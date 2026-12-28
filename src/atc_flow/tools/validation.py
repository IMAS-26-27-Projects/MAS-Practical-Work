"""Facts of one attempt of Safety Validation (no LLM): what each manoeuvre leaves behind.

:func:`load_validation_case` reads ``01``, ``01b``, ``02`` and ``03`` (and, on a retry, the ``04``
of the previous attempt), applies all the manoeuvres together and runs the detector.

A manoeuvre is responsible for:

* every conflict of ``02`` that is still there and has the aircraft it moves;
* every new conflict that disappears without it, also between other aircraft. For example, at an
  airport with reduced capacity a delayed arrival can put another arrival over the limit. If no
  manoeuvre alone explains it, the ones that move its aircraft are responsible, or all of them.

The tools of the crew are the ones of Surveillance (``conflict_detection`` and
``conflict_severity``), applied to the modified plans. They take no arguments: code gives them the
folder, so an agent cannot read the wrong files.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from atc_flow.models import (
    SAFETY_VALIDATION_FILE,
    SURVEILLANCE_FILE,
    TACTICAL_RESOLUTION_FILE,
    ClassifiedConflict,
    Manoeuvre,
    RejectedAttempt,
    SafetyValidationOutput,
    SupervisorReviews,
    SurveillanceOutput,
    TacticalOutput,
    UnsolvedConflict,
    ValidationDecision,
    read_output,
)
from atc_flow.tools.conflict_tool import ConflictDetectionTool
from atc_flow.tools.severity import (
    SeverityTool,
    classify_conflicts,
    detect_with_context,
    load_inputs,
)


@dataclass(frozen=True)
class ValidationCase:
    """The manoeuvres to judge, in the order of ``03``, and everything known about them."""

    tactical: TacticalOutput
    conflicts: dict[str, ClassifiedConflict]
    """Conflicts of 02, by id."""
    remaining: dict[str, list[ClassifiedConflict]]
    """What the detector still finds because of each manoeuvre, by the conflict it solves."""
    attempts: dict[str, list[RejectedAttempt]] = field(default_factory=dict)
    """Manoeuvres rejected in earlier attempts, by conflict id."""
    kept: frozenset[str] = frozenset()
    """Conflicts whose manoeuvre was already approved in the previous attempt."""
    priority_aircraft: frozenset[str] = frozenset()

    @property
    def manoeuvres(self) -> dict[str, Manoeuvre]:
        return {m.conflict_id: m for m in self.tactical.manoeuvres}

    def output(self, reviews: SupervisorReviews) -> SafetyValidationOutput:
        """Content of ``04``: the reviews of the supervisor merged with the facts."""
        manoeuvres = self.manoeuvres
        return SafetyValidationOutput(
            iteration=self.tactical.iteration,
            decisions=[
                ValidationDecision.from_review(
                    review,
                    manoeuvres[review.conflict_id],
                    self.remaining[review.conflict_id],
                    self.conflicts[review.conflict_id],
                    self.attempts.get(review.conflict_id, []),
                )
                for review in reviews.reviews
            ],
            unsolved=[
                UnsolvedConflict(
                    conflict=conflict, earlier_attempts=self.attempts.get(conflict_id, [])
                )
                for conflict_id, conflict in self.conflicts.items()
                if conflict_id not in manoeuvres
            ],
        )


def load_validation_case(output_dir: str | Path) -> ValidationCase:
    """Read the files of this attempt and run the detector on the modified plans."""
    folder = Path(output_dir)
    data, constraints, graph = load_inputs(folder)
    tactical = read_output(folder / TACTICAL_RESOLUTION_FILE, TacticalOutput)
    surveillance = read_output(folder / SURVEILLANCE_FILE, SurveillanceOutput)
    original = {p.aircraft_id: p for p in data.flight_plans}
    moved = {m.aircraft_id: m.modified_flight_plan for m in tactical.manoeuvres}

    def conflicts_after(changes: dict) -> list[ClassifiedConflict]:
        plans = list((original | changes).values())
        found = detect_with_context(data, constraints, graph, plans)
        labels = classify_conflicts(found, graph, constraints.zones)
        return found.with_classifications(labels).conflicts

    after = conflicts_after(moved)
    known = {c.conflict_id for c in surveillance.conflicts}
    responsible = {c.conflict_id: moved.keys() & set(c.aircraft) for c in after}
    if new := responsible.keys() - known:
        without = {
            aircraft_id: {
                c.conflict_id
                for c in conflicts_after({a: p for a, p in moved.items() if a != aircraft_id})
            }
            for aircraft_id in moved
        }
        for conflict_id in new:
            causes = {a for a, left in without.items() if conflict_id not in left}
            responsible[conflict_id] = causes or responsible[conflict_id] or set(moved)

    attempts, kept = _previous_attempt(folder, tactical)
    return ValidationCase(
        tactical=tactical,
        conflicts={c.conflict_id: c for c in surveillance.conflicts},
        remaining={
            m.conflict_id: [c for c in after if m.aircraft_id in responsible[c.conflict_id]]
            for m in tactical.manoeuvres
        },
        attempts=attempts,
        kept=kept,
        priority_aircraft=frozenset(
            p.aircraft_id for p in data.priorities if p.level != "normal" or not p.may_be_moved
        ),
    )


def _previous_attempt(
    folder: Path, tactical: TacticalOutput
) -> tuple[dict[str, list[RejectedAttempt]], frozenset[str]]:
    """Rejected attempts and approved conflicts of the previous ``04``; nothing on the first
    attempt, even if there is an old ``04`` in the folder."""
    if tactical.iteration == 0:
        return {}, frozenset()
    previous = read_output(folder / SAFETY_VALIDATION_FILE, SafetyValidationOutput)
    if previous.iteration != tactical.iteration - 1:
        raise ValueError(
            f"{SAFETY_VALIDATION_FILE} is of iteration {previous.iteration} and "
            f"{TACTICAL_RESOLUTION_FILE} of iteration {tactical.iteration}: on a retry, 04 must be "
            "the one of the previous attempt"
        )
    attempts = {d.conflict_id: d.attempts_so_far(previous.iteration) for d in previous.decisions}
    attempts |= {u.conflict_id: u.earlier_attempts for u in previous.unsolved}
    now = {m.conflict_id: m for m in tactical.manoeuvres}
    kept = frozenset(
        d.conflict_id
        for d in previous.decisions
        if d.decision == "approved"
        and d.conflict_id in now
        and now[d.conflict_id].modified_flight_plan == d.manoeuvre.modified_flight_plan
    )
    return attempts, kept


# --------------------------------------------------------------------------- tools


def _change(manoeuvre: Manoeuvre) -> dict[str, Any]:
    """The manoeuvre without its flight plan, which the agents do not need."""
    return manoeuvre.model_dump(
        exclude={"modified_flight_plan", "rationale", "option_id"}, exclude_none=True
    )


class NoInput(BaseModel):
    """The tools of Safety Validation take no arguments; those that an agent adds are ignored."""


class ManoeuvreCheckTool(ConflictDetectionTool):
    """``ConflictDetectionTool`` on the plans modified by the manoeuvres of ``03``."""

    description: str = (
        "Applies all the proposed manoeuvres together and runs the conflict detector on the "
        "result. Takes no arguments. Returns JSON with one entry per manoeuvre: the conflict it "
        "should solve, the change, and remaining_conflicts, the conflicts that are left because "
        "of it (empty if there are none)."
    )
    args_schema: type[BaseModel] = NoInput
    folder: str = ""
    used: bool = False
    """True once a call has worked; the guardrails of the crew require it."""

    def _run(self, **_ignored: Any) -> str:
        case = load_validation_case(self.folder)
        self.used = True
        hidden = {"conflict_type", "severity", "handling_rules", "movable_aircraft"}
        return json.dumps(
            [
                _change(m)
                | {
                    "remaining_conflicts": [
                        c.model_dump(exclude=hidden, exclude_none=True)
                        for c in case.remaining[m.conflict_id]
                    ]
                }
                for m in case.tactical.manoeuvres
            ]
        )


class ManoeuvreSeverityTool(SeverityTool):
    """``SeverityTool`` on the plans modified by the manoeuvres of ``03``."""

    description: str = (
        "Gives the context to judge each proposed manoeuvre. Takes no arguments. Returns JSON "
        "with one entry per manoeuvre: the change, the reason of the controller, the conflict it "
        "should solve, whether it moves a priority flight and who else may be moved, the type "
        "and severity of every remaining conflict, whether it was already approved in the "
        "previous attempt, and the manoeuvres already rejected for that conflict."
    )
    args_schema: type[BaseModel] = NoInput
    folder: str = ""
    used: bool = False
    """True once a call has worked; the guardrails of the crew require it."""

    def _run(self, **_ignored: Any) -> str:
        case = load_validation_case(self.folder)
        self.used = True
        entries = []
        for m in case.tactical.manoeuvres:
            conflict = case.conflicts[m.conflict_id]
            entries.append(
                _change(m)
                | {
                    "controller_reason": m.rationale,
                    "conflict_type": conflict.conflict_type,
                    "conflict_severity": conflict.severity,
                    "moves_priority_flight": m.aircraft_id in case.priority_aircraft,
                    "movable_aircraft": conflict.movable_aircraft,
                    "handling_rules": conflict.handling_rules,
                    "nearby_zones": conflict.nearby_zones,
                    "remaining_conflicts": [
                        {
                            "conflict_id": c.conflict_id,
                            "aircraft": c.aircraft,
                            "conflict_type": c.conflict_type,
                            "severity": c.severity,
                            "time_to_conflict_s": c.time_to_conflict_s,
                        }
                        for c in case.remaining[m.conflict_id]
                    ],
                    "already_approved": m.conflict_id in case.kept,
                    "earlier_rejections": [
                        _change(a.manoeuvre) | {"reason": a.reason}
                        for a in case.attempts.get(m.conflict_id, [])
                    ],
                }
            )
        return json.dumps(entries)

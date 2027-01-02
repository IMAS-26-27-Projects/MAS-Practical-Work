"""Facts, checks by code and Markdown of ``report.md`` (no LLM).

:func:`load_report_case` reads ``01``, ``01b``, ``02`` and, if there were conflicts, ``04``. The
agents of the Reporting crew only choose the reason of each radio instruction and write short
texts (:class:`~atc_flow.models.ReportContent`); :func:`render_report` puts them next to the facts,
which always come from the files.

**Final check.** Safety Validation applies all the manoeuvres together, but the rejected ones of
the last attempt are not flown: those aircraft keep their original plan. So the detector runs once
more with only the approved manoeuvres. A conflict that nobody flagged goes to the human
controller (``ReportCase.new_conflicts``).
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from atc_flow.models import (
    REPORT_FILE,
    SAFETY_VALIDATION_FILE,
    SURVEILLANCE_FILE,
    AirspaceConstraintsOutput,
    ClassifiedConflict,
    DataManagementOutput,
    InstructionReason,
    Manoeuvre,
    RadioMessage,
    RejectedAttempt,
    ReportContent,
    ReportTexts,
    SafetyValidationOutput,
    SurveillanceOutput,
    ValidationDecision,
    read_output,
)
from atc_flow.tools.phraseology import PhraseologyError, PhraseologyTool, instruction_for
from atc_flow.tools.severity import detect_with_context, load_inputs, never_cache

REASON_BY_SOURCE: dict[str, InstructionReason] = {
    "weather": "weather",
    "airspace": "restricted_area",
    "airport": "airport",
}
"""Reason of an instruction that solves a conflict with a zone, by the source of the zone."""


@dataclass(frozen=True)
class ReportCase:
    """Everything the report needs, read from the files of one run."""

    data: DataManagementOutput
    constraints: AirspaceConstraintsOutput
    surveillance: SurveillanceOutput
    validation: SafetyValidationOutput
    reasons: dict[str, InstructionReason] = field(default_factory=dict)
    """Reason of the instruction of each approved manoeuvre, by conflict id."""
    instructions: dict[str, str] = field(default_factory=dict)
    """Radio instruction of each approved manoeuvre that has a standard one, by conflict id."""
    no_instruction: dict[str, str] = field(default_factory=dict)
    """Why an approved manoeuvre has no standard instruction, by conflict id."""
    new_conflicts: tuple[ClassifiedConflict, ...] = ()
    """Conflicts left with only the approved manoeuvres that were not flagged."""

    @property
    def approved(self) -> list[ValidationDecision]:
        return [d for d in self.validation.decisions if d.decision == "approved"]

    @property
    def flagged(self) -> dict[str, list[RejectedAttempt]]:
        """Conflicts that require a human controller, with their rejected manoeuvres."""
        flagged = {
            d.conflict_id: d.attempts_so_far(self.validation.iteration)
            for d in self.validation.decisions
            if d.decision == "rejected"
        }
        return flagged | {u.conflict_id: u.earlier_attempts for u in self.validation.unsolved}

    @property
    def open_ids(self) -> list[str]:
        """Every conflict that a human controller has to solve: the flagged and the new ones."""
        return [*self.flagged, *(c.conflict_id for c in self.new_conflicts)]

    @property
    def solved_ids(self) -> list[str]:
        return [d.conflict_id for d in self.approved if d.conflict_id not in self.open_ids]

    @property
    def on_hold(self) -> dict[str, list[str]]:
        """Aircraft whose clearance must wait, with the new conflicts to check first."""
        cleared = {d.manoeuvre.aircraft_id for d in self.approved}
        waiting: dict[str, list[str]] = {}
        for conflict in self.new_conflicts:
            for aircraft_id in sorted(cleared & set(conflict.aircraft)) or sorted(cleared):
                waiting.setdefault(aircraft_id, []).append(conflict.conflict_id)
        return waiting

    @property
    def attempts(self) -> int:
        return self.validation.iteration + 1 if self.surveillance.conflicts else 0

    def facts(self) -> dict[str, Any]:
        """What the agents see: only what the report needs, without trajectories or polygons."""
        flagged, open_ids, on_hold = self.flagged, self.open_ids, self.on_hold
        nearby = {z for c in self.surveillance.conflicts for z in c.nearby_zones}
        nearby |= {c.zone_conflict.zone_id for c in self.surveillance.conflicts if c.zone_conflict}
        levels = {p.aircraft_id: p.level for p in self.data.priorities}
        return {
            "counts": {
                "aircraft": len(self.data.aircraft),
                "valid_flight_plans": len(self.data.flight_plans),
                "rejected_flight_plans": len(self.data.rejected_plans),
                "constraint_zones": len(self.constraints.zones),
                "conflicts": len(self.surveillance.conflicts),
                "solved": len(self.solved_ids),
                "require_human_controller": len(open_ids),
                "attempts_of_tactical_resolution": self.attempts,
            },
            "flights": [
                {
                    "aircraft_id": p.aircraft_id,
                    "route": p.route,
                    "flight_level": p.cruise_altitude_ft / 100,
                    "priority": levels.get(p.aircraft_id, "normal"),
                }
                for p in self.data.flight_plans
            ],
            "zones_by_type": dict(Counter(z.type for z in self.constraints.zones)),
            "zones_near_a_conflict": [
                z.model_dump(include={"zone_id", "type", "source", "severity", "description"})
                for z in self.constraints.zones
                if z.zone_id in nearby
            ],
            "conflicts": [
                _conflict_facts(c)
                | {"status": "requires_human_controller" if c.conflict_id in open_ids else "solved"}
                for c in self.surveillance.conflicts
            ],
            "approved_manoeuvres": [
                {"conflict_id": d.conflict_id}
                | _change(d.manoeuvre)
                | {"why": d.manoeuvre.rationale, "supervisor": d.reason}
                | ({"clearance": "on hold"} if d.manoeuvre.aircraft_id in on_hold else {})
                for d in self.approved
            ],
            "require_human_controller": [
                {
                    "conflict_id": conflict_id,
                    "rejected_manoeuvres": [
                        _change(a.manoeuvre) | {"rejected_because": a.reason} for a in attempts
                    ],
                    "no_allowed_manoeuvre_left": conflict_id
                    in {u.conflict_id for u in self.validation.unsolved},
                }
                for conflict_id, attempts in flagged.items()
            ],
            "new_conflicts_with_only_the_approved_manoeuvres": [
                _conflict_facts(c)
                | {"clearances_on_hold": [a for a, ids in on_hold.items() if c.conflict_id in ids]}
                for c in self.new_conflicts
            ],
            "rejected_flight_plans": [
                {"aircraft_id": r.aircraft_id, "errors": r.errors} for r in self.data.rejected_plans
            ],
        }


def _change(manoeuvre: Manoeuvre) -> dict[str, Any]:
    """The manoeuvre without its flight plan and texts, with the level as said on the radio."""
    change = manoeuvre.model_dump(
        exclude={"modified_flight_plan", "rationale", "option_id", "conflict_id"},
        exclude_none=True,
    )
    if manoeuvre.new_cruise_altitude_ft is not None:
        change["new_flight_level"] = manoeuvre.new_cruise_altitude_ft / 100
    return change


def _conflict_facts(conflict: ClassifiedConflict) -> dict[str, Any]:
    detection = conflict.aircraft_conflict or conflict.zone_conflict
    return {
        "conflict_id": conflict.conflict_id,
        "type": conflict.conflict_type,
        "severity": conflict.severity,
        "nearby_zones": conflict.nearby_zones,
    } | detection.model_dump(exclude_none=True)


def load_report_case(output_dir: str | Path) -> ReportCase:
    """Read the files of a finished run and check the approved manoeuvres once more."""
    folder = Path(output_dir)
    data, constraints, graph = load_inputs(folder)
    surveillance = read_output(folder / SURVEILLANCE_FILE, SurveillanceOutput)
    if not surveillance.conflicts:  # an old 04 may be in the folder: it is not of this run
        return ReportCase(data, constraints, surveillance, SafetyValidationOutput())

    validation = read_output(folder / SAFETY_VALIDATION_FILE, SafetyValidationOutput)
    conflicts = {c.conflict_id: c for c in surveillance.conflicts}
    judged = [d.conflict_id for d in validation.decisions]
    judged += [u.conflict_id for u in validation.unsolved]
    if sorted(judged) != sorted(conflicts):
        raise ValueError(
            f"{SAFETY_VALIDATION_FILE} does not have the same conflicts as {SURVEILLANCE_FILE}: "
            "the files are of different runs"
        )

    plans = {p.aircraft_id: p for p in data.flight_plans}
    speeds = {a.id: a.speed_kt for a in data.aircraft}
    sources = {z.zone_id: z.source for z in constraints.zones}
    reasons: dict[str, InstructionReason] = {}
    instructions, no_instruction = {}, {}
    final_plans = dict(plans)
    for decision in validation.decisions:
        if decision.decision != "approved":
            continue
        conflict_id, manoeuvre = decision.conflict_id, decision.manoeuvre
        zone = conflicts[conflict_id].zone_conflict
        reasons[conflict_id] = REASON_BY_SOURCE[sources[zone.zone_id]] if zone else "traffic"
        aircraft_id = manoeuvre.aircraft_id
        final_plans[aircraft_id] = manoeuvre.modified_flight_plan
        try:
            instructions[conflict_id] = instruction_for(
                manoeuvre, plans[aircraft_id], speeds[aircraft_id], reasons[conflict_id]
            )
        except PhraseologyError as error:
            no_instruction[conflict_id] = str(error)

    case = ReportCase(
        data, constraints, surveillance, validation, reasons, instructions, no_instruction
    )
    left = detect_with_context(data, constraints, graph, list(final_plans.values())).conflicts
    new = tuple(c for c in left if c.conflict_id not in case.flagged)
    return ReportCase(
        data, constraints, surveillance, validation, reasons, instructions, no_instruction, new
    )


# --------------------------------------------------------------------------- content by code


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def content_by_code(case: ReportCase) -> ReportContent:
    """The content without an LLM: the reason follows from the conflict; the texts are counts."""
    checked = _count(len(case.data.flight_plans), "flight plan")
    found = _count(len(case.surveillance.conflicts), "conflict")
    return ReportContent(
        written_by="code",
        radio=[
            RadioMessage(conflict_id=i, reason=case.reasons[i], instruction=text)
            for i, text in case.instructions.items()
        ],
        texts=ReportTexts(
            situation=f"{checked} checked, {found} detected."
            if case.data.flight_plans
            else "There is no valid flight plan.",
            resolution=f"{_count(len(case.solved_ids), 'conflict')} solved with an approved "
            f"manoeuvre, {len(case.open_ids)} for a human controller."
            if case.surveillance.conflicts
            else "No manoeuvre was needed.",
        ),
    )


# --------------------------------------------------------------------------- Markdown


def _one_line(text: str) -> str:
    """Texts of an agent cannot add headings, lists or tables to the report."""
    return " ".join(text.split())


def _conflict_line(conflict: ClassifiedConflict) -> str:
    label = f"{conflict.conflict_type}, severity {conflict.severity}"
    c, z = conflict.aircraft_conflict, conflict.zone_conflict
    if c is not None:
        return (
            f"`{conflict.conflict_id}`: {c.aircraft_1} vs {c.aircraft_2} at t={c.time_s} s, "
            f"{c.horizontal_distance_nm} NM / {c.vertical_distance_ft} ft "
            f"(segments {'-'.join(c.segment_1)} / {'-'.join(c.segment_2)}), {label}"
        )
    return (
        f"`{conflict.conflict_id}`: {z.aircraft_id} in zone {z.zone_id} from t={z.entry_time_s} s, "
        f"{label}"
    )


def render_report(
    case: ReportCase,
    content: ReportContent,
    routes: Sequence[str] = (),
    fallback_steps: Sequence[str] = (),
) -> str:
    """The Markdown report. ``routes`` and ``fallback_steps`` are only known by the flow."""
    data, surveillance, validation = case.data, case.surveillance, case.validation
    texts, notes = content.texts, {n.conflict_id: n.note for n in content.texts.controller_notes}

    lines = ["# ATC Report", "", "## Situation", "", _one_line(texts.situation), ""]
    lines.append(f"- Scenario: `{data.scenario_dir}`")
    lines.append(f"- Valid flight plans: {len(data.flight_plans)} of {len(data.aircraft)} aircraft")
    lines.append(f"- Invalid flight plans: {len(data.rejected_plans)}")
    lines.append(f"- Constraint zones: {len(case.constraints.zones)}")
    if not data.flight_plans:
        lines.append("- **No valid flight plan: there was nothing to check.**")
    else:
        lines.append(f"- Conflicts detected: {len(surveillance.conflicts)}")

    if surveillance.conflicts:
        lines += ["", "## Conflicts", ""]
        lines += [f"- {_conflict_line(c)}" for c in surveillance.conflicts]

    lines += ["", "## Resolutions and clearances", "", _one_line(texts.resolution)]
    if case.approved:
        lines.append("")
    for d in case.approved:
        m = d.manoeuvre
        line = (
            f"- Approved `{d.conflict_id}`: {m.aircraft_id} {m.type}, "
            f"cruise {m.modified_flight_plan.cruise_altitude_ft:g} ft"
        )
        lines.append(line + (f". Supervisor: {_one_line(d.reason)}" if d.reason else ""))
    # One plan per aircraft, so one clearance, also if it solves several conflicts.
    clearances: dict[str, tuple[str, list[str]]] = {}
    aircraft = {d.conflict_id: d.manoeuvre.aircraft_id for d in case.approved}
    for message in content.radio:
        _, solved = clearances.setdefault(aircraft[message.conflict_id], (message.instruction, []))
        solved.append(f"`{message.conflict_id}`")
    if clearances:
        lines += ["", "Radio instructions:", ""]
    for aircraft_id, (text, ids) in clearances.items():
        line = f'- "{text}" (solves {", ".join(ids)})'
        if new := case.on_hold.get(aircraft_id):
            line += f". **Do not give it yet**: check {', '.join(f'`{i}`' for i in new)} first"
        lines.append(line)

    human = []
    for d in validation.decisions:
        if d.decision == "rejected":
            human.append(
                f"- **Requires human controller** `{d.conflict_id}`: last manoeuvre "
                f"{d.manoeuvre.aircraft_id} {d.manoeuvre.type}, rejected because: "
                f"{_one_line(d.reason)} ({len(d.earlier_attempts) + 1} attempts)"
            )
            if note := notes.get(d.conflict_id):
                human.append(f"  - Note: {_one_line(note)}")
    for u in validation.unsolved:
        line = f"- **Requires human controller** `{u.conflict_id}`: no allowed manoeuvre"
        if u.earlier_attempts:
            last = u.earlier_attempts[-1]
            line += (
                f" left, last manoeuvre {last.manoeuvre.aircraft_id} "
                f"{last.manoeuvre.type}, rejected because: {_one_line(last.reason)} "
                f"({len(u.earlier_attempts)} attempts)"
            )
        human.append(line)
        if note := notes.get(u.conflict_id):
            human.append(f"  - Note: {_one_line(note)}")
    for c in case.new_conflicts:
        moved = [a for a, ids in case.on_hold.items() if c.conflict_id in ids]
        human.append(
            f"- **Requires human controller** `{c.conflict_id}`: conflict left when only the "
            f"approved manoeuvres are flown. Check it before giving the clearance of "
            f"{', '.join(moved)}"
        )
        if note := notes.get(c.conflict_id):
            human.append(f"  - Note: {_one_line(note)}")
    for conflict_id, why in case.no_instruction.items():
        human.append(
            f"- **Requires human controller** `{conflict_id}`: the manoeuvre is approved but has "
            f"no standard radio instruction ({why})"
        )
    if human:
        lines += ["", "## Requires human controller", "", *human]

    if data.rejected_plans:
        lines += ["", "## Rejected flight plans", ""]
        for rejected in data.rejected_plans:
            errors = "; ".join(rejected.errors)
            lines.append(f"- Rejected plan {rejected.aircraft_id} (not checked): {errors}")

    lines += ["", "## Run", ""]
    if routes:
        lines.append(f"- Routes taken: {' -> '.join(f'`{r}`' for r in routes)}")
    lines.append(f"- Attempts of Tactical Resolution: {case.attempts}")
    if data.flight_plans:
        classified = surveillance.classified_by
        if surveillance.crew_error:
            # Only the first line, as in the other steps: more lines would break the list.
            error = (surveillance.crew_error.strip().splitlines() or [""])[0]
            classified += f" (crew failed: {error})"
        lines.append(f"- Conflicts classified by: {classified}")
    lines.append(f"- Texts of this report written by: {content.written_by}")
    lines += [f"- LLM failed, decided by code: {step}" for step in fallback_steps]
    return "\n".join(lines) + "\n"


def write_report(
    output_dir: str | Path,
    content: ReportContent | None = None,
    routes: Sequence[str] = (),
    fallback_steps: Sequence[str] = (),
    case: ReportCase | None = None,
) -> Path:
    """Write ``report.md``; without ``content``, code writes it all."""
    case = case or load_report_case(output_dir)
    path = Path(output_dir) / REPORT_FILE
    text = render_report(case, content or content_by_code(case), routes, fallback_steps)
    path.write_text(text, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- tools


class NoInput(BaseModel):
    """The tool takes no arguments; those that an agent adds are ignored."""


class ReportFactsTool(BaseTool):
    """Facts of the run, from the folder given by code."""

    name: str = "report_facts"
    description: str = (
        "Reads the files of the run and returns JSON with the facts for the report: counts, "
        "flights, zones, conflicts with their status, approved manoeuvres, conflicts that require "
        "a human controller and rejected flight plans. Takes no arguments."
    )
    args_schema: type[BaseModel] = NoInput
    cache_function: Any = never_cache
    folder: str = ""
    used: bool = False
    """True once a call has worked; the guardrails of the crew require it."""

    def _run(self, **_ignored: Any) -> str:
        facts = load_report_case(self.folder).facts()
        self.used = True
        return json.dumps(facts)


class InstructionInput(BaseModel):
    conflict_id: str = Field(..., description="Conflict solved by the approved manoeuvre")
    reason: InstructionReason = Field(
        ...,
        description="traffic (another aircraft), weather, restricted_area or airport",
    )


class RadioInstructionTool(PhraseologyTool):
    """``PhraseologyTool`` on the folder given by code."""

    description: str = (
        "Writes the standard radio instruction of one approved manoeuvre, e.g. 'AC2, climb to "
        "flight level 320, due traffic'. Give the conflict id and the reason; the template and "
        "the values come from the manoeuvre."
    )
    args_schema: type[BaseModel] = InstructionInput
    folder: str = ""
    used: bool = False
    """True once a call has worked; the guardrails of the crew require it."""

    def _run(self, conflict_id: str, reason: str, **_ignored: Any) -> str:
        text = super()._run(self.folder, conflict_id, reason)
        self.used = True
        return text

#!/usr/bin/env python
"""ATC flow: the six crews, the two routers and the bounded retry loop (Task 1 report, 3.4).

    data_management -> airspace_constraints -> surveillance -> Router 1
      Router 1: conflicts    -> tactical_resolution -> safety_validation -> Router 2
                no conflicts -> reporting
      Router 2: all approved                -> reporting
                rejected and iteration < 2  -> tactical_resolution (rejected conflicts only)
                rejected and iteration == 2 -> reporting, flagged "requires human controller"

The crews exist as skeletons (``crews/``) but are not called yet: each step is a deterministic
placeholder (marked ``TODO(crew)``) that each crew issue (#43-#48) replaces with its kickoff.
So the flow runs end to end without an LLM, the routers decide on real data and
``crewai flow plot`` draws the whole design. Every step reads and writes its intermediate file
in ``output/`` with the models of ``models.py``.

Tactical Resolution reads only ``02`` on the first attempt and only ``04`` on a retry; both
files are self-contained (#32). The iteration counter lives in the flow state, so no agent can
skip the retry limit.

Run:
    crewai run                                  # default scenario
    ATC_SCENARIO=data/scenarios/sample_no_conflict crewai run
    crewai flow plot                            # opens the diagram, copied to docs/task2/
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping
from pathlib import Path

from crewai.flow import Flow, listen, or_, router, start
from pydantic import BaseModel, Field

from atc_flow.models import (
    AIRSPACE_CONSTRAINTS_FILE,
    DATA_MANAGEMENT_FILE,
    REPORT_FILE,
    SAFETY_VALIDATION_FILE,
    SURVEILLANCE_FILE,
    TACTICAL_RESOLUTION_FILE,
    AircraftPriority,
    AircraftRecord,
    AirspaceConstraintsOutput,
    ClassifiedConflict,
    ConflictClassification,
    ConflictClassifications,
    DataManagementOutput,
    Manoeuvre,
    SafetyValidationOutput,
    SupervisorReview,
    SupervisorReviews,
    SurveillanceOutput,
    TacticalOutput,
    Trajectory,
    ValidationDecision,
    read_output,
    write_output,
)
from atc_flow.tools.conflict_detection import (
    PlanValidationError,
    build_trajectory,
    detect_conflicts,
    load_airspace_graph,
    load_flight_plans,
    validate_plan,
)

DEFAULT_SCENARIO = "data/scenarios/sample_conflict"

# Copy of the `crewai flow plot` diagram kept in the repository (Task 2 delivery, #15).
PLOT_DIR = Path(__file__).resolve().parents[2] / "docs" / "task2" / "flow_plot"

# Router labels. They must differ from the names of the methods that listen to them.
CONFLICTS = "conflicts_detected"
NO_CONFLICTS = "no_conflicts"
ALL_APPROVED = "all_approved"
RETRY = "retry_rejected"
FLAGGED = "requires_human_controller"

MAX_RETRIES = 2
"""Times the flow may go back to Tactical Resolution; at most MAX_RETRIES + 1 attempts."""

# Placeholder manoeuvre until the Tactical Resolution crew exists: a level change of a movable
# aircraft, a different one on each attempt (the first one is the worked example of the report),
# cycled if MAX_RETRIES grows.
PLACEHOLDER_LEVEL_CHANGES_FT = (2000.0, -2000.0, 4000.0)


class ATCState(BaseModel):
    scenario_dir: str = Field(default_factory=lambda: os.getenv("ATC_SCENARIO", DEFAULT_SCENARIO))
    output_dir: str = Field(default_factory=lambda: os.getenv("ATC_OUTPUT", "output"))
    data: DataManagementOutput | None = None
    constraints: AirspaceConstraintsOutput | None = None
    surveillance: SurveillanceOutput | None = None
    tactical: TacticalOutput | None = None
    validation: SafetyValidationOutput | None = None
    iteration: int = 0
    tactical_inputs: list[str] = Field(
        default_factory=list, description="File read by Tactical Resolution on each attempt"
    )
    routes: list[str] = Field(default_factory=list, description="Labels returned by the routers")
    flagged_conflicts: list[str] = Field(
        default_factory=list, description="Conflicts that require a human controller"
    )


def classify_conflicts(surveillance: SurveillanceOutput) -> ConflictClassifications:
    """TODO(crew): Conflict Analyst with SeverityTool (#40, #45). Placeholder rule: type from
    the segments, severity "medium", earliest conflict first. Returns ids and labels only."""
    classifications = []
    for conflict in sorted(surveillance.conflicts, key=lambda c: c.time_to_conflict_s):
        c = conflict.aircraft_conflict
        if c is None:
            conflict_type = "aircraft_zone"
        elif c.segment_1 == list(reversed(c.segment_2)):
            conflict_type = "head_on"
        elif c.segment_1 == c.segment_2:
            conflict_type = "same_direction"
        else:
            conflict_type = "crossing"
        classifications.append(
            ConflictClassification(
                conflict_id=conflict.conflict_id, conflict_type=conflict_type, severity="medium"
            )
        )
    return ConflictClassifications(classifications=classifications)


def placeholder_manoeuvre(
    conflict: ClassifiedConflict,
    data: DataManagementOutput,
    iteration: int,
    moved: Mapping[str, Manoeuvre],
    kept: Mapping[str, Manoeuvre],
) -> Manoeuvre:
    """TODO(crew): ROA + EC. Change the level of the last aircraft that may be moved.

    An aircraft has one flight plan per attempt (see ``TacticalOutput``): if it is already moved
    in this attempt (``moved``), its change is reused; an aircraft of an approved manoeuvre
    (``kept``) is not moved again unless it is the only option.

    With the crew, the EC returns ``ManoeuvreChoices`` and code builds each manoeuvre with
    ``Manoeuvre.from_choice`` from the output of ``ResolutionOptionsTool`` (#41, #46).
    """
    candidates = conflict.movable_aircraft or conflict.aircraft
    free = [a for a in candidates if a not in kept]
    reuse = [a for a in candidates if a in moved] or ([] if free else candidates)
    if reuse:
        same = (moved | kept)[reuse[-1]]
        return same.model_copy(
            update={
                "conflict_id": conflict.conflict_id,
                "rationale": f"Placeholder: same change of {same.aircraft_id} as for "
                f"{same.conflict_id}.",
            }
        )
    aircraft_id = free[-1]
    plan = next(p for p in data.flight_plans if p.aircraft_id == aircraft_id)
    change = PLACEHOLDER_LEVEL_CHANGES_FT[iteration % len(PLACEHOLDER_LEVEL_CHANGES_FT)]
    level = plan.cruise_altitude_ft + change
    return Manoeuvre(
        conflict_id=conflict.conflict_id,
        aircraft_id=aircraft_id,
        type="level_change",
        new_cruise_altitude_ft=level,
        modified_flight_plan=plan.model_copy(update={"cruise_altitude_ft": level}),
        rationale="Placeholder: fixed level change until the Tactical Resolution crew exists.",
    )


def review_manoeuvres(
    tactical: TacticalOutput, remaining: dict[str, list[ClassifiedConflict]]
) -> SupervisorReviews:
    """TODO(crew): ATC Supervisor. Reject a manoeuvre if its aircraft is still in conflict.

    Module-level so that the tests can force rejections.
    """
    reviews = []
    for manoeuvre in tactical.manoeuvres:
        left = remaining[manoeuvre.conflict_id]
        if left:
            reviews.append(
                SupervisorReview(
                    conflict_id=manoeuvre.conflict_id,
                    decision="rejected",
                    reason=f"{manoeuvre.aircraft_id} still in conflict: "
                    + ", ".join(c.conflict_id for c in left),
                    suggestion="Try another level or a reroute",
                )
            )
        else:
            reviews.append(SupervisorReview(conflict_id=manoeuvre.conflict_id, decision="approved"))
    return SupervisorReviews(reviews=reviews)


class ATCFlow(Flow[ATCState]):
    def _path(self, name: str) -> Path:
        return Path(self.state.output_dir) / name

    def _graph(self):
        return load_airspace_graph(Path(self.state.data.scenario_dir) / "airspace.graphml")

    @start()
    def data_management(self):
        """TODO(crew): Data Management Crew - validate and normalise the input files."""
        scenario = Path(self.state.scenario_dir)
        missing = [
            f
            for f in ("airspace.graphml", "aircraft.json", "flight_plans.json")
            if not (scenario / f).exists()
        ]
        if missing:
            raise FileNotFoundError(f"Scenario {scenario} is missing: {', '.join(missing)}")

        graph = load_airspace_graph(scenario / "airspace.graphml")
        aircraft = [
            AircraftRecord(**item)
            for item in json.loads((scenario / "aircraft.json").read_text(encoding="utf-8"))
        ]
        by_id = {a.id: a for a in aircraft}
        data = DataManagementOutput(
            scenario_dir=str(scenario),
            aircraft=aircraft,
            flight_plans=[],
            priorities=[AircraftPriority(aircraft_id=a.id) for a in aircraft],
        )
        for plan in load_flight_plans(scenario / "flight_plans.json"):
            errors = validate_plan(plan, set(by_id), graph)
            if errors:
                data.rejected_plans.append(
                    PlanValidationError(aircraft_id=plan.aircraft_id, errors=errors)
                )
                continue
            data.flight_plans.append(plan)
            data.trajectories.append(
                Trajectory(
                    aircraft_id=plan.aircraft_id,
                    points=build_trajectory(plan, by_id[plan.aircraft_id], graph),
                )
            )
        self.state.data = data
        write_output(self._path(DATA_MANAGEMENT_FILE), self.state.data)

    @listen(data_management)
    def airspace_constraints(self):
        """TODO(crew): Airspace Constraints Crew - wind and constraint zones.

        The optional inputs (weather, restricted zones, airport constraints) are not read yet,
        so the file has no wind and no zones, as for the course scenarios.
        """
        self.state.constraints = AirspaceConstraintsOutput()
        write_output(self._path(AIRSPACE_CONSTRAINTS_FILE), self.state.constraints)

    @listen(airspace_constraints)
    def surveillance(self):
        """TODO(crew): Surveillance & Conflict Crew - agents call ConflictDetectionTool.

        Code adds to each conflict the context of 01 and 01b, so 02 is self-contained. The
        Conflict Analyst only returns type, severity and order by conflict id; code applies them.
        """
        data = self.state.data
        detection = detect_conflicts(data.aircraft, data.flight_plans, self._graph())
        surveillance = SurveillanceOutput(
            # TODO(#40): pass nearby_zones from the zones of 01b.
            conflicts=[
                ClassifiedConflict.from_detection(c, data.priorities) for c in detection.conflicts
            ],
            checked_aircraft=[p.aircraft_id for p in data.flight_plans],
            lateral_threshold_nm=detection.lateral_threshold_nm,
            vertical_threshold_ft=detection.vertical_threshold_ft,
        )
        self.state.surveillance = surveillance.with_classifications(
            classify_conflicts(surveillance)
        )
        write_output(self._path(SURVEILLANCE_FILE), self.state.surveillance)

    # `emit` declares the possible outcomes so that `crewai flow plot` can draw every branch.
    @router(surveillance, emit=[CONFLICTS, NO_CONFLICTS])
    def route_on_conflicts(self) -> str:
        """Router 1 (mandatory): Tactical Resolution only when there are conflicts."""
        label = CONFLICTS if self.state.surveillance.has_conflicts else NO_CONFLICTS
        self.state.routes.append(label)
        return label

    @listen(or_(CONFLICTS, RETRY))
    def tactical_resolution(self):
        """TODO(crew): Tactical Resolution Crew, kickoff with inputs={"conflicts_file": source}.

        Reads only 02 on the first attempt and only 04 on a retry. On a retry only the rejected
        conflicts are solved again; the approved manoeuvres are kept.
        """
        if self.state.iteration == 0:
            source = self._path(SURVEILLANCE_FILE)
            to_solve = read_output(source, SurveillanceOutput).conflicts
            kept: list[Manoeuvre] = []
        else:
            source = self._path(SAFETY_VALIDATION_FILE)
            validation = read_output(source, SafetyValidationOutput)
            to_solve = validation.rejected_conflicts
            kept = [d.manoeuvre for d in validation.decisions if d.decision == "approved"]
        self.state.tactical_inputs.append(source.name)
        # TODO(#41, #46): solve conflicts that share an aircraft together (one cluster).
        frozen = {m.aircraft_id: m for m in kept}
        moved: dict[str, Manoeuvre] = {}
        solved = []
        for conflict in to_solve:
            manoeuvre = placeholder_manoeuvre(
                conflict, self.state.data, self.state.iteration, moved, frozen
            )
            moved.setdefault(manoeuvre.aircraft_id, manoeuvre)
            solved.append(manoeuvre)
        self.state.tactical = TacticalOutput(
            iteration=self.state.iteration, manoeuvres=kept + solved
        )
        write_output(self._path(TACTICAL_RESOLUTION_FILE), self.state.tactical)

    @listen(tactical_resolution)
    def safety_validation(self):
        """TODO(crew): Safety Validation Crew.

        VO: run the detector on the modified plans (already the real detector). SUP: review
        each manoeuvre (placeholder rule). Code merges the reviews with the detector result and
        the conflicts of 02, so 04 is self-contained for a retry (#32).
        """
        data, tactical = self.state.data, self.state.tactical
        plans = {p.aircraft_id: p for p in data.flight_plans}
        for manoeuvre in tactical.manoeuvres:
            # One plan per aircraft is guaranteed by TacticalOutput, so nothing is overwritten.
            plans[manoeuvre.aircraft_id] = manoeuvre.modified_flight_plan
        detection = detect_conflicts(data.aircraft, list(plans.values()), self._graph())
        # Remaining conflicts with their context, also the new ones that are not in 02.
        remaining = {
            m.conflict_id: [
                ClassifiedConflict.from_detection(c, data.priorities)
                for c in detection.conflicts
                if m.aircraft_id in (c.aircraft_1, c.aircraft_2)
            ]
            for m in tactical.manoeuvres
        }
        reviews = review_manoeuvres(tactical, remaining)
        manoeuvres = {m.conflict_id: m for m in tactical.manoeuvres}
        conflicts = {c.conflict_id: c for c in self.state.surveillance.conflicts}
        # History of rejected attempts, so a retry never proposes them again.
        previous = self.state.validation
        earlier = (
            {d.conflict_id: d.attempts_so_far(previous.iteration) for d in previous.decisions}
            if previous is not None
            else {}
        )
        self.state.validation = SafetyValidationOutput(
            iteration=self.state.iteration,
            decisions=[
                ValidationDecision.from_review(
                    review,
                    manoeuvres[review.conflict_id],
                    remaining[review.conflict_id],
                    conflicts[review.conflict_id],
                    earlier.get(review.conflict_id, []),
                )
                for review in reviews.reviews
            ],
        )
        write_output(self._path(SAFETY_VALIDATION_FILE), self.state.validation)

    @router(safety_validation, emit=[ALL_APPROVED, RETRY, FLAGGED])
    def route_on_validation(self) -> str:
        """Router 2: report, retry the rejected conflicts, or flag them after the last retry."""
        validation = self.state.validation
        if validation.all_approved:
            label = ALL_APPROVED
        elif self.state.iteration < MAX_RETRIES:
            self.state.iteration += 1
            label = RETRY
        else:
            self.state.flagged_conflicts = validation.rejected_conflict_ids
            label = FLAGGED
        self.state.routes.append(label)
        return label

    @listen(or_(NO_CONFLICTS, ALL_APPROVED, FLAGGED))
    def reporting(self):
        """TODO(crew): Reporting Crew - write the ATC report in Markdown."""
        data, surveillance = self.state.data, self.state.surveillance
        lines = [
            "# ATC Report (placeholder)",
            "",
            f"- Scenario: `{self.state.scenario_dir}`",
            f"- Routes taken: {' -> '.join(f'`{r}`' for r in self.state.routes)}",
            f"- Attempts of Tactical Resolution: {len(self.state.tactical_inputs)}",
            f"- Invalid flight plans: {len(data.rejected_plans)}",
        ]
        if not data.flight_plans:
            lines.append("- **No valid flight plan: there was nothing to check.**")
        else:
            lines.append(f"- Conflicts detected: {len(surveillance.conflicts)}")
        lines.append("")
        for conflict in surveillance.conflicts:
            c = conflict.aircraft_conflict
            if c is None:  # aircraft-zone conflicts arrive with #38
                continue
            lines.append(
                f"- `{conflict.conflict_id}`: {c.aircraft_1} vs {c.aircraft_2} at t={c.time_s} s, "
                f"{c.horizontal_distance_nm} NM / {c.vertical_distance_ft} ft "
                f"(segments {'-'.join(c.segment_1)} / {'-'.join(c.segment_2)}), "
                f"{conflict.conflict_type}, severity {conflict.severity}"
            )
        if self.state.validation is not None:
            lines.append("")
            for d in self.state.validation.decisions:
                m = d.manoeuvre
                if d.decision == "approved":
                    lines.append(
                        f"- Approved `{d.conflict_id}`: {m.aircraft_id} {m.type}, "
                        f"cruise {m.modified_flight_plan.cruise_altitude_ft:g} ft"
                    )
                else:
                    lines.append(
                        f"- **Requires human controller** `{d.conflict_id}`: last manoeuvre "
                        f"{m.aircraft_id} {m.type}, rejected because: {d.reason} "
                        f"({len(d.earlier_attempts) + 1} attempts)"
                    )
        for rejected in data.rejected_plans:
            errors = "; ".join(rejected.errors)
            lines.append(f"- Rejected plan {rejected.aircraft_id} (not checked): {errors}")
        path = self._path(REPORT_FILE)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Report written to {path}")


def kickoff():
    ATCFlow().kickoff()


def plot(target_dir: Path = PLOT_DIR, show: bool = True) -> Path:
    """Entry point of `crewai flow plot`.

    CrewAI writes the diagram (HTML, CSS and JS) to a temporary folder, so a copy is kept in
    ``docs/task2/flow_plot/``. Returns the copied HTML file.
    """
    html = Path(ATCFlow().plot(show=show))
    target_dir.mkdir(parents=True, exist_ok=True)
    for file in html.parent.iterdir():
        shutil.copy2(file, target_dir / file.name)
    print(f"Flow plot copied to {target_dir}")
    return target_dir / html.name


if __name__ == "__main__":
    kickoff()

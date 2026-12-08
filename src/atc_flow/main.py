#!/usr/bin/env python
"""ATC flow - BASELINE PROPOSAL, to be discussed by the team (Task 2).

This file only encodes what the assignment makes mandatory:

    load inputs -> Data Management -> Surveillance & Conflict -> router
        conflicts    -> Tactical Resolution -> Reporting
        no conflicts -> Reporting

None of the crews exist yet: each step is a deterministic placeholder (marked ``TODO(crew)``)
so that the flow already runs end to end without an LLM, the router decides on real data and
``crewai flow plot`` works. Each step writes its intermediate file to ``output/`` so that every
crew can later be developed and tested on its own, as the assignment recommends.

Run:
    crewai run                                  # default scenario
    ATC_SCENARIO=data/scenarios/sample_no_conflict crewai run
    crewai flow plot                            # writes the interactive flow diagram
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from crewai.flow import Flow, listen, or_, router, start
from pydantic import BaseModel, Field

from atc_flow.models import (
    DATA_MANAGEMENT_FILE,
    REPORT_FILE,
    SURVEILLANCE_FILE,
    TACTICAL_RESOLUTION_FILE,
    AircraftPriority,
    AircraftRecord,
    ClassifiedConflict,
    DataManagementOutput,
    Manoeuvre,
    SurveillanceOutput,
    TacticalOutput,
    Trajectory,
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

CONFLICTS = "conflicts_detected"
NO_CONFLICTS = "no_conflicts"

# Placeholder manoeuvre until the Tactical Resolution crew exists: climb the second aircraft
# of each conflict by 2000 ft (the worked example of the Task 1 report).
PLACEHOLDER_CLIMB_FT = 2000.0


class ATCState(BaseModel):
    scenario_dir: str = Field(default_factory=lambda: os.getenv("ATC_SCENARIO", DEFAULT_SCENARIO))
    output_dir: str = Field(default_factory=lambda: os.getenv("ATC_OUTPUT", "output"))
    data: DataManagementOutput | None = None
    surveillance: SurveillanceOutput | None = None
    tactical: TacticalOutput | None = None
    route_taken: str = ""


class ATCFlow(Flow[ATCState]):
    def _path(self, name: str) -> Path:
        return Path(self.state.output_dir) / name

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
    def surveillance(self):
        """TODO(crew): Surveillance & Conflict Crew - agents call ConflictDetectionTool."""
        data = self.state.data
        detection = detect_conflicts(
            data.aircraft,
            data.flight_plans,
            load_airspace_graph(Path(data.scenario_dir) / "airspace.graphml"),
        )
        self.state.surveillance = SurveillanceOutput(
            # TODO(#40): pass nearby_zones from the zones of 01b.
            conflicts=[
                ClassifiedConflict.from_detection(c, data.priorities) for c in detection.conflicts
            ],
            checked_aircraft=[p.aircraft_id for p in data.flight_plans],
            lateral_threshold_nm=detection.lateral_threshold_nm,
            vertical_threshold_ft=detection.vertical_threshold_ft,
        )
        write_output(self._path(SURVEILLANCE_FILE), self.state.surveillance)

    # `emit` declares the possible outcomes so that `crewai flow plot` can draw both branches.
    @router(surveillance, emit=[CONFLICTS, NO_CONFLICTS])
    def route_on_conflicts(self) -> str:
        """Mandatory dynamic routing: Tactical Resolution only when there are conflicts."""
        has_conflicts = (
            self.state.surveillance is not None and self.state.surveillance.has_conflicts
        )
        self.state.route_taken = CONFLICTS if has_conflicts else NO_CONFLICTS
        return self.state.route_taken

    @listen(CONFLICTS)
    def tactical_resolution(self):
        """TODO(crew): Tactical Resolution Crew - propose safe manoeuvres."""
        plans = {p.aircraft_id: p for p in self.state.data.flight_plans}
        manoeuvres = []
        for conflict in self.state.surveillance.conflicts:
            aircraft_id = conflict.aircraft[-1]
            new_altitude = plans[aircraft_id].cruise_altitude_ft + PLACEHOLDER_CLIMB_FT
            manoeuvres.append(
                Manoeuvre(
                    conflict_id=conflict.conflict_id,
                    aircraft_id=aircraft_id,
                    type="level_change",
                    new_cruise_altitude_ft=new_altitude,
                    modified_flight_plan=plans[aircraft_id].model_copy(
                        update={"cruise_altitude_ft": new_altitude}
                    ),
                    rationale="Placeholder: fixed climb until the Tactical Resolution crew exists.",
                )
            )
        self.state.tactical = TacticalOutput(manoeuvres=manoeuvres)
        write_output(self._path(TACTICAL_RESOLUTION_FILE), self.state.tactical)

    @listen(or_(NO_CONFLICTS, tactical_resolution))
    def reporting(self):
        """TODO(crew): Reporting Crew - write the ATC report in Markdown."""
        data, surveillance = self.state.data, self.state.surveillance
        lines = [
            "# ATC Report (placeholder)",
            "",
            f"- Scenario: `{self.state.scenario_dir}`",
            f"- Route taken by the router: `{self.state.route_taken}`",
            f"- Conflicts detected: {len(surveillance.conflicts)}",
            f"- Invalid flight plans: {len(data.rejected_plans)}",
            "",
        ]
        for conflict in surveillance.conflicts:
            c = conflict.aircraft_conflict
            if c is None:  # aircraft-zone conflicts arrive with #38
                continue
            lines.append(
                f"- `{conflict.conflict_id}`: {c.aircraft_1} vs {c.aircraft_2} at t={c.time_s} s, "
                f"{c.horizontal_distance_nm} NM / {c.vertical_distance_ft} ft "
                f"(segments {'-'.join(c.segment_1)} / {'-'.join(c.segment_2)})"
            )
        for rejected in data.rejected_plans:
            lines.append(f"- Rejected plan {rejected.aircraft_id}: {'; '.join(rejected.errors)}")
        path = self._path(REPORT_FILE)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Report written to {path}")


def kickoff():
    ATCFlow().kickoff()


def plot():
    ATCFlow().plot()


if __name__ == "__main__":
    kickoff()

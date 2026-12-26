"""CrewAI custom tool that wraps the deterministic detector.

The agents never compute separations themselves: they call this tool and reason about its
output (severity, priorities, which aircraft to move). With the file of the Airspace
Constraints crew it also checks the constraint zones (weather, restricted areas, airports).
"""

from __future__ import annotations

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from atc_flow.tools.conflict_detection import (
    LATERAL_SEPARATION_NM,
    VERTICAL_SEPARATION_FT,
    detect_conflicts_in_scenario,
)


class ConflictDetectionInput(BaseModel):
    scenario_dir: str = Field(
        ...,
        description="Folder containing airspace.graphml, aircraft.json and flight_plans.json",
    )
    constraints_file: str | None = Field(
        None,
        description="Optional path to 01b_airspace_constraints.json to also check the "
        "constraint zones; leave empty to check aircraft pairs only",
    )
    lateral_threshold_nm: float = Field(LATERAL_SEPARATION_NM, description="Lateral minimum (NM)")
    vertical_threshold_ft: float = Field(
        VERTICAL_SEPARATION_FT, description="Vertical minimum (ft)"
    )


class ConflictDetectionTool(BaseTool):
    name: str = "conflict_detection"
    description: str = (
        "Detects losses of separation between the planned trajectories of a scenario. "
        "Returns JSON with the list of conflicts (aircraft pair, time in seconds, horizontal "
        "distance in NM, vertical distance in ft, route segments), the aircraft inside an "
        "active constraint zone if a 01b file is given (aircraft, zone, entry and exit time in "
        "seconds, route segment) and any invalid flight plans."
    )
    args_schema: type[BaseModel] = ConflictDetectionInput

    def _run(
        self,
        scenario_dir: str,
        constraints_file: str | None = None,
        lateral_threshold_nm: float = LATERAL_SEPARATION_NM,
        vertical_threshold_ft: float = VERTICAL_SEPARATION_FT,
    ) -> str:
        result = detect_conflicts_in_scenario(
            scenario_dir,
            constraints_file=constraints_file or None,
            lateral_threshold_nm=lateral_threshold_nm,
            vertical_threshold_ft=vertical_threshold_ft,
        )
        return result.model_dump_json(indent=2)

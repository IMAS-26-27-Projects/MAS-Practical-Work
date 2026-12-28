"""CrewAI custom tool that wraps the deterministic detector.

The agents never compute separations themselves: they call this tool and reason about its
output (severity, priorities, which aircraft to move). With the file of the Airspace
Constraints crew it also checks the constraint zones (weather, restricted areas, airports).

With ``output_dir`` it checks the validated plans of ``01`` instead of the raw files and
returns the conflicts grouped, with their ids, as in ``02`` (used by the Radar Controller).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from atc_flow.tools.conflict_detection import (
    LATERAL_SEPARATION_NM,
    VERTICAL_SEPARATION_FT,
    detect_conflicts_in_scenario,
)
from atc_flow.tools.severity import detect_with_context, load_inputs, never_cache


def detect_from_files(output_dir: str | Path) -> dict:
    """Unclassified conflicts of the plans of 01 with the zones of 01b, and the rejected plans."""
    data, constraints, graph = load_inputs(output_dir)
    found = detect_with_context(data, constraints, graph)
    hidden = {
        "classified_by": True,
        "crew_error": True,
        "conflicts": {"__all__": {"conflict_type", "severity"}},
    }
    return {
        **found.model_dump(exclude=hidden),
        "rejected_plans": [p.model_dump() for p in data.rejected_plans],
    }


class ConflictDetectionInput(BaseModel):
    output_dir: str | None = Field(
        None,
        description="Folder with 01_data_management.json and 01b_airspace_constraints.json: "
        "checks the validated plans and the zones. Give this or scenario_dir",
    )
    scenario_dir: str | None = Field(
        None,
        description="Folder containing airspace.graphml, aircraft.json and flight_plans.json, "
        "to check the raw plans",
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
        "seconds, route segment) and any invalid flight plans. With output_dir it checks the "
        "validated plans of 01 and gives each conflict its conflict_id."
    )
    args_schema: type[BaseModel] = ConflictDetectionInput
    cache_function: Callable[..., bool] = never_cache

    def _run(
        self,
        output_dir: str | None = None,
        scenario_dir: str | None = None,
        constraints_file: str | None = None,
        lateral_threshold_nm: float = LATERAL_SEPARATION_NM,
        vertical_threshold_ft: float = VERTICAL_SEPARATION_FT,
    ) -> str:
        if output_dir:
            return json.dumps(detect_from_files(output_dir), indent=2)
        if not scenario_dir:
            raise ValueError("give output_dir or scenario_dir")
        result = detect_conflicts_in_scenario(
            scenario_dir,
            constraints_file=constraints_file or None,
            lateral_threshold_nm=lateral_threshold_nm,
            vertical_threshold_ft=vertical_threshold_ft,
        )
        return result.model_dump_json(indent=2)

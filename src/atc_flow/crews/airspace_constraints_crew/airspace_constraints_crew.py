"""Airspace Constraints crew (issue #44).

Turns the optional scenario inputs (``weather.json``, ``restricted_zones.json`` and
``airport_constraints.json``) into ``01b_airspace_constraints.json``
(:class:`AirspaceConstraintsOutput`).

Design rules enforced here:
- **Parallel execution**: both ``load_airspace_restrictions`` (Airspace Manager) and
  ``collect_weather`` (Weather Data Collector) run with ``async_execution=True`` concurrently,
  followed by ``analyse_weather_hazards`` (Weather Hazard Analyst, ``context=[collect_weather]``).
  Python code merges the results into ``01b``.
- **Numbers come from tools, decisions/descriptions come from agents**: guardrails verify
  every structured output against the deterministic tool output so no agent can invent or
  alter coordinates, flight levels, wind speeds, time windows or zone ids.
- **Standalone execution**: :func:`run_airspace_constraints_crew` reads
  ``01_data_management.json`` via :func:`read_output` and writes
  ``01b_airspace_constraints.json`` via :func:`write_output`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from crewai import Agent, Crew, Process, Task, TaskOutput
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, before_kickoff, crew, task
from pydantic import BaseModel, Field, ValidationError

from atc_flow.llm import get_llm
from atc_flow.models import (
    AIRSPACE_CONSTRAINTS_FILE,
    DATA_MANAGEMENT_FILE,
    AirspaceConstraintsOutput,
    DataManagementOutput,
    read_output,
    write_output,
)
from atc_flow.tools.airspace_constraints import (
    AirspaceRestrictionsResult,
    AirspaceRestrictionTool,
    WeatherCoverageReport,
    WeatherHazardTool,
    WeatherSnapshotTool,
    analyse_weather_hazards,
    build_airspace_constraints,
    build_airspace_restriction_zones,
    check_weather_snapshot,
)


class WeatherHazardReview(BaseModel):
    """Structured output of the Weather Hazard Analyst (ids and concise descriptions only).

    Wind samples and zone geometries/numbers remain in the tool output and are merged by code
    so the language model never has to copy numeric arrays.
    """

    zone_ids: list[str] = Field(
        default_factory=list, description="Exact zone_ids returned by weather_hazards, in order"
    )
    descriptions: dict[str, str] = Field(
        default_factory=dict,
        description="Optional one-sentence operational description per zone_id",
    )
    summary: str = Field("", description="One-sentence summary of the weather situation")


def _parse_task_output(result: TaskOutput, model_cls: type[BaseModel]) -> Any | None:
    """Return ``result.pydantic`` if present, else parse JSON from ``result.raw``.

    In CrewAI 1.15.x, task guardrails may run before ``output_pydantic`` populates
    ``result.pydantic``, so parsing ``result.raw`` handles both execution paths.
    """
    if isinstance(getattr(result, "pydantic", None), model_cls):
        return result.pydantic
    raw = (getattr(result, "raw", "") or "").strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        raw = "\n".join(line for line in lines if not line.strip().startswith("```")).strip()
    if not raw:
        return None
    try:
        return model_cls.model_validate_json(raw)
    except ValidationError:
        return None


def validate_coverage_output(
    result: TaskOutput, scenario_dir: str | None = None
) -> tuple[bool, Any]:
    """Guardrail for ``collect_weather``: output must match ``check_weather_snapshot``."""
    model = _parse_task_output(result, WeatherCoverageReport)
    if not isinstance(model, WeatherCoverageReport):
        return (False, "Output must be a valid WeatherCoverageReport JSON object.")
    if not scenario_dir:
        return (False, "scenario_dir is required to validate WeatherCoverageReport against tools.")
    expected = check_weather_snapshot(scenario_dir)
    if model.present != expected.present:
        return (
            False,
            f"present must be {expected.present} (matches weather_snapshot tool).",
        )
    if model.grid_point_count != expected.grid_point_count:
        return (
            False,
            f"grid_point_count must be {expected.grid_point_count}, got {model.grid_point_count}.",
        )
    if sorted(model.pressure_levels_hpa) != sorted(expected.pressure_levels_hpa):
        return (
            False,
            f"pressure_levels_hpa must match tool output {expected.pressure_levels_hpa}.",
        )
    if len(model.coverage_gaps) != len(expected.coverage_gaps):
        return (
            False,
            f"coverage_gaps must contain {len(expected.coverage_gaps)} item(s) "
            f"(matches weather_snapshot tool), got {len(model.coverage_gaps)}.",
        )
    return (True, model.model_dump_json())


def validate_hazard_review_output(
    result: TaskOutput, scenario_dir: str | None = None
) -> tuple[bool, Any]:
    """Guardrail for ``analyse_weather_hazards``: zone ids must match ``weather_hazards``."""
    model = _parse_task_output(result, WeatherHazardReview)
    if not isinstance(model, WeatherHazardReview):
        return (False, "Output must be a valid WeatherHazardReview JSON object.")
    if not scenario_dir:
        return (False, "scenario_dir is required to validate WeatherHazardReview against tools.")
    expected_ids = [z.zone_id for z in analyse_weather_hazards(scenario_dir).zones]
    if sorted(model.zone_ids) != sorted(expected_ids):
        return (
            False,
            f"zone_ids must match weather_hazards tool output {expected_ids}, "
            f"got {model.zone_ids}.",
        )
    unknown = set(model.descriptions) - set(expected_ids)
    if unknown:
        return (False, f"descriptions contains unknown zone_ids: {sorted(unknown)}.")
    return (True, model.model_dump_json())


def validate_restrictions_output(
    result: TaskOutput, scenario_dir: str | None = None
) -> tuple[bool, Any]:
    """Guardrail for ``load_airspace_restrictions``: zones must match ``airspace_restrictions``."""
    model = _parse_task_output(result, AirspaceRestrictionsResult)
    if not isinstance(model, AirspaceRestrictionsResult):
        return (False, "Output must be a valid AirspaceRestrictionsResult JSON object.")
    if not scenario_dir:
        return (
            False,
            "scenario_dir is required to validate AirspaceRestrictionsResult against tools.",
        )
    expected = build_airspace_restriction_zones(scenario_dir)
    if [z.zone_id for z in sorted(model.zones, key=lambda z: z.zone_id)] != [
        z.zone_id for z in expected
    ]:
        return (
            False,
            f"zone_ids must match airspace_restrictions tool output "
            f"{[z.zone_id for z in expected]}.",
        )
    by_id = {z.zone_id: z for z in expected}
    for zone in model.zones:
        ref = by_id[zone.zone_id]
        if (
            zone.type != ref.type
            or zone.source != ref.source
            or zone.geometry != ref.geometry
            or zone.lower_fl != ref.lower_fl
            or zone.upper_fl != ref.upper_fl
            or zone.time_windows != ref.time_windows
            or zone.affected_movements != ref.affected_movements
            or zone.max_movements_per_hour != ref.max_movements_per_hour
        ):
            return (
                False,
                f"Zone {zone.zone_id!r} values do not match airspace_restrictions tool output; "
                "do not alter any numbers or geometry.",
            )
    return (True, model.model_dump_json())


@CrewBase
class AirspaceConstraintsCrew:
    """Turn the weather, the restricted zones and the airport constraints into wind per flight
    level and constraint zones."""

    agents: list[BaseAgent]
    tasks: list[Task]

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    def __init__(self) -> None:
        self._scenario_dir: str | None = None

    @before_kickoff
    def _capture_inputs(self, inputs: dict[str, Any] | None) -> dict[str, Any] | None:
        if inputs and "scenario_dir" in inputs:
            self._scenario_dir = str(inputs["scenario_dir"])
        return inputs

    @agent
    def airspace_manager(self) -> Agent:
        return Agent(
            config=self.agents_config["airspace_manager"],  # type: ignore[index]
            tools=[AirspaceRestrictionTool()],
            llm=get_llm(),
        )

    @agent
    def weather_data_collector(self) -> Agent:
        return Agent(
            config=self.agents_config["weather_data_collector"],  # type: ignore[index]
            tools=[WeatherSnapshotTool()],
            llm=get_llm(),
        )

    @agent
    def weather_hazard_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["weather_hazard_analyst"],  # type: ignore[index]
            tools=[WeatherHazardTool()],
            llm=get_llm(),
        )

    @task
    def load_airspace_restrictions(self) -> Task:
        return Task(
            config=self.tasks_config["load_airspace_restrictions"],  # type: ignore[index]
            async_execution=True,
            output_pydantic=AirspaceRestrictionsResult,
            guardrail=lambda result: validate_restrictions_output(result, self._scenario_dir),
        )

    @task
    def collect_weather(self) -> Task:
        return Task(
            config=self.tasks_config["collect_weather"],  # type: ignore[index]
            async_execution=True,
            output_pydantic=WeatherCoverageReport,
            guardrail=lambda result: validate_coverage_output(result, self._scenario_dir),
        )

    @task
    def analyse_weather_hazards(self) -> Task:
        return Task(
            config=self.tasks_config["analyse_weather_hazards"],  # type: ignore[index]
            context=[self.collect_weather()],
            output_pydantic=WeatherHazardReview,
            guardrail=lambda result: validate_hazard_review_output(result, self._scenario_dir),
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )


def merge_crew_outputs(
    scenario_dir: str | Path,
    hazard_review: WeatherHazardReview | None = None,
) -> AirspaceConstraintsOutput:
    """Merge deterministic tool facts with optional WHA descriptions into ``01b``.

    Starts from :func:`build_airspace_constraints` (which also enforces unique ``zone_id``
    values across weather, airspace and airport zones), then applies concise weather zone
    descriptions from ``hazard_review`` without altering any numbers.
    """
    base = build_airspace_constraints(scenario_dir)
    descriptions = hazard_review.descriptions if hazard_review is not None else {}
    if not descriptions:
        return base

    zones = [
        zone.model_copy(update={"description": descriptions[zone.zone_id].strip()})
        if zone.source == "weather"
        and zone.zone_id in descriptions
        and descriptions[zone.zone_id].strip()
        else zone
        for zone in base.zones
    ]
    return base.model_copy(update={"zones": zones})


def run_airspace_constraints_crew(
    scenario_dir: str | Path,
    output_dir: str | Path,
) -> AirspaceConstraintsOutput:
    """Run ``AirspaceConstraintsCrew`` standalone and write ``01b_airspace_constraints.json``.

    Validates ``01_data_management.json`` via :func:`read_output`, kicks off the crew
    (AM running asynchronously alongside WDC -> WHA), merges the outputs by code and writes
    ``01b_airspace_constraints.json`` via :func:`write_output`.
    """
    out_path = Path(output_dir)
    data = read_output(out_path / DATA_MANAGEMENT_FILE, DataManagementOutput)
    resolved_scenario = str(scenario_dir or data.scenario_dir)

    result = (
        AirspaceConstraintsCrew()
        .crew()
        .kickoff(inputs={"scenario_dir": resolved_scenario, "output_dir": str(out_path)})
    )
    hazard_review = result.pydantic if isinstance(result.pydantic, WeatherHazardReview) else None
    constraints = merge_crew_outputs(resolved_scenario, hazard_review=hazard_review)
    write_output(out_path / AIRSPACE_CONSTRAINTS_FILE, constraints)
    return constraints

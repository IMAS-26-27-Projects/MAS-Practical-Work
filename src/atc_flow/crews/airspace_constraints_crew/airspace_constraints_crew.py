"""Airspace Constraints crew (issue #44).

Turns the optional scenario inputs (``weather.json``, ``restricted_zones.json`` and
``airport_constraints.json``) into ``01b_airspace_constraints.json``
(:class:`AirspaceConstraintsOutput`).

Design rules enforced here:
- **Parallel execution**: both ``load_airspace_restrictions`` (Airspace Manager) and
  ``collect_weather`` (Weather Data Collector) run with ``async_execution=True`` concurrently,
  followed by ``analyse_weather_hazards`` (Weather Hazard Analyst, ``context=[collect_weather]``).
  Python code merges the results into ``01b``.
- **Numbers come from tools, decisions/descriptions come from agents**: each agent must have
  called its tool, and the guardrails compare every answer with the result of the tools, so no
  agent can invent or alter coordinates, flight levels, time windows or zone ids. The numbers
  in a description must be in its zone.
- **Standalone execution**: :func:`run_airspace_constraints_crew` reads
  ``01_data_management.json`` via :func:`read_output` and writes
  ``01b_airspace_constraints.json`` via :func:`write_output`.
"""

from __future__ import annotations

import re
from pathlib import Path

from crewai import Agent, Crew, Process, Task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, crew, task
from pydantic import BaseModel, Field

from atc_flow.crews.guardrails import GUARDRAIL_RETRIES, make_guardrail, require_tool
from atc_flow.llm import get_llm
from atc_flow.models import (
    AIRSPACE_CONSTRAINTS_FILE,
    DATA_MANAGEMENT_FILE,
    AirspaceConstraintsOutput,
    ConstraintZone,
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
from atc_flow.tools.data_management import ScenarioTool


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


# --------------------------------------------------------------------------- checks


def check_coverage(answer: WeatherCoverageReport, expected: WeatherCoverageReport) -> list[str]:
    """What is wrong with the answer of WDC. Empty list = valid."""
    problems = []
    if answer.present != expected.present:
        problems.append(f"present must be {str(expected.present).lower()}")
    if answer.grid_point_count != expected.grid_point_count:
        problems.append(f"grid_point_count must be {expected.grid_point_count}")
    if sorted(answer.pressure_levels_hpa) != sorted(expected.pressure_levels_hpa):
        problems.append(f"pressure_levels_hpa must be {expected.pressure_levels_hpa}")
    # Only the count: the wording may change, and code writes the gaps of 01b.
    if len(answer.coverage_gaps) != len(expected.coverage_gaps):
        problems.append(f"coverage_gaps must have {len(expected.coverage_gaps)} item(s)")
    return problems


# A number, with the letters written before it: "FL163", "WX1", "AC77", "20".
_NUMBER = re.compile(r"([A-Za-z]*)[-_]?(\d+(?:\.\d+)?)")


def _numbers(text: str) -> set[str]:
    """Numbers and ids with a number. The same value always looks the same: ``FL080``, ``80`` and
    ``80.0``, or ``10,800`` and ``10800``."""
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    return {
        ("" if letters.upper() == "FL" else letters.upper()) + f"{float(number):.10g}"
        for letters, number in _NUMBER.findall(text)
    }


def invented_numbers(description: str, zone: ConstraintZone) -> list[str]:
    """Numbers and ids of ``description`` that are not in ``zone``."""
    return sorted(_numbers(description) - _numbers(zone.model_dump_json()))


def check_hazard_review(answer: WeatherHazardReview, expected: list[ConstraintZone]) -> list[str]:
    """What is wrong with the answer of WHA. Empty list = valid."""
    zones = {z.zone_id: z for z in expected}
    problems = []
    if sorted(answer.zone_ids) != sorted(zones):
        problems.append(f"zone_ids must be {list(zones)}")
    if unknown := sorted(set(answer.descriptions) - set(zones)):
        problems.append(f"descriptions has unknown zones: {', '.join(unknown)}")
    for zone_id, description in answer.descriptions.items():
        if zone_id in zones and (invented := invented_numbers(description, zones[zone_id])):
            problems.append(
                f"the description of {zone_id} has values that are not in the zone: "
                f"{', '.join(invented)}"
            )
    return problems


def check_restrictions(
    answer: AirspaceRestrictionsResult, expected: list[ConstraintZone]
) -> list[str]:
    """What is wrong with the answer of AM. Empty list = valid."""
    zones = {z.zone_id: z for z in expected}
    if sorted(z.zone_id for z in answer.zones) != sorted(zones):
        return [f"the zone_ids must be {list(zones)}"]
    # The wording of the description and the severity are not compared: code writes 01b.
    free = {"description", "severity"}
    return [
        f"zone {z.zone_id} is not as in the tool: do not change any number or geometry"
        for z in answer.zones
        if z.model_dump(exclude=free) != zones[z.zone_id].model_dump(exclude=free)
    ]


def _no_scenario(_output):
    return False, "scenario_dir is required to check the answer against the tools."


# --------------------------------------------------------------------------- crew


@CrewBase
class AirspaceConstraintsCrew:
    """Turn the weather, the restricted zones and the airport constraints into wind per flight
    level and constraint zones.

    ``scenario_dir`` gives the tools their folder and the guardrails the expected answers. Without
    it no answer is accepted.
    """

    agents: list[BaseAgent]
    tasks: list[Task]

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    def __init__(self, scenario_dir: str | Path = "") -> None:
        self.scenario_dir = str(scenario_dir)

    def _checked(self, model, check, expected, tool: ScenarioTool) -> dict:
        """Task settings of a structured answer with its guardrail. ``expected`` is the function
        that gives the result of the tool. The agent must have called ``tool``: with the real
        model, the Weather Hazard Analyst sometimes answered "no zones" without it.
        """
        guardrail = _no_scenario
        if self.scenario_dir:
            check = require_tool(tool, check)
            guardrail = make_guardrail(model, check, expected(self.scenario_dir))
        return {
            "output_pydantic": model,
            "guardrail": guardrail,
            "guardrail_max_retries": GUARDRAIL_RETRIES,
        }

    @agent
    def airspace_manager(self) -> Agent:
        return Agent(
            config=self.agents_config["airspace_manager"],  # type: ignore[index]
            tools=[AirspaceRestrictionTool(scenario_dir=self.scenario_dir)],
            llm=get_llm(),
        )

    @agent
    def weather_data_collector(self) -> Agent:
        return Agent(
            config=self.agents_config["weather_data_collector"],  # type: ignore[index]
            tools=[WeatherSnapshotTool(scenario_dir=self.scenario_dir)],
            llm=get_llm(),
        )

    @agent
    def weather_hazard_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["weather_hazard_analyst"],  # type: ignore[index]
            tools=[WeatherHazardTool(scenario_dir=self.scenario_dir)],
            llm=get_llm(),
        )

    @task
    def load_airspace_restrictions(self) -> Task:
        return Task(
            config=self.tasks_config["load_airspace_restrictions"],  # type: ignore[index]
            async_execution=True,
            **self._checked(
                AirspaceRestrictionsResult,
                check_restrictions,
                build_airspace_restriction_zones,
                self.airspace_manager().tools[0],
            ),
        )

    @task
    def collect_weather(self) -> Task:
        return Task(
            config=self.tasks_config["collect_weather"],  # type: ignore[index]
            async_execution=True,
            **self._checked(
                WeatherCoverageReport,
                check_coverage,
                check_weather_snapshot,
                self.weather_data_collector().tools[0],
            ),
        )

    @task
    def analyse_weather_hazards(self) -> Task:
        return Task(
            config=self.tasks_config["analyse_weather_hazards"],  # type: ignore[index]
            context=[self.collect_weather()],
            **self._checked(
                WeatherHazardReview,
                check_hazard_review,
                lambda folder: analyse_weather_hazards(folder).zones,
                self.weather_hazard_analyst().tools[0],
            ),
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

    result = AirspaceConstraintsCrew(resolved_scenario).crew().kickoff()
    hazard_review = result.pydantic if isinstance(result.pydantic, WeatherHazardReview) else None
    constraints = merge_crew_outputs(resolved_scenario, hazard_review=hazard_review)
    write_output(out_path / AIRSPACE_CONSTRAINTS_FILE, constraints)
    return constraints

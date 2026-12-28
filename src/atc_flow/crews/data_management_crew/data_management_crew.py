"""Data Management crew (issue #43).

The Flight Data Assistant (FDA) loads and validates the scenario. Then the Trajectory Planner (TP)
and the Flight Priority Officer (FPO) work in parallel: nominal trajectories and priorities.

Input: the scenario files. Output: ``01_data_management.json``. The agents only write aircraft ids
and priority labels, and the guardrails accept them only if the agent called its tool and the
answer matches it. Code merges the results of the three tools (``prepare_scenario``), so no number
of ``01`` goes through the LLM.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from crewai import Agent, Crew, Process, Task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, crew, task
from crewai.tasks.conditional_task import ConditionalTask

from atc_flow.crews.guardrails import GUARDRAIL_RETRIES, make_guardrail
from atc_flow.llm import get_llm
from atc_flow.models import (
    DATA_MANAGEMENT_FILE,
    DataManagementOutput,
    PriorityAssignments,
    ScenarioCheck,
    TrajectoryCheck,
    write_output,
)
from atc_flow.tools.data_management import (
    PriorityRulesTool,
    ScenarioLoaderTool,
    ScenarioTool,
    TrajectoryTool,
    prepare_scenario,
)

# --------------------------------------------------------------------------- checks


def _check_ids(what: str, given: Iterable[str], expected: Iterable[str]) -> list[str]:
    """Same ids as the tool. The order and repeated ids do not matter: one aircraft can have
    several rejected plans."""
    given, expected = set(given), set(expected)
    found = {"missing in": expected - given, "not from the tool, remove from": given - expected}
    return [f"{problem} {what}: {', '.join(sorted(ids))}" for problem, ids in found.items() if ids]


def check_scenario(answer: ScenarioCheck, data: DataManagementOutput) -> list[str]:
    """What is wrong with the answer of FDA. Empty list = valid."""
    valid = [p.aircraft_id for p in data.flight_plans]
    rejected = [p.aircraft_id for p in data.rejected_plans]
    return _check_ids("valid_aircraft", answer.valid_aircraft, valid) + _check_ids(
        "rejected_aircraft", answer.rejected_aircraft, rejected
    )


def check_trajectories(answer: TrajectoryCheck, data: DataManagementOutput) -> list[str]:
    """What is wrong with the answer of TP. Empty list = valid."""
    return _check_ids(
        "aircraft_ids", answer.aircraft_ids, [t.aircraft_id for t in data.trajectories]
    )


def check_priorities(answer: PriorityAssignments, data: DataManagementOutput) -> list[str]:
    """What is wrong with the answer of FPO. Empty list = valid."""
    expected = {p.aircraft_id: p for p in data.priorities}
    problems = _check_ids("priorities", [p.aircraft_id for p in answer.priorities], expected)
    for given in answer.priorities:
        rule = expected.get(given.aircraft_id)
        if rule and (given.level, given.may_be_moved) != (rule.level, rule.may_be_moved):
            problems.append(
                f"{rule.aircraft_id} must have level {rule.level} and may_be_moved "
                f"{str(rule.may_be_moved).lower()}, as in the tool"
            )
    return problems


# --------------------------------------------------------------------------- crew


@CrewBase
class DataManagementCrew:
    """Validate the scenario, build the 4D trajectories and mark the priority flights.

    ``data`` (the result of the tools for this scenario) gives the tools their folder and turns on
    the guardrails.
    """

    agents: list[BaseAgent]
    tasks: list[Task]

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    def __init__(self, data: DataManagementOutput | None = None) -> None:
        self.data = data
        self.scenario_dir = data.scenario_dir if data else ""

    def _checked(self, model, check, tool: ScenarioTool) -> dict:
        """Task settings of a structured answer with its guardrail.

        The agent must have called its tool: with the real model, the Trajectory Planner copied the
        list of the Flight Data Assistant instead.
        """

        def check_with_tool(answer, data):
            if not tool.used:
                return [f"call the {tool.name} tool and answer with its result"]
            return check(answer, data)

        return {
            "output_pydantic": model,
            "guardrail": make_guardrail(model, check_with_tool, self.data) if self.data else None,
            "guardrail_max_retries": GUARDRAIL_RETRIES,
        }

    @agent
    def flight_data_assistant(self) -> Agent:
        return Agent(
            config=self.agents_config["flight_data_assistant"],  # type: ignore[index]
            tools=[ScenarioLoaderTool(scenario_dir=self.scenario_dir)],
            llm=get_llm(),
        )

    @agent
    def trajectory_planner(self) -> Agent:
        return Agent(
            config=self.agents_config["trajectory_planner"],  # type: ignore[index]
            tools=[TrajectoryTool(scenario_dir=self.scenario_dir)],
            llm=get_llm(),
        )

    @agent
    def flight_priority_officer(self) -> Agent:
        return Agent(
            config=self.agents_config["flight_priority_officer"],  # type: ignore[index]
            tools=[PriorityRulesTool(scenario_dir=self.scenario_dir)],
            llm=get_llm(),
        )

    @task
    def validate_scenario(self) -> Task:
        return Task(
            config=self.tasks_config["validate_scenario"],  # type: ignore[index]
            **self._checked(ScenarioCheck, check_scenario, self.flight_data_assistant().tools[0]),
        )

    @task
    def build_trajectories(self) -> Task:
        return Task(
            config=self.tasks_config["build_trajectories"],  # type: ignore[index]
            async_execution=True,
            **self._checked(
                TrajectoryCheck, check_trajectories, self.trajectory_planner().tools[0]
            ),
        )

    @task
    def assign_priorities(self) -> Task:
        return Task(
            config=self.tasks_config["assign_priorities"],  # type: ignore[index]
            async_execution=True,
            **self._checked(
                PriorityAssignments, check_priorities, self.flight_priority_officer().tools[0]
            ),
        )

    @task
    def wait_for_both(self) -> Task:
        """Always skipped, so it never calls the LLM. CrewAI does not accept a crew that ends with
        two asynchronous tasks; this one only makes the crew wait for TP and FPO."""
        return ConditionalTask(
            config=self.tasks_config["wait_for_both"],  # type: ignore[index]
            condition=lambda _: False,
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )


def run_data_management_crew(
    scenario_dir: str | Path, output_dir: str | Path
) -> DataManagementOutput:
    """Run the crew on a scenario and write ``01`` in ``output_dir``.

    Raises if the LLM fails or an answer is still wrong after the guardrail retries; ``01`` is not
    written then.
    """
    data = prepare_scenario(scenario_dir)
    DataManagementCrew(data).crew().kickoff()
    write_output(Path(output_dir) / DATA_MANAGEMENT_FILE, data)
    return data

"""Surveillance crew (issue #45).

Detect every loss of separation (aircraft-aircraft and aircraft-zone) and prioritise the
conflicts. The Radar Controller runs ConflictDetectionTool, the Conflict Analyst runs
SeverityTool and returns type, severity and order by conflict id.

The crew writes no number into ``02``: the flow builds it with code and only applies the
analyst's classification (``SurveillanceOutput.with_classifications``). The guardrail sends
the answer back if a conflict is missing, unknown or repeated, or if a type was changed.
"""

from __future__ import annotations

from crewai import Agent, Crew, Process, Task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, crew, task
from pydantic import ValidationError

from atc_flow.llm import get_llm
from atc_flow.models import ConflictClassifications
from atc_flow.tools.conflict_tool import ConflictDetectionTool
from atc_flow.tools.severity import SeverityTool

GUARDRAIL_RETRIES = 2  # extra attempts the analyst gets after a rejected answer


def check_classifications(
    answer: ConflictClassifications, expected: ConflictClassifications
) -> list[str]:
    """What is wrong with the analyst's answer compared with ``expected`` (the SeverityTool
    output). Severity and order may change, ids and types may not. Empty list = valid."""
    types = {c.conflict_id: c.conflict_type for c in expected.classifications}
    ids = [c.conflict_id for c in answer.classifications]
    problems = []

    missing = sorted(set(types) - set(ids))
    if missing:
        problems.append(f"missing conflicts: {', '.join(missing)}")
    unknown = sorted(set(ids) - set(types))
    if unknown:
        problems.append(f"unknown conflicts: {', '.join(unknown)}")
    repeated = sorted({i for i in ids if ids.count(i) > 1})
    if repeated:
        problems.append(f"repeated conflicts: {', '.join(repeated)}")

    for c in answer.classifications:
        if c.conflict_id in types and c.conflict_type != types[c.conflict_id]:
            problems.append(f"{c.conflict_id} must stay {types[c.conflict_id]}")
    return problems


def classification_guardrail(expected: ConflictClassifications):
    """Guardrail of the analyst's task, built for the conflicts of this run."""

    def guardrail(output):  # CrewAI refuses a string return annotation here
        answer = output.pydantic
        if not isinstance(answer, ConflictClassifications):
            try:
                answer = ConflictClassifications.model_validate_json(output.raw)
            except ValidationError as error:
                return False, f"Answer is not valid JSON: {error}"
        problems = check_classifications(answer, expected)
        if problems:
            return False, "Fix: " + "; ".join(problems)
        return True, answer

    return guardrail


@CrewBase
class SurveillanceCrew:
    """Detect every loss of separation and prioritise the conflicts.

    ``expected`` (the SeverityTool output of this run) turns on the guardrail.
    """

    agents: list[BaseAgent]
    tasks: list[Task]

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    def __init__(self, expected: ConflictClassifications | None = None) -> None:
        self.expected = expected

    @agent
    def radar_controller(self) -> Agent:
        return Agent(
            config=self.agents_config["radar_controller"],  # type: ignore[index]
            tools=[ConflictDetectionTool()],
            llm=get_llm(),
        )

    @agent
    def conflict_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["conflict_analyst"],  # type: ignore[index]
            tools=[SeverityTool()],
            llm=get_llm(),
        )

    @task
    def detect_conflicts(self) -> Task:
        return Task(config=self.tasks_config["detect_conflicts"])  # type: ignore[index]

    @task
    def prioritise_conflicts(self) -> Task:
        guardrail = classification_guardrail(self.expected) if self.expected else None
        return Task(
            config=self.tasks_config["prioritise_conflicts"],  # type: ignore[index]
            output_pydantic=ConflictClassifications,
            guardrail=guardrail,
            guardrail_max_retries=GUARDRAIL_RETRIES,
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )


def classify_with_crew(
    expected: ConflictClassifications, scenario_dir: str, output_dir: str
) -> ConflictClassifications:
    """Run the crew and return the analyst's classification. Needs 01 and 01b in output_dir.

    The answer is checked again because CrewAI can still return it after the last retry.
    """
    result = (
        SurveillanceCrew(expected)
        .crew()
        .kickoff(inputs={"scenario_dir": scenario_dir, "output_dir": output_dir})
    )
    answer = result.pydantic
    if not isinstance(answer, ConflictClassifications):
        answer = ConflictClassifications.model_validate_json(result.raw)
    problems = check_classifications(answer, expected)
    if problems:
        raise ValueError("Analyst answer rejected: " + "; ".join(problems))
    return answer

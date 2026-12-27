"""Surveillance crew (issue #45).

Detect every loss of separation (aircraft-aircraft and aircraft-zone) and prioritise the
conflicts. The Radar Controller runs ConflictDetectionTool, the Conflict Analyst runs
SeverityTool and returns type, severity and order by conflict id.

The crew writes no number into ``02``: code builds it and only applies the analyst's
classification (``SurveillanceOutput.with_classifications``). The guardrail compares the
answer with the SeverityTool output (see ``check_classifications``).

``run_surveillance`` is the whole step: 01 and 01b in, 02 out.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

from crewai import Agent, Crew, Process, Task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, crew, task
from pydantic import ValidationError

from atc_flow.llm import get_llm
from atc_flow.models import (
    SURVEILLANCE_FILE,
    ConflictClassifications,
    SurveillanceOutput,
    write_output,
)
from atc_flow.tools.conflict_tool import ConflictDetectionTool
from atc_flow.tools.severity import (
    SEVERITIES,
    SeverityTool,
    classify_conflicts,
    detect_with_context,
    load_inputs,
)

log = logging.getLogger(__name__)

GUARDRAIL_RETRIES = 2  # extra attempts the analyst gets after a rejected answer
MAX_SEVERITY_CHANGE = 1  # levels away from the tool's severity


def check_classifications(
    answer: ConflictClassifications, expected: ConflictClassifications
) -> list[str]:
    """What is wrong with the analyst's answer compared with ``expected`` (the SeverityTool
    output). Ids and types may not change; a severity may move one level and the list must stay
    ordered by severity. Empty list = valid."""
    types = {c.conflict_id: c.conflict_type for c in expected.classifications}
    levels = {c.conflict_id: SEVERITIES.index(c.severity) for c in expected.classifications}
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
        if c.conflict_id in levels:
            tool_level = levels[c.conflict_id]
            if abs(SEVERITIES.index(c.severity) - tool_level) > MAX_SEVERITY_CHANGE:
                low, high = tool_level - MAX_SEVERITY_CHANGE, tool_level + MAX_SEVERITY_CHANGE
                allowed = SEVERITIES[max(low, 0) : high + 1]
                problems.append(f"{c.conflict_id} severity must be one of {', '.join(allowed)}")

    given = [SEVERITIES.index(c.severity) for c in answer.classifications]
    if given != sorted(given, reverse=True):
        problems.append("order the conflicts by severity, critical first")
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
        if self.expected is None:
            warnings.warn(
                "SurveillanceCrew without expected: the analyst's answer is not checked",
                stacklevel=2,
            )
            guardrail = None
        else:
            guardrail = classification_guardrail(self.expected)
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

    CrewAI raises after the last retry; the second check is only a safety net.
    """
    result = (
        SurveillanceCrew(expected)
        .crew()
        .kickoff(inputs={"scenario_dir": str(scenario_dir), "output_dir": str(output_dir)})
    )
    answer = result.pydantic
    if not isinstance(answer, ConflictClassifications):
        answer = ConflictClassifications.model_validate_json(result.raw)
    problems = check_classifications(answer, expected)
    if problems:
        raise ValueError("Analyst answer rejected: " + "; ".join(problems))
    return answer


def run_surveillance(output_dir: str | Path, use_crew: bool = True) -> SurveillanceOutput:
    """Surveillance step: reads 01 and 01b, writes and returns 02.

    If the crew fails the tool classification is kept, and 02 says so (``classified_by``).
    """
    data, constraints, graph = load_inputs(output_dir)
    found = detect_with_context(data, constraints, graph)
    labels = classify_conflicts(found, graph, constraints.zones)
    source, error = "code", None
    if use_crew and found.has_conflicts:
        try:
            labels = classify_with_crew(labels, data.scenario_dir, output_dir)
            source = "crew"
        except Exception as exc:  # LLM unreachable, guardrail gave up, ...
            source, error = "fallback", f"{type(exc).__name__}: {exc}"
            log.warning("Surveillance crew failed, using the tool classification: %s", error)
    surveillance = found.with_classifications(labels).model_copy(
        update={"classified_by": source, "crew_error": error}
    )
    write_output(Path(output_dir) / SURVEILLANCE_FILE, surveillance)
    return surveillance

"""Surveillance crew (skeleton).

Detect every loss of separation (aircraft-aircraft and aircraft-zone) and prioritise the
conflicts.

Reads ``01_data_management.json`` and ``01b_airspace_constraints.json``; writes
``02_surveillance.json``, the self-contained input of Tactical Resolution: code adds to each
conflict the aircraft that may be moved, their handling rules and the nearby zones (issue #32).
Agents and tasks are placeholders; the flow still uses a deterministic step.
"""

from crewai import Agent, Crew, Process, Task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, crew, task

from atc_flow.llm import get_llm
from atc_flow.models import ConflictClassifications
from atc_flow.tools.conflict_tool import ConflictDetectionTool


@CrewBase
class SurveillanceCrew:
    """Detect every loss of separation (aircraft-aircraft and aircraft-zone) and prioritise the
    conflicts."""

    agents: list[BaseAgent]
    tasks: list[Task]

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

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
            llm=get_llm(),
        )

    @task
    def detect_conflicts(self) -> Task:
        return Task(config=self.tasks_config["detect_conflicts"])  # type: ignore[index]

    @task
    def prioritise_conflicts(self) -> Task:
        return Task(
            config=self.tasks_config["prioritise_conflicts"],  # type: ignore[index]
            output_pydantic=ConflictClassifications,
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )

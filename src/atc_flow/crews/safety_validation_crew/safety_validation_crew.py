"""Safety validation crew (skeleton).

Check every proposed manoeuvre again and approve or reject it with structured feedback.

Reads ``01``, ``01b``, ``02`` and ``03_tactical_resolution.json``; writes
``04_safety_validation.json``. The ATC Supervisor only outputs its reviews
(``SupervisorReviews``); code merges them with the detector result and the context of ``02`` so
that ``04`` is self-contained for a retry (issue #32). Agents and tasks are placeholders; the
flow still uses a deterministic step.

TODO(#47): add a guardrail to the reviews. If two conflicts are solved with the same flight plan
of the same aircraft, the supervisor must approve both or reject both (see ``crews/README.md``).
"""

from crewai import Agent, Crew, Process, Task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, crew, task

from atc_flow.llm import get_llm
from atc_flow.models import SupervisorReviews
from atc_flow.tools.conflict_tool import ConflictDetectionTool


@CrewBase
class SafetyValidationCrew:
    """Check every proposed manoeuvre again and approve or reject it with structured feedback."""

    agents: list[BaseAgent]
    tasks: list[Task]

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    @agent
    def verification_officer(self) -> Agent:
        return Agent(
            config=self.agents_config["verification_officer"],  # type: ignore[index]
            tools=[ConflictDetectionTool()],
            llm=get_llm(),
        )

    @agent
    def atc_supervisor(self) -> Agent:
        return Agent(
            config=self.agents_config["atc_supervisor"],  # type: ignore[index]
            llm=get_llm(),
        )

    @task
    def verify_manoeuvres(self) -> Task:
        return Task(config=self.tasks_config["verify_manoeuvres"])  # type: ignore[index]

    @task
    def review_manoeuvres(self) -> Task:
        return Task(
            config=self.tasks_config["review_manoeuvres"],  # type: ignore[index]
            output_pydantic=SupervisorReviews,
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )

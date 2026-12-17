"""Reporting crew (skeleton).

Write the ATC report in Markdown and the standard radio instructions.

Reads every previous intermediate file; writes ``report.md``. Agents and tasks are placeholders;
the flow still uses a deterministic step.
"""

from crewai import Agent, Crew, Process, Task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, crew, task

from atc_flow.llm import get_llm


@CrewBase
class ReportingCrew:
    """Write the ATC report in Markdown and the standard radio instructions."""

    agents: list[BaseAgent]
    tasks: list[Task]

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    @agent
    def radio_communications_officer(self) -> Agent:
        return Agent(
            config=self.agents_config["radio_communications_officer"],  # type: ignore[index]
            llm=get_llm(),
        )

    @agent
    def report_officer(self) -> Agent:
        return Agent(
            config=self.agents_config["report_officer"],  # type: ignore[index]
            llm=get_llm(),
        )

    @task
    def write_radio_instructions(self) -> Task:
        return Task(config=self.tasks_config["write_radio_instructions"])  # type: ignore[index]

    @task
    def write_report(self) -> Task:
        return Task(config=self.tasks_config["write_report"])  # type: ignore[index]

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )

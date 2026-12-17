"""Data management crew (skeleton).

Load, validate and normalise the scenario, build the 4D trajectories and mark priority flights.

Reads the scenario files in ``scenario_dir``; writes ``01_data_management.json``. Agents and
tasks are placeholders; the flow still uses a deterministic step.
"""

from crewai import Agent, Crew, Process, Task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, crew, task

from atc_flow.llm import get_llm


@CrewBase
class DataManagementCrew:
    """Load, validate and normalise the scenario, build the 4D trajectories and mark priority
    flights."""

    agents: list[BaseAgent]
    tasks: list[Task]

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    @agent
    def flight_data_assistant(self) -> Agent:
        return Agent(
            config=self.agents_config["flight_data_assistant"],  # type: ignore[index]
            llm=get_llm(),
        )

    @agent
    def trajectory_planner(self) -> Agent:
        return Agent(
            config=self.agents_config["trajectory_planner"],  # type: ignore[index]
            llm=get_llm(),
        )

    @agent
    def flight_priority_officer(self) -> Agent:
        return Agent(
            config=self.agents_config["flight_priority_officer"],  # type: ignore[index]
            llm=get_llm(),
        )

    @task
    def validate_scenario(self) -> Task:
        return Task(config=self.tasks_config["validate_scenario"])  # type: ignore[index]

    @task
    def build_trajectories(self) -> Task:
        return Task(config=self.tasks_config["build_trajectories"])  # type: ignore[index]

    @task
    def assign_priorities(self) -> Task:
        return Task(config=self.tasks_config["assign_priorities"])  # type: ignore[index]

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )

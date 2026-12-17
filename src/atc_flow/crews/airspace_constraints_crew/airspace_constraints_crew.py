"""Airspace constraints crew (skeleton).

Turn the weather, the restricted zones and the airport constraints into wind per flight level
and constraint zones.

Reads ``01_data_management.json`` and the optional inputs of ``scenario_dir``; writes
``01b_airspace_constraints.json``. Agents and tasks are placeholders; the flow still uses a
deterministic step.
"""

from crewai import Agent, Crew, Process, Task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, crew, task

from atc_flow.llm import get_llm


@CrewBase
class AirspaceConstraintsCrew:
    """Turn the weather, the restricted zones and the airport constraints into wind per flight
    level and constraint zones."""

    agents: list[BaseAgent]
    tasks: list[Task]

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    @agent
    def weather_data_collector(self) -> Agent:
        return Agent(
            config=self.agents_config["weather_data_collector"],  # type: ignore[index]
            llm=get_llm(),
        )

    @agent
    def weather_hazard_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["weather_hazard_analyst"],  # type: ignore[index]
            llm=get_llm(),
        )

    @agent
    def airspace_manager(self) -> Agent:
        return Agent(
            config=self.agents_config["airspace_manager"],  # type: ignore[index]
            llm=get_llm(),
        )

    @task
    def collect_weather(self) -> Task:
        return Task(config=self.tasks_config["collect_weather"])  # type: ignore[index]

    @task
    def analyse_weather_hazards(self) -> Task:
        return Task(config=self.tasks_config["analyse_weather_hazards"])  # type: ignore[index]

    @task
    def load_airspace_restrictions(self) -> Task:
        return Task(config=self.tasks_config["load_airspace_restrictions"])  # type: ignore[index]

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )

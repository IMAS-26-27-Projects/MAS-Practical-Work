"""Tactical resolution crew (skeleton).

Propose one manoeuvre for each conflict. The Resolution Options Analyst prepares the simulated
options so that the Executive Controller only decides (lecturer feedback, issue #32).

Reads only ``02_surveillance.json`` on the first attempt and ``04_safety_validation.json`` on a
retry (both self-contained, chosen by the flow); the options tool reads ``01``, ``01b`` and
``03`` itself. The Executive Controller outputs only the id of the chosen option per conflict;
code builds the manoeuvres from the tool output (``Manoeuvre.from_choice``) and writes
``03_tactical_resolution.json``. Agents and tasks are placeholders; the
flow still uses a deterministic step.
"""

from crewai import Agent, Crew, Process, Task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, crew, task

from atc_flow.llm import get_llm
from atc_flow.models import ManoeuvreChoices, OptionsBrief


@CrewBase
class TacticalResolutionCrew:
    """Propose one manoeuvre for each conflict."""

    agents: list[BaseAgent]
    tasks: list[Task]

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    @agent
    def resolution_options_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["resolution_options_analyst"],  # type: ignore[index]
            llm=get_llm(),
        )

    @agent
    def executive_controller(self) -> Agent:
        return Agent(
            config=self.agents_config["executive_controller"],  # type: ignore[index]
            llm=get_llm(),
        )

    @task
    def build_options_brief(self) -> Task:
        return Task(
            config=self.tasks_config["build_options_brief"],  # type: ignore[index]
            output_pydantic=OptionsBrief,
        )

    @task
    def choose_manoeuvres(self) -> Task:
        return Task(
            config=self.tasks_config["choose_manoeuvres"],  # type: ignore[index]
            output_pydantic=ManoeuvreChoices,
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )

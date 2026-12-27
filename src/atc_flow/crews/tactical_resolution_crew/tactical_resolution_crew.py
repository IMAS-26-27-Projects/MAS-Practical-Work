"""Tactical Resolution crew (issue #46).

Propose one manoeuvre for each conflict. The Resolution Options Analyst (ROA) shortlists the
options simulated by the tools and the Executive Controller (EC) chooses one per conflict
(lecturer feedback, issue #32).

Input: ``02_surveillance.json`` on the first attempt, ``04_safety_validation.json`` on a retry.
The tools read ``01`` and ``01b`` from the same folder. The agents only write option ids and
short texts: code builds each manoeuvre from the tool result (``Manoeuvre.from_choice``) and
:func:`run_tactical_crew` writes ``03_tactical_resolution.json``. On a retry ``03`` keeps the
approved manoeuvres.

The guardrails send an answer back if a conflict is missing, unknown or repeated, if an option
does not exist for its conflict, or if an aircraft would get two flight plans. They do not judge
whether the manoeuvres are safe: that is the job of Safety Validation.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from crewai import Agent, Crew, Process, Task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, crew, task
from pydantic import BaseModel, ValidationError

from atc_flow.llm import get_llm
from atc_flow.models import (
    TACTICAL_RESOLUTION_FILE,
    Manoeuvre,
    ManoeuvreChoices,
    OptionsBrief,
    ResolutionOptions,
    TacticalOutput,
    write_output,
)
from atc_flow.tools.manoeuvres import (
    ManoeuvreSimulatorTool,
    ResolutionOptionsTool,
    load_situation,
    resolution_options,
    tactical_output,
)

GUARDRAIL_RETRIES = 2
"""Extra attempts an agent gets after a rejected answer."""

IDS_IN_MESSAGE = 5
"""Valid option ids shown to the agent when it uses one that does not exist."""

AnswerT = TypeVar("AnswerT", bound=BaseModel)


# --------------------------------------------------------------------------- checks


def _check_ids(ids: list[str], options: ResolutionOptions) -> list[str]:
    """Every conflict with options once, and no unknown conflict."""
    known = {entry.conflict_id for entry in options.conflicts}
    needed = [entry.conflict_id for entry in options.conflicts if entry.options]
    found = {
        "missing conflicts": [i for i in needed if i not in ids],
        "unknown conflicts": sorted(set(ids) - known),
        "repeated conflicts": sorted({i for i in ids if ids.count(i) > 1}),
    }
    return [f"{what}: {', '.join(which)}" for what, which in found.items() if which]


def _check_option(conflict_id: str, option_id: str, options: ResolutionOptions) -> list[str]:
    entry = next((e for e in options.conflicts if e.conflict_id == conflict_id), None)
    if entry is None:  # already reported as an unknown conflict
        return []
    valid = [o.option_id for o in entry.options]
    if option_id in valid:
        return []
    examples = ", ".join(valid[:IDS_IN_MESSAGE]) or "none"
    return [
        f"{option_id!r} is not an option of {conflict_id}. Valid ids are, for example: {examples}"
    ]


def check_brief(brief: OptionsBrief, options: ResolutionOptions) -> list[str]:
    """What is wrong with the brief of ROA. Empty list = valid."""
    problems = _check_ids([c.conflict_id for c in brief.conflicts], options)
    with_options = {e.conflict_id for e in options.conflicts if e.options}
    for entry in brief.conflicts:
        if not entry.shortlisted_option_ids and entry.conflict_id in with_options:
            problems.append(f"{entry.conflict_id} has options but none is shortlisted")
        for option_id in entry.shortlisted_option_ids:
            problems += _check_option(entry.conflict_id, option_id, options)
    return problems


def check_choices(choices: ManoeuvreChoices, options: ResolutionOptions) -> list[str]:
    """What is wrong with the choices of EC. Empty list = valid."""
    problems = _check_ids([c.conflict_id for c in choices.choices], options)
    for choice in choices.choices:
        problems += _check_option(choice.conflict_id, choice.option_id, options)
    if problems:
        return problems
    first: dict[str, Manoeuvre] = {}
    for manoeuvre in build_manoeuvres(choices, options):
        other = first.setdefault(manoeuvre.aircraft_id, manoeuvre)
        if other.modified_flight_plan != manoeuvre.modified_flight_plan:
            problems.append(
                f"{manoeuvre.aircraft_id} would get two flight plans: {other.option_id} and "
                f"{manoeuvre.option_id}. Use the same manoeuvre in both conflicts or move "
                "another aircraft in one of them"
            )
    return problems


def build_manoeuvres(choices: ManoeuvreChoices, options: ResolutionOptions) -> list[Manoeuvre]:
    """The chosen options with the values of the tool, in the order of the conflicts."""
    order = [entry.conflict_id for entry in options.conflicts]
    chosen = sorted(choices.choices, key=lambda c: order.index(c.conflict_id))
    return [Manoeuvre.from_choice(choice, options) for choice in chosen]


def _parse(raw: str, model: type[AnswerT]) -> AnswerT:
    """Read the JSON object of an answer, also inside a code block or between other text."""
    found = re.search(r"\{.*\}", raw, re.DOTALL)
    return model.model_validate_json(found.group() if found else raw)


def make_guardrail(
    model: type[AnswerT],
    check: Callable[[AnswerT, ResolutionOptions], list[str]],
    options: ResolutionOptions,
):
    """Task guardrail for the options of this attempt."""

    def guardrail(output):  # CrewAI refuses a string return annotation here
        try:
            answer = _parse(output.raw, model)
        except ValidationError as error:
            return False, f"The answer is not a valid {model.__name__} JSON: {error}"
        if problems := check(answer, options):
            return False, "Fix: " + "; ".join(problems)
        # CrewAI builds `output_pydantic` from a string; it ignores a returned model.
        return True, answer.model_dump_json()

    return guardrail


# --------------------------------------------------------------------------- crew


@CrewBase
class TacticalResolutionCrew:
    """Propose one manoeuvre for each conflict.

    ``options`` (every option of this attempt) turns on the guardrails.
    """

    agents: list[BaseAgent]
    tasks: list[Task]

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    def __init__(self, options: ResolutionOptions | None = None) -> None:
        self.options = options

    def _guardrail(self, model, check):
        return make_guardrail(model, check, self.options) if self.options else None

    @agent
    def resolution_options_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["resolution_options_analyst"],  # type: ignore[index]
            tools=[ResolutionOptionsTool(), ManoeuvreSimulatorTool()],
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
            guardrail=self._guardrail(OptionsBrief, check_brief),
            guardrail_max_retries=GUARDRAIL_RETRIES,
        )

    @task
    def choose_manoeuvres(self) -> Task:
        return Task(
            config=self.tasks_config["choose_manoeuvres"],  # type: ignore[index]
            output_pydantic=ManoeuvreChoices,
            guardrail=self._guardrail(ManoeuvreChoices, check_choices),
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


def run_tactical_crew(conflicts_file: str | Path) -> TacticalOutput:
    """Run the crew on ``02`` or ``04`` and write ``03`` next to it.

    Raises if the LLM fails or an answer is still wrong after the guardrail retries; ``03`` is
    not written then. The LLM is not called if no conflict has an allowed manoeuvre.
    """
    path = Path(conflicts_file)
    options = resolution_options(load_situation(path))
    manoeuvres: list[Manoeuvre] = []
    if any(entry.options for entry in options.conflicts):
        result = TacticalResolutionCrew(options).crew().kickoff({"conflicts_file": str(path)})
        choices = _parse(result.raw, ManoeuvreChoices)
        if problems := check_choices(choices, options):
            raise ValueError("Executive Controller answer rejected: " + "; ".join(problems))
        manoeuvres = build_manoeuvres(choices, options)
    output = tactical_output(path, manoeuvres)
    write_output(path.parent / TACTICAL_RESOLUTION_FILE, output)
    return output

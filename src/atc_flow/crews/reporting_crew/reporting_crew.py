"""Reporting crew (issue #48).

Write the ATC report in Markdown and the standard radio instructions. The Radio Communications
Officer (RCO) gives each approved manoeuvre its instruction and the ATC Report Officer (RO) writes
the texts of the report.

Input: ``01``, ``01b``, ``02`` and ``04``. Output: ``report.md``. The agents write no fact: code
builds the lists and copies the instructions (``tools/report.py``).

The guardrails compare the answers with the files, and each agent must have called its tool. RCO
must give every approved manoeuvre the instruction of the tool with the reason of its conflict. RO
must write a note for every conflict that requires a human controller (also the new ones of the
final check) and say how many there are, and every number and id in its texts must be in the facts.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

from crewai import Agent, Crew, Process, Task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, crew, task

from atc_flow.crews.guardrails import (
    GUARDRAIL_RETRIES,
    check_ids,
    make_guardrail,
    parse_answer,
    require_tool,
)
from atc_flow.llm import get_llm
from atc_flow.models import RadioMessages, ReportContent, ReportTexts
from atc_flow.tools.report import (
    RadioInstructionTool,
    ReportCase,
    ReportFactsTool,
    load_report_case,
    write_report,
)

MAX_WORDS = 120
"""Longest text of the report officer."""

# --------------------------------------------------------------------------- checks


def check_radio(answer: RadioMessages, case: ReportCase) -> list[str]:
    """What is wrong with the instructions of RCO. Empty list = valid."""
    ids = [m.conflict_id for m in answer.messages]
    if problems := check_ids(ids, case.instructions, case.instructions):
        return problems
    for message in answer.messages:
        reason = case.reasons[message.conflict_id]
        text = case.instructions[message.conflict_id]
        if message.reason != reason:
            problems.append(f"the reason of {message.conflict_id} is {reason}")
        elif message.instruction != text:
            problems.append(f'the instruction of {message.conflict_id} must be "{text}"')
    return problems


def check_texts(answer: ReportTexts, case: ReportCase) -> list[str]:
    """What is wrong with the texts of RO. Empty list = valid."""
    open_ids = case.open_ids
    problems = check_ids([n.conflict_id for n in answer.controller_notes], open_ids, open_ids)
    said = _values(answer.resolution) | _words(answer.resolution)
    one_open = len(open_ids) == 1 and _ONE_OPEN.search(answer.resolution)
    if open_ids and str(len(open_ids)) not in said and not one_open:
        problems.append(f"resolution must say how many conflicts are still open: {len(open_ids)}")
    texts = {"situation": answer.situation, "resolution": answer.resolution}
    texts |= {f"note of {n.conflict_id}": n.note for n in answer.controller_notes}
    known = json.dumps(case.facts()) + " " + " ".join(case.instructions.values())
    for name, text in texts.items():
        if not text.strip():
            problems.append(f"{name} is empty")
        elif len(text.split()) > MAX_WORDS:
            problems.append(f"{name} has more than {MAX_WORDS} words")
        if invented := unknown_values(text, known):
            problems.append(f"{name} has values that are not in the facts: {', '.join(invented)}")
    return problems


_ONE_OPEN = re.compile(
    r"(?<!\bno )\bconflict\b(?:[^.]|\.\d)*\b(?:open|human controller)\b", re.IGNORECASE
)
"""``The conflict remains open``: with only one open conflict, the number is not needed."""
_VALUE = re.compile(r"[\w@.,:-]*\d[\w@.,:-]*")
_NUMBER = re.compile(r"(?:FL)?(\d+(?:\.\d+)?)(?:st|nd|rd|th|s|min|NM|nm|ft|kt)?")


def _values(text: str) -> set[str]:
    """Numbers and ids with a digit, e.g. ``AC1``; the same number always looks the same
    (``32,000.0`` and ``32000``, ``FL320`` and ``320``)."""
    values = set()
    for word in _VALUE.findall(text):
        word = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", word).strip(".,:-")
        for part in [word] if "@" in word else re.split(r"[,:]", word):
            number = _NUMBER.fullmatch(part)
            values.add(f"{float(number[1]):g}" if number else part)
    return values


_NUMBER_WORDS = {
    word: str(number)
    for number, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
} | {
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
    "hundred": "100",
    "thousand": "1000",
}


def _words(text: str) -> set[str]:
    """Numbers written as words, as digits: ``nine`` is ``9``."""
    return {_NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in _NUMBER_WORDS}


def unknown_values(text: str, known: str) -> list[str]:
    """Numbers and ids of ``text`` that are not in ``known``.

    Numbers as words count too, except "one" and "two": "one of them" and "the two aircraft" are
    normal English and not a count.
    """
    allowed = _values(known)
    words = _words(text) - {"1", "2"} - allowed
    # "AC1-AC2" is fine if both aircraft are known.
    return sorted(
        words
        | {
            value
            for value in _values(text) - allowed
            if "@" in value or not _values(value.replace("-", " ")) <= allowed
        }
    )


# --------------------------------------------------------------------------- crew


@CrewBase
class ReportingCrew:
    """Write the ATC report in Markdown and the standard radio instructions.

    ``case`` (the facts of the run) turns on the guardrails. ``output_dir`` is the folder that the
    tools read.
    """

    agents: list[BaseAgent]
    tasks: list[Task]

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    def __init__(self, case: ReportCase | None = None, output_dir: str | Path = "") -> None:
        self.case = case
        self.output_dir = str(output_dir)
        self.has_radio = case is None or bool(case.instructions)

    def _guardrail(self, model, check, tool):
        return make_guardrail(model, require_tool(tool, check), self.case) if self.case else None

    @agent
    def radio_communications_officer(self) -> Agent:
        return Agent(
            config=self.agents_config["radio_communications_officer"],  # type: ignore[index]
            tools=[
                RadioInstructionTool(folder=self.output_dir),
                ReportFactsTool(folder=self.output_dir),
            ],
            llm=get_llm(),
        )

    @agent
    def report_officer(self) -> Agent:
        return Agent(
            config=self.agents_config["report_officer"],  # type: ignore[index]
            tools=[ReportFactsTool(folder=self.output_dir)],
            llm=get_llm(),
        )

    @task
    def write_radio_instructions(self) -> Task:
        tool = self.radio_communications_officer().tools[0]
        return Task(
            config=self.tasks_config["write_radio_instructions"],  # type: ignore[index]
            output_pydantic=RadioMessages,
            guardrail=self._guardrail(RadioMessages, check_radio, tool),
            guardrail_max_retries=GUARDRAIL_RETRIES,
        )

    @task
    def write_report(self) -> Task:
        tool = self.report_officer().tools[0]
        return Task(
            config=self.tasks_config["write_report"],  # type: ignore[index]
            context=[],  # with the instructions of RCO, the real model guessed the facts
            output_pydantic=ReportTexts,
            guardrail=self._guardrail(ReportTexts, check_texts, tool),
            guardrail_max_retries=GUARDRAIL_RETRIES,
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks if self.has_radio else [self.write_report()],
            process=Process.sequential,
            verbose=True,
        )


def run_reporting_crew(
    output_dir: str | Path, routes: Sequence[str] = (), fallback_steps: Sequence[str] = ()
) -> ReportContent:
    """Run the crew on the files of ``output_dir`` and write ``report.md`` there.

    Raises if the LLM fails or an answer is still wrong after the guardrail retries; the report is
    not written then. ``routes`` and ``fallback_steps`` are only known by the flow.
    """
    folder = Path(output_dir)
    case = load_report_case(folder)
    result = ReportingCrew(case, folder).crew().kickoff()
    radio = RadioMessages()
    if case.instructions:
        radio = parse_answer(result.tasks_output[0].raw, RadioMessages)
    texts = parse_answer(result.raw, ReportTexts)
    if problems := check_radio(radio, case) + check_texts(texts, case):
        raise ValueError("Reporting answer rejected: " + "; ".join(problems))
    content = ReportContent(written_by="crew", radio=radio.messages, texts=texts)
    write_report(folder, content, routes, fallback_steps, case)
    return content

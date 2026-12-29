"""Guardrail shared by the crews: read the JSON of an answer and check it with code."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

GUARDRAIL_RETRIES = 2
"""Extra attempts an agent gets after a rejected answer."""

AnswerT = TypeVar("AnswerT", bound=BaseModel)
ExpectedT = TypeVar("ExpectedT")


class ToolNotUsed(Exception):
    """The agent answered without its tool, so the whole answer is a guess."""


def parse_answer(raw: str, model: type[AnswerT]) -> AnswerT:
    """Read the JSON object of an answer, also inside a code block or between other text."""
    found = re.search(r"\{.*\}", raw, re.DOTALL)
    return model.model_validate_json(found.group() if found else raw)


def check_ids(ids: list[str], needed: Iterable[str], known: Iterable[str]) -> list[str]:
    """Every needed conflict once, and no unknown conflict."""
    found = {
        "missing conflicts": [i for i in needed if i not in ids],
        "unknown conflicts": sorted(set(ids) - set(known)),
        "repeated conflicts": sorted({i for i in ids if ids.count(i) > 1}),
    }
    return [f"{what}: {', '.join(which)}" for what, which in found.items() if which]


def require_tool(
    tool: Any, check: Callable[[AnswerT, ExpectedT], list[str]]
) -> Callable[[AnswerT, ExpectedT], list[str]]:
    """``check``, but the agent must have called ``tool`` (``tool.used``) before it answers.

    With the real model, an agent sometimes copied or guessed the answer instead (#43).
    """

    def check_with_tool(answer, expected):
        if not tool.used:
            raise ToolNotUsed(f"call the {tool.name} tool now and answer only with its result")
        return check(answer, expected)

    return check_with_tool


def make_guardrail(
    model: type[AnswerT],
    check: Callable[[AnswerT, ExpectedT], list[str]],
    expected: ExpectedT,
):
    """Task guardrail. ``check`` compares the answer with ``expected`` (the result of the tools in
    this run) and returns what is wrong with it; an empty list means that the answer is valid."""

    def guardrail(output):  # CrewAI refuses a string return annotation here
        try:
            answer = parse_answer(output.raw, model)
        except ValidationError as error:
            return False, f"The answer is not a valid {model.__name__} JSON: {error}"
        try:
            problems = check(answer, expected)
        except ToolNotUsed as error:
            # CrewAI shows the rejected answer in the next attempt and the real model copied it
            # three times (#48), so the guess is removed.
            output.raw = "(removed: it was written without the tool)"
            return False, f"Fix: {error}"
        if problems:
            return False, "Fix: " + "; ".join(problems)
        # CrewAI builds `output_pydantic` from a string; it ignores a returned model.
        return True, answer.model_dump_json()

    return guardrail

"""Guardrail shared by the crews: read the JSON of an answer and check it with code."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import TypeVar

from pydantic import BaseModel, ValidationError

GUARDRAIL_RETRIES = 2
"""Extra attempts an agent gets after a rejected answer."""

AnswerT = TypeVar("AnswerT", bound=BaseModel)
ExpectedT = TypeVar("ExpectedT")


def parse_answer(raw: str, model: type[AnswerT]) -> AnswerT:
    """Read the JSON object of an answer, also inside a code block or between other text."""
    found = re.search(r"\{.*\}", raw, re.DOTALL)
    return model.model_validate_json(found.group() if found else raw)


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
        if problems := check(answer, expected):
            return False, "Fix: " + "; ".join(problems)
        # CrewAI builds `output_pydantic` from a string; it ignores a returned model.
        return True, answer.model_dump_json()

    return guardrail

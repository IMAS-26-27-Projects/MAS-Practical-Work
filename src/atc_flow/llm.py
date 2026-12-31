"""Shared LLM configuration loaded from environment variables / ``.env``.

Every crew obtains its language model through :func:`get_llm` so that no crew
hard-codes a model or provider and team members can switch between local Ollama
and the URV DEIM department server (``ia.deim.urv.cat``) only by editing ``.env``.
"""

from __future__ import annotations

import json
import os
from typing import Any

import httpx
from crewai import LLM
from crewai.llms.hooks.base import BaseInterceptor
from dotenv import load_dotenv

DEFAULT_MODEL = "ollama/qwen3.5:4b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TIMEOUT_S = 30.0
DEFAULT_OLLAMA_TIMEOUT_S = 120.0
CALL_RETRIES = 2
"""Extra attempts for one lost call."""
FORCED_CALL_TOKENS = 150
"""Limit of a forced tool call, about 10 seconds. The tools of the crews take short arguments."""
TRUE_VALUES = {"1", "true", "yes", "on"}

# Load .env once on import without overriding variables already present in the environment.
load_dotenv(override=False)


class ToolFirst(BaseInterceptor[httpx.Request, httpx.Response]):
    """An agent with tools must call one before it answers.

    CrewAI always sends ``tool_choice="auto"``, and with the URV model half of the answers were
    then written without the tool. ``required`` is sent only until the first result of a tool, so
    the agent still chooses the tool and its arguments, and then answers freely.

    With ``required``, the URV model often writes the call and then does not stop, so the call was
    lost in the timeout and kept the server busy. ``max_tokens`` stops it: the tool call is already
    complete. One call at a time, so that the limit cannot cut a second one.
    """

    def on_outbound(self, message: httpx.Request) -> httpx.Request:
        if message.method != "POST":
            return message
        body = json.loads(message.content)
        if not body.get("tools") or any(m["role"] == "tool" for m in body["messages"]):
            return message
        forced = {
            "tool_choice": "required",
            "parallel_tool_calls": False,
            "max_tokens": FORCED_CALL_TOKENS,
        }
        headers = {k: v for k, v in message.headers.items() if k.lower() != "content-length"}
        return httpx.Request(
            message.method,
            message.url,
            headers=headers,
            content=json.dumps(body | forced).encode(),
            extensions=message.extensions,
        )

    def on_inbound(self, message: httpx.Response) -> httpx.Response:
        return message


def _parse_temperature(raw: str | None) -> float:
    """Parse temperature from an environment variable string."""
    if raw is None or not raw.strip():
        return DEFAULT_TEMPERATURE
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Invalid LLM temperature {raw!r}: expected a floating-point number."
        ) from exc


def _parse_timeout(raw: str | None, default: float = DEFAULT_TIMEOUT_S) -> float:
    """Parse the timeout of one LLM call, in seconds."""
    if raw is None or not raw.strip():
        return default
    try:
        seconds = float(raw)
    except ValueError:
        seconds = 0.0
    if not seconds > 0:
        raise ValueError(f"Invalid LLM_TIMEOUT_S {raw!r}: expected a positive number of seconds.")
    return seconds


def get_llm(
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    temperature: float | None = None,
) -> LLM:
    """Build a :class:`crewai.LLM` from ``.env`` / environment variables.

    Environment variables read (unless overridden by keyword arguments):

    - ``MODEL``: model identifier in CrewAI ``provider/model`` format
      (default: ``ollama/qwen3.5:4b``).
    - ``API_BASE`` / ``OPENAI_BASE_URL``: endpoint URL. For ``openai/...`` models,
      ``OPENAI_BASE_URL`` takes precedence over ``API_BASE``; for Ollama models,
      ``API_BASE`` takes precedence and defaults to ``http://localhost:11434``.
    - ``OPENAI_API_KEY``: API key for hosted or OpenAI-compatible endpoints
      (optional for local Ollama).
    - ``LLM_TEMPERATURE`` (fallback ``TEMPERATURE``): sampling temperature
      (default: ``0.2``).
    - ``LLM_TIMEOUT_S``: seconds to wait for one answer (default: ``30``, or ``120``
      with Ollama). A normal answer of the URV server takes 1 to 8 seconds, but some calls never
      get one. The client repeats only that call (``CALL_RETRIES``); CrewAI would start the whole
      task again.
    """
    resolved_model = (model if model is not None else os.getenv("MODEL", "")).strip()
    if not resolved_model:
        resolved_model = DEFAULT_MODEL

    if "/" not in resolved_model:
        candidate_base = (
            base_url
            if base_url is not None
            else (os.getenv("API_BASE") or os.getenv("OPENAI_BASE_URL") or "")
        ).strip()
        if not candidate_base or ":11434" in candidate_base:
            resolved_model = f"ollama/{resolved_model}"

    is_ollama = resolved_model.startswith(("ollama/", "ollama_chat/"))
    is_openai = resolved_model.startswith("openai/")

    if base_url is not None:
        resolved_base_url = base_url.strip() or None
    elif is_openai:
        resolved_base_url = (
            os.getenv("OPENAI_BASE_URL") or os.getenv("API_BASE") or ""
        ).strip() or None
    else:
        resolved_base_url = (
            os.getenv("API_BASE") or os.getenv("OPENAI_BASE_URL") or ""
        ).strip() or None

    if resolved_base_url is None and is_ollama:
        resolved_base_url = DEFAULT_OLLAMA_BASE_URL

    resolved_api_key = (
        api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
    ).strip() or None

    if temperature is not None:
        resolved_temperature = float(temperature)
    else:
        resolved_temperature = _parse_temperature(
            os.getenv("LLM_TEMPERATURE") or os.getenv("TEMPERATURE")
        )

    kwargs: dict[str, Any] = {
        "model": resolved_model,
        "temperature": resolved_temperature,
        "timeout": _parse_timeout(
            os.getenv("LLM_TIMEOUT_S"),
            DEFAULT_OLLAMA_TIMEOUT_S if is_ollama else DEFAULT_TIMEOUT_S,
        ),
        "max_retries": CALL_RETRIES,
    }
    if is_openai:
        kwargs["interceptor"] = ToolFirst()
    if resolved_base_url is not None:
        kwargs["base_url"] = resolved_base_url
    if resolved_api_key is not None:
        kwargs["api_key"] = resolved_api_key

    return LLM(**kwargs)


def llm_enabled() -> bool:
    """``ATC_USE_LLM=true`` makes the flow run the crews that are ready. Off by default, so
    the flow and CI run without an LLM."""
    return os.getenv("ATC_USE_LLM", "").strip().lower() in TRUE_VALUES

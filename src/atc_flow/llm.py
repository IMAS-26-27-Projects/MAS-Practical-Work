"""Shared LLM configuration loaded from environment variables / ``.env``.

Every crew obtains its language model through :func:`get_llm` so that no crew
hard-codes a model or provider and team members can switch between local Ollama
and the URV DEIM department server (``ia.deim.urv.cat``) only by editing ``.env``.
"""

from __future__ import annotations

import os
from typing import Any

from crewai import LLM
from dotenv import load_dotenv

DEFAULT_MODEL = "ollama/qwen3.5:4b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TIMEOUT_S = 120.0
TRUE_VALUES = {"1", "true", "yes", "on"}

# Load .env once on import without overriding variables already present in the environment.
load_dotenv(override=False)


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


def _parse_timeout(raw: str | None) -> float:
    """Parse the timeout of one LLM call, in seconds."""
    if raw is None or not raw.strip():
        return DEFAULT_TIMEOUT_S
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
    - ``LLM_TIMEOUT_S``: seconds to wait for one answer (default: ``120``). Without a limit, a
      lost connection (e.g. the VPN goes down) blocks the flow for a long time. Only CrewAI
      repeats a failed call, not the client as well.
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
        "timeout": _parse_timeout(os.getenv("LLM_TIMEOUT_S")),
        "max_retries": 0,
    }
    if resolved_base_url is not None:
        kwargs["base_url"] = resolved_base_url
    if resolved_api_key is not None:
        kwargs["api_key"] = resolved_api_key

    return LLM(**kwargs)


def llm_enabled() -> bool:
    """``ATC_USE_LLM=true`` makes the flow run the crews that are ready. Off by default, so
    the flow and CI run without an LLM."""
    return os.getenv("ATC_USE_LLM", "").strip().lower() in TRUE_VALUES

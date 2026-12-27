"""Tests for the shared LLM configuration (issue #35).

Unit tests run in CI without calling any LLM. The live connectivity test is
marked ``@pytest.mark.llm`` and only runs with ``uv run pytest -m llm``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from atc_flow.crews.airspace_constraints_crew import AirspaceConstraintsCrew
from atc_flow.crews.data_management_crew import DataManagementCrew
from atc_flow.crews.reporting_crew import ReportingCrew
from atc_flow.crews.safety_validation_crew import SafetyValidationCrew
from atc_flow.crews.surveillance_crew import SurveillanceCrew
from atc_flow.crews.tactical_resolution_crew import TacticalResolutionCrew
from atc_flow.llm import DEFAULT_TEMPERATURE, DEFAULT_TIMEOUT_S, get_llm

CREWS_DIR = Path(__file__).resolve().parents[1] / "src" / "atc_flow" / "crews"

LLM_ENV_VARS = (
    "MODEL",
    "API_BASE",
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
    "LLM_TEMPERATURE",
    "TEMPERATURE",
    "LLM_TIMEOUT_S",
)

ALL_CREWS = [
    DataManagementCrew,
    AirspaceConstraintsCrew,
    SurveillanceCrew,
    TacticalResolutionCrew,
    SafetyValidationCrew,
    ReportingCrew,
]


def _clear_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in LLM_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_get_llm_defaults_to_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    llm = get_llm()
    assert llm.model == "qwen3.5:4b"
    assert llm.base_url == "http://localhost:11434/v1"
    assert llm.temperature == DEFAULT_TEMPERATURE


def test_get_llm_ollama_custom_env(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("MODEL", "ollama/llama3.2:3b")
    monkeypatch.setenv("API_BASE", "http://127.0.0.1:11435")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.5")

    llm = get_llm()
    assert llm.model == "llama3.2:3b"
    assert llm.base_url == "http://127.0.0.1:11435/v1"
    assert llm.temperature == 0.5


def test_get_llm_ollama_without_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("MODEL", "qwen3-coder:30b")
    monkeypatch.setenv("API_BASE", "http://localhost:11434")

    llm = get_llm()
    assert llm.model == "qwen3-coder:30b"
    assert llm.base_url == "http://localhost:11434/v1"


def test_get_llm_department_openai_compatible_env(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("MODEL", "openai/Fast (Qwen3.6-35B-A3B)")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://ia.deim.urv.cat:4000/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.1")

    llm = get_llm()
    assert llm.model == "Fast (Qwen3.6-35B-A3B)"
    assert llm.base_url == "https://ia.deim.urv.cat:4000/v1"
    assert llm.api_key == "test-key"
    assert llm.temperature == 0.1


def test_get_llm_api_base_fallback_for_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("MODEL", "openai/Fast (Qwen3.6-35B-A3B)")
    monkeypatch.setenv("API_BASE", "https://ia.deim.urv.cat:4000/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    llm = get_llm()
    assert llm.model == "Fast (Qwen3.6-35B-A3B)"
    assert llm.base_url == "https://ia.deim.urv.cat:4000/v1"


def test_get_llm_temperature_fallback_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("TEMPERATURE", "0.4")
    assert get_llm().temperature == 0.4

    monkeypatch.setenv("LLM_TEMPERATURE", "not-a-float")
    with pytest.raises(ValueError, match="Invalid LLM temperature"):
        get_llm()


def test_get_llm_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """A lost connection must fail, not block the flow."""
    _clear_llm_env(monkeypatch)
    assert get_llm().timeout == DEFAULT_TIMEOUT_S
    monkeypatch.setenv("LLM_TIMEOUT_S", "30")
    assert get_llm().timeout == 30
    for wrong in ("0", "soon"):
        monkeypatch.setenv("LLM_TIMEOUT_S", wrong)
        with pytest.raises(ValueError, match="Invalid LLM_TIMEOUT_S"):
            get_llm()


def test_get_llm_keyword_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("MODEL", "ollama/qwen3.5:4b")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.9")

    llm = get_llm(
        model="openai/qwen3:32b",
        base_url="https://ia.deim.urv.cat/api",
        api_key="override-key",
        temperature=0.0,
    )
    assert llm.model == "qwen3:32b"
    assert llm.base_url == "https://ia.deim.urv.cat/api"
    assert llm.api_key == "override-key"
    assert llm.temperature == 0.0


@pytest.mark.parametrize("crew_cls", ALL_CREWS)
def test_crews_use_configured_llm(crew_cls, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every crew builds its agents with get_llm(), with no hard-coded model."""
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("MODEL", "openai/sentinel-model")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.3")

    crew = crew_cls().crew()
    assert crew.agents
    for agent in crew.agents:
        assert agent.llm.model == "sentinel-model"
        assert agent.llm.base_url == "https://example.invalid/v1"
        assert agent.llm.temperature == 0.3


def test_agents_yaml_never_hardcodes_llm() -> None:
    """No crew YAML file may hard-code an `llm` setting."""
    for yaml_path in sorted(CREWS_DIR.glob("*/config/agents.yaml")):
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        for agent_name, cfg in data.items():
            assert "llm" not in cfg, f"{yaml_path} hard-codes llm for {agent_name}"


@pytest.mark.llm
def test_llm_connectivity() -> None:
    """Live connectivity check against the LLM configured in .env."""
    llm = get_llm()
    reply = llm.call("Reply with OK and nothing else.")
    assert isinstance(reply, str)
    assert reply.strip()

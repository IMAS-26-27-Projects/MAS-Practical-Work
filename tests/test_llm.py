"""Tests for the shared LLM configuration (issue #35).

Unit tests run in CI without calling any LLM. The live connectivity test is
marked ``@pytest.mark.llm`` and only runs with ``uv run pytest -m llm``.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
import yaml
from crewai import Agent, Crew, Task
from crewai.llms.providers.openai.completion import OpenAICompletion
from crewai.tools import tool

from atc_flow.crews.airspace_constraints_crew import AirspaceConstraintsCrew
from atc_flow.crews.data_management_crew import DataManagementCrew
from atc_flow.crews.reporting_crew import ReportingCrew
from atc_flow.crews.safety_validation_crew import SafetyValidationCrew
from atc_flow.crews.surveillance_crew import SurveillanceCrew
from atc_flow.crews.tactical_resolution_crew import TacticalResolutionCrew
from atc_flow.llm import (
    DEFAULT_OLLAMA_TIMEOUT_S,
    DEFAULT_TEMPERATURE,
    FORCED_CALL_TOKENS,
    ToolFirst,
    get_llm,
)

REAL_CALL = OpenAICompletion.call  # conftest.py replaces it in every test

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
    assert get_llm().timeout == DEFAULT_OLLAMA_TIMEOUT_S
    assert get_llm(model="openai/x", base_url="http://x/v1", api_key="k").timeout == 30
    monkeypatch.setenv("LLM_TIMEOUT_S", "30")
    assert get_llm().timeout == 30
    for wrong in ("0", "soon"):
        monkeypatch.setenv("LLM_TIMEOUT_S", wrong)
        with pytest.raises(ValueError, match="Invalid LLM_TIMEOUT_S"):
            get_llm()


@pytest.fixture
def server():
    """An OpenAI-compatible server on this computer: it calls the tool, then answers. It never
    answers the first request, as the URV server sometimes does."""
    requests: list[dict] = []
    stop = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            if len(requests) == 1:
                stop.wait(10)
                return
            message = {"role": "assistant", "content": "The level is 320."}
            if requests[-1]["messages"][-1]["role"] != "tool":
                call = {"name": "flight_level", "arguments": "{}"}
                calls = [{"id": "1", "type": "function", "function": call}]
                message = {"role": "assistant", "content": None, "tool_calls": calls}
            answer = {
                "id": "1",
                "object": "chat.completion",
                "created": 1,
                "model": "fake",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
            body = json.dumps(answer).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}/v1", requests
    stop.set()
    http.shutdown()
    http.server_close()


def test_an_agent_calls_its_tool_first_and_a_lost_call_is_repeated(server, monkeypatch) -> None:
    url, requests = server
    monkeypatch.setenv("LLM_TIMEOUT_S", "1")
    monkeypatch.setattr(OpenAICompletion, "call", REAL_CALL)  # only this local server

    @tool("flight_level")
    def flight_level() -> str:
        """Flight level of the aircraft."""
        return "320"

    llm = get_llm(model="openai/fake", base_url=url, api_key="k")
    agent = Agent(role="r", goal="g", backstory="b", tools=[flight_level], llm=llm)
    task = Task(description="Which level?", expected_output="The level", agent=agent)
    assert Crew(agents=[agent], tasks=[task]).kickoff().raw == "The level is 320."

    lost, repeated, after_tool = requests
    assert lost == repeated  # only the call, not the whole task
    assert repeated["tool_choice"] == "required"
    assert repeated["max_tokens"] == FORCED_CALL_TOKENS  # the URV model does not stop alone
    assert "max_tokens" not in after_tool
    assert after_tool["tool_choice"] == "auto"


def test_a_call_without_tools_does_not_change() -> None:
    request = httpx.Request("POST", "http://x", json={"messages": [{"role": "user"}]})
    assert ToolFirst().on_outbound(request) is request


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

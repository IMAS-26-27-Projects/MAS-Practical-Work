"""Shared fixtures."""

from pathlib import Path

import pytest
from crewai import LLM
from crewai.llms.providers.openai.completion import OpenAICompletion

from atc_flow import main
from atc_flow.crews.surveillance_crew.surveillance_crew import run_surveillance
from atc_flow.models import (
    AIRSPACE_CONSTRAINTS_FILE,
    DATA_MANAGEMENT_FILE,
    SAFETY_VALIDATION_FILE,
    TACTICAL_RESOLUTION_FILE,
    write_output,
)
from atc_flow.tools.airspace_constraints import build_airspace_constraints
from atc_flow.tools.data_management import prepare_scenario
from atc_flow.tools.manoeuvres import best_manoeuvres, load_situation, tactical_output
from atc_flow.tools.report import content_by_code, load_report_case, write_report
from atc_flow.tools.validation import load_validation_case


@pytest.fixture(autouse=True)
def no_llm_unless_marked(request, monkeypatch):
    """Ignore ATC_USE_LLM from a local .env and fail if a model is called, except in tests
    marked llm. The use of the department LLM is limited.

    The check is at the end because the flow hides a failed call: it falls back to code.
    """
    if request.node.get_closest_marker("llm") is not None:
        yield
        return
    calls = []

    def refuse(self, *args, **kwargs):
        calls.append(self.model)
        raise RuntimeError("a test without the llm marker called a real LLM")

    monkeypatch.delenv("ATC_USE_LLM", raising=False)
    # Classes returned by get_llm(): OpenAICompletion (URV and Ollama) or LLM (the others).
    for provider in (LLM, OpenAICompletion):
        monkeypatch.setattr(provider, "call", refuse)
    yield
    assert not calls, f"this test called a real LLM {len(calls)} time(s): {calls[0]}"


@pytest.fixture
def data_by_code(monkeypatch):
    """With ATC_USE_LLM=true, the flow does not run the Data Management crew."""

    def by_code(scenario_dir, output_dir):
        data = prepare_scenario(scenario_dir)
        write_output(Path(output_dir) / DATA_MANAGEMENT_FILE, data)
        return data

    monkeypatch.setattr(main, "run_data_management_crew", by_code)


@pytest.fixture
def airspace_constraints_by_code(monkeypatch):
    """With ATC_USE_LLM=true, the flow does not run the Airspace Constraints crew."""

    def by_code(scenario_dir, output_dir):
        constraints = build_airspace_constraints(scenario_dir)
        write_output(Path(output_dir) / AIRSPACE_CONSTRAINTS_FILE, constraints)
        return constraints

    monkeypatch.setattr(main, "run_airspace_constraints_crew", by_code)


@pytest.fixture
def surveillance_by_code(monkeypatch):
    """With ATC_USE_LLM=true, the flow does not run the Surveillance crew."""
    monkeypatch.setattr(
        main, "run_surveillance", lambda folder, use_crew: run_surveillance(folder, use_crew=False)
    )


@pytest.fixture
def tactical_by_code(monkeypatch):
    """With ATC_USE_LLM=true, the flow does not run the Tactical Resolution crew."""

    def by_code(source):
        output = tactical_output(source, best_manoeuvres(load_situation(source)))
        write_output(source.parent / TACTICAL_RESOLUTION_FILE, output)
        return output

    monkeypatch.setattr(main, "run_tactical_crew", by_code)


@pytest.fixture
def safety_by_code(monkeypatch):
    """With ATC_USE_LLM=true, the flow does not run the Safety Validation crew."""

    def by_code(folder):
        case = load_validation_case(folder)
        output = case.output(main.review_manoeuvres(case.tactical, case.remaining))
        write_output(Path(folder) / SAFETY_VALIDATION_FILE, output)
        return output

    monkeypatch.setattr(main, "run_safety_crew", by_code)


@pytest.fixture
def reporting_by_code(monkeypatch):
    """With ATC_USE_LLM=true, the flow does not run the Reporting crew."""

    def by_code(folder, routes, fallback_steps):
        write_report(folder, routes=routes, fallback_steps=fallback_steps)
        return content_by_code(load_report_case(folder))

    monkeypatch.setattr(main, "run_reporting_crew", by_code)

"""End-to-end evaluation script and its safety check, without an LLM (issue #49)."""

import csv
import importlib.util
import os
from pathlib import Path

import pytest
from crewai.events import LLMCallCompletedEvent, crewai_event_bus
from crewai.events.types.llm_events import LLMCallType

from atc_flow import main
from atc_flow.evaluation import (
    RESULTS_CSV,
    RESULTS_MD,
    USE_LLM_ENV,
    RunResult,
    TokenCounter,
    evaluate,
    find_scenarios,
    residual_conflicts,
    run_once,
    summary_markdown,
    write_csv,
)
from atc_flow.main import ATCFlow
from atc_flow.models import (
    DATA_MANAGEMENT_FILE,
    SAFETY_VALIDATION_FILE,
    DataManagementOutput,
    SafetyValidationOutput,
    SupervisorReview,
    SupervisorReviews,
    read_output,
    write_output,
)

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "data" / "scenarios"


def reject_always(conflict_ids: set[str]):
    """Stub of the ATC Supervisor that always rejects ``conflict_ids``, so they get flagged."""

    def review(tactical, remaining):
        return SupervisorReviews(
            reviews=[
                SupervisorReview(conflict_id=m.conflict_id, decision="rejected", reason="forced")
                if m.conflict_id in conflict_ids
                else SupervisorReview(conflict_id=m.conflict_id, decision="approved")
                for m in tactical.manoeuvres
            ]
        )

    return review


# --------------------------------------------------------------------------- runs


def test_finds_every_scenario():
    names = [p.name for p in find_scenarios(SCENARIOS)]
    assert {"sample_conflict", "sample_conflict_2", "sample_no_conflict"} <= set(names)
    assert names == sorted(names)


def test_every_scenario_passes_without_an_llm(tmp_path):
    scenarios = [
        SCENARIOS / n for n in ("sample_conflict", "sample_conflict_2", "sample_no_conflict")
    ]
    results = evaluate(scenarios, runs=1, runs_dir=tmp_path)
    by_name = {r.scenario: r for r in results}
    assert all(r.status == "ok" for r in results), [r.error for r in results]
    assert by_name["sample_conflict"].route == "conflicts_detected -> all_approved"
    assert (by_name["sample_conflict"].conflicts, by_name["sample_conflict"].approved) == (1, 1)
    assert (by_name["sample_conflict_2"].conflicts, by_name["sample_conflict_2"].approved) == (2, 2)
    assert by_name["sample_no_conflict"].route == "no_conflicts"
    assert all(r.total_tokens == 0 and r.llm_calls == 0 for r in results)
    assert (tmp_path / "sample_conflict" / "run_1" / SAFETY_VALIDATION_FILE).exists()


def test_runs_go_to_separate_folders(tmp_path):
    results = evaluate([SCENARIOS / "sample_no_conflict"], runs=2, runs_dir=tmp_path)
    assert [r.run for r in results] == [1, 2]
    assert len({r.output_dir for r in results}) == 2


def test_llm_switch_is_set_during_the_runs_and_restored(tmp_path, monkeypatch):
    monkeypatch.setenv(USE_LLM_ENV, "keep-me")
    seen = []

    class RecordingFlow(ATCFlow):
        def kickoff(self, *args, **kwargs):
            seen.append(os.environ[USE_LLM_ENV])
            return super().kickoff(*args, **kwargs)

    evaluate([SCENARIOS / "sample_no_conflict"], 1, tmp_path, flow_factory=RecordingFlow)
    evaluate([SCENARIOS / "sample_no_conflict"], 1, tmp_path, True, flow_factory=RecordingFlow)
    assert seen == ["false", "true"]
    assert os.environ[USE_LLM_ENV] == "keep-me"


def test_at_least_one_run(tmp_path):
    with pytest.raises(ValueError, match="at least 1"):
        evaluate([SCENARIOS / "sample_conflict"], runs=0, runs_dir=tmp_path)


def test_a_run_that_raises_is_recorded_not_fatal(tmp_path):
    class BrokenFlow(ATCFlow):
        def kickoff(self, *args, **kwargs):
            raise RuntimeError("LLM unreachable")

    result = run_once(SCENARIOS / "sample_conflict", tmp_path, flow_factory=BrokenFlow)
    assert result.status == "error"
    assert result.error == "RuntimeError: LLM unreachable"
    assert result.route == ""


def test_retries_and_flagged_conflicts_are_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "review_manoeuvres", reject_always({"AC1-AC2@112.5"}))
    result = run_once(SCENARIOS / "sample_conflict", tmp_path)
    assert result.route == (
        "conflicts_detected -> retry_rejected -> retry_rejected -> requires_human_controller"
    )
    assert (result.retries, result.flagged, result.approved) == (main.MAX_RETRIES, 1, 0)
    assert result.status == "ok"  # a flagged conflict is an honest outcome, not a residual


# --------------------------------------------------------------------------- safety check


def test_no_residual_without_conflicts(tmp_path):
    run_once(SCENARIOS / "sample_no_conflict", tmp_path)
    assert residual_conflicts(tmp_path) == []


def test_an_approved_manoeuvre_that_solves_nothing_is_caught(tmp_path):
    """Forge 04 so the approved manoeuvre keeps the original plan: the conflict remains."""
    run_once(SCENARIOS / "sample_conflict", tmp_path)
    path = tmp_path / SAFETY_VALIDATION_FILE
    validation = read_output(path, SafetyValidationOutput)
    data = read_output(tmp_path / DATA_MANAGEMENT_FILE, DataManagementOutput)
    [decision] = validation.decisions
    original = next(p for p in data.flight_plans if p.aircraft_id == decision.manoeuvre.aircraft_id)
    useless = decision.manoeuvre.model_copy(update={"modified_flight_plan": original})
    forged = decision.model_copy(update={"manoeuvre": useless})
    write_output(path, validation.model_copy(update={"decisions": [forged]}))
    assert residual_conflicts(tmp_path) == [decision.conflict_id]


def test_run_with_a_residual_conflict_fails(tmp_path, monkeypatch):
    """The flow approves a manoeuvre that solves nothing; the evaluation must flag the run."""
    original_review = main.review_manoeuvres

    def approve_useless(tactical, remaining):
        return original_review(tactical, {conflict_id: [] for conflict_id in remaining})

    def keep_original_plan(conflict, data, iteration, moved, kept):
        manoeuvre = placeholder(conflict, data, iteration, moved, kept)
        plan = next(p for p in data.flight_plans if p.aircraft_id == manoeuvre.aircraft_id)
        return manoeuvre.model_copy(update={"modified_flight_plan": plan})

    placeholder = main.placeholder_manoeuvre
    monkeypatch.setattr(main, "review_manoeuvres", approve_useless)
    monkeypatch.setattr(main, "placeholder_manoeuvre", keep_original_plan)
    result = run_once(SCENARIOS / "sample_conflict", tmp_path)
    assert result.status == "residual_conflict"
    assert result.residual_conflicts == "AC1-AC2@112.5"


# --------------------------------------------------------------------------- tokens


def test_token_counter_adds_up_the_usage():
    tokens = TokenCounter()
    tokens.add({"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120})
    tokens.add({"prompt_tokens": 10, "completion_tokens": 5})  # no total: prompt + completion
    tokens.add(None)  # provider without usage: one call, 0 tokens
    assert (tokens.calls, tokens.prompt_tokens, tokens.completion_tokens) == (3, 110, 25)
    assert tokens.total_tokens == 135


def test_token_counter_listens_only_while_attached():
    def emit(total: int) -> None:
        event = LLMCallCompletedEvent(
            call_id=f"test-{total}",
            response="OK",
            call_type=LLMCallType.LLM_CALL,
            model="test",
            usage={"total_tokens": total},
        )
        crewai_event_bus.emit(object(), event)
        crewai_event_bus.flush()

    with TokenCounter() as tokens:
        emit(7)
    emit(1000)  # after detaching: not counted
    assert (tokens.calls, tokens.total_tokens) == (1, 7)


# --------------------------------------------------------------------------- reports


def test_csv_has_one_row_per_run(tmp_path):
    results = [RunResult("a", 1, total_tokens=5), RunResult("a", 2, status="error", error="x")]
    path = write_csv(results, tmp_path / RESULTS_CSV)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert [(r["run"], r["status"], r["total_tokens"]) for r in rows] == [
        ("1", "ok", "5"),
        ("2", "error", "0"),
    ]


def test_summary_lists_the_failed_runs():
    results = [
        RunResult("s", 1, route="no_conflicts"),
        RunResult("s", 2, status="error", error="RuntimeError: boom"),
        RunResult("s", 3, status="residual_conflict", residual_conflicts="AC1-AC2@1.0"),
    ]
    text = summary_markdown(results, "T")
    assert "| s | 3 | 1 | 1 | 1 | `no_conflicts` |" in text
    assert "- s run 2 (error): RuntimeError: boom" in text
    assert "- s run 3 (residual_conflict): residual conflicts: AC1-AC2@1.0" in text


def test_command_line_writes_both_tables(tmp_path):
    spec = importlib.util.spec_from_file_location("evaluate_cli", ROOT / "scripts" / "evaluate.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    code = cli.main(
        [
            "--scenario",
            str(SCENARIOS / "sample_no_conflict"),
            "--out",
            str(tmp_path),
            "--runs-dir",
            str(tmp_path / "runs"),
        ]
    )
    assert code == 0
    assert (tmp_path / RESULTS_CSV).exists()
    assert "| sample_no_conflict | 1 | 1 | 0 | 0 |" in (tmp_path / RESULTS_MD).read_text("utf-8")

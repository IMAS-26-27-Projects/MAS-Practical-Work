"""End-to-end evaluation script and its safety check, without an LLM (issue #49)."""

import csv
import importlib.util
import json
import os
import shutil
from pathlib import Path

import pytest
from crewai.events import LLMCallCompletedEvent, crewai_event_bus
from crewai.events.types.llm_events import LLMCallType

from atc_flow import main
from atc_flow.evaluation import (
    RESULTS_CSV,
    RESULTS_MD,
    RUN_FILES,
    USE_LLM_ENV,
    RunResult,
    TokenCounter,
    _not_flagged,
    evaluate,
    find_scenarios,
    hide_secrets,
    residual_conflicts,
    run_once,
    summary_markdown,
    write_csv,
)
from atc_flow.main import ATCFlow
from atc_flow.models import (
    REPORT_FILE,
    SAFETY_VALIDATION_FILE,
    Manoeuvre,
    SafetyValidationOutput,
    SupervisorReview,
    SupervisorReviews,
    read_output,
    write_output,
)
from atc_flow.tools.data_management import prepare_scenario
from atc_flow.tools.manoeuvres import apply_manoeuvre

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


def useless_manoeuvres(scenario: Path, best=main.best_manoeuvres):
    """Stub of ``best_manoeuvres``: the same manoeuvres, but every aircraft keeps its plan."""
    plans = {p.aircraft_id: p for p in prepare_scenario(scenario).flight_plans}
    return lambda situation: [
        m.model_copy(update={"modified_flight_plan": plans[m.aircraft_id]}) for m in best(situation)
    ]


def copy_scenario(name: str, target: Path) -> Path:
    return Path(shutil.copytree(SCENARIOS / name, target))


def load_cli():
    spec = importlib.util.spec_from_file_location("evaluate_cli", ROOT / "scripts" / "evaluate.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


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
            seen.append(os.environ[USE_LLM_ENV])  # and stop: "true" would call the LLM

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
    scenario = SCENARIOS / "sample_no_conflict"
    run_once(scenario, tmp_path)
    assert residual_conflicts(scenario, tmp_path) == []


def test_run_with_a_residual_conflict_fails(tmp_path, monkeypatch):
    """The flow approves a manoeuvre that solves nothing; the evaluation must fail the run."""
    scenario = SCENARIOS / "sample_conflict"
    monkeypatch.setattr(main, "best_manoeuvres", useless_manoeuvres(scenario))
    monkeypatch.setattr(main, "review_manoeuvres", reject_always(set()))  # approves everything
    result = run_once(scenario, tmp_path)
    assert result.approved == 1
    assert result.status == "residual_conflict"
    assert result.residual_conflicts == "AC1-AC2@112.5"


def forge_04(output_dir: Path, **update) -> None:
    path = output_dir / SAFETY_VALIDATION_FILE
    write_output(path, read_output(path, SafetyValidationOutput).model_copy(update=update))


def test_a_conflict_that_nobody_solved_or_flagged_is_caught(tmp_path):
    scenario = SCENARIOS / "sample_conflict"
    run_once(scenario, tmp_path)
    forge_04(tmp_path, decisions=[])
    assert residual_conflicts(scenario, tmp_path) == ["AC1-AC2@112.5"]
    (tmp_path / SAFETY_VALIDATION_FILE).unlink()  # as if Surveillance had missed it
    assert residual_conflicts(scenario, tmp_path) == ["AC1-AC2@112.5"]


def test_solving_only_one_of_two_separate_pairs_is_caught(tmp_path):
    """AC3 and AC4 repeat the conflict of AC1 and AC2, 10000 ft higher."""
    scenario = copy_scenario("sample_conflict", tmp_path / "two_pairs")
    twin = {"AC1": "AC3", "AC2": "AC4"}
    aircraft = json.loads((scenario / "aircraft.json").read_text())
    aircraft += [a | {"id": twin[a["id"]]} for a in aircraft]
    plans = json.loads((scenario / "flight_plans.json").read_text())
    plans += [
        p | {"aircraft_id": twin[p["aircraft_id"]], "cruise_altitude_ft": 40000} for p in plans
    ]
    (scenario / "aircraft.json").write_text(json.dumps(aircraft))
    (scenario / "flight_plans.json").write_text(json.dumps(plans))
    out = tmp_path / "out"
    result = run_once(scenario, out)
    assert (result.status, result.approved) == ("ok", 2)
    decisions = read_output(out / SAFETY_VALIDATION_FILE, SafetyValidationOutput).decisions
    forge_04(out, decisions=[d for d in decisions if d.conflict_id.startswith("AC1-")])
    assert residual_conflicts(scenario, out) == ["AC3-AC4@112.5"]


def test_a_conflict_without_any_manoeuvre_is_flagged_not_residual(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "best_manoeuvres", lambda situation: [])
    result = run_once(SCENARIOS / "sample_conflict", tmp_path)
    assert (result.status, result.flagged, result.manoeuvres) == ("ok", 1, 0)


@pytest.mark.parametrize("flagged", ["AC1-AC2@112.5", "AC1-AC2@337.5"])
def test_a_flagged_conflict_does_not_hide_another_of_the_same_pair(tmp_path, monkeypatch, flagged):
    """One conflict is flagged; the manoeuvre of the other is approved but solves nothing."""
    scenario = SCENARIOS / "sample_conflict_2"
    monkeypatch.setattr(main, "best_manoeuvres", useless_manoeuvres(scenario))
    monkeypatch.setattr(main, "review_manoeuvres", reject_always({flagged}))
    result = run_once(scenario, tmp_path)
    assert (result.approved, result.flagged) == (1, 1)
    assert result.status == "residual_conflict"
    assert {flagged, result.residual_conflicts} == {"AC1-AC2@112.5", "AC1-AC2@337.5"}


@pytest.fixture
def not_flown(tmp_path, monkeypatch) -> tuple[Path, Path, str]:
    """AC1 climbs to the level of AC3, which is safe only if AC3 waits on the ground. The delay of
    AC3 is rejected, so it is not flown and AC1 meets AC3. Returns scenario, output and that pair.
    """
    scenario = copy_scenario("sample_conflict", tmp_path / "not_flown")
    aircraft = json.loads((scenario / "aircraft.json").read_text())
    plans = json.loads((scenario / "flight_plans.json").read_text())
    second = next(p for p in plans if p["aircraft_id"] == "AC2")
    aircraft.append(aircraft[0] | {"id": "AC3"})
    plans.append(
        second | {"aircraft_id": "AC3", "departure_time_s": 60, "cruise_altitude_ft": 32000}
    )
    closure = {
        "airport_node": second["route"][0],
        "type": "closure",
        "affected_movements": "departures",
        "time_windows": [{"start_s": 30, "end_s": 90}],
    }
    (scenario / "aircraft.json").write_text(json.dumps(aircraft))
    (scenario / "flight_plans.json").write_text(json.dumps(plans))
    (scenario / "airport_constraints.json").write_text(json.dumps([closure]))

    def manoeuvres(situation):
        made = []
        for conflict in situation.conflicts:
            if conflict.aircraft == ["AC3"]:
                change = apply_manoeuvre(situation, conflict, "AC3", "delay_or_hold", delay_s=1800)
            else:
                change = apply_manoeuvre(
                    situation, conflict, "AC1", "level_change", new_cruise_altitude_ft=32000
                )
            made.append(
                Manoeuvre(
                    **change.model_dump(), conflict_id=conflict.conflict_id, rationale="forced"
                )
            )
        return made

    monkeypatch.setattr(main, "best_manoeuvres", manoeuvres)
    monkeypatch.setattr(
        main, "review_manoeuvres", reject_always({f"AC3-APT-{second['route'][0]}@60"})
    )
    return scenario, tmp_path / "out", "AC1-AC3@"


def test_a_conflict_of_a_manoeuvre_not_flown_is_excused_if_the_report_says_so(not_flown):
    scenario, out, pair = not_flown
    result = run_once(scenario, out)
    assert (result.status, result.approved, result.flagged) == ("ok", 1, 1)
    report = out / REPORT_FILE
    text = report.read_text()
    assert f"**Requires human controller** `{pair}" in text
    report.write_text(text.replace(pair, "AC9-AC9@"))  # the report does not say it
    (left,) = residual_conflicts(scenario, out)
    assert left.startswith(pair)
    report.unlink()
    assert residual_conflicts(scenario, out) == [left]


def test_flagged_conflict_is_still_excused_if_its_time_changed():
    decision = SupervisorReview(conflict_id="AC1-AC2@100", decision="rejected", reason="forced")
    validation = SafetyValidationOutput.model_construct(decisions=[decision], unsolved=[])
    assert _not_flagged(["AC1-AC2@130"], validation) == []
    assert _not_flagged(["AC1-AC2@130", "AC1-AC2@400"], validation) == ["AC1-AC2@400"]
    assert _not_flagged(["AC1-AC3@100"], validation) == ["AC1-AC3@100"]


def test_zones_come_from_the_scenario_not_from_01b(tmp_path):
    """01b without the zone, as a crew that lost it would write: the check still finds it."""
    scenario = copy_scenario("sample_no_conflict", tmp_path / "zone")
    aircraft = prepare_scenario(scenario).flight_plans[0].aircraft_id
    zone = {
        "zone_id": "R1",
        "type": "restricted",
        "geometry": {
            "kind": "circle",
            "center": {"latitude": 41.0, "longitude": 2.0},
            "radius_nm": 200,
        },
        "lower_fl": 0,
        "upper_fl": 600,
        "time_windows": [{"start_s": 0, "end_s": 100000}],
    }
    (scenario / "restricted_zones.json").write_text(json.dumps([zone]))
    out = tmp_path / "out"
    out.mkdir()
    (out / "01b_airspace_constraints.json").write_text("{}")
    residual = residual_conflicts(scenario, out)
    assert [r for r in residual if r.startswith(f"{aircraft}-R1@")]


# --------------------------------------------------------------------------- old files


def test_files_of_an_earlier_run_are_not_read(tmp_path):
    run_once(SCENARIOS / "sample_conflict_2", tmp_path)
    (tmp_path / "notes.txt").write_text("mine")

    class BrokenFlow(ATCFlow):
        def kickoff(self, *args, **kwargs):
            raise RuntimeError("fails at once")

    result = run_once(SCENARIOS / "sample_conflict", tmp_path, flow_factory=BrokenFlow)
    assert (result.status, result.conflicts) == ("error", 0)
    assert not [name for name in RUN_FILES if (tmp_path / name).exists()]
    assert (tmp_path / "notes.txt").exists()  # only the files of the flow are deleted


# --------------------------------------------------------------------------- fallbacks


def test_fallbacks_are_recorded_and_not_counted_as_llm_results(tmp_path, monkeypatch):
    def fail(*args):
        raise ConnectionError("LLM unreachable\nsecond line")

    surveillance = main.run_surveillance

    def surveillance_fallback(folder, use_crew):
        return surveillance(folder, use_crew=False).model_copy(
            update={"classified_by": "fallback", "crew_error": "ConnectionError: down"}
        )

    monkeypatch.setattr(main, "run_data_management_crew", fail)
    monkeypatch.setattr(main, "run_airspace_constraints_crew", fail)
    monkeypatch.setattr(main, "run_surveillance", surveillance_fallback)
    monkeypatch.setattr(main, "run_tactical_crew", fail)
    monkeypatch.setattr(main, "run_safety_crew", fail)
    monkeypatch.setattr(main, "run_reporting_crew", fail)
    [result] = evaluate([SCENARIOS / "sample_conflict"], 1, tmp_path, use_llm=True)
    assert result.status == "ok"
    assert result.llm and result.llm_calls == 0 and not result.llm_only
    assert result.fallbacks.split(" | ") == [
        "data_management: ConnectionError: LLM unreachable",
        "airspace_constraints: ConnectionError: LLM unreachable",
        "tactical_resolution, attempt 1: ConnectionError: LLM unreachable",
        "safety_validation, attempt 1: ConnectionError: LLM unreachable",
        "reporting: ConnectionError: LLM unreachable",
        "surveillance: ConnectionError: down",
    ]


def test_llm_only_needs_calls_and_no_fallback():
    assert RunResult("s", 1, llm=True, llm_calls=2).llm_only
    assert not RunResult("s", 1, llm=True, llm_calls=0).llm_only
    assert not RunResult("s", 1, llm=True, llm_calls=2, fallbacks="surveillance: x").llm_only
    assert not RunResult("s", 1, llm=True, llm_calls=2, status="error").llm_only


# --------------------------------------------------------------------------- secrets


@pytest.mark.parametrize(
    "text",
    [
        "Incorrect API key provided: sk-abc12***wxyz.",
        "Received API Key = sk-...wxyz, Key Hash (Token) =wxyz99",
        "headers: Authorization: Bearer abcwxyz",
        "{'api_key': 'abcwxyz'}",
        "refused by the server: my-own-wxyz-key",
    ],
)
def test_api_keys_are_hidden(monkeypatch, text):
    monkeypatch.setenv("OPENAI_API_KEY", "my-own-wxyz-key")
    assert "wxyz" not in hide_secrets(text)
    assert "[hidden]" in hide_secrets(text)


def test_normal_errors_are_not_changed():
    text = "ValidationError: 2 errors for TacticalOutput: AC1-AC2@112.5 has no manoeuvre"
    assert hide_secrets(text) == text


def test_the_error_of_a_run_hides_the_key(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "my-own-wxyz-key")

    class BrokenFlow(ATCFlow):
        def kickoff(self, *args, **kwargs):
            raise RuntimeError("401 for my-own-wxyz-key")

    result = run_once(SCENARIOS / "sample_conflict", tmp_path, flow_factory=BrokenFlow)
    assert result.error == "RuntimeError: 401 for [hidden]"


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
        RunResult("s", 2, status="error", error="RuntimeError: boom\n  more"),
        RunResult("s", 3, status="residual_conflict", residual_conflicts="AC1-AC2@1.0"),
    ]
    text = summary_markdown(results, "T")
    assert "| s | 3 | 1 | - | 1 | 1 | `no_conflicts` |" in text
    assert "- s run 2 (error): RuntimeError: boom\n- s run 3" in text  # first line only
    assert "- s run 3 (residual_conflict): residual conflicts: AC1-AC2@1.0" in text


def test_summary_separates_the_runs_not_decided_by_the_llm():
    results = [
        RunResult("s", 1, llm=True, llm_calls=4),
        RunResult("s", 2, llm=True, llm_calls=4, fallbacks="surveillance: down"),
        RunResult("s", 3, llm=True),
    ]
    text = summary_markdown(results, "T")
    assert "| s | 3 | 3 | 1 | 0 | 0 |" in text
    assert "- s run 1:" not in text
    assert "- s run 2: surveillance: down" in text
    assert "- s run 3: no LLM call completed; no fallback recorded" in text


def test_interrupted_evaluation_keeps_the_finished_runs(tmp_path, monkeypatch):
    cli = load_cli()

    def two_runs_then_ctrl_c(scenarios, runs, runs_dir, use_llm, progress):
        progress(RunResult("s", 1))
        assert (tmp_path / RESULTS_CSV).exists()  # saved after the first run
        progress(RunResult("s", 2))
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "evaluate", two_runs_then_ctrl_c)
    assert cli.main(["--runs", "5", "--out", str(tmp_path)]) == 130
    rows = list(csv.DictReader((tmp_path / RESULTS_CSV).open(encoding="utf-8")))
    assert [r["run"] for r in rows] == ["1", "2"]
    assert "interrupted" in (tmp_path / RESULTS_MD).read_text("utf-8")


def test_command_line_warns_about_runs_without_llm_calls(tmp_path, monkeypatch, capsys):
    cli = load_cli()
    monkeypatch.setattr(
        cli, "evaluate", lambda *args, progress: progress(RunResult("s", 1, llm=True))
    )
    assert cli.main(["--llm", "--out", str(tmp_path)]) == 0
    assert "no LLM call completed" in capsys.readouterr().err


def test_command_line_writes_both_tables(tmp_path):
    code = load_cli().main(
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
    assert "| sample_no_conflict | 1 | 1 | - | 0 | 0 |" in (tmp_path / RESULTS_MD).read_text(
        "utf-8"
    )

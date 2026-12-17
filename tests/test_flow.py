"""The complete flow runs without an LLM and both routers take the right branch (issue #31)."""

import json
import shutil
from pathlib import Path

import pytest
from crewai.flow.visualization import build_flow_structure

from atc_flow import main
from atc_flow.main import (
    ALL_APPROVED,
    CONFLICTS,
    FLAGGED,
    MAX_RETRIES,
    NO_CONFLICTS,
    RETRY,
    ATCFlow,
)
from atc_flow.models import (
    SafetyValidationOutput,
    SupervisorReview,
    SupervisorReviews,
    SurveillanceOutput,
    TacticalOutput,
    read_output,
)
from atc_flow.tools.conflict_tool import ConflictDetectionTool

SCENARIOS = Path(__file__).resolve().parents[1] / "data" / "scenarios"


def run(scenario: str | Path, output_dir: Path) -> ATCFlow:
    flow = ATCFlow()
    flow.kickoff(inputs={"scenario_dir": str(SCENARIOS / scenario), "output_dir": str(output_dir)})
    return flow


def supervisor(reject: set[str], attempts: int, seen: list[TacticalOutput]):
    """Stub of the ATC Supervisor: rejects the conflicts in ``reject`` during the first
    ``attempts`` attempts and approves everything else. Records the 03 it receives."""

    def review(tactical, remaining):
        seen.append(tactical)
        rejecting = len(seen) <= attempts
        return SupervisorReviews(
            reviews=[
                SupervisorReview(conflict_id=m.conflict_id, decision="rejected", reason="forced")
                if rejecting and m.conflict_id in reject
                else SupervisorReview(conflict_id=m.conflict_id, decision="approved")
                for m in tactical.manoeuvres
            ]
        )

    return review


@pytest.mark.parametrize(
    ("scenario", "expected_route", "resolved"),
    [
        ("sample_no_conflict", NO_CONFLICTS, False),
        ("sample_conflict", CONFLICTS, True),
        ("sample_conflict_2", CONFLICTS, True),
    ],
)
def test_router_1_branches(tmp_path, scenario, expected_route, resolved):
    flow = run(scenario, tmp_path)
    assert flow.state.routes[0] == expected_route
    for name in ("01_data_management.json", "01b_airspace_constraints.json", "report.md"):
        assert (tmp_path / name).exists()
    assert (tmp_path / "03_tactical_resolution.json").exists() is resolved
    assert (tmp_path / "04_safety_validation.json").exists() is resolved


def test_all_approved_at_the_first_attempt(tmp_path):
    """Worked example of the report: AC2 climbs to FL320 and the detector finds no conflict."""
    flow = run("sample_conflict", tmp_path)
    assert flow.state.routes == [CONFLICTS, ALL_APPROVED]
    assert flow.state.tactical_inputs == ["02_surveillance.json"]
    assert flow.state.validation.decisions[0].manoeuvre.new_cruise_altitude_ft == 32000
    assert "Approved `AC1-AC2@112.5`" in (tmp_path / "report.md").read_text()


def test_approved_after_one_retry(tmp_path, monkeypatch):
    seen: list[TacticalOutput] = []
    monkeypatch.setattr(main, "review_manoeuvres", supervisor({"AC1-AC2@112.5"}, 1, seen))
    flow = run("sample_conflict", tmp_path)
    assert flow.state.routes == [CONFLICTS, RETRY, ALL_APPROVED]
    assert flow.state.iteration == 1
    assert not flow.state.flagged_conflicts


def test_still_rejected_at_iteration_2_is_flagged(tmp_path, monkeypatch):
    seen: list[TacticalOutput] = []
    monkeypatch.setattr(main, "review_manoeuvres", supervisor({"AC1-AC2@112.5"}, 99, seen))
    flow = run("sample_conflict", tmp_path)
    assert flow.state.routes == [CONFLICTS, RETRY, RETRY, FLAGGED]
    assert flow.state.iteration == MAX_RETRIES
    assert len(seen) == MAX_RETRIES + 1
    assert flow.state.flagged_conflicts == ["AC1-AC2@112.5"]
    # The last 04 carries the whole history, so no attempt is repeated.
    (last,) = read_output(tmp_path / "04_safety_validation.json", SafetyValidationOutput).decisions
    assert [a.iteration for a in last.earlier_attempts] == [0, 1]
    tried = [a.manoeuvre.new_cruise_altitude_ft for a in last.earlier_attempts]
    assert len({*tried, last.manoeuvre.new_cruise_altitude_ft}) == 3
    report = (tmp_path / "report.md").read_text()
    assert "Requires human controller** `AC1-AC2@112.5`" in report
    assert "forced" in report  # the reason of the last rejection


def test_tactical_reads_only_02_then_04(tmp_path, monkeypatch):
    """Issue #32: 02 on the first attempt, 04 on every retry, never the raw files."""
    monkeypatch.setattr(main, "review_manoeuvres", supervisor({"AC1-AC2@112.5"}, 99, []))
    flow = run("sample_conflict", tmp_path)
    assert flow.state.tactical_inputs == [
        "02_surveillance.json",
        "04_safety_validation.json",
        "04_safety_validation.json",
    ]


def test_retry_only_solves_the_rejected_conflicts(tmp_path, monkeypatch):
    seen: list[TacticalOutput] = []
    monkeypatch.setattr(main, "review_manoeuvres", supervisor({"AC1-AC2@112.5"}, 1, seen))
    flow = run("sample_conflict_2", tmp_path)
    first, retry = seen
    assert [m.conflict_id for m in first.manoeuvres] == ["AC1-AC2@112.5", "AC1-AC2@337.5"]
    kept = {m.conflict_id: m for m in retry.manoeuvres}
    assert kept["AC1-AC2@337.5"] == first.manoeuvres[1]  # approved: kept unchanged
    assert kept["AC1-AC2@112.5"] != first.manoeuvres[0]  # rejected: solved again
    assert retry.iteration == 1
    assert flow.state.routes == [CONFLICTS, RETRY, ALL_APPROVED]
    # The approved manoeuvre moves AC2, so the retry moves the other aircraft instead of
    # giving AC2 a second, different plan.
    assert kept["AC1-AC2@112.5"].aircraft_id != kept["AC1-AC2@337.5"].aircraft_id


def test_placeholder_survives_more_retries(tmp_path, monkeypatch):
    """The placeholder level changes cycle, so raising MAX_RETRIES does not crash."""
    monkeypatch.setattr(main, "MAX_RETRIES", 4)
    monkeypatch.setattr(main, "review_manoeuvres", supervisor({"AC1-AC2@112.5"}, 99, []))
    flow = run("sample_conflict", tmp_path)
    assert flow.state.routes == [CONFLICTS, RETRY, RETRY, RETRY, RETRY, FLAGGED]


def test_no_valid_flight_plan_means_nothing_to_check(tmp_path):
    scenario = tmp_path / "invalid"
    shutil.copytree(SCENARIOS / "sample_conflict", scenario)
    plans = json.loads((scenario / "flight_plans.json").read_text())
    for plan in plans:
        plan["route"] = ["A", "Z"]  # Z is not a node of the graph
    (scenario / "flight_plans.json").write_text(json.dumps(plans))
    flow = run(scenario, tmp_path / "out")
    assert flow.state.routes == [NO_CONFLICTS]
    report = (tmp_path / "out" / "report.md").read_text()
    assert "nothing to check" in report
    assert "Rejected plan AC1" in report


def test_plot_draws_the_whole_design(tmp_path):
    """`crewai flow plot`: six crews, both routers, every branch and the retry loop."""
    structure = build_flow_structure(ATCFlow())
    assert set(structure["router_methods"]) == {"route_on_conflicts", "route_on_validation"}
    routes = {
        (e["source"], e["router_event"], e["target"])
        for e in structure["edges"]
        if e["is_router_event"]
    }
    assert routes == {
        ("route_on_conflicts", CONFLICTS, "tactical_resolution"),
        ("route_on_conflicts", NO_CONFLICTS, "reporting"),
        ("route_on_validation", ALL_APPROVED, "reporting"),
        ("route_on_validation", RETRY, "tactical_resolution"),  # the loop
        ("route_on_validation", FLAGGED, "reporting"),
    }
    crews = {"data_management", "airspace_constraints", "surveillance"}
    crews |= {"tactical_resolution", "safety_validation", "reporting"}
    assert crews <= set(structure["nodes"])
    html = main.plot(tmp_path, show=False)
    assert {p.name for p in tmp_path.iterdir()} >= {html.name, "crewai_flow_script.js"}


def test_tool_returns_json():
    out = ConflictDetectionTool().run(scenario_dir=str(SCENARIOS / "sample_conflict"))
    assert len(json.loads(out)["conflicts"]) == 1


def test_04_is_all_a_retry_needs(tmp_path, monkeypatch):
    """Each rejected decision carries the conflict with its context, the rejected manoeuvre,
    the remaining conflicts and the supervisor's feedback."""
    monkeypatch.setattr(main, "review_manoeuvres", supervisor({"AC1-AC2@112.5"}, 1, []))
    # 04 of the first attempt is overwritten by the retry, so stop after the first validation.
    monkeypatch.setattr(main, "MAX_RETRIES", 0)
    run("sample_conflict", tmp_path)
    validation = read_output(tmp_path / "04_safety_validation.json", SafetyValidationOutput)
    (decision,) = validation.decisions
    assert decision.decision == "rejected" and decision.reason
    assert decision.conflict.movable_aircraft == ["AC1", "AC2"]
    assert decision.conflict.aircraft_conflict is not None
    assert decision.manoeuvre.conflict_id == decision.conflict_id
    assert validation.rejected_conflicts == [decision.conflict]


def test_02_has_the_analyst_classification(tmp_path):
    run("sample_conflict_2", tmp_path)
    surveillance = read_output(tmp_path / "02_surveillance.json", SurveillanceOutput)
    assert [c.conflict_id for c in surveillance.conflicts] == ["AC1-AC2@112.5", "AC1-AC2@337.5"]
    assert [(c.conflict_type, c.severity) for c in surveillance.conflicts] == [
        ("head_on", "critical"),  # less than 5 minutes away
        ("head_on", "high"),
    ]

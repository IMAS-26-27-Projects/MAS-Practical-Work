"""Own scenarios: expected conflicts and route of each one, without an LLM (issue #34)."""

import json
import shutil
from pathlib import Path

import pytest

from atc_flow.main import ALL_APPROVED, CONFLICTS, FLAGGED, NO_CONFLICTS, RETRY, ATCFlow
from atc_flow.models import SURVEILLANCE_FILE
from atc_flow.tools.airspace_constraints import build_airspace_constraints
from atc_flow.tools.conflict_detection import load_airspace_graph
from atc_flow.tools.data_management import prepare_scenario
from atc_flow.tools.inputs import load_weather_snapshot
from atc_flow.tools.manoeuvres import load_situation, resolution_options
from atc_flow.tools.severity import detect_with_context

SCENARIOS = Path(__file__).resolve().parents[1] / "data" / "scenarios"

# scenario: ({pair: time of the conflict in s}, route)
EXPECTED = {
    "no_conflict_real_weather": ({}, [NO_CONFLICTS]),
    "head_on_level_change": ({"AC1-AC2": 446}, [CONFLICTS, ALL_APPROVED]),
    "priority_flight": ({"AC1-AC2": 949, "AC3-AC4": 446}, [CONFLICTS, ALL_APPROVED]),
    "invalid_plans": ({}, [NO_CONFLICTS]),
    "retry_then_flag": ({"AC1-AC2": 1075}, [CONFLICTS, RETRY, RETRY, FLAGGED]),
}


def run(scenario: Path, output_dir: Path) -> ATCFlow:
    flow = ATCFlow()
    flow.kickoff(inputs={"scenario_dir": str(scenario), "output_dir": str(output_dir)})
    return flow


def moved(flow: ATCFlow) -> dict[str, float | None]:
    return {m.aircraft_id: m.new_cruise_altitude_ft for m in flow.state.tactical.manoeuvres}


@pytest.mark.parametrize("name", EXPECTED)
def test_detector_finds_the_expected_conflicts(name):
    """With the zones of the scenario, also those of its weather, which the flow must read too."""
    scenario = SCENARIOS / name
    data, constraints = prepare_scenario(scenario), build_airspace_constraints(scenario)
    graph = load_airspace_graph(scenario / "airspace.graphml")
    found = {}
    for conflict in detect_with_context(data, constraints, graph).conflicts:
        pair, _, time_s = conflict.conflict_id.rpartition("@")
        found[pair] = pytest.approx(float(time_s), abs=1)
    assert found == EXPECTED[name][0]


@pytest.mark.parametrize("name", EXPECTED)
def test_flow_takes_the_expected_route(name, tmp_path):
    flow = run(SCENARIOS / name, tmp_path)
    assert flow.state.routes == EXPECTED[name][1]
    assert (tmp_path / "report.md").exists()


@pytest.mark.parametrize("name", EXPECTED)
def test_scenario_has_a_readme_and_complete_real_weather(name):
    scenario = SCENARIOS / name
    assert "**Expected result**" in (scenario / "README.md").read_text(encoding="utf-8")
    assert load_weather_snapshot(scenario) is not None
    assert build_airspace_constraints(scenario).coverage_gaps == []


def test_head_on_descends_because_the_level_above_is_taken(tmp_path):
    assert moved(run(SCENARIOS / "head_on_level_change", tmp_path)) == {"AC1": 28000}


def test_only_the_flights_without_priority_are_moved(tmp_path):
    flow = run(SCENARIOS / "priority_flight", tmp_path)
    assert moved(flow) == {"AC2": 32000, "AC4": 38000}
    assert [c.movable_aircraft for c in flow.state.surveillance.conflicts] == [["AC4"], ["AC2"]]


def test_without_their_status_the_priority_flights_would_be_moved(tmp_path):
    """So the scenario really depends on the status."""
    scenario = Path(shutil.copytree(SCENARIOS / "priority_flight", tmp_path / "no_status"))
    aircraft = json.loads((scenario / "aircraft.json").read_text(encoding="utf-8"))
    for item in aircraft:
        item.pop("status", None)
    (scenario / "aircraft.json").write_text(json.dumps(aircraft), encoding="utf-8")
    assert set(moved(run(scenario, tmp_path / "out"))) == {"AC1", "AC3"}


def test_invalid_plans_are_rejected_and_reported(tmp_path):
    flow = run(SCENARIOS / "invalid_plans", tmp_path)
    assert flow.state.surveillance.checked_aircraft == ["AC1", "AC2"]
    errors = {p.aircraft_id: p.errors for p in flow.state.data.rejected_plans}
    assert errors == {
        "AC3": [
            "unknown route node: WP9",
            "missing graph edge: WP1 -> WP9",
            "missing graph edge: WP9 -> LEPA",
        ],
        "AC4": ["missing graph edge: LEBL -> LEIB"],
        "AC99": ["unknown aircraft_id: AC99"],
    }
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert all(f"Rejected plan {aircraft}" in report for aircraft in errors)


def test_retry_then_flag_has_no_solution(tmp_path):
    flow = run(SCENARIOS / "retry_then_flag", tmp_path)
    (decision,) = flow.state.validation.decisions
    assert flow.state.flagged_conflicts == [decision.conflict_id]
    first = decision.earlier_attempts[0]
    assert "AC1-AC3@" in first.reason  # the first manoeuvre creates a new conflict
    assert len(decision.earlier_attempts) == 2
    (conflict,) = resolution_options(load_situation(tmp_path / SURVEILLANCE_FILE)).conflicts
    assert conflict.options
    assert not any(option.conflict_free for option in conflict.options)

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
    "head_on_level_change": ({"AC1-AC2": 447}, [CONFLICTS, ALL_APPROVED]),
    "priority_flight": ({"AC1-AC2": 934, "AC3-AC4": 445}, [CONFLICTS, ALL_APPROVED]),
    "invalid_plans": ({}, [NO_CONFLICTS]),
    "retry_then_flag": ({"AC1-AC2": 1091}, [CONFLICTS, RETRY, RETRY, FLAGGED]),
    "storm_reroute": ({"AC1-WX1": 137}, [CONFLICTS, ALL_APPROVED]),
    "restricted_zone_active_window": ({"AC1-MIL1": 652}, [CONFLICTS, ALL_APPROVED]),
    "airport_closure_delay": ({"AC1-APT-LEPA": 894}, [CONFLICTS, ALL_APPROVED]),
}


def run(scenario: Path, output_dir: Path) -> ATCFlow:
    flow = ATCFlow()
    flow.kickoff(inputs={"scenario_dir": str(scenario), "output_dir": str(output_dir)})
    return flow


def moved(flow: ATCFlow) -> dict[str, float | None]:
    return {m.aircraft_id: m.new_cruise_altitude_ft for m in flow.state.tactical.manoeuvres}


def detect(scenario: Path) -> dict[str, float]:
    """Time of each conflict, with the zones of the scenario, also those of its weather."""
    data, constraints = prepare_scenario(scenario), build_airspace_constraints(scenario)
    graph = load_airspace_graph(scenario / "airspace.graphml")
    found = {}
    for conflict in detect_with_context(data, constraints, graph).conflicts:
        pair, _, time_s = conflict.conflict_id.rpartition("@")
        found[pair] = float(time_s)
    return found


@pytest.mark.parametrize("name", EXPECTED)
def test_detector_finds_the_expected_conflicts(name):
    assert detect(SCENARIOS / name) == pytest.approx(EXPECTED[name][0], abs=1)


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


def test_storm_is_avoided_with_a_new_route(tmp_path):
    flow = run(SCENARIOS / "storm_reroute", tmp_path)
    (zone,) = flow.state.constraints.zones
    assert (zone.type, zone.source) == ("storm", "weather")
    (manoeuvre,) = flow.state.tactical.manoeuvres
    assert (manoeuvre.aircraft_id, manoeuvre.type) == ("AC1", "reroute")
    assert manoeuvre.new_route == ["LEGE", "WP7", "WP8", "LEVC"]


def test_military_zone_counts_only_inside_its_window(tmp_path):
    flow = run(SCENARIOS / "restricted_zone_active_window", tmp_path / "out")
    (manoeuvre,) = flow.state.tactical.manoeuvres
    assert (manoeuvre.aircraft_id, manoeuvre.type) == ("AC1", "speed_change")
    assert manoeuvre.new_speed_kt < 480

    # The same zone, always active: now the other two aircraft are in conflict too.
    scenario = SCENARIOS / "restricted_zone_active_window"
    scenario = Path(shutil.copytree(scenario, tmp_path / "always_active"))
    zones = json.loads((scenario / "restricted_zones.json").read_text(encoding="utf-8"))
    zones[0]["time_windows"] = [{"start_s": 0, "end_s": 7200}]
    (scenario / "restricted_zones.json").write_text(json.dumps(zones), encoding="utf-8")
    assert set(detect(scenario)) == {"AC1-MIL1", "AC2-MIL1", "AC3-MIL1"}


def test_closed_airport_means_a_delay_on_the_ground(tmp_path):
    flow = run(SCENARIOS / "airport_closure_delay", tmp_path)
    (manoeuvre,) = flow.state.tactical.manoeuvres
    assert (manoeuvre.aircraft_id, manoeuvre.type) == ("AC1", "delay_or_hold")
    assert (manoeuvre.delay_s, manoeuvre.hold_node) == (420, None)

"""Tests for wind-corrected ETAs in the detector (issue #39)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from atc_flow.models import AirspaceConstraintsOutput, LatLon, WindSample, write_output
from atc_flow.tools import conflict_detection
from atc_flow.tools.airspace_constraints import build_airspace_constraints
from atc_flow.tools.conflict_detection import (
    Aircraft,
    FlightPlan,
    _nearest_wind,
    build_trajectory,
    detect_conflicts,
    detect_conflicts_in_scenario,
    load_airspace_graph,
    project,
)
from atc_flow.tools.data_management import prepare_scenario
from atc_flow.tools.severity import detect_with_context

SCENARIOS_DIR = Path(__file__).resolve().parents[1] / "data" / "scenarios"
SAMPLE_CONFLICT = SCENARIOS_DIR / "sample_conflict"
WIND_CONFLICT = SCENARIOS_DIR / "wind_conflict"


def _wind(direction_deg: float, speed_kt: float, fl: int = 300, time_s: float = 0.0) -> WindSample:
    return WindSample(
        position=LatLon(latitude=41.0, longitude=2.25),
        time_s=time_s,
        flight_level=fl,
        direction_deg=direction_deg,
        speed_kt=speed_kt,
    )


def test_no_wind_preserves_exact_existing_etAs() -> None:
    graph = load_airspace_graph(SAMPLE_CONFLICT / "airspace.graphml")
    ac = Aircraft(id="AC1", speed_kt=480)
    plan = FlightPlan(
        aircraft_id="AC1", route=["A", "B"], departure_time_s=0.0, cruise_altitude_ft=30000
    )

    no_wind = build_trajectory(plan, ac, graph)
    empty_wind = build_trajectory(plan, ac, graph, wind=[])
    assert no_wind == empty_wind
    # 30 NM at 480 kt = 225.0 s
    assert no_wind[-1].time_s == pytest.approx(225.0)


def test_pure_headwind_and_tailwind_etAs() -> None:
    """sample_conflict edge A->B is due East (30 NM); B->A is due West (30 NM)."""
    graph = load_airspace_graph(SAMPLE_CONFLICT / "airspace.graphml")
    ac = Aircraft(id="AC1", speed_kt=450)
    eastbound = FlightPlan(
        aircraft_id="AC1", route=["A", "B"], departure_time_s=0.0, cruise_altitude_ft=30000
    )
    westbound = FlightPlan(
        aircraft_id="AC1", route=["B", "A"], departure_time_s=0.0, cruise_altitude_ft=30000
    )

    # Wind FROM East (090 deg) at 50 kt -> pure headwind for eastbound (GS=400 kt),
    # pure tailwind for westbound (GS=500 kt).
    east_wind = [_wind(direction_deg=90.0, speed_kt=50.0)]
    traj_headwind = build_trajectory(eastbound, ac, graph, wind=east_wind)
    traj_tailwind = build_trajectory(westbound, ac, graph, wind=east_wind)

    assert traj_headwind[-1].time_s == pytest.approx(30.0 / 400.0 * 3600.0)  # 270.0 s
    assert traj_tailwind[-1].time_s == pytest.approx(30.0 / 500.0 * 3600.0)  # 216.0 s

    # Pure crosswind (FROM North, 000 deg) leaves eastbound ETA unchanged (GS=450 kt -> 240.0 s).
    north_wind = [_wind(direction_deg=0.0, speed_kt=50.0)]
    traj_crosswind = build_trajectory(eastbound, ac, graph, wind=north_wind)
    assert traj_crosswind[-1].time_s == pytest.approx(30.0 / 450.0 * 3600.0)  # 240.0 s


def test_wind_selects_nearest_flight_level() -> None:
    graph = load_airspace_graph(SAMPLE_CONFLICT / "airspace.graphml")
    ac = Aircraft(id="AC1", speed_kt=450)
    plan = FlightPlan(
        aircraft_id="AC1", route=["A", "B"], departure_time_s=0.0, cruise_altitude_ft=30000
    )
    wind = [
        _wind(direction_deg=90.0, speed_kt=50.0, fl=301),  # nearest to FL300 -> GS=400 kt
        _wind(direction_deg=270.0, speed_kt=100.0, fl=387),
    ]
    traj = build_trajectory(plan, ac, graph, wind=wind)
    assert traj[-1].time_s == pytest.approx(270.0)


def test_wind_is_chosen_by_level_then_hour_then_distance() -> None:
    """The filters choose the same sample as the full comparison, also when there are ties."""
    graph = load_airspace_graph(WIND_CONFLICT / "airspace.graphml")
    wind = build_airspace_constraints(WIND_CONFLICT).wind
    assert len({w.flight_level for w in wind}) > 1
    assert len({w.time_s for w in wind}) > 1
    for altitude_ft in (24000, 30000, 34400, 41000):
        for time_s in (0, 1799, 1800, 1801, 9000):
            for midpoint in ((0.0, 0.0), (12.5, -7.0), (-300.0, 40.0)):

                def key(sample, level=altitude_ft / 100, time_s=time_s, midpoint=midpoint):
                    place = project(graph, sample.position.latitude, sample.position.longitude)
                    return (
                        abs(sample.flight_level - level),
                        abs(sample.time_s - time_s),
                        math.dist(place, midpoint),
                    )

                chosen = _nearest_wind(midpoint, altitude_ft, time_s, graph, wind)
                assert key(chosen) == min(map(key, wind))


def test_only_the_wind_of_the_nearest_level_and_hour_is_projected(monkeypatch) -> None:
    """Projecting every sample made the manoeuvre search take minutes with real weather."""
    graph = load_airspace_graph(WIND_CONFLICT / "airspace.graphml")
    wind = build_airspace_constraints(WIND_CONFLICT).wind
    projected = []
    real_to_plane = conflict_detection.projection(graph)

    def counting(_graph):
        def to_plane(latitude, longitude):
            projected.append((latitude, longitude))
            return real_to_plane(latitude, longitude)

        return to_plane

    monkeypatch.setattr(conflict_detection, "projection", counting)
    _nearest_wind((0.0, 0.0), 30000, 0, graph, wind)
    points = {(w.position.latitude, w.position.longitude) for w in wind}
    assert len(projected) == len(points) < len(wind)


def test_headwind_exceeding_tas_raises_value_error() -> None:
    graph = load_airspace_graph(SAMPLE_CONFLICT / "airspace.graphml")
    ac = Aircraft(id="AC1", speed_kt=100)
    plan = FlightPlan(
        aircraft_id="AC1", route=["A", "B"], departure_time_s=0.0, cruise_altitude_ft=30000
    )
    with pytest.raises(ValueError, match="Headwind"):
        build_trajectory(plan, ac, graph, wind=[_wind(direction_deg=90.0, speed_kt=100.0)])


def test_wind_conflict_scenario_creates_conflict_only_with_wind(tmp_path: Path) -> None:
    """In wind_conflict: 0 conflicts without wind, 1 crossing conflict at t=540 s with wind."""
    # Without wind (01b omitted): safe crossing (> 5 NM separation).
    no_wind_result = detect_conflicts_in_scenario(WIND_CONFLICT)
    assert no_wind_result.conflicts == []
    assert no_wind_result.validation_errors == []

    # With wind from weather.json via build_airspace_constraints (01b): 50 kt East wind
    # creates a crossing conflict at X (t = 540 s, 0.0 NM).
    constraints = build_airspace_constraints(WIND_CONFLICT)
    assert constraints.zones == []  # 50 kt < 60 kt turbulence threshold
    assert constraints.wind
    assert constraints.coverage_gaps == []

    constraints_path = write_output(tmp_path / "01b_airspace_constraints.json", constraints)
    with_wind_result = detect_conflicts_in_scenario(
        WIND_CONFLICT, constraints_file=constraints_path
    )
    # Raw detector reports each segment pair meeting at X; all occur at t=540 s, 0.0 NM.
    assert with_wind_result.has_conflicts
    for conflict in with_wind_result.conflicts:
        assert (conflict.aircraft_1, conflict.aircraft_2) == ("AC1", "AC2")
        assert conflict.time_s == pytest.approx(540.0, abs=0.5)
        assert conflict.horizontal_distance_nm == pytest.approx(0.0, abs=0.1)

    # Also verify detect_with_context propagates 01b wind cleanly.
    data = prepare_scenario(WIND_CONFLICT)
    graph = load_airspace_graph(WIND_CONFLICT / "airspace.graphml")
    surveillance = detect_with_context(data, constraints, graph)
    assert len(surveillance.conflicts) == 1
    assert surveillance.conflicts[0].conflict_id == "AC1-AC2@540"

    # And detect_conflicts directly with empty constraints gives 0 conflicts.
    assert detect_conflicts(data.aircraft, data.flight_plans, graph, wind=()).conflicts == []
    assert detect_with_context(data, AirspaceConstraintsOutput(), graph).conflicts == []

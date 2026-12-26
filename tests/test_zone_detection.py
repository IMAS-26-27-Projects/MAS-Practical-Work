"""Aircraft-zone conflicts of the detector (#38): one detector for every conflict (rule 2).

The test airspace lies on the equator, where 0.5 degrees of longitude are 30 NM, so at 480 kt
an aircraft needs 225 s per segment and positions are easy to check by hand.
"""

import json
from pathlib import Path

import networkx as nx
import pytest

from atc_flow.models import (
    AirspaceConstraintsOutput,
    CircleArea,
    ConstraintZone,
    DataManagementOutput,
    LatLon,
    NodeArea,
    PolygonArea,
    TimeWindow,
)
from atc_flow.tools.conflict_detection import (
    Aircraft,
    FlightPlan,
    detect_conflicts,
    detect_conflicts_in_scenario,
)
from atc_flow.tools.conflict_tool import ConflictDetectionTool
from atc_flow.tools.severity import classify_conflicts, detect_with_context

SCENARIOS = Path(__file__).resolve().parents[1] / "data" / "scenarios"


@pytest.fixture
def graph():
    """W - X - E from west to east, N - X - S from north to south; 30 NM per edge."""
    g = nx.DiGraph()
    nodes = {"W": (0, -0.5), "X": (0, 0), "E": (0, 0.5), "N": (0.5, 0), "S": (-0.5, 0)}
    for name, (lat, lon) in nodes.items():
        g.add_node(name, latitude=lat, longitude=lon)
    for a, b in [("W", "X"), ("X", "E"), ("N", "X"), ("X", "S")]:
        g.add_edge(a, b, distance_nm=30.0)
        g.add_edge(b, a, distance_nm=30.0)
    return g


def plan(aircraft_id, route, departure_s=0, altitude_ft=30000):
    return FlightPlan(
        aircraft_id=aircraft_id,
        route=route,
        departure_time_s=departure_s,
        cruise_altitude_ft=altitude_ft,
    )


AIRCRAFT = [Aircraft(id=f"AC{i}", speed_kt=480) for i in range(1, 4)]


def area(zone_id="WX1", geometry=None, fl=(280, 320), windows=((0, 2000),), **extra):
    defaults = {"type": "storm", "source": "weather", "lower_fl": fl[0], "upper_fl": fl[1]}
    return ConstraintZone(
        zone_id=zone_id,
        geometry=geometry or CircleArea(center=LatLon(latitude=0, longitude=0), radius_nm=5),
        time_windows=[TimeWindow(start_s=a, end_s=b) for a, b in windows],
        **(defaults | extra),
    )


def airport(node, type_="closure", movements="both", windows=((0, 2000),), **extra):
    return ConstraintZone(
        zone_id=f"APT-{node}",
        type=type_,
        source="airport",
        geometry=NodeArea(node_id=node),
        affected_movements=movements,
        time_windows=[TimeWindow(start_s=a, end_s=b) for a, b in windows],
        **extra,
    )


def zone_conflicts(graph, plans, zones):
    return detect_conflicts(AIRCRAFT, plans, graph, zones=zones).zone_conflicts


# --------------------------------------------------------------------------- areas


def test_segment_crossing_a_circle(graph):
    """Inside from 25 NM to 35 NM along W-X-E: one stay across two segments."""
    (c,) = zone_conflicts(graph, [plan("AC1", ["W", "X", "E"])], [area()])
    assert (c.aircraft_id, c.zone_id, c.segment) == ("AC1", "WX1", ["W", "X"])
    assert c.entry_time_s == pytest.approx(187.5)
    assert c.exit_time_s == pytest.approx(262.5)


def test_segment_crossing_a_polygon(graph):
    """Square of 0.1 degrees (6 NM) around X: inside from 27 NM to 33 NM."""
    square = PolygonArea(
        points=[
            LatLon(latitude=-0.05, longitude=-0.05),
            LatLon(latitude=-0.05, longitude=0.05),
            LatLon(latitude=0.05, longitude=0.05),
            LatLon(latitude=0.05, longitude=-0.05),
        ]
    )
    (c,) = zone_conflicts(graph, [plan("AC1", ["W", "X", "E"])], [area(geometry=square)])
    assert c.entry_time_s == pytest.approx(202.5)
    assert c.exit_time_s == pytest.approx(247.5)


def test_concave_polygon_gives_two_stays(graph):
    """A U shape open to the north (9 NM wide, gap of 6 NM): in, out through the gap, in again."""
    u_shape = PolygonArea(
        points=[
            LatLon(latitude=-0.05, longitude=-0.15),
            LatLon(latitude=-0.05, longitude=0.15),
            LatLon(latitude=0.05, longitude=0.15),
            LatLon(latitude=0.05, longitude=0.05),
            LatLon(latitude=-0.02, longitude=0.05),
            LatLon(latitude=-0.02, longitude=-0.05),
            LatLon(latitude=0.05, longitude=-0.05),
            LatLon(latitude=0.05, longitude=-0.15),
        ]
    )
    first, second = zone_conflicts(graph, [plan("AC1", ["W", "X", "E"])], [area(geometry=u_shape)])
    assert (first.entry_time_s, first.exit_time_s) == pytest.approx((157.5, 202.5))
    assert (second.entry_time_s, second.exit_time_s) == pytest.approx((247.5, 292.5))


def test_inside_the_area_but_outside_the_level_band(graph):
    assert zone_conflicts(graph, [plan("AC1", ["W", "X", "E"])], [area(fl=(320, 340))]) == []


def test_band_limits_are_inside(graph):
    assert zone_conflicts(graph, [plan("AC1", ["W", "X", "E"])], [area(fl=(300, 340))])


def test_outside_the_active_window(graph):
    assert zone_conflicts(graph, [plan("AC1", ["W", "X", "E"])], [area(windows=((0, 100),))]) == []


def test_window_starting_inside_the_stay(graph):
    (c,) = zone_conflicts(graph, [plan("AC1", ["W", "X", "E"])], [area(windows=((200, 2000),))])
    assert (c.entry_time_s, c.exit_time_s) == pytest.approx((200.0, 262.5))


def test_two_windows_give_two_conflicts(graph):
    zone = area(windows=((0, 200), (250, 2000)))
    first, second = zone_conflicts(graph, [plan("AC1", ["W", "X", "E"])], [zone])
    assert (first.entry_time_s, first.exit_time_s) == pytest.approx((187.5, 200.0))
    assert (second.entry_time_s, second.exit_time_s) == pytest.approx((250.0, 262.5))


def test_touching_the_border_is_not_a_conflict(graph):
    """A circle of 5 NM whose centre is 5 NM north of the route only touches it."""
    tangent = CircleArea(center=LatLon(latitude=5 / 60, longitude=0), radius_nm=5)
    assert zone_conflicts(graph, [plan("AC1", ["W", "X", "E"])], [area(geometry=tangent)]) == []


def test_route_starting_inside_a_zone(graph):
    start = CircleArea(center=LatLon(latitude=0, longitude=-0.5), radius_nm=5)
    (c,) = zone_conflicts(graph, [plan("AC1", ["W", "X"])], [area(geometry=start)])
    assert (c.entry_time_s, c.exit_time_s) == pytest.approx((0.0, 37.5))


def test_every_aircraft_and_zone_is_checked(graph):
    plans = [plan("AC1", ["W", "X", "E"]), plan("AC2", ["N", "X", "S"], departure_s=60)]
    far = CircleArea(center=LatLon(latitude=3, longitude=3), radius_nm=5)
    found = zone_conflicts(graph, plans, [area("NEAR"), area("FAR", far)])
    assert [(c.aircraft_id, c.zone_id) for c in found] == [("AC1", "NEAR"), ("AC2", "NEAR")]


# --------------------------------------------------------------------------- airports


def test_airport_closure_at_departure(graph):
    (c,) = zone_conflicts(graph, [plan("AC1", ["W", "X"])], [airport("W")])
    assert (c.zone_id, c.entry_time_s, c.exit_time_s, c.segment) == ("APT-W", 0, 0, ["W", "X"])


def test_airport_closure_at_arrival(graph):
    (c,) = zone_conflicts(graph, [plan("AC1", ["W", "X", "E"])], [airport("E")])
    assert (c.entry_time_s, c.segment) == (pytest.approx(450.0), ["X", "E"])


def test_overflight_of_a_closed_airport_is_not_a_conflict(graph):
    assert zone_conflicts(graph, [plan("AC1", ["W", "X", "E"])], [airport("X")]) == []


def test_only_the_affected_movements_count(graph):
    plans = [plan("AC1", ["W", "X"])]
    assert zone_conflicts(graph, plans, [airport("W", movements="arrivals")]) == []
    assert zone_conflicts(graph, plans, [airport("W", movements="departures")])


def test_movement_outside_the_window_is_not_a_conflict(graph):
    plans = [plan("AC1", ["W", "X"], departure_s=600)]
    assert zone_conflicts(graph, plans, [airport("W", windows=((0, 300),))]) == []


def test_reduced_capacity_stops_the_movements_over_the_limit(graph):
    plans = [plan(f"AC{i}", ["W", "X"], departure_s=600 * (i - 1)) for i in (1, 2, 3)]
    zone = airport("W", "reduced_capacity", "departures", max_movements_per_hour=2)
    (c,) = zone_conflicts(graph, plans, [zone])
    assert (c.aircraft_id, c.entry_time_s) == ("AC3", 1200)


def test_reduced_capacity_counts_only_the_last_hour(graph):
    plans = [plan("AC1", ["W", "X"]), plan("AC2", ["W", "X"], departure_s=3600)]
    zone = airport("W", "reduced_capacity", "departures", max_movements_per_hour=1)
    assert zone_conflicts(graph, plans, [zone]) == []


# --------------------------------------------------------------------------- contract


def test_no_zones_gives_the_previous_result():
    """Without zones the detector output is exactly the notebook's, as before #38."""
    for scenario in ("sample_no_conflict", "sample_conflict", "sample_conflict_2"):
        result = detect_conflicts_in_scenario(SCENARIOS / scenario)
        assert result.zone_conflicts == []
        assert result.has_conflicts == bool(result.conflicts)


def test_zone_conflicts_alone_are_conflicts(graph):
    result = detect_conflicts(AIRCRAFT, [plan("AC1", ["W", "X", "E"])], graph, zones=[area()])
    assert result.conflicts == []
    assert result.has_conflicts


def test_invalid_plans_are_not_checked_against_zones(graph):
    plans = [plan("AC1", ["W", "Q"]), plan("GHOST", ["W", "X"])]
    result = detect_conflicts(AIRCRAFT, plans, graph, zones=[area(), airport("W")])
    assert result.zone_conflicts == []
    assert {e.aircraft_id for e in result.validation_errors} == {"AC1", "GHOST"}


def test_tool_checks_the_zones_of_a_01b_file(tmp_path):
    """sample_conflict: AC1 leaves node A (41N 2E) at FL300; a storm sits on A."""
    storm = area(geometry=CircleArea(center=LatLon(latitude=41, longitude=2), radius_nm=3))
    constraints = tmp_path / "01b_airspace_constraints.json"
    constraints.write_text(AirspaceConstraintsOutput(zones=[storm]).model_dump_json())
    tool = ConflictDetectionTool()
    scenario = str(SCENARIOS / "sample_conflict")

    with_zones = json.loads(tool.run(scenario_dir=scenario, constraints_file=str(constraints)))
    without = json.loads(tool.run(scenario_dir=scenario))

    assert {c["aircraft_id"] for c in with_zones["zone_conflicts"]} == {"AC1", "AC2"}
    assert without["zone_conflicts"] == []
    assert with_zones["conflicts"] == without["conflicts"]


def test_zone_conflicts_reach_02(graph):
    """Code adds the zone conflicts to 02 with their context; the analyst's rule types them."""
    data = DataManagementOutput(
        scenario_dir="unused",
        aircraft=[{"id": "AC1", "speed_kt": 480}],
        flight_plans=[plan("AC1", ["W", "X", "E"])],
    )
    zones = [area("WX1"), airport("E"), area("NEXT", fl=(320, 340))]
    found = detect_with_context(data, AirspaceConstraintsOutput(zones=zones), graph)
    by_id = {c.conflict_id: c for c in found.conflicts}
    assert set(by_id) == {"AC1-WX1@187.5", "AC1-APT-E@450"}
    assert by_id["AC1-WX1@187.5"].movable_aircraft == ["AC1"]
    assert "NEXT" in by_id["AC1-WX1@187.5"].nearby_zones
    assert "WX1" not in by_id["AC1-WX1@187.5"].nearby_zones
    labels = classify_conflicts(found, graph, zones).classifications
    assert {c.conflict_id: c.conflict_type for c in labels} == {
        "AC1-WX1@187.5": "aircraft_zone",
        "AC1-APT-E@450": "airport",
    }

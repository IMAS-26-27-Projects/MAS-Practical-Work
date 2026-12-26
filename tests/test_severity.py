"""SeverityTool: type, severity, order and context of the conflicts (issue #40)."""

import json
import random
from pathlib import Path

import networkx as nx
import pytest

from atc_flow.main import ATCFlow
from atc_flow.models import (
    AircraftPriority,
    AirspaceConstraintsOutput,
    CircleArea,
    ClassifiedConflict,
    ConstraintZone,
    DataManagementOutput,
    LatLon,
    Manoeuvre,
    NodeArea,
    PolygonArea,
    SurveillanceOutput,
    TacticalOutput,
    TimeWindow,
    ZoneConflict,
    write_output,
)
from atc_flow.tools.conflict_detection import (
    Aircraft,
    Conflict,
    FlightPlan,
    _separation_at,
    build_trajectory,
)
from atc_flow.tools.severity import SeverityTool, classify_conflicts, detect_with_context
from atc_flow.tools.zones import nearby_zones, zone_distance_nm

SCENARIOS = Path(__file__).resolve().parents[1] / "data" / "scenarios"


@pytest.fixture
def graph() -> nx.DiGraph:
    """Star of 30 NM legs on the equator (1 degree = 60 NM): W-X-E, N-X-S and SSW-X-NNE."""
    g = nx.DiGraph()
    nodes = {"X": (0, 0), "W": (0, -0.5), "E": (0, 0.5), "N": (0.5, 0), "S": (-0.5, 0)}
    nodes |= {"NNE": (0.5, 0.3), "SSW": (-0.5, -0.3)}  # keep the mean at X
    for node, (lat, lon) in nodes.items():
        g.add_node(node, latitude=float(lat), longitude=float(lon))
    for node in nodes:
        if node != "X":
            g.add_edge(node, "X", distance_nm=30.0)
            g.add_edge("X", node, distance_nm=30.0)
    return g


def pair(seg1, seg2, time_s=1000.0, lateral=0.0, vertical=0.0, names=("AC1", "AC2"), priorities=()):
    return ClassifiedConflict.from_detection(
        Conflict(
            aircraft_1=names[0],
            aircraft_2=names[1],
            time_s=time_s,
            horizontal_distance_nm=lateral,
            vertical_distance_ft=vertical,
            segment_1=list(seg1),
            segment_2=list(seg2),
        ),
        priorities,
    )


def in_zone(zone_id, entry_time_s=1000.0):
    return ClassifiedConflict.from_detection(
        ZoneConflict(
            aircraft_id="AC1",
            zone_id=zone_id,
            entry_time_s=entry_time_s,
            exit_time_s=entry_time_s + 60,
            segment=["W", "X"],
        )
    )


def zone(zone_id="WX1", geometry=None, fl=(280, 320), window=(0, 2000), **extra):
    defaults = {"type": "storm", "source": "weather", "lower_fl": fl[0], "upper_fl": fl[1]}
    return ConstraintZone(
        zone_id=zone_id,
        geometry=geometry or CircleArea(center=LatLon(latitude=0, longitude=0), radius_nm=5),
        time_windows=[TimeWindow(start_s=window[0], end_s=window[1])],
        **(defaults | extra),
    )


def airport(zone_id="APT-X", node="X", **extra):
    return ConstraintZone(
        zone_id=zone_id,
        type="closure",
        source="airport",
        geometry=NodeArea(node_id=node),
        affected_movements="both",
        time_windows=[TimeWindow(start_s=0, end_s=2000)],
        **extra,
    )


def classify(graph, *conflicts, zones=()):
    out = SurveillanceOutput(
        conflicts=list(conflicts), lateral_threshold_nm=5.0, vertical_threshold_ft=1000.0
    )
    return classify_conflicts(out, graph, zones).classifications


# --------------------------------------------------------------------------- type


@pytest.mark.parametrize(
    ("segment_1", "segment_2", "expected"),
    [
        (("W", "X"), ("E", "X"), "head_on"),
        (("W", "X"), ("X", "W"), "head_on"),
        (("W", "X"), ("N", "X"), "crossing"),
        (("W", "X"), ("W", "X"), "same_direction"),
        (("W", "X"), ("X", "E"), "same_direction"),  # one follows the other
        (("S", "X"), ("X", "NNE"), "same_direction"),  # 31 degrees apart
    ],
)
def test_type_of_two_aircraft(graph, segment_1, segment_2, expected):
    (label,) = classify(graph, pair(segment_1, segment_2))
    assert label.conflict_type == expected


def test_type_and_severity_of_a_zone(graph):
    labels = classify(
        graph,
        in_zone("WX1"),
        in_zone("APT-X"),
        zones=[zone("WX1", severity="low"), airport(severity="high")],
    )
    assert [(c.conflict_type, c.severity) for c in labels] == [
        ("airport", "high"),
        ("aircraft_zone", "low"),
    ]


def test_unknown_zone_is_an_error(graph):
    with pytest.raises(ValueError, match="not in 01b"):
        classify(graph, in_zone("R99"))


# --------------------------------------------------------------------------- severity


@pytest.mark.parametrize(
    ("lateral", "vertical", "expected"),
    [
        (0.0, 0.0, "high"),
        (3.0, 0.0, "medium"),
        (0.0, 500.0, "medium"),
        (4.5, 0.0, "low"),
        (0.0, 1000.0, "low"),  # the better of the two separations counts
    ],
)
def test_severity_from_the_separation(graph, lateral, vertical, expected):
    (label,) = classify(graph, pair("WX", "EX", lateral=lateral, vertical=vertical))
    assert label.severity == expected


def test_imminent_and_priority_raise_the_severity(graph):
    medevac = [AircraftPriority(aircraft_id="AC1", level="priority", may_be_moved=False)]

    def severity(**kwargs):
        return classify(graph, pair("WX", "EX", lateral=4.5, **kwargs))[0].severity

    assert severity() == "low"
    assert severity(time_s=300.0) == "medium"
    assert severity(time_s=300.1) == "low"
    assert severity(priorities=medevac) == "medium"
    assert severity(time_s=10.0, priorities=medevac) == "high"
    worst = pair("WX", "EX", time_s=10.0, priorities=medevac)
    assert classify(graph, worst)[0].severity == "critical"  # capped


# --------------------------------------------------------------------------- order


def test_order_and_ties(graph):
    conflicts = [
        pair("WX", "EX", names=("A", "B"), lateral=4.5, time_s=400),  # low, earliest
        pair("WX", "EX", names=("C", "D"), time_s=900),  # high, late
        pair("WX", "EX", names=("G", "H"), lateral=1, time_s=800),  # high, same time, farther
        pair("WX", "EX", names=("E", "F"), time_s=800),  # tie with I-J, decided by the id
        pair("WX", "EX", names=("I", "J"), time_s=800),
    ]
    expected = ["E-F@800", "I-J@800", "G-H@800", "C-D@900", "A-B@400"]
    assert [c.conflict_id for c in classify(graph, *conflicts)] == expected
    assert [c.conflict_id for c in classify(graph, *conflicts[::-1])] == expected


# --------------------------------------------------------------------------- context of 02


def scenario(graph, routes, priorities=(), altitude=30000):
    return DataManagementOutput(
        scenario_dir="unused",
        aircraft=[Aircraft(id=a, speed_kt=480).model_dump() for a in routes],
        flight_plans=[
            FlightPlan(
                aircraft_id=a, route=list(r), departure_time_s=0, cruise_altitude_ft=altitude
            )
            for a, r in routes.items()
        ],
        priorities=list(priorities),
    )


def test_priority_aircraft_is_never_movable(graph):
    rules = ["MEDEVAC: move the other aircraft"]
    data = scenario(
        graph,
        {"AC1": "WXE", "AC2": "EXW"},
        [
            AircraftPriority(
                aircraft_id="AC1", level="priority", may_be_moved=False, handling_rules=rules
            )
        ],
    )
    found = detect_with_context(data, AirspaceConstraintsOutput(), graph)
    assert found.has_conflicts
    for c in found.conflicts:
        assert c.movable_aircraft == ["AC2"]
        assert c.priority_aircraft == ["AC1"]
        assert c.handling_rules == {"AC1": rules}


def test_routes_that_cross_at_a_waypoint_are_one_conflict(graph):
    """The detector reports the encounter once per pair of segments, all with the same id."""
    data = scenario(graph, {"AC1": "WXE", "AC2": "NXS"})
    found = detect_with_context(data, AirspaceConstraintsOutput(), graph)
    (conflict,) = found.conflicts
    assert conflict.aircraft_conflict.segment_1 == ["W", "X"]
    (label,) = classify_conflicts(found, graph).classifications
    assert label.conflict_type == "crossing"


@pytest.fixture
def airway() -> nx.DiGraph:
    """P0 to P5 in a line of 30 NM legs (both ways), crossed at P2 by N-P2-S."""
    g = nx.DiGraph()
    for i in range(6):
        g.add_node(f"P{i}", latitude=0.0, longitude=i * 0.5)
    g.add_node("N", latitude=0.5, longitude=1.0)
    g.add_node("S", latitude=-0.5, longitude=1.0)
    for a, b in [*((f"P{i}", f"P{i + 1}") for i in range(5)), ("N", "P2"), ("P2", "S")]:
        g.add_edge(a, b, distance_nm=30.0)
        g.add_edge(b, a, distance_nm=30.0)
    return g


LINE = [f"P{i}" for i in range(6)]


def encounters(graph, *flights, zones=()):
    """Flights are (route, departure_s, speed_kt); returns the conflicts of 02."""
    data = DataManagementOutput(
        scenario_dir="unused",
        aircraft=[{"id": f"AC{i}", "speed_kt": f[2]} for i, f in enumerate(flights, 1)],
        flight_plans=[
            FlightPlan(
                aircraft_id=f"AC{i}", route=f[0], departure_time_s=f[1], cruise_altitude_ft=30000
            )
            for i, f in enumerate(flights, 1)
        ],
    )
    return detect_with_context(data, AirspaceConstraintsOutput(zones=list(zones)), graph).conflicts


def test_following_along_several_segments_is_one_conflict(airway):
    # FL320-340: near the aircraft at FL300 but not entered, so it is not a zone conflict (#38).
    end = zone(
        "END", CircleArea(center=LatLon(latitude=0, longitude=2.5), radius_nm=1), fl=(320, 340)
    )
    (c,) = encounters(airway, (LINE, 0, 480), (LINE, 30, 480), zones=[end])
    assert c.time_to_conflict_s == 30
    assert c.aircraft_conflict.horizontal_distance_nm == pytest.approx(4.0)
    assert c.nearby_zones == ["END"]  # near the last segments, not the first ones


def test_crossing_close_to_a_waypoint_is_one_conflict(airway):
    (c,) = encounters(airway, (LINE, 0, 480), (["N", "P2", "S"], 245, 480))
    assert c.conflict_id == "AC1-AC2@460"  # closest approach, a real detector result
    assert c.aircraft_conflict.horizontal_distance_nm == pytest.approx(1.886)
    assert c.time_to_conflict_s == 450  # first detection


def test_faster_aircraft_catching_up_is_one_conflict(airway):
    (c,) = encounters(airway, (LINE, 0, 420), (LINE, 60, 480))
    assert c.aircraft_conflict.horizontal_distance_nm == pytest.approx(0.0)
    assert c.time_to_conflict_s < c.aircraft_conflict.time_s


def test_meeting_twice_is_two_conflicts(airway):
    """Separation is recovered in between, so each encounter needs its own solution."""
    first, second = encounters(airway, (["P0", "P1", "P0"], 0, 480), (["P1", "P0", "P1"], 0, 480))
    assert [first.time_to_conflict_s, second.time_to_conflict_s] == [112.5, 337.5]


def test_grouping_agrees_with_a_dense_sampling(airway):
    """Random flights: as many conflicts as separate intervals below the minimum."""
    rng = random.Random(40)
    nodes = list(airway)
    seen = set()
    for _ in range(150):
        flights, trajectories = [], []
        for name in ("AC1", "AC2"):
            route = [rng.choice(nodes)]
            while len(route) < 5:
                route.append(rng.choice(list(airway[route[-1]])))
            departure, speed = rng.randrange(0, 300, 10), rng.choice([420, 450, 480])
            flights.append((route, departure, speed))
            plan = FlightPlan(
                aircraft_id=name, route=route, departure_time_s=departure, cruise_altitude_ft=30000
            )
            trajectories.append(build_trajectory(plan, Aircraft(id=name, speed_kt=speed), airway))
        start = max(t[0].time_s for t in trajectories)
        end = min(t[-1].time_s for t in trajectories)
        intervals, below, marginal = 0, False, False
        for step in range(int((end - start) * 4) + 1):
            distance, _ = _separation_at(*trajectories, start + step / 4)
            marginal |= abs(distance - 5.0) < 1e-6
            intervals += distance <= 5.0 and not below
            below = distance <= 5.0
        if marginal:
            continue
        found = encounters(airway, *flights)
        assert len(found) == intervals, flights
        assert len({c.conflict_id for c in found}) == len(found)
        seen.add(intervals)
    assert {0, 1, 2} <= seen


def test_nearby_zones_reach_02(graph):
    data = scenario(graph, {"AC1": "WXE", "AC2": "NXS"})
    far = CircleArea(center=LatLon(latitude=3, longitude=3), radius_nm=5)
    # NEAR is above the aircraft (FL300): near, but not entered, so not a zone conflict (#38).
    constraints = AirspaceConstraintsOutput(zones=[zone("NEAR", fl=(320, 340)), zone("FAR", far)])
    found = detect_with_context(data, constraints, graph)
    assert [c.nearby_zones for c in found.conflicts] == [["NEAR"]]


@pytest.mark.parametrize(
    ("candidate", "near"),
    [
        (zone(), True),
        (zone(window=(2800, 3500)), True),  # starts exactly 30 min after the conflict
        (zone(window=(2801, 3500)), False),
        (zone(fl=(340, 400)), True),  # reachable with a 4000 ft climb
        (zone(fl=(350, 400)), False),
        (zone(fl=(0, 250)), False),
        (airport(), True),  # no level band
        (airport(node="S"), False),  # 30 NM away
    ],
)
def test_nearby_zone_rule(graph, candidate, near):
    ids = nearby_zones([candidate], [["W", "X"], ["E", "X"]], 1000.0, [30000.0], graph)
    assert ids == ([candidate.zone_id] if near else [])


def test_zone_that_ended_long_before_is_not_near(graph):
    for time_s, near in ((1900.0, ["WX1"]), (1901.0, [])):  # 30 min after the end at 100 s
        ended = zone(window=(0, 100))
        assert nearby_zones([ended], [["W", "X"]], time_s, [30000.0], graph) == near


def test_holding_aircraft_has_no_course(graph):
    (label,) = classify(graph, pair(("X", "X"), ("W", "X")))
    assert label.conflict_type == "crossing"


def box(lat0, lon0, lat1, lon1):
    corners = [(lat0, lon0), (lat0, lon1), (lat1, lon1), (lat1, lon0)]
    return PolygonArea(points=[LatLon(latitude=a, longitude=b) for a, b in corners])


@pytest.mark.parametrize(
    ("geometry", "expected"),
    [
        (CircleArea(center=LatLon(latitude=0.5, longitude=0), radius_nm=10), 20.0),
        (CircleArea(center=LatLon(latitude=0.1, longitude=0), radius_nm=10), 0.0),
        (box(0.25, -0.1, 0.5, 0.1), 15.0),
        (box(-0.1, -0.1, 0.1, 0.1), 0.0),  # crossed, both ends outside
        (box(-1, -1, 1, 1), 0.0),  # the whole segment is inside
    ],
)
def test_distance_to_a_zone(graph, geometry, expected):
    segment = ((-30.0, 0.0), (30.0, 0.0))
    assert zone_distance_nm(zone(geometry=geometry), segment, graph) == pytest.approx(expected)


# --------------------------------------------------------------------------- the tool


def test_tool_matches_the_flow_and_judges_the_manoeuvres(tmp_path):
    flow = ATCFlow()
    flow.kickoff(
        inputs={"scenario_dir": str(SCENARIOS / "sample_conflict"), "output_dir": str(tmp_path)}
    )
    before = SurveillanceOutput.model_validate_json(SeverityTool().run(output_dir=str(tmp_path)))
    assert before == flow.state.surveillance
    after = SeverityTool().run(output_dir=str(tmp_path), after_manoeuvres=True)
    assert json.loads(after)["conflicts"] == []  # AC2 climbs to FL320

    plan = flow.state.data.flight_plans[1].model_copy(update={"cruise_altitude_ft": 31000})
    weak = Manoeuvre(
        conflict_id="AC1-AC2@112.5",
        aircraft_id="AC2",
        type="level_change",
        new_cruise_altitude_ft=31000,
        modified_flight_plan=plan,
        rationale="Only 1000 ft: exactly at the minimum, still a conflict for the detector",
    )
    write_output(
        tmp_path / "03_tactical_resolution.json", TacticalOutput(iteration=0, manoeuvres=[weak])
    )
    after = json.loads(SeverityTool().run(output_dir=str(tmp_path), after_manoeuvres=True))
    assert [c["severity"] for c in after["conflicts"]] == ["medium"]  # low, but imminent

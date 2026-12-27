"""ManoeuvreSimulatorTool and ResolutionOptionsTool (issue #41)."""

import importlib.util
import json
import math
import random
from pathlib import Path

import networkx as nx
import pytest

from atc_flow.main import ATCFlow
from atc_flow.models import (
    AIRSPACE_CONSTRAINTS_FILE,
    DATA_MANAGEMENT_FILE,
    MAX_DELAY_S,
    MAX_LEVEL_CHANGE_FT,
    SAFETY_VALIDATION_FILE,
    SURVEILLANCE_FILE,
    TACTICAL_RESOLUTION_FILE,
    AircraftPriority,
    AirspaceConstraintsOutput,
    CircleArea,
    ConstraintZone,
    DataManagementOutput,
    LatLon,
    Manoeuvre,
    ManoeuvreChange,
    ManoeuvreChoice,
    NodeArea,
    RejectedAttempt,
    ResolutionOptions,
    SafetyValidationOutput,
    SimulationResult,
    SupervisorReview,
    TacticalOutput,
    TimeWindow,
    ValidationDecision,
    write_output,
)
from atc_flow.tools import zones as zones_module
from atc_flow.tools.conflict_detection import (
    Aircraft,
    FlightPlan,
    build_trajectory,
    detect_conflicts,
    position_at,
    validate_plan,
)
from atc_flow.tools.manoeuvres import (
    MAX_REROUTES,
    OPTIONS_PER_TYPE,
    ManoeuvreError,
    ManoeuvreSimulatorTool,
    ResolutionOptionsTool,
    Situation,
    apply_manoeuvre,
    candidate_changes,
    load_situation,
    resolution_options,
    simulate,
)
from atc_flow.tools.severity import SeverityTool, classify_conflicts, detect_with_context

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "data" / "scenarios"


@pytest.fixture(scope="module")
def graph() -> nx.DiGraph:
    """30 NM legs near the equator (1 degree = 60 NM), both ways::

          N1  N2
          |   |
    W --- A - B --- E      W-C-D-E is the detour, 2 x 45 + 30 NM.
          |   |
          S1  S2
    """
    g = nx.DiGraph()
    nodes = {"W": (0, 0), "A": (0, 0.5), "B": (0, 1), "E": (0, 1.5)}
    nodes |= {"N1": (0.5, 0.5), "S1": (-0.5, 0.5), "N2": (0.5, 1), "S2": (-0.5, 1)}
    nodes |= {"C": (-0.75, 0.25), "D": (-0.75, 1.25)}
    for node, (lat, lon) in nodes.items():
        g.add_node(node, latitude=float(lat), longitude=float(lon))
    legs = [("W", "A", 30), ("A", "B", 30), ("B", "E", 30), ("W", "C", 45), ("C", "D", 60)]
    legs += [("D", "E", 45), ("N1", "A", 30), ("A", "S1", 30), ("N2", "B", 30), ("B", "S2", 30)]
    for a, b, distance in legs:
        g.add_edge(a, b, distance_nm=float(distance))
        g.add_edge(b, a, distance_nm=float(distance))
    return g


def flight(aircraft_id, route, departure_s=0, level=300, **extra) -> FlightPlan:
    return FlightPlan(
        aircraft_id=aircraft_id,
        route=route.split("-"),
        departure_time_s=departure_s,
        cruise_altitude_ft=level * 100,
        **extra,
    )


def situation(graph, *plans, priorities=(), zones=(), approved=(), **extra) -> Situation:
    """First attempt on ``plans`` at 480 kt, with the conflicts found by the detector."""
    data = DataManagementOutput(
        scenario_dir="unused",
        aircraft=[{"id": p.aircraft_id, "speed_kt": 480} for p in plans],
        flight_plans=list(plans),
        priorities=list(priorities),
    )
    constraints = AirspaceConstraintsOutput(zones=list(zones))
    found = detect_with_context(data, constraints, graph)
    labels = classify_conflicts(found, graph, constraints.zones)
    return Situation(
        data=data,
        constraints=constraints,
        graph=graph,
        conflicts=extra.pop("conflicts", found.with_classifications(labels).conflicts),
        approved={m.aircraft_id: m for m in approved},
        **extra,
    )


def manoeuvre(change: ManoeuvreChange, conflict_id: str) -> Manoeuvre:
    fields = change.model_dump(include=set(ManoeuvreChange.model_fields))
    return Manoeuvre(**fields, conflict_id=conflict_id, rationale="test")


def storm(zone_id="WX1", **extra) -> ConstraintZone:
    """Over A at every level between FL280 and FL320."""
    defaults = {
        "type": "storm",
        "source": "weather",
        "geometry": CircleArea(center=LatLon(latitude=0, longitude=0.5), radius_nm=10),
        "lower_fl": 280,
        "upper_fl": 320,
        "time_windows": [TimeWindow(start_s=0, end_s=9000)],
    }
    return ConstraintZone(zone_id=zone_id, **(defaults | extra))


def airport(node="E", type="closure", window=(0, 1000), **extra) -> ConstraintZone:
    return ConstraintZone(
        zone_id=f"APT-{node}",
        type=type,
        source="airport",
        geometry=NodeArea(node_id=node),
        affected_movements="arrivals",
        time_windows=[TimeWindow(start_s=window[0], end_s=window[1])],
        **extra,
    )


def short(options):
    """Ids without the conflict: AC2-FL320."""
    return [o.option_id.split("/")[1] for o in options]


# --------------------------------------------------------------------------- the modified plan


def test_new_speed_changes_the_trajectory(graph):
    aircraft = Aircraft(id="AC1", speed_kt=480)
    times = [p.time_s for p in build_trajectory(flight("AC1", "W-A-B"), aircraft, graph)]
    assert times == pytest.approx([0, 225, 450])
    slower = flight("AC1", "W-A-B", cruise_speed_kt=450)
    times = [p.time_s for p in build_trajectory(slower, aircraft, graph)]
    assert times == pytest.approx([0, 240, 480])


def test_hold_stays_at_the_waypoint(graph):
    plan = flight("AC1", "W-A-B-A-S1", hold_node="A", hold_s=120)
    points = build_trajectory(plan, Aircraft(id="AC1", speed_kt=480), graph)
    assert [p.node_id for p in points] == ["W", "A", "A", "B", "A", "S1"]  # only the first time
    assert [p.time_s for p in points] == pytest.approx([0, 225, 345, 570, 795, 1020])


def test_detector_sees_a_holding_aircraft(graph):
    """AC1 has passed A when AC2 gets there, unless it holds."""
    fleet = [Aircraft(id="AC1", speed_kt=480), Aircraft(id="AC2", speed_kt=480)]
    crossing = flight("AC2", "N1-A-S1", 120)
    assert not detect_conflicts(fleet, [flight("AC1", "W-A-B"), crossing], graph).conflicts
    holding = flight("AC1", "W-A-B", hold_node="A", hold_s=180)
    found = detect_conflicts(fleet, [holding, crossing], graph).conflicts
    assert ["A", "A"] in [c.segment_1 for c in found]
    assert min(c.horizontal_distance_nm for c in found) == 0


@pytest.mark.parametrize(
    "extra",
    [{"hold_node": "W", "hold_s": 60}, {"hold_node": "Z", "hold_s": 60}]
    + [{"hold_node": "A"}, {"hold_s": 60}],
)
def test_invalid_hold_is_an_invalid_plan(graph, extra):
    assert validate_plan(flight("AC1", "W-A-B", **extra), {"AC1"}, graph)


# --------------------------------------------------------------------------- simulator and limits


@pytest.fixture
def head_on(graph) -> Situation:
    return situation(graph, flight("AC1", "W-A-B-E"), flight("AC2", "E-B-A-W"))


@pytest.mark.parametrize(
    ("type", "parameters", "changed"),
    [
        ("level_change", {"new_cruise_altitude_ft": 34000}, {"cruise_altitude_ft": 34000}),
        ("level_change", {"new_cruise_altitude_ft": 26000}, {"cruise_altitude_ft": 26000}),
        ("speed_change", {"new_speed_kt": 504}, {"cruise_speed_kt": 504}),
        ("speed_change", {"new_speed_kt": 456}, {"cruise_speed_kt": 456}),
        ("delay_or_hold", {"delay_s": 1800}, {"departure_time_s": 1800}),
        ("delay_or_hold", {"delay_s": 60, "hold_node": "B"}, {"hold_node": "B", "hold_s": 60}),
        ("reroute", {"new_route": ["E", "D", "C", "W"]}, {"route": ["E", "D", "C", "W"]}),
    ],
)
def test_each_manoeuvre_changes_only_its_part_of_the_plan(head_on, type, parameters, changed):
    """The values are the limits, so they are also the largest ones allowed."""
    change = apply_manoeuvre(head_on, head_on.conflicts[0], "AC2", type, **parameters)
    assert change.modified_flight_plan == head_on.plans["AC2"].model_copy(update=changed)


@pytest.mark.parametrize(
    ("type", "parameters", "message"),
    [
        ("level_change", {"new_cruise_altitude_ft": 35000}, "at most 4000 ft"),
        ("level_change", {"new_cruise_altitude_ft": 32500}, "steps of 1000 ft"),
        ("level_change", {"new_cruise_altitude_ft": 30000}, "not allowed"),
        ("speed_change", {"new_speed_kt": 510}, "at most 5%"),
        ("speed_change", {"new_speed_kt": 450}, "at most 5%"),
        ("speed_change", {"new_speed_kt": 470}, "steps of 6 kt"),
        ("speed_change", {"new_speed_kt": 480}, "not allowed"),
        ("delay_or_hold", {"delay_s": 1860}, "at most 1800 s"),
        ("delay_or_hold", {"delay_s": 90}, "whole minutes"),
        ("delay_or_hold", {"delay_s": 0}, "whole minutes"),
        ("delay_or_hold", {"delay_s": -60}, "whole minutes"),
        ("delay_or_hold", {"delay_s": 60, "hold_node": "W"}, "Intermediate waypoints.*: B, A"),
        ("reroute", {"new_route": ["E", "B", "A", "W"]}, "is the planned one"),
        ("reroute", {"new_route": ["E", "D", "C"]}, "start at E and end at W"),
        ("reroute", {"new_route": []}, "start at E and end at W"),
        ("reroute", {"new_route": ["E", "W"]}, "missing graph edge: E -> W"),
        ("reroute", {"new_route": ["E", "Z", "W"]}, "unknown route node: Z"),
        ("reroute", {"new_route": ["E", "B", "E", "D", "C", "W"]}, "twice"),
        ("level_change", {}, "needs new_cruise_altitude_ft"),
        ("reroute", {"new_route": ["E", "D", "C", "W"], "delay_s": 60}, "does not use delay_s"),
    ],
)
def test_values_outside_the_limits_are_rejected(head_on, type, parameters, message):
    with pytest.raises(ManoeuvreError, match=message):
        apply_manoeuvre(head_on, head_on.conflicts[0], "AC2", type, **parameters)


def test_level_change_stays_above_the_ground(graph):
    low = situation(graph, flight("AC1", "W-A-B", level=20), flight("AC2", "B-A-W", level=20))
    with pytest.raises(ManoeuvreError, match="above the ground"):
        apply_manoeuvre(low, low.conflicts[0], "AC1", "level_change", new_cruise_altitude_ft=0)
    resolution_options(low)  # does not try them either


def test_aircraft_of_another_conflict_is_rejected(head_on):
    with pytest.raises(ManoeuvreError, match="AC9 is not in conflict"):
        apply_manoeuvre(head_on, head_on.conflicts[0], "AC9", "level_change")


def test_speed_change_only_outside_weather(graph):
    """A storm rules it out; a restricted area at the same place does not."""
    restricted = storm("R1", type="restricted", source="airspace")
    for zone, allowed in ((storm(), False), (restricted, True)):
        now = situation(graph, flight("AC1", "W-A-B"), zones=[zone])
        (conflict,) = now.conflicts
        types = {c.type for c in candidate_changes(now, conflict, "AC1")}
        assert ("speed_change" in types) is allowed
        if not allowed:
            with pytest.raises(ManoeuvreError, match="weather"):
                apply_manoeuvre(now, conflict, "AC1", "speed_change", new_speed_kt=486)


# --------------------------------------------------------------------------- the four types work


def test_reroute_around_a_storm(graph):
    now = situation(graph, flight("AC1", "W-A-B-E"), zones=[storm(lower_fl=100, upper_fl=500)])
    (entry,) = resolution_options(now).conflicts
    best = entry.options[0]
    assert best.conflict_free and best.type == "reroute"
    assert best.new_route == ["W", "C", "D", "E"]


def test_no_reroute_without_another_path():
    g = nx.DiGraph()
    g.add_node("A", latitude=0.0, longitude=0.0)
    g.add_node("B", latitude=0.0, longitude=0.5)
    g.add_edge("A", "B", distance_nm=30.0)
    g.add_edge("B", "A", distance_nm=30.0)
    for route in ("A-B", "A-B-A"):  # the second one ends where it starts
        now = situation(g, flight("AC1", route), flight("AC2", "B-A"))
        types = {c.type for c in candidate_changes(now, now.conflicts[0], "AC1")}
        assert types == {"level_change", "speed_change", "delay_or_hold"}


def test_delay_and_hold_for_a_closed_airport(graph):
    """Arrival at 675 s, closed until 1000 s: 6 minutes, on the ground or at B."""
    now = situation(graph, flight("AC1", "W-A-B-E"), zones=[airport()])
    free = [o for o in resolution_options(now).conflicts[0].options if o.conflict_free]
    delays = [o for o in free if o.type == "delay_or_hold"]
    assert short(delays[:3]) == ["AC1-delay-6min", "AC1-hold-A-6min", "AC1-hold-B-6min"]
    assert all(o.type != "level_change" for o in free)  # a level does not open an airport


def test_speed_change_can_solve_a_conflict(graph):
    """They cross at B 3.8 NM apart; AC1 only has to get there a bit earlier."""
    now = situation(graph, flight("AC1", "W-A-B-E"), flight("AC2", "N2-B-S2", 265))
    free = [o for o in resolution_options(now).conflicts[0].options if o.conflict_free]
    assert "speed_change" in {o.type for o in free}


# --------------------------------------------------------------------------- what is conflict-free


def test_other_conflicts_of_the_scenario_do_not_count(graph):
    """Two independent conflicts: each one has options that solve it."""
    plans = [flight("AC1", "W-A"), flight("AC2", "A-W")]
    plans += [flight("AC3", "N2-B"), flight("AC4", "B-N2")]
    now = situation(graph, *plans)
    options = resolution_options(now)
    assert len(options.conflicts) == 2 and len(options.clusters) == 2
    assert all(entry.options[0].conflict_free for entry in options.conflicts)


def test_second_conflict_of_the_moved_aircraft_counts(graph):
    """AC3 is waiting at FL320, so climbing AC2 to FL320 only changes the problem."""
    now = situation(
        graph, flight("AC1", "W-A-B"), flight("AC2", "B-A-W"), flight("AC3", "W-A-B", level=320)
    )
    conflict = now.conflicts[0]
    climb = apply_manoeuvre(now, conflict, "AC2", "level_change", new_cruise_altitude_ft=32000)
    result = simulate(now, conflict, climb)
    assert not result.conflict_free
    (left,) = result.resulting_conflicts
    assert left.aircraft == ["AC2", "AC3"]
    assert result.remaining_conflicts == [left.conflict_id]


def test_new_conflict_of_another_aircraft_counts(graph):
    """Only one arrival per hour at E. AC1 is first and AC2 over the limit; if AC2 overtakes
    AC1, then AC1 is over it."""
    capacity = airport(type="reduced_capacity", window=(0, 9000), max_movements_per_hour=1)
    now = situation(
        graph, flight("AC1", "W-A-B-E"), flight("AC2", "N2-B-E", 250, 340), zones=[capacity]
    )
    (conflict,) = now.conflicts
    assert conflict.aircraft == ["AC2"]
    faster = ManoeuvreChange(
        aircraft_id="AC2",
        type="speed_change",
        new_speed_kt=600,  # beyond the limits, only to swap the order
        modified_flight_plan=flight("AC2", "N2-B-E", 200, 340, cruise_speed_kt=600),
    )
    result = simulate(now, conflict, faster)
    assert result.remaining_conflicts == ["AC1-APT-E@675"]
    assert not result.conflict_free


# --------------------------------------------------------------------------- priority flights


def test_priority_aircraft_is_never_proposed(graph):
    medevac = AircraftPriority(aircraft_id="AC2", level="priority", may_be_moved=False)
    now = situation(graph, flight("AC1", "W-A-B"), flight("AC2", "B-A-W"), priorities=[medevac])
    (entry,) = resolution_options(now).conflicts
    assert entry.options and {o.aircraft_id for o in entry.options} == {"AC1"}
    with pytest.raises(ManoeuvreError, match="may not be moved.*: AC1"):
        apply_manoeuvre(now, now.conflicts[0], "AC2", "level_change", new_cruise_altitude_ft=32000)


def test_no_movable_aircraft_means_no_option(graph):
    fixed = [AircraftPriority(aircraft_id=a, may_be_moved=False) for a in ("AC1", "AC2")]
    now = situation(graph, flight("AC1", "W-A-B"), flight("AC2", "B-A-W"), priorities=fixed)
    (entry,) = resolution_options(now).conflicts
    assert entry.options == []
    assert "human controller" in entry.note


@pytest.mark.parametrize("zone", [storm(lower_fl=100, upper_fl=500), airport()])
def test_priority_aircraft_alone_against_a_zone_can_avoid_it(graph, zone):
    """There is no other aircraft to move, so the priority flight goes around or waits."""
    medevac = AircraftPriority(aircraft_id="AC1", level="priority", may_be_moved=False)
    now = situation(graph, flight("AC1", "W-A-B-E"), priorities=[medevac], zones=[zone])
    (conflict,) = now.conflicts
    assert conflict.priority_aircraft == conflict.movable_aircraft == ["AC1"]
    assert resolution_options(now).conflicts[0].options[0].conflict_free


# --------------------------------------------------------------------------- ranking


def test_ranking(graph):
    """Conflict-free first, then level, speed, reroute and delay, each from the smallest."""
    now = situation(graph, flight("AC1", "W-A-B-E"), flight("AC2", "N2-B-S2", 265))
    (entry,) = resolution_options(now).conflicts
    left = [len(o.remaining_conflicts) for o in entry.options]
    assert left == sorted(left)
    free = [o for o in entry.options if o.conflict_free]
    types = list(dict.fromkeys(o.type for o in free))
    assert types == ["level_change", "speed_change", "reroute", "delay_or_hold"]
    assert short(free[:4]) == ["AC1-FL320", "AC2-FL320", "AC1-FL280", "AC2-FL280"]
    delays = [o.delay_s for o in free if o.type == "delay_or_hold"]
    assert delays == sorted(delays)


def test_ties_move_the_flight_without_priority(graph):
    priority = AircraftPriority(aircraft_id="AC1", level="priority")  # movable, but better not
    now = situation(graph, flight("AC1", "W-A-B"), flight("AC2", "B-A-W"), priorities=[priority])
    (entry,) = resolution_options(now).conflicts
    assert short(entry.options[:2]) == ["AC2-FL320", "AC2-FL280"]


def test_candidates_are_finite_and_unique(graph):
    now = situation(graph, flight("AC1", "W-A-B-E"), flight("AC2", "E-B-A-W"))
    (entry,) = resolution_options(now).conflicts
    ids = [o.option_id for o in entry.options]
    assert len(set(ids)) == len(ids)
    # Per aircraft: 8 levels, 8 speeds, the reroutes, and 30 delays on the ground or at the
    # only waypoint before the conflict (337.5 s).
    routes = 1
    assert routes <= MAX_REROUTES
    assert len(ids) == 2 * (8 + 8 + routes + 30 * 2)
    assert resolution_options(now) == resolution_options(
        situation(graph, flight("AC1", "W-A-B-E"), flight("AC2", "E-B-A-W"))
    )


def test_agents_see_the_best_options_of_each_type(graph):
    now = situation(graph, flight("AC1", "W-A-B-E"), flight("AC2", "N2-B-S2", 265))
    (full,) = resolution_options(now).conflicts
    (seen,) = resolution_options(now, OPTIONS_PER_TYPE).conflicts
    assert [o for o in full.options if o in seen.options] == seen.options  # same order
    assert all(o.conflict_free for o in seen.options)
    for type in {o.type for o in seen.options}:
        best = [o for o in full.options if o.type == type][:OPTIONS_PER_TYPE]
        assert [o for o in seen.options if o.type == type] == [o for o in best if o.conflict_free]


def test_partial_options_are_shown_when_nothing_is_conflict_free(graph):
    """AC1 is inside a storm that covers every level, route and time."""
    everywhere = CircleArea(center=LatLon(latitude=0, longitude=0.75), radius_nm=200)
    huge = storm(geometry=everywhere, lower_fl=0, upper_fl=600)
    now = situation(graph, flight("AC1", "W-A-B-E"), zones=[huge])
    (entry,) = resolution_options(now, OPTIONS_PER_TYPE).conflicts
    assert entry.options and not any(o.conflict_free for o in entry.options)
    assert "No allowed manoeuvre" in entry.note


# --------------------------------------------------------------------------- clusters


def test_clusters(graph):
    """AC2 links two conflicts; the pair around B is independent."""
    plans = [flight("AC1", "W-A"), flight("AC2", "A-W"), flight("AC3", "W-A", 10)]
    plans += [flight("AC4", "N2-B"), flight("AC5", "B-N2")]
    now = situation(graph, *plans)
    clusters = resolution_options(now).clusters
    by_id = {c.conflict_id: set(c.aircraft) for c in now.conflicts}
    assert sorted(i for group in clusters for i in group) == sorted(by_id)
    aircraft = [set().union(*(by_id[i] for i in group)) for group in clusters]
    assert sorted(map(sorted, aircraft)) == [["AC1", "AC2", "AC3"], ["AC4", "AC5"]]


def test_arrivals_at_a_reduced_airport_are_one_cluster(graph):
    plans = [flight(f"AC{i}", "B-E", 300 * i, 260 + 20 * i) for i in range(1, 4)]
    capacity = airport(type="reduced_capacity", window=(0, 9000), max_movements_per_hour=1)
    closed = airport(window=(0, 9000))
    assert len(resolution_options(situation(graph, *plans, zones=[capacity])).clusters) == 1
    assert len(resolution_options(situation(graph, *plans, zones=[closed])).clusters) == 3


# --------------------------------------------------------------------------- retry


def test_retry_uses_the_approved_plans(graph):
    """AC2 was approved at FL320, so on the retry AC3 cannot use FL320."""
    plans = [flight("AC1", "W-A-B"), flight("AC2", "B-A-W"), flight("AC3", "W-A-B", level=280)]
    first = situation(graph, *plans)
    conflict = first.conflicts[0]
    climb = apply_manoeuvre(first, conflict, "AC2", "level_change", new_cruise_altitude_ft=32000)
    approved = [manoeuvre(climb, conflict.conflict_id)]

    # The conflict to solve on the retry: AC3 with an AC4 that comes the other way.
    plans.append(flight("AC4", "B-A-W", level=280))
    before = situation(graph, *plans)
    pending = [c for c in before.conflicts if c.aircraft == ["AC3", "AC4"]]
    retry = situation(graph, *plans, approved=approved, conflicts=pending)

    up = {"new_cruise_altitude_ft": 32000}
    for now, free in ((before, True), (retry, False)):
        change = apply_manoeuvre(now, pending[0], "AC3", "level_change", **up)
        result = simulate(now, pending[0], change)
        with_ac2 = [c for c in result.resulting_conflicts if "AC2" in c.aircraft]
        assert (not with_ac2) is free
    assert retry.plans["AC2"].cruise_altitude_ft == 32000


def test_approved_aircraft_keeps_its_only_plan(graph):
    """One aircraft has one plan: AC2 can only be proposed with its approved manoeuvre."""
    plans = [flight("AC1", "W-A-B"), flight("AC2", "B-A-W")]
    first = situation(graph, *plans)
    (conflict,) = first.conflicts
    climb = apply_manoeuvre(first, conflict, "AC2", "level_change", new_cruise_altitude_ft=32000)
    approved = manoeuvre(climb, "AC2-AC9@50")
    retry = situation(graph, *plans, approved=[approved], conflicts=[conflict])
    with pytest.raises(ManoeuvreError, match="already has an approved manoeuvre for AC2-AC9@50"):
        apply_manoeuvre(retry, conflict, "AC2", "level_change", new_cruise_altitude_ft=28000)
    options = resolution_options(retry).conflicts[0].options
    assert short(options[:1]) == ["AC2-FL320"]  # nothing else has to change
    assert [o.modified_flight_plan for o in options if o.aircraft_id == "AC2"] == [
        approved.modified_flight_plan
    ]


def test_rejected_manoeuvres_are_not_proposed_again(tmp_path):
    """Those of the last attempt and of the earlier ones, read from 04."""
    folder = tmp_path / "out"
    ATCFlow().kickoff(
        inputs={"scenario_dir": str(SCENARIOS / "sample_conflict"), "output_dir": str(folder)}
    )
    now = load_situation(folder / SURVEILLANCE_FILE)
    (conflict,) = now.conflicts
    first, second, third = resolution_options(now).conflicts[0].options[:3]
    review = SupervisorReview(conflict_id=conflict.conflict_id, decision="rejected", reason="no")
    earlier = RejectedAttempt(
        iteration=0, manoeuvre=manoeuvre(first, conflict.conflict_id), reason="no"
    )
    decision = ValidationDecision.from_review(
        review, manoeuvre(second, conflict.conflict_id), [], conflict, [earlier]
    )
    write_output(
        folder / SAFETY_VALIDATION_FILE, SafetyValidationOutput(iteration=1, decisions=[decision])
    )
    retry = ResolutionOptions.model_validate_json(
        ResolutionOptionsTool(conflicts_file=str(folder / SAFETY_VALIDATION_FILE)).run()
    )
    ids = [o.option_id for o in retry.conflicts[0].options]
    assert ids[0] == third.option_id  # same id as on the first attempt
    assert not {first.option_id, second.option_id} & set(ids)


# --------------------------------------------------------------------------- the tools


@pytest.fixture(scope="module")
def sample(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("sample_conflict")
    ATCFlow().kickoff(
        inputs={"scenario_dir": str(SCENARIOS / "sample_conflict"), "output_dir": str(folder)}
    )
    return folder


def test_worked_example_of_the_report(sample):
    """AC2 climbs to FL320 in sample_conflict: conflict-free."""
    out = ManoeuvreSimulatorTool(conflicts_file=str(sample / SURVEILLANCE_FILE)).run(
        conflict_id="AC1-AC2@112.5",
        aircraft_id="AC2",
        type="level_change",
        new_cruise_altitude_ft=32000,
        new_speed_kt=None,
        hold_node="",  # agents often send empty values for what they do not use
        new_route=[],
    )
    result = SimulationResult.model_validate_json(out)
    assert result.conflict_free and result.resulting_conflicts == []
    assert result.option_id == "AC1-AC2@112.5/AC2-FL320"
    assert result.modified_flight_plan.cruise_altitude_ft == 32000


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"new_cruise_altitude_ft": 40000}, "at most 4000 ft"),
        ({"conflict_id": "AC1-AC9@1"}, "Conflicts: AC1-AC2@112.5"),
    ],
)
def test_simulator_explains_what_is_wrong(sample, change, message):
    arguments = {
        "conflict_id": "AC1-AC2@112.5",
        "aircraft_id": "AC2",
        "type": "level_change",
        "new_cruise_altitude_ft": 32000,
    }
    tool = ManoeuvreSimulatorTool(conflicts_file=str(sample / SURVEILLANCE_FILE))
    answer = json.loads(tool.run(**(arguments | change)))
    assert answer["allowed"] is False
    assert message in answer["error"]


@pytest.mark.parametrize("path", ["", "output/report.md"])
def test_the_conflicts_must_come_from_02_or_04(path):
    with pytest.raises(ManoeuvreError, match="must be 02_surveillance.json or 04"):
        load_situation(path)


def test_chosen_option_becomes_a_safe_manoeuvre(sample, tmp_path):
    """From the tool to 03: every id the agents see resolves, and its plan has no conflict."""
    path = str(sample / SURVEILLANCE_FILE)
    seen = ResolutionOptions.model_validate_json(ResolutionOptionsTool(conflicts_file=path).run())
    full = resolution_options(load_situation(path))
    for name in (DATA_MANAGEMENT_FILE, AIRSPACE_CONSTRAINTS_FILE):
        (tmp_path / name).write_text((sample / name).read_text())
    for option in seen.conflicts[0].options:
        choice = ManoeuvreChoice(
            conflict_id="AC1-AC2@112.5", option_id=option.option_id, rationale="best"
        )
        chosen = Manoeuvre.from_choice(choice, full)
        assert chosen.modified_flight_plan == option.modified_flight_plan
        write_output(tmp_path / TACTICAL_RESOLUTION_FILE, TacticalOutput(manoeuvres=[chosen]))
        after = json.loads(SeverityTool().run(output_dir=str(tmp_path), after_manoeuvres=True))
        assert after["conflicts"] == []


@pytest.mark.parametrize("tool", [ManoeuvreSimulatorTool, ResolutionOptionsTool, SeverityTool])
def test_results_are_never_cached(tool):
    """On the second retry 04 has the same path as on the first one, but other conflicts."""
    assert tool().cache_function({}, "result") is False


def test_the_limits_are_the_same_everywhere():
    """The snapshot of the weather and nearby_zones cover every allowed manoeuvre."""
    spec = importlib.util.spec_from_file_location("fw", ROOT / "scripts" / "fetch_weather.py")
    fetch_weather = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fetch_weather)
    assert fetch_weather.DEFAULT_MAX_DELAY_S == zones_module.NEARBY_ZONE_TIME_S == MAX_DELAY_S
    assert (
        fetch_weather.DEFAULT_ALTITUDE_MARGIN_FT
        == zones_module.NEARBY_ZONE_ALTITUDE_FT
        == MAX_LEVEL_CHANGE_FT
    )


# --------------------------------------------------------------------------- independent check


def _position(points, time_s):
    for p0, p1 in zip(points[:-1], points[1:], strict=True):
        if p0.time_s <= time_s <= p1.time_s:
            return position_at(p0, p1, time_s)
    return None


def test_conflict_free_options_agree_with_a_dense_sampling(graph):
    """Random traffic: sample the positions every 2 s, without the detector."""
    rng = random.Random(41)
    routes = ["W-A-B-E", "E-B-A-W", "N1-A-S1", "S2-B-N2", "W-C-D-E", "N1-A-B-S2"]
    checked = 0
    for _ in range(12):
        plans = [
            flight(f"AC{i}", rng.choice(routes), rng.randrange(0, 240, 20), rng.choice([300, 320]))
            for i in range(1, 5)
        ]
        now = situation(graph, *plans)
        tracks = {a: build_trajectory(p, now.aircraft(a), graph) for a, p in now.plans.items()}
        for entry in resolution_options(now).conflicts:
            free = [o for o in entry.options if o.conflict_free]
            for option in rng.sample(free, min(6, len(free))):
                moved = option.aircraft_id
                track = build_trajectory(option.modified_flight_plan, now.aircraft(moved), graph)
                for time_s in range(int(track[0].time_s), int(track[-1].time_s) + 1, 2):
                    own = _position(track, time_s)
                    for other in tracks.keys() - {moved}:
                        at = _position(tracks[other], time_s)
                        if own and at:
                            lateral = math.hypot(own[0] - at[0], own[1] - at[1])
                            assert lateral > 5 or abs(own[2] - at[2]) > 1000, option.option_id
                checked += 1
    assert checked > 50

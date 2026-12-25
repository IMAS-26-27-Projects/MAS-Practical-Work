"""ScenarioLoaderTool, TrajectoryTool and PriorityRulesTool (issue #36)."""

import json
import shutil
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from atc_flow.main import ATCFlow
from atc_flow.models import (
    AircraftPriority,
    DataManagementOutput,
    SurveillanceOutput,
    Trajectory,
    read_output,
)
from atc_flow.tools.conflict_detection import (
    build_trajectory,
    detect_conflicts,
    detect_conflicts_in_scenario,
    load_aircraft,
    load_airspace_graph,
    load_flight_plans,
)
from atc_flow.tools.data_management import (
    STATUS_RULES,
    PriorityRulesTool,
    ScenarioLoaderTool,
    TrajectoryTool,
    load_scenario,
    prepare_scenario,
    priority_for,
)

SCENARIOS = Path(__file__).resolve().parents[1] / "data" / "scenarios"
COURSE_SCENARIOS = ["sample_no_conflict", "sample_conflict", "sample_conflict_2"]

PLAN = {
    "aircraft_id": "AC1",
    "route": ["A", "B"],
    "departure_time_s": 0,
    "cruise_altitude_ft": 30000,
}


@pytest.fixture
def scenario(tmp_path):
    """Copy of sample_conflict (nodes A and B, aircraft AC1 and AC2) with other contents."""

    def build(plans=None, aircraft=None) -> Path:
        folder = tmp_path / "scenario"
        shutil.copytree(SCENARIOS / "sample_conflict", folder, dirs_exist_ok=True)
        for name, content in (("flight_plans.json", plans), ("aircraft.json", aircraft)):
            if content is not None:
                (folder / name).write_text(json.dumps(content), encoding="utf-8")
        return folder

    return build


# --------------------------------------------------------------------------- scenario loader


@pytest.mark.parametrize("name", COURSE_SCENARIOS)
def test_loader_reads_the_course_scenarios(name):
    folder = SCENARIOS / name
    out = ScenarioLoaderTool().run(scenario_dir=str(folder))
    data = DataManagementOutput.model_validate_json(out)
    assert data.flight_plans == load_flight_plans(folder / "flight_plans.json")
    assert [(a.id, a.speed_kt) for a in data.aircraft] == [
        (a.id, a.speed_kt) for a in load_aircraft(folder / "aircraft.json")
    ]
    assert data.rejected_plans == [] and data.scenario_dir == str(folder)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"aircraft_id": "GHOST"}, "unknown aircraft_id: GHOST"),
        ({"route": ["A", "Z"]}, "unknown route node: Z"),
        ({"route": ["A", "A"]}, "missing graph edge: A -> A"),
        ({"route": ["A"]}, "at least two nodes"),
        ({"departure_time_s": -5}, "departure_time_s"),
        ({"cruise_altitude_ft": "high"}, "cruise_altitude_ft"),
        ({"route": None}, "route"),
    ],
)
def test_invalid_plan_is_rejected_with_its_reason(scenario, change, reason):
    """The other plan of the scenario is still used."""
    valid = PLAN | {"aircraft_id": "AC2", "route": ["B", "A"]}
    data = load_scenario(scenario(plans=[PLAN | change, valid]))
    (rejected,) = data.rejected_plans
    assert rejected.aircraft_id == (PLAN | change)["aircraft_id"]
    assert any(reason in error for error in rejected.errors)
    assert [p.aircraft_id for p in data.flight_plans] == ["AC2"]


def test_plan_without_a_field_is_rejected(scenario):
    plan = {k: v for k, v in PLAN.items() if k != "aircraft_id"}
    (rejected,) = load_scenario(scenario(plans=[plan])).rejected_plans
    assert rejected.aircraft_id == "unknown"
    assert "aircraft_id" in rejected.errors[0]


def test_one_plan_per_aircraft(scenario):
    """The detector keeps one plan per aircraft, so a second one would be lost in silence."""
    data = load_scenario(scenario(plans=[PLAN, PLAN | {"cruise_altitude_ft": 32000}]))
    assert [p.cruise_altitude_ft for p in data.flight_plans] == [30000]
    assert "already has a flight plan" in data.rejected_plans[0].errors[0]


def test_an_invalid_plan_does_not_block_the_valid_one(scenario):
    data = load_scenario(scenario(plans=[PLAN | {"route": ["A", "Z"]}, PLAN]))
    assert len(data.flight_plans) == len(data.rejected_plans) == 1


def test_missing_file_and_repeated_aircraft_are_errors(scenario):
    folder = scenario(aircraft=[{"id": "AC1", "speed_kt": 480}, {"id": "AC1", "speed_kt": 300}])
    with pytest.raises(ValueError, match="repeated aircraft ids: AC1"):
        load_scenario(folder)
    (folder / "aircraft.json").unlink()
    with pytest.raises(FileNotFoundError, match="aircraft.json"):
        load_scenario(folder)


@pytest.mark.parametrize(
    ("status", "expected"),
    [(" sts/hosp ", "STS/HOSP"), (7700, "7700"), ("", None), (None, None)],
)
def test_status_is_normalised(scenario, status, expected):
    folder = scenario(aircraft=[{"id": "AC1", "speed_kt": 480, "status": status}])
    assert load_scenario(folder).aircraft[0].status == expected


# --------------------------------------------------------------------------- trajectories


@pytest.mark.parametrize("name", COURSE_SCENARIOS)
def test_trajectories_are_those_of_the_detector(name):
    folder = SCENARIOS / name
    out = TrajectoryTool().run(scenario_dir=str(folder))
    graph = load_airspace_graph(folder / "airspace.graphml")
    aircraft = {a.id: a for a in load_aircraft(folder / "aircraft.json")}
    assert TypeAdapter(list[Trajectory]).validate_json(out) == [
        Trajectory(
            aircraft_id=p.aircraft_id, points=build_trajectory(p, aircraft[p.aircraft_id], graph)
        )
        for p in load_flight_plans(folder / "flight_plans.json")
    ]


def test_rejected_plan_has_no_trajectory(scenario):
    folder = scenario(plans=[PLAN, PLAN | {"aircraft_id": "AC2", "route": ["A", "Z"]}])
    trajectories = json.loads(TrajectoryTool().run(scenario_dir=str(folder)))
    assert [t["aircraft_id"] for t in trajectories] == ["AC1"]


# --------------------------------------------------------------------------- priorities


@pytest.mark.parametrize(
    ("codes", "level", "may_be_moved"),
    [
        (["7700", "7600", "7500"], "emergency", False),
        (["MEDEVAC", "HOSP"], "priority", False),
        (["HEAD", "STATE", "SAR", "FFR", "HUM", "HAZMAT"], "priority", True),
        (["FLTCK", "ALTRV", "ATFMX", "MARSA", "NONRVSM"], "priority", True),
    ],
)
def test_every_status_code(codes, level, may_be_moved):
    for code in codes:
        for status in (code, f"STS/{code}"):
            priority = priority_for("AC1", status)
            assert (priority.level, priority.may_be_moved) == (level, may_be_moved), status
            assert STATUS_RULES[code].meaning in priority.handling_rules[0]


def test_no_code_of_the_table_is_untested():
    tested = test_every_status_code.pytestmark[0].args[1]
    assert sorted(c for codes, *_ in tested for c in codes) == sorted(STATUS_RULES)


@pytest.mark.parametrize("status", [None, "", "STS/"])
def test_no_status_is_a_normal_flight(status):
    assert priority_for("AC1", status) == AircraftPriority(aircraft_id="AC1")


def test_unknown_status_gives_no_priority_but_a_warning():
    priority = priority_for("AC1", "STS/PIZZA")
    assert (priority.level, priority.may_be_moved) == ("normal", True)
    assert priority.handling_rules == ["Unknown status 'PIZZA': no priority given"]


def test_the_strictest_of_several_codes_counts():
    for status in ("STS/STATE MEDEVAC", "STS/MEDEVAC, STS/STATE"):
        priority = priority_for("AC1", status)
        assert (priority.level, priority.may_be_moved) == ("priority", False)
    assert priority_for("AC1", "STS/HOSP 7700").level == "emergency"
    mixed = priority_for("AC1", "STS/HOSP PIZZA")
    assert not mixed.may_be_moved and "PIZZA" in mixed.handling_rules[-1]


def test_priority_tool_has_one_entry_per_aircraft(scenario):
    folder = scenario(
        aircraft=[{"id": "AC1", "speed_kt": 480}, {"id": "AC2", "speed_kt": 480, "status": 7700}]
    )
    out = PriorityRulesTool().run(scenario_dir=str(folder))
    first, second = TypeAdapter(list[AircraftPriority]).validate_json(out)
    assert first == AircraftPriority(aircraft_id="AC1")
    assert (second.aircraft_id, second.level) == ("AC2", "emergency")


# --------------------------------------------------------------------------- in the flow


@pytest.mark.parametrize("name", COURSE_SCENARIOS)
def test_the_detector_gives_the_same_on_01(name):
    """01 has everything the detector needs, with the same numbers as the input files."""
    data = prepare_scenario(SCENARIOS / name)
    graph = load_airspace_graph(SCENARIOS / name / "airspace.graphml")
    assert detect_conflicts(
        data.aircraft, data.flight_plans, graph
    ) == detect_conflicts_in_scenario(SCENARIOS / name)


def test_priority_reaches_02(scenario, tmp_path):
    """An ambulance in sample_conflict: only the other aircraft may be moved."""
    folder = scenario(
        aircraft=[
            {"id": "AC1", "speed_kt": 480},
            {"id": "AC2", "speed_kt": 480, "status": "STS/MEDEVAC"},
        ]
    )
    out = tmp_path / "out"
    ATCFlow().kickoff(inputs={"scenario_dir": str(folder), "output_dir": str(out)})
    (conflict,) = read_output(out / "02_surveillance.json", SurveillanceOutput).conflicts
    assert conflict.movable_aircraft == ["AC1"]
    assert conflict.priority_aircraft == ["AC2"]
    assert "move the other one" in conflict.handling_rules["AC2"][-1]

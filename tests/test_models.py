"""Contract between crews (issue #30): every intermediate file round-trips through its model,
and the models reject the inconsistent data an agent could produce."""

from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from atc_flow import models
from atc_flow.main import ATCFlow
from atc_flow.models import (
    AIRSPACE_CONSTRAINTS_FILE,
    DATA_MANAGEMENT_FILE,
    SAFETY_VALIDATION_FILE,
    SURVEILLANCE_FILE,
    TACTICAL_RESOLUTION_FILE,
    AircraftPriority,
    AircraftRecord,
    AirspaceConstraintsOutput,
    CircleArea,
    ClassifiedConflict,
    ConstraintZone,
    DataManagementOutput,
    LatLon,
    Manoeuvre,
    NodeArea,
    PolygonArea,
    SafetyValidationOutput,
    SurveillanceOutput,
    TacticalOutput,
    TimeWindow,
    Trajectory,
    ValidationDecision,
    WindSample,
    ZoneConflict,
    conflict_id_for,
    read_output,
    write_output,
)
from atc_flow.tools.conflict_detection import (
    Conflict,
    FlightPlan,
    PlanValidationError,
    TrajectoryPoint,
)

SCENARIOS = Path(__file__).resolve().parents[1] / "data" / "scenarios"

PLAN_AC2 = FlightPlan(
    aircraft_id="AC2", route=["B", "A"], departure_time_s=0, cruise_altitude_ft=30000
)
HEAD_ON = Conflict(
    aircraft_1="AC1",
    aircraft_2="AC2",
    time_s=112.5,
    horizontal_distance_nm=0.0,
    vertical_distance_ft=0.0,
    segment_1=["A", "B"],
    segment_2=["B", "A"],
)
STORM = ConstraintZone(
    zone_id="WX1",
    type="storm",
    source="weather",
    geometry=CircleArea(center=LatLon(latitude=41.0, longitude=2.25), radius_nm=20),
    lower_fl=250,
    upper_fl=400,
    time_windows=[TimeWindow(start_s=0, end_s=3600)],
    severity="high",
)
CLOSURE = ConstraintZone(
    zone_id="APT-B",
    type="closure",
    source="airport",
    geometry=NodeArea(node_id="B"),
    time_windows=[TimeWindow(start_s=0, end_s=1800)],
    affected_movements="arrivals",
)
CLIMB = Manoeuvre(
    conflict_id="AC1-AC2@112.5",
    aircraft_id="AC2",
    type="level_change",
    new_cruise_altitude_ft=32000,
    modified_flight_plan=PLAN_AC2.model_copy(update={"cruise_altitude_ft": 32000}),
    rationale="Climb AC2 to FL320, due traffic.",
)

EXAMPLES: list[BaseModel] = [
    DataManagementOutput(
        scenario_dir="data/scenarios/sample_conflict",
        aircraft=[AircraftRecord(id="AC1", speed_kt=480, status="STS/MEDEVAC")],
        flight_plans=[PLAN_AC2],
        rejected_plans=[PlanValidationError(aircraft_id="AC9", errors=["unknown route node: Z"])],
        trajectories=[
            Trajectory(
                aircraft_id="AC2",
                points=[TrajectoryPoint(node_id="B", time_s=0, x_nm=0, y_nm=0, altitude_ft=30000)],
            )
        ],
        priorities=[
            AircraftPriority(
                aircraft_id="AC1", level="priority", may_be_moved=False, handling_rules=["x"]
            )
        ],
    ),
    AirspaceConstraintsOutput(
        wind=[
            WindSample(
                position=LatLon(latitude=41, longitude=2),
                time_s=0,
                flight_level=300,
                direction_deg=270,
                speed_kt=60,
            )
        ],
        zones=[
            STORM,
            CLOSURE,
            ConstraintZone(
                zone_id="R1",
                type="military",
                source="airspace",
                geometry=PolygonArea(
                    points=[
                        LatLon(latitude=41, longitude=2),
                        LatLon(latitude=41.2, longitude=2),
                        LatLon(latitude=41.2, longitude=2.2),
                    ]
                ),
                lower_fl=0,
                upper_fl=660,
                time_windows=[TimeWindow(start_s=600, end_s=1200)],
            ),
        ],
    ),
    SurveillanceOutput(
        conflicts=[
            ClassifiedConflict.from_detection(HEAD_ON),
            ClassifiedConflict.from_detection(
                ZoneConflict(
                    aircraft_id="AC1",
                    zone_id="WX1",
                    entry_time_s=300,
                    exit_time_s=420,
                    segment=["A", "B"],
                )
            ),
        ],
        checked_aircraft=["AC1", "AC2"],
        lateral_threshold_nm=5,
        vertical_threshold_ft=1000,
    ),
    TacticalOutput(iteration=1, manoeuvres=[CLIMB]),
    SafetyValidationOutput(
        iteration=1,
        decisions=[
            ValidationDecision(conflict_id="AC1-AC2@112.5", decision="approved"),
            ValidationDecision(
                conflict_id="AC1-WX1@300",
                decision="rejected",
                reason="Enters storm zone WX1",
                remaining_conflicts=["AC1-WX1@300"],
                suggestion="Reroute via C",
            ),
        ],
    ),
]


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda m: type(m).__name__)
def test_round_trip_through_file(tmp_path, example):
    path = write_output(tmp_path / "nested" / "file.json", example)
    assert read_output(path, type(example)) == example


OWN_MODELS = [
    obj
    for obj in vars(models).values()
    if isinstance(obj, type) and issubclass(obj, BaseModel) and obj.__module__ == models.__name__
]


@pytest.mark.parametrize("model", OWN_MODELS, ids=lambda m: m.__name__)
def test_every_field_is_documented(model):
    """Agents read the docstrings and field descriptions when a model is an output_pydantic."""
    assert model.__doc__
    own_fields = model.__annotations__  # fields inherited from the detector are not ours
    undocumented = [n for n in own_fields if not model.model_fields[n].description]
    assert not undocumented, f"{model.__name__}: {undocumented}"


def test_conflict_ids_are_stable():
    assert conflict_id_for(HEAD_ON) == "AC1-AC2@112.5"
    assert ClassifiedConflict.from_detection(HEAD_ON).aircraft == ["AC1", "AC2"]


def test_safety_validation_helpers():
    validation = EXAMPLES[-1]
    assert not validation.all_approved
    assert validation.rejected_conflict_ids == ["AC1-WX1@300"]


@pytest.mark.parametrize(
    "update",
    [
        {"type": "speed_change"},  # parameter of another manoeuvre
        {"new_speed_kt": 470},  # two parameters at once
        {"hold_node": "A"},  # hold only with delay_or_hold
        {"aircraft_id": "AC1"},  # modified plan belongs to AC2
    ],
)
def test_manoeuvre_rejects_inconsistent_parameters(update):
    with pytest.raises(ValidationError):
        Manoeuvre(**(CLIMB.model_dump() | update))


def test_manoeuvre_types_are_closed():
    with pytest.raises(ValidationError):
        Manoeuvre(**(CLIMB.model_dump() | {"type": "vector"}))


def test_delay_in_whole_minutes():
    base = CLIMB.model_dump() | {"type": "delay_or_hold", "new_cruise_altitude_ft": None}
    assert Manoeuvre(**(base | {"delay_s": 120})).delay_s == 120
    with pytest.raises(ValidationError):
        Manoeuvre(**(base | {"delay_s": 90}))


@pytest.mark.parametrize(
    ("zone", "update"),
    [
        (STORM, {"type": "closure"}),  # airport type from a weather source
        (STORM, {"upper_fl": None}),  # area zones need a flight-level band
        (STORM, {"lower_fl": 410}),  # band upside down
        (STORM, {"geometry": {"kind": "node", "node_id": "A"}}),  # node only for airports
        (CLOSURE, {"lower_fl": 0, "upper_fl": 100}),  # airports have no band
        (CLOSURE, {"affected_movements": None}),
        (CLOSURE, {"max_movements_per_hour": 10}),  # only for reduced_capacity
        (CLOSURE, {"time_windows": []}),
    ],
)
def test_constraint_zone_rejects_inconsistent_data(zone, update):
    with pytest.raises(ValidationError):
        ConstraintZone(**(zone.model_dump() | update))


def test_classified_conflict_needs_exactly_one_detection():
    with pytest.raises(ValidationError):
        ClassifiedConflict(conflict_id="x", time_to_conflict_s=0)


def test_rejection_needs_a_reason():
    with pytest.raises(ValidationError):
        ValidationDecision(conflict_id="x", decision="rejected")


def test_time_window_is_ordered():
    with pytest.raises(ValidationError):
        TimeWindow(start_s=10, end_s=5)


@pytest.mark.parametrize("scenario", ["sample_no_conflict", "sample_conflict", "sample_conflict_2"])
def test_flow_files_match_the_contract(tmp_path, scenario):
    ATCFlow().kickoff(
        inputs={"scenario_dir": str(SCENARIOS / scenario), "output_dir": str(tmp_path)}
    )
    data = read_output(tmp_path / DATA_MANAGEMENT_FILE, DataManagementOutput)
    surveillance = read_output(tmp_path / SURVEILLANCE_FILE, SurveillanceOutput)
    assert {t.aircraft_id for t in data.trajectories} == {"AC1", "AC2"}
    assert surveillance.checked_aircraft == ["AC1", "AC2"]
    if surveillance.has_conflicts:
        tactical = read_output(tmp_path / TACTICAL_RESOLUTION_FILE, TacticalOutput)
        ids = [m.conflict_id for m in tactical.manoeuvres]
        assert ids == [c.conflict_id for c in surveillance.conflicts]
    # Not produced by the flow yet (#31).
    assert not (tmp_path / AIRSPACE_CONSTRAINTS_FILE).exists()
    assert not (tmp_path / SAFETY_VALIDATION_FILE).exists()

"""Contract between crews (issue #30): every intermediate file round-trips through its model,
and the models reject the inconsistent data an agent could produce."""

from pathlib import Path
from typing import get_args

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
    ConflictBrief,
    ConflictClassification,
    ConflictClassifications,
    ConflictOptions,
    ConstraintZone,
    DataManagementOutput,
    LatLon,
    Manoeuvre,
    ManoeuvreChoice,
    ManoeuvreChoices,
    ManoeuvreOption,
    NodeArea,
    OptionsBrief,
    PolygonArea,
    PriorityAssignments,
    RadioMessages,
    RejectedAttempt,
    ReportTexts,
    ResolutionOptions,
    SafetyValidationOutput,
    ScenarioCheck,
    SupervisorReview,
    SupervisorReviews,
    SurveillanceOutput,
    TacticalOutput,
    TimeWindow,
    Trajectory,
    TrajectoryCheck,
    ValidationDecision,
    VerificationReport,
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
MEDEVAC = AircraftPriority(
    aircraft_id="AC1", level="priority", may_be_moved=False, handling_rules=["Do not move AC1"]
)
STORM_CONFLICT = ClassifiedConflict.from_detection(
    ZoneConflict(
        aircraft_id="AC2", zone_id="WX1", entry_time_s=300, exit_time_s=420, segment=["B", "A"]
    ),
    nearby_zones=["WX1"],
)
CLIMB_INTO_STORM = CLIMB.model_copy(update={"conflict_id": STORM_CONFLICT.conflict_id})
VALIDATION = SafetyValidationOutput(
    iteration=1,
    decisions=[
        ValidationDecision(conflict_id="AC1-AC2@112.5", decision="approved", manoeuvre=CLIMB),
        ValidationDecision(
            conflict_id="AC2-WX1@300",
            decision="rejected",
            reason="Still inside storm zone WX1",
            suggestion="Reroute via C",
            manoeuvre=CLIMB_INTO_STORM,
            remaining_conflicts=[STORM_CONFLICT],
            conflict=STORM_CONFLICT,
        ),
    ],
)
CLIMB_OPTION = ManoeuvreOption(
    option_id="AC1-AC2@112.5/1",
    aircraft_id="AC2",
    type="level_change",
    new_cruise_altitude_ft=32000,
    modified_flight_plan=CLIMB.modified_flight_plan,
    conflict_free=True,
)
OPTIONS = ResolutionOptions(
    conflicts=[ConflictOptions(conflict_id="AC1-AC2@112.5", options=[CLIMB_OPTION])],
    clusters=[["AC1-AC2@112.5"]],
)
BRIEF = OptionsBrief(
    conflicts=[
        ConflictBrief(
            conflict_id="AC1-AC2@112.5",
            shortlisted_option_ids=["AC1-AC2@112.5/1"],
            notes="/1: AC2 climbs to FL320, conflict-free.",
        )
    ]
)
CHOICE = ManoeuvreChoice(
    conflict_id="AC1-AC2@112.5", option_id="AC1-AC2@112.5/1", rationale="Smallest change."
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
        conflicts=[ClassifiedConflict.from_detection(HEAD_ON, [MEDEVAC]), STORM_CONFLICT],
        checked_aircraft=["AC1", "AC2"],
        lateral_threshold_nm=5,
        vertical_threshold_ft=1000,
    ),
    TacticalOutput(iteration=1, manoeuvres=[CLIMB]),
    VALIDATION,
    # Outputs of the options tool and of the agents (not intermediate files).
    OPTIONS,
    BRIEF,
    ManoeuvreChoices(choices=[CHOICE]),
    ConflictClassifications(
        classifications=[
            ConflictClassification(
                conflict_id="AC1-AC2@112.5", conflict_type="head_on", severity="high"
            )
        ]
    ),
    SupervisorReviews(reviews=[SupervisorReview(conflict_id="AC1-AC2@112.5", decision="approved")]),
]


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda m: type(m).__name__)
def test_round_trip_through_file(tmp_path, example):
    path = write_output(tmp_path / "nested" / "file.json", example)
    assert read_output(path, type(example)) == example


OWN_MODELS = [
    obj
    for obj in vars(models).values()
    if isinstance(obj, type) and issubclass(obj, BaseModel) and obj.__module__ == models.__name__
] + [ZoneConflict]  # defined next to Conflict in the detector, but written by the team (#38)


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
    assert not VALIDATION.all_approved
    assert VALIDATION.rejected_conflict_ids == ["AC2-WX1@300"]
    assert VALIDATION.rejected_conflicts == [STORM_CONFLICT]


def test_02_carries_the_context_of_01_and_01b():
    """Issue #32: the first attempt of Tactical Resolution needs nothing but 02."""
    conflict = ClassifiedConflict.from_detection(HEAD_ON, [MEDEVAC], nearby_zones=["WX1"])
    assert conflict.priority_aircraft == ["AC1"]
    assert conflict.movable_aircraft == ["AC2"]
    assert conflict.handling_rules == {"AC1": ["Do not move AC1"]}
    assert conflict.nearby_zones == ["WX1"]


def test_aircraft_without_priority_entry_may_be_moved():
    conflict = ClassifiedConflict.from_detection(HEAD_ON)
    assert conflict.movable_aircraft == ["AC1", "AC2"]
    assert conflict.priority_aircraft == []
    assert conflict.handling_rules == {}


def test_supervisor_only_writes_its_judgement():
    """The LLM part of 04 has no numbers: they are merged by code (rule 3)."""
    assert set(SupervisorReview.model_fields) == {"conflict_id", "decision", "reason", "suggestion"}


def test_04_is_self_contained_for_a_retry():
    """Issue #32: a retry of Tactical Resolution needs nothing but 04."""
    rejected = SupervisorReview(
        conflict_id=STORM_CONFLICT.conflict_id, decision="rejected", reason="Still in WX1"
    )
    new_conflict = ClassifiedConflict.from_detection(
        HEAD_ON.model_copy(update={"aircraft_2": "AC3"}), [MEDEVAC]
    )  # created by the manoeuvre, not in 02
    decision = ValidationDecision.from_review(
        rejected, CLIMB_INTO_STORM, [STORM_CONFLICT, new_conflict], STORM_CONFLICT
    )
    assert decision.conflict == STORM_CONFLICT
    assert decision.manoeuvre == CLIMB_INTO_STORM
    assert decision.remaining_conflicts[1].movable_aircraft == ["AC3"]
    approved = SupervisorReview(conflict_id="AC1-AC2@112.5", decision="approved")
    assert ValidationDecision.from_review(approved, CLIMB, [], STORM_CONFLICT).conflict is None


@pytest.mark.parametrize(
    "update",
    [
        {"conflict": None},  # rejected without the conflict to solve again
        {"manoeuvre": CLIMB},  # manoeuvre of another conflict
        {"conflict": ClassifiedConflict.from_detection(HEAD_ON)},  # context of another conflict
    ],
)
def test_validation_decision_rejects_inconsistent_context(update):
    rejected = VALIDATION.decisions[1]
    with pytest.raises(ValidationError):
        ValidationDecision(**(rejected.model_dump() | update))


def test_options_are_checked_like_manoeuvres():
    with pytest.raises(ValidationError):
        ManoeuvreOption(**(CLIMB_OPTION.model_dump() | {"new_speed_kt": 470}))


def test_agents_of_tactical_resolution_write_no_numbers():
    """Review of #32: the options come only from the tool; agents refer to them by id."""
    assert set(ManoeuvreChoice.model_fields) == {"conflict_id", "option_id", "rationale"}
    assert set(ConflictBrief.model_fields) == {
        "conflict_id",
        "shortlisted_option_ids",
        "feedback",
        "notes",
    }


def test_code_builds_the_manoeuvre_from_the_chosen_option():
    manoeuvre = Manoeuvre.from_choice(CHOICE, OPTIONS)
    assert manoeuvre.modified_flight_plan == CLIMB_OPTION.modified_flight_plan
    assert manoeuvre.new_cruise_altitude_ft == 32000
    assert (manoeuvre.option_id, manoeuvre.rationale) == (CHOICE.option_id, CHOICE.rationale)


@pytest.mark.parametrize(
    "update",
    [
        {"option_id": "AC1-AC2@112.5/9"},  # the tool did not produce it
        {"conflict_id": "AC1-AC2@337.5"},  # option of another conflict
    ],
)
def test_choice_of_an_unknown_option_is_refused(update):
    with pytest.raises(ValueError):
        Manoeuvre.from_choice(CHOICE.model_copy(update=update), OPTIONS)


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
        SupervisorReview(conflict_id="x", decision="rejected")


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
    read_output(tmp_path / AIRSPACE_CONSTRAINTS_FILE, AirspaceConstraintsOutput)
    if surveillance.has_conflicts:
        tactical = read_output(tmp_path / TACTICAL_RESOLUTION_FILE, TacticalOutput)
        validation = read_output(tmp_path / SAFETY_VALIDATION_FILE, SafetyValidationOutput)
        ids = [c.conflict_id for c in surveillance.conflicts]
        assert [m.conflict_id for m in tactical.manoeuvres] == ids
        assert [d.conflict_id for d in validation.decisions] == ids
    else:
        assert not (tmp_path / TACTICAL_RESOLUTION_FILE).exists()
        assert not (tmp_path / SAFETY_VALIDATION_FILE).exists()


# Structured outputs written by a language model (rule 3: decisions only, no numbers).
LLM_OUTPUTS = [
    ScenarioCheck,
    TrajectoryCheck,
    PriorityAssignments,
    ConflictClassifications,
    OptionsBrief,
    ManoeuvreChoices,
    VerificationReport,
    SupervisorReviews,
    RadioMessages,
    ReportTexts,
]


def _leaf_types(annotation):
    args = get_args(annotation)
    if args:
        for arg in args:
            yield from _leaf_types(arg)
    elif isinstance(annotation, type) and issubclass(annotation, BaseModel):
        for field in annotation.model_fields.values():
            yield from _leaf_types(field.annotation)
    else:
        yield annotation


@pytest.mark.parametrize("model", LLM_OUTPUTS, ids=lambda m: m.__name__)
def test_llm_outputs_have_no_numbers(model):
    """Every number of the system comes from a tool or from code, never from an LLM output."""
    numeric = [
        t
        for t in _leaf_types(model)
        # In Python bool is a subclass of int, but yes or no is a decision, not a number.
        if isinstance(t, type) and issubclass(t, int | float) and t is not bool
    ]
    assert not numeric, f"{model.__name__} has numeric fields: {numeric}"


def test_code_applies_the_classification_of_the_analyst():
    surveillance = EXAMPLES[2]
    ids = [c.conflict_id for c in surveillance.conflicts][::-1]
    labels = ConflictClassifications(
        classifications=[
            ConflictClassification(conflict_id=i, conflict_type="crossing", severity="low")
            for i in ids
        ]
    )
    classified = surveillance.with_classifications(labels)
    assert [c.conflict_id for c in classified.conflicts] == ids  # reordered
    assert {(c.conflict_type, c.severity) for c in classified.conflicts} == {("crossing", "low")}
    by_id = {c.conflict_id: c for c in surveillance.conflicts}
    for c in classified.conflicts:  # the detector numbers are untouched
        assert c.aircraft_conflict == by_id[c.conflict_id].aircraft_conflict


def test_classification_must_cover_exactly_the_conflicts():
    labels = ConflictClassifications(
        classifications=[
            ConflictClassification(
                conflict_id="AC1-AC2@112.5", conflict_type="head_on", severity="low"
            )
        ]
    )
    with pytest.raises(ValueError):
        EXAMPLES[2].with_classifications(labels)  # AC2-WX1@300 is missing


def test_04_keeps_the_history_of_rejected_attempts():
    rejected = VALIDATION.decisions[1]
    history = rejected.attempts_so_far(iteration=1)
    assert history == [
        RejectedAttempt(
            iteration=1,
            manoeuvre=rejected.manoeuvre,
            reason=rejected.reason,
            suggestion=rejected.suggestion,
        )
    ]
    assert VALIDATION.decisions[0].attempts_so_far(iteration=1) == []  # approved


def test_tactical_output_has_one_plan_per_aircraft():
    """Safety Validation applies every manoeuvre: two plans for one aircraft would clash."""
    same_aircraft = CLIMB.model_copy(update={"conflict_id": "AC1-AC2@337.5"})
    assert len(TacticalOutput(manoeuvres=[CLIMB, same_aircraft]).manoeuvres) == 2
    descend = same_aircraft.model_copy(
        update={
            "new_cruise_altitude_ft": 28000,
            "modified_flight_plan": PLAN_AC2.model_copy(update={"cruise_altitude_ft": 28000}),
        }
    )
    with pytest.raises(ValidationError, match="two different flight plans for AC2"):
        TacticalOutput(manoeuvres=[CLIMB, descend])

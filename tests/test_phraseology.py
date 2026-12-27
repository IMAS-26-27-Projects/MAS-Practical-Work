"""Standard radio instructions: one test per template and explicit errors (issue #42)."""

import shutil
from pathlib import Path

import pytest

from atc_flow.main import ATCFlow
from atc_flow.models import (
    SAFETY_VALIDATION_FILE,
    SURVEILLANCE_FILE,
    Manoeuvre,
    SafetyValidationOutput,
    SurveillanceOutput,
    read_output,
    write_output,
)
from atc_flow.tools.conflict_detection import FlightPlan
from atc_flow.tools.phraseology import (
    TEMPLATES,
    PhraseologyError,
    PhraseologyTool,
    instruction_for,
    radio_instruction,
)

SCENARIOS = Path(__file__).resolve().parents[1] / "data" / "scenarios"

PLAN = FlightPlan(
    aircraft_id="AC1",
    route=["A", "B", "C", "D", "E"],
    departure_time_s=0,
    cruise_altitude_ft=30000,
)
SPEED_KT = 450


def manoeuvre(type_: str, **change) -> Manoeuvre:
    """A manoeuvre of AC1 whose modified plan matches the change."""
    plan = PLAN.model_copy(
        update={
            "route": change.get("new_route", PLAN.route),
            "cruise_altitude_ft": change.get("new_cruise_altitude_ft", PLAN.cruise_altitude_ft),
            "departure_time_s": PLAN.departure_time_s + change.get("delay_s", 0),
        }
    )
    return Manoeuvre(
        aircraft_id="AC1",
        type=type_,
        modified_flight_plan=plan,
        conflict_id="AC1-AC2@112.5",
        rationale="test",
        **change,
    )


# --------------------------------------------------------------------------- one per template


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (
            manoeuvre("level_change", new_cruise_altitude_ft=32000),
            "AC1, climb to flight level 320, due traffic",
        ),
        (
            manoeuvre("level_change", new_cruise_altitude_ft=28000),
            "AC1, descend to flight level 280, due traffic",
        ),
        (
            manoeuvre("speed_change", new_speed_kt=480),
            "AC1, increase speed to 480 knots, due traffic",
        ),
        (
            manoeuvre("speed_change", new_speed_kt=420),
            "AC1, reduce speed to 420 knots, due traffic",
        ),
        (
            manoeuvre("delay_or_hold", delay_s=300, hold_node="B"),
            "AC1, hold at B, expect further clearance in 5 minutes, due traffic",
        ),
        (
            manoeuvre("delay_or_hold", delay_s=600),
            "AC1, expect departure delay 10 minutes, due traffic",
        ),
        (
            manoeuvre("reroute", new_route=["A", "D", "E"]),
            "AC1, proceed direct D, due traffic",
        ),
        (
            manoeuvre("reroute", new_route=["A", "X", "Y", "E"]),
            "AC1, reroute via A X Y E, due traffic",
        ),
    ],
    ids=list(TEMPLATES),
)
def test_each_template(change, expected):
    assert instruction_for(change, PLAN, SPEED_KT, "traffic") == expected


def test_every_template_is_tested():
    """A new template must get its own case in test_each_template."""
    assert list(TEMPLATES) == [
        "climb",
        "descend",
        "increase_speed",
        "reduce_speed",
        "hold",
        "departure_delay",
        "proceed_direct",
        "reroute",
    ]


@pytest.mark.parametrize(
    ("reason", "words"),
    [
        ("traffic", "due traffic"),
        ("weather", "due weather"),
        ("restricted_area", "due restricted area"),
        ("airport", "due airport restrictions"),
    ],
)
def test_each_reason(reason, words):
    text = radio_instruction("climb", "AC2", reason, flight_level=320)
    assert text == f"AC2, climb to flight level 320, {words}"


def test_low_flight_level_has_three_digits_and_one_minute_is_singular():
    assert radio_instruction("descend", "AC1", "weather", flight_level=90) == (
        "AC1, descend to flight level 090, due weather"
    )
    assert radio_instruction("departure_delay", "AC1", "airport", minutes=1) == (
        "AC1, expect departure delay 1 minute, due airport restrictions"
    )


# --------------------------------------------------------------------------- explicit errors


@pytest.mark.parametrize(
    ("template", "reason", "params", "message"),
    [
        ("turn_left", "traffic", {"heading": 90}, "unknown template"),
        ("climb", "fuel", {"flight_level": 320}, "unknown reason"),
        ("climb", "traffic", {}, "climb needs flight_level"),
        ("hold", "traffic", {"waypoint": "B"}, "hold needs minutes"),
        ("climb", "traffic", {"flight_level": 320, "speed_kt": 450}, "does not take speed_kt"),
        ("climb", "traffic", {"flight_level": 325.5}, "whole number"),
        ("climb", "traffic", {"flight_level": "320"}, "whole number"),
        ("climb", "traffic", {"flight_level": 0}, "positive"),
        ("climb", "traffic", {"flight_level": 1000}, "above 999"),
        ("reduce_speed", "traffic", {"speed_kt": float("nan")}, "whole number"),
        ("proceed_direct", "traffic", {"waypoint": ""}, "non-empty id"),
        ("proceed_direct", "traffic", {"waypoint": "W P"}, "non-empty id"),
        ("reroute", "traffic", {"route": ["A"]}, "at least two waypoints"),
    ],
)
def test_invalid_input_is_an_explicit_error(template, reason, params, message):
    with pytest.raises(PhraseologyError, match=message):
        radio_instruction(template, "AC1", reason, **params)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (manoeuvre("level_change", new_cruise_altitude_ft=32050), "not a whole flight level"),
        (manoeuvre("level_change", new_cruise_altitude_ft=30000), "already at 30000 ft"),
        (manoeuvre("speed_change", new_speed_kt=450), "already at 450 knots"),
        (manoeuvre("speed_change", new_speed_kt=437.5), "whole number"),
        (manoeuvre("reroute", new_route=PLAN.route), "is its current route"),
    ],
)
def test_manoeuvre_without_a_standard_message_is_an_error(change, message):
    with pytest.raises(PhraseologyError, match=message):
        instruction_for(change, PLAN, SPEED_KT, "traffic")


def test_plan_of_another_aircraft_is_an_error():
    other = PLAN.model_copy(update={"aircraft_id": "AC9"})
    with pytest.raises(PhraseologyError, match="another aircraft"):
        instruction_for(manoeuvre("speed_change", new_speed_kt=420), other, SPEED_KT, "traffic")


@pytest.mark.parametrize(
    ("new_route", "expected"),
    [
        (["A", "C", "D", "E"], "proceed direct C"),  # one waypoint cut out
        (["A", "E"], "proceed direct E"),  # straight to the destination
        (["A", "C", "E"], "reroute via A C E"),  # two separate stretches cut out
        (["A", "B", "C", "D"], "reroute via A B C D"),  # another destination
        (["B", "C", "D", "E"], "reroute via B C D E"),  # another first waypoint
    ],
)
def test_proceed_direct_only_when_one_stretch_is_cut_out(new_route, expected):
    text = instruction_for(manoeuvre("reroute", new_route=new_route), PLAN, SPEED_KT, "weather")
    assert text == f"AC1, {expected}, due weather"


# --------------------------------------------------------------------------- CrewAI tool


@pytest.fixture(scope="module")
def sample_conflict(tmp_path_factory) -> Path:
    """Intermediate files of the flow on sample_conflict (no LLM), run once for the module.
    Tests that change a file work on a copy."""
    output_dir = tmp_path_factory.mktemp("sample_conflict")
    ATCFlow().kickoff(
        inputs={
            "scenario_dir": str(SCENARIOS / "sample_conflict"),
            "output_dir": str(output_dir),
        }
    )
    return output_dir


def test_tool_gives_the_worked_example_of_the_readme(sample_conflict):
    validation = read_output(sample_conflict / SAFETY_VALIDATION_FILE, SafetyValidationOutput)
    [decision] = validation.decisions
    text = PhraseologyTool().run(
        output_dir=str(sample_conflict), conflict_id=decision.conflict_id, reason="traffic"
    )
    assert text == "AC2, climb to flight level 320, due traffic"


def test_tool_rejects_an_unknown_conflict(sample_conflict):
    with pytest.raises(PhraseologyError, match="is not in 04"):
        PhraseologyTool().run(output_dir=str(sample_conflict), conflict_id="X", reason="traffic")


def test_tool_rejects_an_unknown_reason(sample_conflict):
    with pytest.raises(ValueError, match="reason"):
        PhraseologyTool().run(
            output_dir=str(sample_conflict), conflict_id="AC1-AC2@112.5", reason="fuel"
        )


def test_tool_gives_no_instruction_for_a_rejected_manoeuvre(sample_conflict, tmp_path):
    output_dir = shutil.copytree(sample_conflict, tmp_path / "output")
    path = output_dir / SAFETY_VALIDATION_FILE
    validation = read_output(path, SafetyValidationOutput)
    [conflict] = read_output(output_dir / SURVEILLANCE_FILE, SurveillanceOutput).conflicts
    rejected = validation.decisions[0].model_copy(
        update={"decision": "rejected", "reason": "forced", "conflict": conflict}
    )
    write_output(path, validation.model_copy(update={"decisions": [rejected]}))
    with pytest.raises(PhraseologyError, match="was rejected"):
        PhraseologyTool().run(
            output_dir=str(output_dir), conflict_id=rejected.conflict_id, reason="traffic"
        )

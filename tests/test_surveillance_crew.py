"""Surveillance crew (#45): guardrail, crew and flow. Only the llm test calls a model."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from atc_flow import main
from atc_flow.crews.surveillance_crew import surveillance_crew as module
from atc_flow.crews.surveillance_crew.surveillance_crew import (
    GUARDRAIL_RETRIES,
    SurveillanceCrew,
    check_classifications,
    classification_guardrail,
    classify_with_crew,
    run_surveillance,
)
from atc_flow.main import ATCFlow
from atc_flow.models import (
    AIRSPACE_CONSTRAINTS_FILE,
    DATA_MANAGEMENT_FILE,
    AirspaceConstraintsOutput,
    ConflictClassification,
    ConflictClassifications,
    SurveillanceOutput,
    read_output,
    write_output,
)
from atc_flow.tools.conflict_tool import ConflictDetectionTool
from atc_flow.tools.data_management import prepare_scenario

SCENARIOS = Path(__file__).resolve().parents[1] / "data" / "scenarios"

# SeverityTool output for sample_conflict_2
EXPECTED = ConflictClassifications(
    classifications=[
        ConflictClassification(
            conflict_id="AC1-AC2@112.5", conflict_type="head_on", severity="critical"
        ),
        ConflictClassification(
            conflict_id="AC1-AC2@337.5", conflict_type="head_on", severity="high"
        ),
    ]
)


def answer(*entries):
    return ConflictClassifications(
        classifications=[
            ConflictClassification(conflict_id=i, conflict_type=t, severity=s)
            for i, t, s in entries
        ]
    )


def run(scenario: str | Path, output_dir: Path) -> ATCFlow:
    flow = ATCFlow()
    flow.kickoff(inputs={"scenario_dir": str(SCENARIOS / scenario), "output_dir": str(output_dir)})
    return flow


def write_inputs(scenario: str | Path, output_dir: Path) -> Path:
    """Write 01 and 01b like the first two steps of the flow."""
    write_output(output_dir / DATA_MANAGEMENT_FILE, prepare_scenario(SCENARIOS / scenario))
    write_output(output_dir / AIRSPACE_CONSTRAINTS_FILE, AirspaceConstraintsOutput())
    return output_dir


def scenario_with_extra_plan(tmp_path: Path, plan: dict) -> Path:
    """sample_conflict_2 with one more flight plan."""
    folder = tmp_path / "scenario"
    shutil.copytree(SCENARIOS / "sample_conflict_2", folder)
    plans = json.loads((folder / "flight_plans.json").read_text())
    (folder / "flight_plans.json").write_text(json.dumps([*plans, plan]))
    return folder


# Guardrail


def test_the_tool_output_is_a_valid_answer():
    assert check_classifications(EXPECTED, EXPECTED) == []


def test_the_analyst_may_change_severity_and_order():
    reordered = answer(
        ("AC1-AC2@337.5", "head_on", "critical"), ("AC1-AC2@112.5", "head_on", "critical")
    )
    assert check_classifications(reordered, EXPECTED) == []


def test_a_missing_conflict_is_rejected():
    (problem,) = check_classifications(answer(("AC1-AC2@112.5", "head_on", "high")), EXPECTED)
    assert problem == "missing conflicts: AC1-AC2@337.5"


def test_an_invented_conflict_is_rejected():
    invented = answer(*[(c.conflict_id, "head_on", "high") for c in EXPECTED.classifications])
    invented.classifications.append(
        ConflictClassification(conflict_id="AC1-AC3@50", conflict_type="crossing", severity="low")
    )
    (problem,) = check_classifications(invented, EXPECTED)
    assert problem == "unknown conflicts: AC1-AC3@50"


def test_a_repeated_conflict_is_rejected():
    repeated = answer(
        ("AC1-AC2@112.5", "head_on", "critical"),
        ("AC1-AC2@112.5", "head_on", "critical"),
        ("AC1-AC2@337.5", "head_on", "high"),
    )
    (problem,) = check_classifications(repeated, EXPECTED)
    assert problem == "repeated conflicts: AC1-AC2@112.5"


def test_the_type_given_by_the_geometry_cannot_change():
    changed = answer(
        ("AC1-AC2@112.5", "crossing", "critical"), ("AC1-AC2@337.5", "head_on", "high")
    )
    (problem,) = check_classifications(changed, EXPECTED)
    assert problem == "AC1-AC2@112.5 must stay head_on"


def test_severity_may_move_one_level_only():
    # high -> low is two levels
    lowered = answer(("AC1-AC2@112.5", "head_on", "critical"), ("AC1-AC2@337.5", "head_on", "low"))
    (problem,) = check_classifications(lowered, EXPECTED)
    assert problem == "AC1-AC2@337.5 severity must be one of medium, high, critical"


def test_a_critical_conflict_cannot_become_low():
    lowered = answer(("AC1-AC2@337.5", "head_on", "high"), ("AC1-AC2@112.5", "head_on", "low"))
    assert "AC1-AC2@112.5 severity must be one of high, critical" in check_classifications(
        lowered, EXPECTED
    )


def test_the_order_must_follow_the_severity():
    upside_down = answer(
        ("AC1-AC2@337.5", "head_on", "high"), ("AC1-AC2@112.5", "head_on", "critical")
    )
    (problem,) = check_classifications(upside_down, EXPECTED)
    assert problem == "order the conflicts by severity, critical first"


def test_guardrail_accepts_the_structured_output():
    output = SimpleNamespace(pydantic=EXPECTED, raw="")
    assert classification_guardrail(EXPECTED)(output) == (True, EXPECTED)


def test_guardrail_reads_the_raw_json_when_there_is_no_structured_output():
    output = SimpleNamespace(pydantic=None, raw=EXPECTED.model_dump_json())
    ok, value = classification_guardrail(EXPECTED)(output)
    assert ok and value == EXPECTED


def test_guardrail_tells_the_agent_what_to_fix():
    wrong = answer(("AC1-AC2@112.5", "head_on", "critical"))
    ok, message = classification_guardrail(EXPECTED)(SimpleNamespace(pydantic=wrong, raw=""))
    assert not ok and message.startswith("Fix:") and "AC1-AC2@337.5" in message


def test_guardrail_rejects_text_that_is_not_json():
    ok, message = classification_guardrail(EXPECTED)(SimpleNamespace(pydantic=None, raw="done"))
    assert not ok and "not valid JSON" in message


# Crew


def test_each_agent_has_its_tool():
    controller, analyst = SurveillanceCrew().crew().agents
    assert [t.name for t in controller.tools] == ["conflict_detection"]
    assert [t.name for t in analyst.tools] == ["conflict_severity"]


def test_the_analyst_reads_the_controller_report():
    detect, prioritise = SurveillanceCrew().crew().tasks
    assert prioritise.context == [detect]


def test_guardrail_only_with_the_expected_conflicts():
    with pytest.warns(UserWarning, match="not checked"):
        assert SurveillanceCrew().crew().tasks[-1].guardrail is None
    prioritise = SurveillanceCrew(EXPECTED).crew().tasks[-1]
    assert prioritise.guardrail is not None
    assert prioritise.guardrail_max_retries == GUARDRAIL_RETRIES


class FakeCrew:
    """Replaces SurveillanceCrew: keeps the kickoff inputs, returns a fixed result."""

    def __init__(self, result):
        self.result, self.inputs = result, None

    def __call__(self, expected):
        return self

    def crew(self):
        return self

    def kickoff(self, inputs):
        self.inputs = inputs
        return self.result


def test_classify_with_crew_returns_the_analyst_answer(monkeypatch):
    reordered = answer(
        ("AC1-AC2@337.5", "head_on", "critical"), ("AC1-AC2@112.5", "head_on", "high")
    )
    fake = FakeCrew(SimpleNamespace(pydantic=reordered, raw=""))
    monkeypatch.setattr(module, "SurveillanceCrew", fake)
    assert classify_with_crew(EXPECTED, "scenario", "out") == reordered
    assert fake.inputs == {"scenario_dir": "scenario", "output_dir": "out"}


def test_classify_with_crew_never_returns_a_rejected_answer(monkeypatch):
    wrong = answer(("AC1-AC2@112.5", "head_on", "critical"))
    monkeypatch.setattr(module, "SurveillanceCrew", FakeCrew(SimpleNamespace(pydantic=wrong)))
    with pytest.raises(ValueError, match="Analyst answer rejected"):
        classify_with_crew(EXPECTED, "scenario", "out")


# Detection tool


def test_the_tool_skips_a_plan_rejected_by_data_management(tmp_path):
    scenario = scenario_with_extra_plan(tmp_path, {"aircraft_id": "AC1", "route": ["A", "B"]})
    output = write_inputs(scenario, tmp_path / "out")
    found = json.loads(ConflictDetectionTool().run(output_dir=str(output)))
    assert [c["conflict_id"] for c in found["conflicts"]] == ["AC1-AC2@112.5", "AC1-AC2@337.5"]
    assert [p["aircraft_id"] for p in found["rejected_plans"]] == ["AC1"]


def test_the_tool_sees_the_same_conflicts_as_02(tmp_path):
    second = {"aircraft_id": "AC1", "route": ["A", "B"], "departure_time_s": 0.0}
    scenario = scenario_with_extra_plan(tmp_path, {**second, "cruise_altitude_ft": 34000})
    output = write_inputs(scenario, tmp_path / "out")
    found = json.loads(ConflictDetectionTool().run(output_dir=str(output)))
    surveillance = run_surveillance(output, use_crew=False)
    assert [c["conflict_id"] for c in found["conflicts"]] == [
        c.conflict_id for c in surveillance.conflicts
    ]
    assert len(found["conflicts"]) == 2


def test_the_tool_does_not_classify(tmp_path):
    output = write_inputs("sample_conflict_2", tmp_path)
    (conflict, _) = json.loads(ConflictDetectionTool().run(output_dir=str(output)))["conflicts"]
    assert "severity" not in conflict and "conflict_type" not in conflict


# run_surveillance


def test_run_surveillance_writes_02_from_the_files(tmp_path):
    output = write_inputs("sample_conflict_2", tmp_path)
    surveillance = run_surveillance(output, use_crew=False)
    assert read_output(tmp_path / "02_surveillance.json", SurveillanceOutput) == surveillance
    assert surveillance.classified_by == "code" and surveillance.crew_error is None


def test_a_failing_crew_falls_back_to_the_tool(tmp_path, monkeypatch, caplog):
    def unreachable(*args):
        raise ConnectionError("LLM server unreachable")

    monkeypatch.setattr(module, "classify_with_crew", unreachable)
    surveillance = run_surveillance(write_inputs("sample_conflict_2", tmp_path))
    assert surveillance.classified_by == "fallback"
    assert surveillance.crew_error == "ConnectionError: LLM server unreachable"
    assert [(c.conflict_id, c.severity) for c in surveillance.conflicts] == [
        (c.conflict_id, c.severity) for c in EXPECTED.classifications
    ]
    assert "using the tool classification" in caplog.text


# Flow


def test_without_atc_use_llm_the_flow_does_not_call_the_crew(tmp_path, monkeypatch):
    def fail(*args):
        raise AssertionError("the crew must not run without ATC_USE_LLM")

    monkeypatch.setattr(module, "classify_with_crew", fail)
    run("sample_conflict_2", tmp_path)
    surveillance = read_output(tmp_path / "02_surveillance.json", SurveillanceOutput)
    assert surveillance.conflicts and surveillance.classified_by == "code"


@pytest.mark.usefixtures(
    "data_by_code",
    "airspace_constraints_by_code",
    "tactical_by_code",
    "safety_by_code",
    "reporting_by_code",
)
def test_with_atc_use_llm_02_has_the_crew_classification(tmp_path, monkeypatch):
    calls = []

    def crew(expected, scenario_dir, output_dir):
        calls.append((expected, scenario_dir, output_dir))
        assert (Path(output_dir) / "01b_airspace_constraints.json").exists()
        return answer(
            ("AC1-AC2@112.5", "head_on", "critical"), ("AC1-AC2@337.5", "head_on", "medium")
        )

    monkeypatch.setenv("ATC_USE_LLM", "true")
    monkeypatch.setattr(module, "classify_with_crew", crew)
    run("sample_conflict_2", tmp_path)

    ((expected, scenario_dir, output_dir),) = calls
    assert expected == EXPECTED
    assert (scenario_dir, output_dir) == (str(SCENARIOS / "sample_conflict_2"), str(tmp_path))
    surveillance = read_output(tmp_path / "02_surveillance.json", SurveillanceOutput)
    assert surveillance.classified_by == "crew"
    assert [(c.conflict_id, c.severity) for c in surveillance.conflicts] == [
        ("AC1-AC2@112.5", "critical"),
        ("AC1-AC2@337.5", "medium"),
    ]
    assert surveillance.conflicts[0].aircraft_conflict.time_s == 112.5  # from the detector


@pytest.mark.usefixtures(
    "data_by_code",
    "airspace_constraints_by_code",
    "tactical_by_code",
    "safety_by_code",
    "reporting_by_code",
)
def test_the_flow_reaches_the_report_when_the_crew_fails(tmp_path, monkeypatch):
    def rejected(*args):
        raise ValueError("Analyst answer rejected: missing conflicts\n  AC1-AC2@337.5\n# more")

    monkeypatch.setenv("ATC_USE_LLM", "true")
    monkeypatch.setattr(module, "classify_with_crew", rejected)
    run("sample_conflict_2", tmp_path)
    report = (tmp_path / "report.md").read_text()
    # Only the first line of the error, or it would break the list.
    error = "ValueError: Analyst answer rejected: missing conflicts"
    assert f"- Conflicts classified by: fallback (crew failed: {error})\n" in report


@pytest.mark.usefixtures(
    "data_by_code",
    "airspace_constraints_by_code",
    "reporting_by_code",
)
def test_no_conflicts_means_no_crew_call(tmp_path, monkeypatch):
    def fail(*args):
        raise AssertionError("nothing to classify: the crew must not run")

    monkeypatch.setenv("ATC_USE_LLM", "true")
    monkeypatch.setattr(module, "classify_with_crew", fail)
    flow = run("sample_no_conflict", tmp_path)
    assert flow.state.surveillance.conflicts == []


# With the real LLM


@pytest.mark.llm
@pytest.mark.usefixtures(
    "data_by_code",
    "airspace_constraints_by_code",
    "tactical_by_code",
    "safety_by_code",
    "reporting_by_code",
)
@pytest.mark.parametrize("scenario", ["sample_conflict", "sample_conflict_2"])
def test_crew_with_the_real_llm(tmp_path, monkeypatch, scenario):
    monkeypatch.setenv("ATC_USE_LLM", "true")
    flow = run(scenario, tmp_path)
    surveillance = read_output(tmp_path / "02_surveillance.json", SurveillanceOutput)
    assert surveillance.classified_by == "crew", surveillance.crew_error
    assert surveillance.conflicts
    assert all(c.conflict_type and c.severity for c in surveillance.conflicts)
    assert flow.state.routes[0] == main.CONFLICTS

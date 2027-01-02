"""Safety Validation crew (#47): facts, guardrails, crew and flow. Only llm tests call a model."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from crewai import BaseLLM

from atc_flow import main
from atc_flow.crews.guardrails import GUARDRAIL_RETRIES, make_guardrail
from atc_flow.crews.safety_validation_crew import run_safety_crew
from atc_flow.crews.safety_validation_crew import safety_validation_crew as module
from atc_flow.crews.safety_validation_crew.safety_validation_crew import (
    SafetyValidationCrew,
    check_report,
    check_reviews,
)
from atc_flow.main import ALL_APPROVED, CONFLICTS, FLAGGED, RETRY, ATCFlow
from atc_flow.models import (
    AIRSPACE_CONSTRAINTS_FILE,
    DATA_MANAGEMENT_FILE,
    SAFETY_VALIDATION_FILE,
    SURVEILLANCE_FILE,
    TACTICAL_RESOLUTION_FILE,
    AirspaceConstraintsOutput,
    ConstraintZone,
    DataManagementOutput,
    Manoeuvre,
    ManoeuvreVerification,
    NodeArea,
    SafetyValidationOutput,
    SupervisorReview,
    SupervisorReviews,
    SurveillanceOutput,
    TacticalOutput,
    TimeWindow,
    VerificationReport,
    read_output,
    write_output,
)
from atc_flow.tools.manoeuvres import (
    best_manoeuvres,
    load_situation,
    resolution_options,
    tactical_output,
)
from atc_flow.tools.severity import detect_with_context, load_inputs
from atc_flow.tools.validation import (
    ManoeuvreCheckTool,
    ManoeuvreSeverityTool,
    load_validation_case,
)

SCENARIOS = Path(__file__).resolve().parents[1] / "data" / "scenarios"
FIRST, SECOND = "AC1-AC2@112.5", "AC1-AC2@337.5"


def run(scenario: str | Path, output_dir: Path) -> ATCFlow:
    flow = ATCFlow()
    flow.kickoff(inputs={"scenario_dir": str(SCENARIOS / scenario), "output_dir": str(output_dir)})
    return flow


def approve(conflict_id: str) -> SupervisorReview:
    return SupervisorReview(conflict_id=conflict_id, decision="approved", reason="No conflict.")


def reject(conflict_id: str, suggestion: str | None = "Descend instead") -> SupervisorReview:
    return SupervisorReview(
        conflict_id=conflict_id, decision="rejected", reason="Unsafe.", suggestion=suggestion
    )


def reviews(*entries: SupervisorReview) -> SupervisorReviews:
    return SupervisorReviews(reviews=list(entries))


def report(**remaining: list[str]) -> VerificationReport:
    ids = {"first": FIRST, "second": SECOND}
    return VerificationReport(
        checks=[
            ManoeuvreVerification(conflict_id=ids[k], remaining_conflicts=v)
            for k, v in remaining.items()
        ]
    )


def propose(folder: Path, *moves: tuple[str, str]) -> None:
    """Write 03 with the options (conflict id, manoeuvre), e.g. (FIRST, "AC1-FL310")."""
    options = resolution_options(load_situation(folder / SURVEILLANCE_FILE))
    chosen = []
    for conflict_id, move in moves:
        option = options.option(conflict_id, f"{conflict_id}/{move}")
        chosen.append(
            Manoeuvre(
                **option.model_dump(exclude={"option_id", "conflict_free", "remaining_conflicts"}),
                conflict_id=conflict_id,
                option_id=option.option_id,
                rationale="r",
            )
        )
    write_output(folder / TACTICAL_RESOLUTION_FILE, TacticalOutput(manoeuvres=chosen))


@pytest.fixture(scope="module")
def solved(tmp_path_factory) -> Path:
    """sample_conflict_2 after the first attempt: AC1 to FL320 solves both conflicts."""
    folder = tmp_path_factory.mktemp("solved")
    run("sample_conflict_2", folder)
    (folder / SAFETY_VALIDATION_FILE).unlink()
    return folder


@pytest.fixture
def safe(solved, tmp_path) -> Path:
    return Path(shutil.copytree(solved, tmp_path / "safe"))


@pytest.fixture
def unsafe(solved, tmp_path) -> Path:
    """AC1 to FL310 for both conflicts: too close to AC2 at FL300."""
    folder = Path(shutil.copytree(solved, tmp_path / "unsafe"))
    propose(folder, (FIRST, "AC1-FL310"), (SECOND, "AC1-FL310"))
    return folder


@pytest.fixture
def retry(tmp_path, monkeypatch) -> Path:
    """Second attempt on sample_conflict_2: SECOND was approved with AC1 and FIRST is new."""
    folder = tmp_path / "retry"

    def reject_the_first(tactical, remaining):
        return reviews(reject(FIRST), approve(SECOND))

    with monkeypatch.context() as patch:
        patch.setattr(main, "review_manoeuvres", reject_the_first)
        patch.setattr(main, "MAX_RETRIES", 0)
        run("sample_conflict_2", folder)
    source = folder / SAFETY_VALIDATION_FILE
    write_output(
        folder / TACTICAL_RESOLUTION_FILE,
        tactical_output(source, best_manoeuvres(load_situation(source))),
    )
    return folder


# --------------------------------------------------------------------------- facts


def test_remaining_conflicts_come_from_the_detector(safe, unsafe):
    assert load_validation_case(safe).remaining == {FIRST: [], SECOND: []}
    case = load_validation_case(unsafe)
    assert {k: [c.conflict_id for c in v] for k, v in case.remaining.items()} == {
        FIRST: [FIRST, SECOND],
        SECOND: [FIRST, SECOND],
    }
    assert all(c.severity for c in case.remaining[FIRST])


def test_manoeuvres_are_checked_together(solved, tmp_path):
    """Each climb is conflict-free alone; both to FL320 keep the two aircraft at one level."""
    folder = Path(shutil.copytree(solved, tmp_path / "both"))
    propose(folder, (FIRST, "AC1-FL320"), (SECOND, "AC2-FL320"))
    case = load_validation_case(folder)
    assert case.remaining[FIRST] and case.remaining[SECOND]


def test_a_manoeuvre_is_responsible_for_a_conflict_between_other_flights(tmp_path):
    """One arrival per hour at the airport. AC2 is delayed because it lands 50 minutes after AC1,
    and then AC3, which nobody moves, lands less than one hour after AC2."""
    run("sample_conflict", tmp_path)
    data = read_output(tmp_path / DATA_MANAGEMENT_FILE, DataManagementOutput)
    plan, aircraft = data.flight_plans[0], data.aircraft[0]
    priority = data.priorities[0]
    departures = {"AC1": 0, "AC2": 50 * 60, "AC3": 115 * 60}
    data = data.model_copy(
        update={
            "aircraft": [aircraft.model_copy(update={"id": a}) for a in departures],
            "flight_plans": [
                plan.model_copy(
                    update={
                        "aircraft_id": a,
                        "departure_time_s": t,
                        "cruise_altitude_ft": 30000 + 2000 * i,
                    }
                )
                for i, (a, t) in enumerate(departures.items())
            ],
            "priorities": [priority.model_copy(update={"aircraft_id": a}) for a in departures],
        }
    )
    airport = ConstraintZone(
        zone_id="APT",
        source="airport",
        type="reduced_capacity",
        severity="medium",
        geometry=NodeArea(node_id=plan.route[-1]),
        time_windows=[TimeWindow(start_s=0, end_s=20000)],
        max_movements_per_hour=1,
        affected_movements="arrivals",
        description="Reduced capacity",
    )
    write_output(tmp_path / DATA_MANAGEMENT_FILE, data)
    write_output(tmp_path / AIRSPACE_CONSTRAINTS_FILE, AirspaceConstraintsOutput(zones=[airport]))
    found = detect_with_context(*load_inputs(tmp_path))
    write_output(tmp_path / SURVEILLANCE_FILE, found)
    (conflict,) = found.conflicts
    assert conflict.aircraft == ["AC2"]

    propose(tmp_path, (conflict.conflict_id, "AC2-delay-15min"))
    case = load_validation_case(tmp_path)
    (left,) = case.remaining[conflict.conflict_id]
    assert left.aircraft == ["AC3"]
    output = case.output(main.review_manoeuvres(case.tactical, case.remaining))
    assert output.rejected_conflict_ids == [conflict.conflict_id]

    # AC3 also climbs, for another reason: the delay of AC2 is still the cause, not the climb.
    file = tmp_path / TACTICAL_RESOLUTION_FILE
    (delay,) = read_output(file, TacticalOutput).manoeuvres
    own = data.flight_plans[2]
    climb = Manoeuvre(
        aircraft_id="AC3",
        type="level_change",
        new_cruise_altitude_ft=own.cruise_altitude_ft + 2000,
        modified_flight_plan=own.model_copy(
            update={"cruise_altitude_ft": own.cruise_altitude_ft + 2000}
        ),
        conflict_id="AC3-AC4@1",
        rationale="r",
    )
    write_output(file, TacticalOutput(manoeuvres=[delay, climb]))
    remaining = load_validation_case(tmp_path).remaining
    assert [c.aircraft for c in remaining[conflict.conflict_id]] == [["AC3"]]
    assert remaining["AC3-AC4@1"] == []


def test_an_old_04_is_ignored_on_the_first_attempt(safe):
    write_output(safe / SAFETY_VALIDATION_FILE, SafetyValidationOutput(iteration=2))
    case = load_validation_case(safe)
    assert (case.attempts, case.kept) == ({}, frozenset())


def test_a_retry_needs_the_04_of_the_previous_attempt(retry):
    assert load_validation_case(retry).kept == {SECOND}
    write_output(retry / SAFETY_VALIDATION_FILE, SafetyValidationOutput(iteration=1))
    with pytest.raises(ValueError, match="must be the one of the previous attempt"):
        load_validation_case(retry)


# --------------------------------------------------------------------------- tools


def test_the_tools_take_no_file_from_the_agent(unsafe):
    checked = json.loads(ManoeuvreCheckTool(folder=str(unsafe)).run(output_dir="elsewhere"))
    assert [c["conflict_id"] for c in checked] == [FIRST, SECOND]
    (left, _) = checked[0]["remaining_conflicts"]
    assert left["aircraft_conflict"]["vertical_distance_ft"] == 1000
    for tool in (ManoeuvreCheckTool, ManoeuvreSeverityTool):
        assert tool(folder="x").args_schema.model_fields == {}


def test_the_supervisor_sees_the_history(retry):
    first = next(
        e
        for e in json.loads(ManoeuvreSeverityTool(folder=str(retry)).run())
        if e["conflict_id"] == FIRST
    )
    assert first["already_approved"] is False
    assert first["earlier_rejections"][0]["reason"] == "Unsafe."
    assert first["moves_priority_flight"] is False


# --------------------------------------------------------------------------- guardrails


def test_valid_answers(safe, unsafe):
    good, bad = load_validation_case(safe), load_validation_case(unsafe)
    assert check_report(report(first=[], second=[]), good) == []
    assert check_report(report(first=[SECOND, FIRST], second=[FIRST, SECOND]), bad) == []
    assert check_reviews(reviews(approve(FIRST), approve(SECOND)), good) == []
    assert check_reviews(reviews(reject(FIRST), reject(SECOND)), bad) == []


def test_the_report_must_match_the_detector(unsafe):
    case = load_validation_case(unsafe)
    (problem,) = check_report(report(first=[], second=[FIRST, SECOND]), case)
    assert problem == (
        f"after the manoeuvre for {FIRST} the tool finds {FIRST}, {SECOND}, not no conflict"
    )
    (problem,) = check_report(report(first=[FIRST, SECOND]), case)
    assert problem == f"missing conflicts: {SECOND}"


def test_an_unsafe_manoeuvre_cannot_be_approved(unsafe):
    problems = check_reviews(reviews(approve(FIRST), reject(SECOND)), load_validation_case(unsafe))
    assert problems == [f"{FIRST} cannot be approved: the detector still finds {FIRST}, {SECOND}"]


@pytest.mark.parametrize(
    ("answer", "problem"),
    [
        ([approve(FIRST)], f"missing conflicts: {SECOND}"),
        ([approve(FIRST), approve(SECOND), approve("X")], "unknown conflicts: X"),
        ([approve(FIRST), approve(FIRST), approve(SECOND)], f"repeated conflicts: {FIRST}"),
        (
            [reject(FIRST), approve(SECOND)],
            f"{FIRST} and {SECOND} are solved with the same manoeuvre of AC1: approve both or "
            "reject both",
        ),
    ],
)
def test_wrong_reviews_are_explained(safe, answer, problem):
    assert check_reviews(reviews(*answer), load_validation_case(safe)) == [problem]


def test_a_safe_manoeuvre_may_be_rejected_with_a_suggestion(safe):
    case = load_validation_case(safe)
    assert check_reviews(reviews(reject(FIRST), reject(SECOND)), case) == []
    problems = check_reviews(reviews(reject(FIRST, None), reject(SECOND, " ")), case)
    assert problems == [f"{i} is rejected without a suggestion" for i in (FIRST, SECOND)]


def test_an_approved_manoeuvre_that_is_still_safe_stays_approved(retry):
    case = load_validation_case(retry)
    assert case.remaining == {SECOND: [], FIRST: []}
    (problem,) = check_reviews(reviews(approve(FIRST), reject(SECOND)), case)
    assert problem.startswith(f"{SECOND} was approved in the previous attempt")
    assert check_reviews(reviews(reject(FIRST), approve(SECOND)), case) == []


def test_a_rejection_without_a_reason_goes_back_to_the_agent(safe):
    guardrail = make_guardrail(SupervisorReviews, check_reviews, load_validation_case(safe))
    raw = json.dumps({"reviews": [{"conflict_id": FIRST, "decision": "rejected"}]})
    ok, message = guardrail(SimpleNamespace(raw=raw))
    assert not ok and "a rejected manoeuvre needs a reason" in message


# --------------------------------------------------------------------------- crew


class ScriptedLLM(BaseLLM):
    """Answers with the given texts, in order, and keeps the prompts."""

    answers: list[str] = []
    prompts: list[str] = []

    def call(self, messages, *args, **kwargs):
        self.prompts.append(messages if isinstance(messages, str) else json.dumps(messages))
        return self.answers.pop(0)


@pytest.fixture
def scripted(monkeypatch):
    def use(*answers) -> ScriptedLLM:
        texts = [a if isinstance(a, str) else final(a) for a in answers]
        llm = ScriptedLLM(model="scripted", answers=texts, prompts=[])
        monkeypatch.setattr(module, "get_llm", lambda: llm)
        return llm

    return use


def final(answer) -> str:
    return f"Thought: I know the answer\nFinal Answer: {answer.model_dump_json()}"


def call_tool(name: str) -> str:
    return f"Thought: I need the evidence\nAction: {name}\nAction Input: {{}}"


def test_each_agent_has_its_tool():
    officer, supervisor = SafetyValidationCrew().crew().agents
    assert [t.name for t in officer.tools] == ["conflict_detection"]
    assert [t.name for t in supervisor.tools] == ["conflict_severity"]
    verify, review = SafetyValidationCrew().crew().tasks
    assert review.context == [verify]


def test_the_guardrails_are_on_with_the_case(safe):
    for task in SafetyValidationCrew(load_validation_case(safe), safe).crew().tasks:
        assert task.guardrail is not None
        assert task.guardrail_max_retries == GUARDRAIL_RETRIES


def test_the_crew_corrects_an_unsafe_approval_and_writes_04(unsafe, scripted):
    """The real CrewAI crew: both tools, a wrong approval, the corrected one."""
    left = [FIRST, SECOND]
    llm = scripted(
        call_tool("conflict_detection"),
        report(first=left, second=left),
        call_tool("conflict_severity"),
        reviews(approve(FIRST), approve(SECOND)),
        reviews(reject(SECOND), reject(FIRST)),
    )
    output = run_safety_crew(unsafe)
    assert llm.answers == []
    assert "cannot be approved" in llm.prompts[-1]
    assert read_output(unsafe / SAFETY_VALIDATION_FILE, SafetyValidationOutput) == output
    assert output.rejected_conflict_ids == [FIRST, SECOND]  # the order of 03
    decision = output.decisions[0]
    assert decision.suggestion == "Descend instead"
    assert decision.conflict.aircraft_conflict is not None  # copied by code from 02
    assert [c.conflict_id for c in decision.remaining_conflicts] == left


def test_an_answer_without_the_tool_is_rejected(safe, scripted):
    """Even if it is right: "no conflict remains" must come from the detector, not from luck."""
    verified, approved = report(first=[], second=[]), reviews(approve(FIRST), approve(SECOND))
    llm = scripted(
        verified,
        call_tool("conflict_detection"),
        verified,
        approved,
        call_tool("conflict_severity"),
        approved,
    )
    assert run_safety_crew(safe).all_approved
    assert llm.answers == []
    assert "call the conflict_detection tool" in llm.prompts[1]
    assert "call the conflict_severity tool" in llm.prompts[4]


def test_the_crew_never_writes_an_unsafe_approval(unsafe, scripted):
    left = [FIRST, SECOND]
    wrong = reviews(approve(FIRST), approve(SECOND))
    detect, context = call_tool("conflict_detection"), call_tool("conflict_severity")
    scripted(detect, report(first=left, second=left), context, *[wrong] * (GUARDRAIL_RETRIES + 1))
    with pytest.raises(Exception, match="guardrail validation"):
        run_safety_crew(unsafe)
    assert not (unsafe / SAFETY_VALIDATION_FILE).exists()


# --------------------------------------------------------------------------- flow


def test_without_atc_use_llm_the_flow_does_not_call_the_crew(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "run_safety_crew", lambda folder: pytest.fail("LLM called"))
    assert run("sample_conflict", tmp_path).state.routes == [CONFLICTS, ALL_APPROVED]


@pytest.mark.usefixtures(
    "data_by_code",
    "airspace_constraints_by_code",
    "surveillance_by_code",
    "tactical_by_code",
    "reporting_by_code",
)
def test_the_rejection_of_the_crew_starts_a_retry(tmp_path, monkeypatch, scripted):
    """The supervisor rejects a safe climb with a reason, and accepts the next manoeuvre."""
    monkeypatch.setenv("ATC_USE_LLM", "true")
    llm = scripted(
        call_tool("conflict_detection"),
        report(first=[]),
        call_tool("conflict_severity"),
        reviews(reject(FIRST)),
        call_tool("conflict_detection"),
        report(first=[]),
        call_tool("conflict_severity"),
        reviews(approve(FIRST)),
    )
    flow = run("sample_conflict", tmp_path)
    assert flow.state.routes == [CONFLICTS, RETRY, ALL_APPROVED]
    assert flow.state.fallback_steps == [] and llm.answers == []
    assert "earlier_rejections" in llm.prompts[-1] and "Unsafe." in llm.prompts[-1]
    (decision,) = flow.state.validation.decisions
    assert [a.reason for a in decision.earlier_attempts] == ["Unsafe."]


@pytest.mark.usefixtures(
    "data_by_code",
    "airspace_constraints_by_code",
    "surveillance_by_code",
    "tactical_by_code",
    "reporting_by_code",
)
def test_if_the_llm_fails_the_flow_decides_without_it_and_says_so(tmp_path, monkeypatch):
    def fail(folder):
        raise ConnectionError("LLM unreachable\nsecond line")

    monkeypatch.setenv("ATC_USE_LLM", "true")
    monkeypatch.setattr(main, "run_safety_crew", fail)
    flow = run("sample_conflict", tmp_path)
    assert flow.state.routes == [CONFLICTS, ALL_APPROVED]
    step = "safety_validation, attempt 1: ConnectionError: LLM unreachable"
    assert flow.state.fallback_steps == [step]
    assert f"- LLM failed, decided by code: {step}\n" in (tmp_path / "report.md").read_text()


@pytest.mark.usefixtures(
    "data_by_code",
    "airspace_constraints_by_code",
    "surveillance_by_code",
    "reporting_by_code",
)
def test_without_manoeuvres_the_llm_is_not_called(tmp_path, monkeypatch, scripted):
    """Neither flight may be moved: 04 only has the unsolved conflict."""
    scenario = shutil.copytree(SCENARIOS / "sample_conflict", tmp_path / "ambulances")
    aircraft = json.loads((scenario / "aircraft.json").read_text())
    for record in aircraft:
        record["status"] = "STS/MEDEVAC"
    (scenario / "aircraft.json").write_text(json.dumps(aircraft))
    monkeypatch.setenv("ATC_USE_LLM", "true")
    llm = scripted()
    flow = run(scenario, tmp_path / "out")
    assert flow.state.routes == [CONFLICTS, FLAGGED]
    assert [u.conflict_id for u in flow.state.validation.unsolved] == [FIRST]
    assert llm.prompts == [] and flow.state.fallback_steps == []


# --------------------------------------------------------------------------- with the real LLM


@pytest.mark.llm
@pytest.mark.parametrize("scenario", ["sample_conflict", "sample_conflict_2"])
def test_the_real_llm_approves_safe_manoeuvres(tmp_path, scenario):
    run(scenario, tmp_path)  # without the LLM: writes the input files
    (tmp_path / SAFETY_VALIDATION_FILE).unlink()
    output = run_safety_crew(tmp_path)
    assert read_output(tmp_path / SAFETY_VALIDATION_FILE, SafetyValidationOutput) == output
    conflicts = read_output(tmp_path / SURVEILLANCE_FILE, SurveillanceOutput).conflicts
    assert len(output.decisions) == len(conflicts)
    assert output.all_approved


@pytest.mark.llm
def test_the_real_llm_rejects_unsafe_manoeuvres(unsafe):
    output = run_safety_crew(unsafe)
    assert output.rejected_conflict_ids == [FIRST, SECOND]
    assert all(d.reason and d.suggestion for d in output.decisions)


@pytest.mark.llm
def test_the_whole_loop_with_the_real_llm(tmp_path, monkeypatch):
    """The four crews that are ready, on the scenario with two conflicts."""
    monkeypatch.setenv("ATC_USE_LLM", "true")
    flow = run("sample_conflict_2", tmp_path)
    assert flow.state.fallback_steps == []
    assert flow.state.routes[-1] == ALL_APPROVED

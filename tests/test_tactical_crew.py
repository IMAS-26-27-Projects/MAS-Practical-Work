"""Tactical Resolution crew (#46): guardrails, crew and flow. Only the llm tests call a model."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from crewai import BaseLLM

from atc_flow import main
from atc_flow.crews.tactical_resolution_crew import run_tactical_crew
from atc_flow.crews.tactical_resolution_crew import tactical_resolution_crew as module
from atc_flow.crews.tactical_resolution_crew.tactical_resolution_crew import (
    GUARDRAIL_RETRIES,
    TacticalResolutionCrew,
    check_brief,
    check_choices,
    make_guardrail,
)
from atc_flow.main import ALL_APPROVED, CONFLICTS, FLAGGED, RETRY, ATCFlow
from atc_flow.models import (
    SAFETY_VALIDATION_FILE,
    SURVEILLANCE_FILE,
    TACTICAL_RESOLUTION_FILE,
    ConflictBrief,
    ManoeuvreChoice,
    ManoeuvreChoices,
    OptionsBrief,
    SafetyValidationOutput,
    SupervisorReview,
    SupervisorReviews,
    TacticalOutput,
    read_output,
)
from atc_flow.tools.manoeuvres import (
    ResolutionOptionsTool,
    best_manoeuvres,
    load_situation,
    resolution_options,
)

SCENARIOS = Path(__file__).resolve().parents[1] / "data" / "scenarios"
FIRST, SECOND = "AC1-AC2@112.5", "AC1-AC2@337.5"


def run(scenario: str | Path, output_dir: Path) -> ATCFlow:
    flow = ATCFlow()
    flow.kickoff(inputs={"scenario_dir": str(SCENARIOS / scenario), "output_dir": str(output_dir)})
    return flow


def choose(*pairs: tuple[str, str]) -> ManoeuvreChoices:
    """Choices from (conflict id, manoeuvre), e.g. (FIRST, "AC2-FL320")."""
    return ManoeuvreChoices(
        choices=[
            ManoeuvreChoice(conflict_id=c, option_id=f"{c}/{m}", rationale="r") for c, m in pairs
        ]
    )


def brief(*pairs: tuple[str, list[str]]) -> OptionsBrief:
    return OptionsBrief(
        conflicts=[
            ConflictBrief(conflict_id=c, shortlisted_option_ids=[f"{c}/{m}" for m in ms])
            for c, ms in pairs
        ]
    )


def reject_first(times: int):
    """Stub of the ATC Supervisor: rejects FIRST during the first ``times`` attempts."""
    attempts = []

    def review(tactical, remaining):
        attempts.append(tactical)
        return SupervisorReviews(
            reviews=[
                SupervisorReview(
                    conflict_id=m.conflict_id,
                    decision="rejected",
                    reason="too close to the storm",
                    suggestion="descend",
                )
                if m.conflict_id == FIRST and len(attempts) <= times
                else SupervisorReview(conflict_id=m.conflict_id, decision="approved")
                for m in tactical.manoeuvres
            ]
        )

    return review


@pytest.fixture(scope="module")
def two_conflicts(tmp_path_factory) -> Path:
    """Output folder of the flow for sample_conflict_2: AC1 and AC2 meet twice."""
    folder = tmp_path_factory.mktemp("two")
    run("sample_conflict_2", folder)
    return folder


@pytest.fixture(scope="module")
def options(two_conflicts):
    return resolution_options(load_situation(two_conflicts / SURVEILLANCE_FILE))


@pytest.fixture
def retry_file(tmp_path, monkeypatch) -> Path:
    """04 after the first attempt on sample_conflict_2: FIRST rejected, SECOND approved."""
    monkeypatch.setattr(main, "review_manoeuvres", reject_first(99))
    monkeypatch.setattr(main, "MAX_RETRIES", 0)
    run("sample_conflict_2", tmp_path)
    return tmp_path / SAFETY_VALIDATION_FILE


# --------------------------------------------------------------------------- guardrails


def test_valid_answers(options):
    assert check_brief(brief((FIRST, ["AC1-FL320"]), (SECOND, ["AC2-FL320"])), options) == []
    assert check_choices(choose((FIRST, "AC1-FL320"), (SECOND, "AC1-FL320")), options) == []


@pytest.mark.parametrize(
    ("pairs", "problem"),
    [
        ([(FIRST, "AC1-FL320")], f"missing conflicts: {SECOND}"),
        (
            [(FIRST, "AC1-FL320"), (FIRST, "AC1-FL320"), (SECOND, "AC1-FL320")],
            f"repeated conflicts: {FIRST}",
        ),
        (
            [(FIRST, "AC1-FL320"), (SECOND, "AC1-FL320"), ("CONFLICT-001", "UP")],
            "unknown conflicts: CONFLICT-001",
        ),
        ([(FIRST, "AC1-FL999"), (SECOND, "AC1-FL320")], f"Valid ids are, for example: {FIRST}/"),
        ([(FIRST, "AC1-FL320"), (SECOND, "AC1-FL280")], "AC1 would get two flight plans"),
    ],
)
def test_wrong_choices_are_explained(options, pairs, problem):
    (message,) = check_choices(choose(*pairs), options)
    assert problem in message


def test_an_option_of_another_conflict_is_rejected(options):
    choices = choose((FIRST, "AC1-FL320"), (SECOND, "AC1-FL320"))
    choices.choices[1].option_id = f"{FIRST}/AC1-FL320"
    (message,) = check_choices(choices, options)
    assert f"is not an option of {SECOND}" in message


def test_the_brief_needs_an_option_per_conflict(options):
    (message,) = check_brief(brief((FIRST, ["AC1-FL320"]), (SECOND, [])), options)
    assert message == f"{SECOND} has options but none is shortlisted"


def test_the_brief_needs_a_conflict_free_option_if_there_is_one(options):
    """AC1 at FL310 is still too close to AC2 at FL300."""
    (message,) = check_brief(brief((FIRST, ["AC1-FL310"]), (SECOND, ["AC1-FL320"])), options)
    assert f"every option shortlisted for {FIRST} leaves conflicts" in message


def test_the_brief_must_allow_one_plan_per_aircraft(options):
    (message,) = check_brief(brief((FIRST, ["AC1-FL320"]), (SECOND, ["AC1-FL280"])), options)
    assert "an aircraft would always get two flight plans" in message


def test_the_controller_chooses_from_the_brief(options):
    shortlists = brief((FIRST, ["AC1-FL320"]), (SECOND, ["AC1-FL320"]))
    choices = choose((FIRST, "AC2-FL320"), (SECOND, "AC1-FL320"))
    (message,) = check_choices(choices, options, shortlists)
    assert message == (
        f"{FIRST}/AC2-FL320 is not in the brief. Shortlisted for {FIRST}: {FIRST}/AC1-FL320"
    )


def test_the_controller_takes_a_conflict_free_option_if_it_can(options):
    shortlists = brief((FIRST, ["AC1-FL310", "AC1-FL320"]), (SECOND, ["AC1-FL310", "AC1-FL320"]))
    good = choose((FIRST, "AC1-FL320"), (SECOND, "AC1-FL320"))
    assert check_choices(good, options, shortlists) == []
    bad = choose((FIRST, "AC1-FL310"), (SECOND, "AC1-FL310"))
    messages = check_choices(bad, options, shortlists)
    assert len(messages) == 2
    assert messages[0] == (
        f"{FIRST}/AC1-FL310 leaves conflicts. Shortlisted options that leave none: "
        f"{FIRST}/AC1-FL320"
    )


def test_an_option_that_leaves_conflicts_is_valid_when_nothing_better_fits(options):
    """Each conflict has a conflict-free option, but together they give AC1 two plans."""
    shortlists = brief((FIRST, ["AC1-FL310", "AC1-FL320"]), (SECOND, ["AC1-FL310", "AC1-FL280"]))
    assert check_brief(shortlists, options) == []
    choices = choose((FIRST, "AC1-FL310"), (SECOND, "AC1-FL310"))
    assert check_choices(choices, options, shortlists) == []


@pytest.mark.parametrize("text", ["{}", "```json\n{}\n```", "My decision:\n{}\nEnd."])
def test_guardrail_reads_the_json_of_the_answer(options, text):
    answer = choose((FIRST, "AC1-FL320"), (SECOND, "AC1-FL320"))
    raw = text.replace("{}", answer.model_dump_json())
    ok, value = make_guardrail(ManoeuvreChoices, check_choices, options)(SimpleNamespace(raw=raw))
    assert ok and ManoeuvreChoices.model_validate_json(value) == answer


def test_guardrail_tells_the_agent_what_to_fix(options):
    guardrail = make_guardrail(ManoeuvreChoices, check_choices, options)
    ok, message = guardrail(SimpleNamespace(raw=choose((FIRST, "AC1-FL320")).model_dump_json()))
    assert not ok and message == f"Fix: missing conflicts: {SECOND}"
    ok, message = guardrail(SimpleNamespace(raw="I would climb AC1"))
    assert not ok and "not a valid ManoeuvreChoices JSON" in message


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
        texts = [a if isinstance(a, str) else a.model_dump_json() for a in answers]
        llm = ScriptedLLM(model="scripted", answers=texts, prompts=[])
        monkeypatch.setattr(module, "get_llm", lambda: llm)
        return llm

    return use


def call_options_tool(**arguments) -> str:
    return (
        "Thought: I need the options\nAction: resolution_options\n"
        f"Action Input: {json.dumps(arguments)}"
    )


def final(answer) -> str:
    return f"Thought: I know the answer\nFinal Answer: {answer.model_dump_json()}"


def test_tools_and_guardrails():
    analyst, controller = TacticalResolutionCrew().crew().agents
    assert [t.name for t in analyst.tools] == ["resolution_options", "manoeuvre_simulator"]
    assert controller.tools == []  # it only decides
    assert all(t.guardrail is None for t in TacticalResolutionCrew().crew().tasks)


def test_the_guardrails_are_on_with_the_options(options):
    for task in TacticalResolutionCrew(options).crew().tasks:
        assert task.guardrail is not None
        assert task.guardrail_max_retries == GUARDRAIL_RETRIES


def test_the_crew_corrects_a_wrong_answer_and_writes_03(two_conflicts, tmp_path, scripted):
    """The real CrewAI crew: tool call, brief, a wrong choice, the corrected one."""
    folder = shutil.copytree(two_conflicts, tmp_path / "out")
    (folder / TACTICAL_RESOLUTION_FILE).unlink()
    source = folder / SURVEILLANCE_FILE
    llm = scripted(
        call_options_tool(),
        final(brief((FIRST, ["AC2-FL320"]), (SECOND, ["AC2-FL320"]))),
        final(choose((FIRST, "AC2-FL320"), (SECOND, "AC2-FL999"))),
        final(choose((SECOND, "AC2-FL320"), (FIRST, "AC2-FL320"))),
    )
    output = run_tactical_crew(source)
    assert llm.answers == []  # every answer was used
    assert "is not an option of" in llm.prompts[-1]  # the controller was told what was wrong
    assert read_output(folder / TACTICAL_RESOLUTION_FILE, TacticalOutput) == output
    assert [m.conflict_id for m in output.manoeuvres] == [FIRST, SECOND]
    assert {m.modified_flight_plan.cruise_altitude_ft for m in output.manoeuvres} == {32000}


def test_the_crew_checks_the_choice_against_the_brief(two_conflicts, tmp_path, scripted):
    """AC1 to FL320 is a valid option, but the analyst did not shortlist it."""
    folder = shutil.copytree(two_conflicts, tmp_path / "out")
    llm = scripted(
        final(brief((FIRST, ["AC2-FL320"]), (SECOND, ["AC2-FL320"]))),
        final(choose((FIRST, "AC1-FL320"), (SECOND, "AC1-FL320"))),
        final(choose((FIRST, "AC2-FL320"), (SECOND, "AC2-FL320"))),
    )
    output = run_tactical_crew(folder / SURVEILLANCE_FILE)
    assert llm.answers == []
    assert "is not in the brief" in llm.prompts[-1]
    assert {m.aircraft_id for m in output.manoeuvres} == {"AC2"}


def test_the_agent_cannot_choose_the_file_of_the_tools(retry_file, scripted):
    """The model once opened 04 on a first attempt; an old one could have been there."""
    source = retry_file.parent / SURVEILLANCE_FILE
    for tool in TacticalResolutionCrew(conflicts_file=source).crew().agents[0].tools:
        assert tool.conflicts_file == str(source)
        assert "conflicts_file" not in tool.args_schema.model_fields
    llm = scripted(
        call_options_tool(conflicts_file=str(retry_file)),
        final(brief((FIRST, ["AC1-FL320"]), (SECOND, ["AC1-FL320"]))),
        final(choose((FIRST, "AC1-FL320"), (SECOND, "AC1-FL320"))),
    )
    run_tactical_crew(source)
    assert f"{SECOND}/AC1-FL320" in llm.prompts[1]  # the options of 02
    assert "too close to the storm" not in llm.prompts[1]  # not the feedback of 04


def test_the_crew_raises_when_the_retries_are_used_up(two_conflicts, tmp_path, scripted):
    folder = shutil.copytree(two_conflicts, tmp_path / "out")
    (folder / TACTICAL_RESOLUTION_FILE).unlink()
    scripted(*[final(brief((FIRST, ["AC9-UP"])))] * (GUARDRAIL_RETRIES + 1))
    with pytest.raises(Exception, match="guardrail validation"):
        run_tactical_crew(folder / SURVEILLANCE_FILE)
    assert not (folder / TACTICAL_RESOLUTION_FILE).exists()


# --------------------------------------------------------------------------- retry


def test_the_tool_gives_the_feedback_of_the_supervisor(retry_file):
    (entry,) = json.loads(ResolutionOptionsTool(conflicts_file=str(retry_file)).run())["conflicts"]
    assert entry["conflict_id"] == FIRST
    assert entry["feedback"] == [
        f"{FIRST}/AC1-FL320 was rejected: too close to the storm (suggestion: descend)"
    ]


def test_on_a_retry_03_keeps_the_approved_manoeuvres(retry_file, scripted):
    approved = read_output(retry_file, SafetyValidationOutput).decisions[1].manoeuvre
    scripted(final(brief((FIRST, ["AC2-FL280"]))), final(choose((FIRST, "AC2-FL280"))))
    output = run_tactical_crew(retry_file)
    assert output.iteration == 1
    assert output.manoeuvres[0] == approved
    assert (output.manoeuvres[1].conflict_id, output.manoeuvres[1].aircraft_id) == (FIRST, "AC2")


# --------------------------------------------------------------------------- flow


def test_best_manoeuvres_solve_shared_conflicts_together(two_conflicts):
    first, second = best_manoeuvres(load_situation(two_conflicts / SURVEILLANCE_FILE))
    assert first.modified_flight_plan == second.modified_flight_plan


def test_without_atc_use_llm_the_flow_does_not_call_the_crew(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "run_tactical_crew", lambda source: pytest.fail("LLM called"))
    assert run("sample_conflict", tmp_path).state.routes == [CONFLICTS, ALL_APPROVED]


@pytest.mark.usefixtures(
    "data_by_code",
    "airspace_constraints_by_code",
    "surveillance_by_code",
    "safety_by_code",
    "reporting_by_code",
)
def test_the_flow_uses_the_crew_on_every_attempt(tmp_path, monkeypatch, scripted):
    """Two attempts with the crew: the retry gets the feedback and changes the manoeuvre."""
    monkeypatch.setenv("ATC_USE_LLM", "true")
    monkeypatch.setattr(main, "review_manoeuvres", reject_first(1))
    llm = scripted(
        final(brief((FIRST, ["AC2-FL320"]))),
        final(choose((FIRST, "AC2-FL320"))),
        call_options_tool(),
        final(brief((FIRST, ["AC2-FL280"]))),
        final(choose((FIRST, "AC2-FL280"))),
    )
    flow = run("sample_conflict", tmp_path)
    assert flow.state.routes == [CONFLICTS, RETRY, ALL_APPROVED]
    assert flow.state.fallback_steps == []
    assert "too close to the storm" in llm.prompts[3]
    (decision,) = flow.state.validation.decisions
    assert decision.manoeuvre.new_cruise_altitude_ft == 28000


@pytest.mark.usefixtures(
    "data_by_code",
    "airspace_constraints_by_code",
    "surveillance_by_code",
    "safety_by_code",
    "reporting_by_code",
)
def test_if_the_llm_fails_the_flow_decides_without_it_and_says_so(tmp_path, monkeypatch, caplog):
    def fail(source):
        raise ConnectionError("LLM unreachable\nsecond line")

    monkeypatch.setenv("ATC_USE_LLM", "true")
    monkeypatch.setattr(main, "run_tactical_crew", fail)
    flow = run("sample_conflict", tmp_path)
    assert flow.state.routes == [CONFLICTS, ALL_APPROVED]
    step = "tactical_resolution, attempt 1: ConnectionError: LLM unreachable"
    assert flow.state.fallback_steps == [step]
    assert "LLM unreachable" in caplog.text
    report = (tmp_path / "report.md").read_text()
    assert f"- LLM failed, decided by code: {step}\n" in report


@pytest.mark.usefixtures(
    "data_by_code",
    "airspace_constraints_by_code",
    "surveillance_by_code",
    "safety_by_code",
    "reporting_by_code",
)
@pytest.mark.parametrize("use_llm", ["false", "true"])
def test_two_flights_that_may_not_be_moved_need_a_human(tmp_path, monkeypatch, scripted, use_llm):
    """No allowed manoeuvre: the LLM is not called and the conflict is never 'all approved'."""
    scenario = shutil.copytree(SCENARIOS / "sample_conflict", tmp_path / "ambulances")
    aircraft = json.loads((scenario / "aircraft.json").read_text())
    for record in aircraft:
        record["status"] = "STS/MEDEVAC"
    (scenario / "aircraft.json").write_text(json.dumps(aircraft))
    monkeypatch.setenv("ATC_USE_LLM", use_llm)
    llm = scripted()
    flow = run(scenario, tmp_path / "out")
    assert flow.state.surveillance.conflicts[0].movable_aircraft == []
    assert flow.state.routes == [CONFLICTS, FLAGGED]
    assert flow.state.flagged_conflicts == [FIRST]
    assert flow.state.fallback_steps == [] and llm.prompts == []
    report = (tmp_path / "out" / "report.md").read_text()
    assert f"Requires human controller** `{FIRST}`: no allowed manoeuvre\n" in report


def test_a_conflict_that_runs_out_of_options_keeps_its_history(tmp_path, monkeypatch):
    """Attempt 1: SECOND is approved with AC1, so AC1 may not change again, and FIRST is
    rejected. AC2 may not be moved: on the retry FIRST has no option left."""
    scenario = shutil.copytree(SCENARIOS / "sample_conflict_2", tmp_path / "one_ambulance")
    aircraft = json.loads((scenario / "aircraft.json").read_text())
    for record in aircraft:
        if record["id"] == "AC2":
            record["status"] = "STS/MEDEVAC"
    (scenario / "aircraft.json").write_text(json.dumps(aircraft))
    monkeypatch.setattr(main, "review_manoeuvres", reject_first(99))
    flow = run(scenario, tmp_path / "out")
    assert flow.state.routes == [CONFLICTS, RETRY, FLAGGED]
    assert flow.state.flagged_conflicts == [FIRST]
    validation = read_output(tmp_path / "out" / SAFETY_VALIDATION_FILE, SafetyValidationOutput)
    assert [d.conflict_id for d in validation.decisions] == [SECOND]
    (unsolved,) = validation.unsolved
    (attempt,) = unsolved.earlier_attempts
    assert unsolved.conflict_id == FIRST
    assert (attempt.iteration, attempt.reason) == (0, "too close to the storm")
    report = (tmp_path / "out" / "report.md").read_text()
    assert (
        f"`{FIRST}`: no allowed manoeuvre left, last manoeuvre AC1 level_change, "
        "rejected because: too close to the storm (1 attempts)"
    ) in report


# --------------------------------------------------------------------------- with the real LLM


@pytest.mark.llm
@pytest.mark.parametrize("scenario", ["sample_conflict", "sample_conflict_2"])
def test_crew_with_the_real_llm(tmp_path, scenario):
    run(scenario, tmp_path)  # without the LLM: writes 01, 01b and 02
    situation = load_situation(tmp_path / SURVEILLANCE_FILE)
    output = run_tactical_crew(tmp_path / SURVEILLANCE_FILE)
    assert read_output(tmp_path / TACTICAL_RESOLUTION_FILE, TacticalOutput) == output
    assert {m.conflict_id for m in output.manoeuvres} == {
        c.conflict_id for c in situation.conflicts
    }


@pytest.mark.llm
def test_retry_with_the_real_llm(retry_file):
    before = read_output(retry_file, SafetyValidationOutput)
    output = run_tactical_crew(retry_file)
    assert output.iteration == 1
    rejected = before.decisions[0].manoeuvre.modified_flight_plan
    (new,) = [m for m in output.manoeuvres if m.conflict_id == FIRST]
    assert new.modified_flight_plan != rejected

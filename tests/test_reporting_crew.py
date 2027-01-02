"""Reporting crew (#48): facts, guardrails, crew and flow. Only the llm tests call a model."""

import json
import shutil
from pathlib import Path

import pytest
from crewai import BaseLLM

from atc_flow import main
from atc_flow.crews.guardrails import GUARDRAIL_RETRIES
from atc_flow.crews.reporting_crew import ReportingCrew, run_reporting_crew
from atc_flow.crews.reporting_crew import reporting_crew as module
from atc_flow.crews.reporting_crew.reporting_crew import (
    MAX_WORDS,
    check_radio,
    check_texts,
    unknown_values,
)
from atc_flow.main import ALL_APPROVED, CONFLICTS, NO_CONFLICTS, ATCFlow
from atc_flow.models import (
    AIRSPACE_CONSTRAINTS_FILE,
    REPORT_FILE,
    SAFETY_VALIDATION_FILE,
    SURVEILLANCE_FILE,
    TACTICAL_RESOLUTION_FILE,
    AirspaceConstraintsOutput,
    CircleArea,
    ConstraintZone,
    ControllerNote,
    RadioMessage,
    RadioMessages,
    ReportTexts,
    SafetyValidationOutput,
    SupervisorReview,
    SupervisorReviews,
    TimeWindow,
    read_output,
    write_output,
)
from atc_flow.tools.manoeuvres import best_manoeuvres, load_situation, tactical_output
from atc_flow.tools.phraseology import PhraseologyError
from atc_flow.tools.report import (
    RadioInstructionTool,
    ReportFactsTool,
    content_by_code,
    load_report_case,
    render_report,
    write_report,
)
from atc_flow.tools.severity import classify_conflicts, detect_with_context, load_inputs
from atc_flow.tools.validation import load_validation_case

SCENARIOS = Path(__file__).resolve().parents[1] / "data" / "scenarios"
FIRST, SECOND = "AC1-AC2@112.5", "AC1-AC2@337.5"
CLIMB = "AC1, climb to flight level 320, due traffic"


def run(scenario: str | Path, output_dir: Path) -> ATCFlow:
    flow = ATCFlow()
    flow.kickoff(inputs={"scenario_dir": str(SCENARIOS / scenario), "output_dir": str(output_dir)})
    return flow


@pytest.fixture(scope="module")
def solved(tmp_path_factory) -> Path:
    """sample_conflict_2: AC1 climbs to FL320 and that solves both conflicts."""
    folder = tmp_path_factory.mktemp("solved")
    run("sample_conflict_2", folder)
    (folder / REPORT_FILE).unlink()
    return folder


@pytest.fixture
def flagged(tmp_path, monkeypatch) -> Path:
    """sample_conflict rejected three times: a human controller has to solve it."""

    def never(tactical, remaining):
        return SupervisorReviews(
            reviews=[
                SupervisorReview(conflict_id=FIRST, decision="rejected", reason="Too late.")
                for _ in tactical.manoeuvres
            ]
        )

    with monkeypatch.context() as patch:
        patch.setattr(main, "review_manoeuvres", never)
        run("sample_conflict", tmp_path / "flagged")
    (tmp_path / "flagged" / REPORT_FILE).unlink()
    return tmp_path / "flagged"


def radio(*ids: str, reason="traffic", instruction=CLIMB) -> RadioMessages:
    return RadioMessages(
        messages=[RadioMessage(conflict_id=i, reason=reason, instruction=instruction) for i in ids]
    )


def texts(resolution="AC1 climbs to FL320.", notes: dict[str, str] | None = None) -> ReportTexts:
    return ReportTexts(
        situation="AC1 and AC2 fly in opposite directions on the same airway.",
        resolution=resolution,
        controller_notes=[
            ControllerNote(conflict_id=i, note=note) for i, note in (notes or {}).items()
        ],
    )


# --------------------------------------------------------------------------- facts


def test_one_clearance_for_a_manoeuvre_that_solves_two_conflicts(solved):
    case = load_report_case(solved)
    assert case.instructions == {FIRST: CLIMB, SECOND: CLIMB}
    text = render_report(case, content_by_code(case))
    assert text.count(CLIMB) == 1
    assert f'"{CLIMB}" (solves `{FIRST}`, `{SECOND}`)' in text


def test_the_facts_say_what_needs_a_human(flagged):
    facts = load_report_case(flagged).facts()
    assert facts["counts"]["require_human_controller"] == 1
    assert facts["counts"]["attempts_of_tactical_resolution"] == 3
    (conflict,) = facts["require_human_controller"]
    assert [a["rejected_because"] for a in conflict["rejected_manoeuvres"]] == ["Too late."] * 3
    assert facts["conflicts"][0]["status"] == "requires_human_controller"


def test_a_rejected_manoeuvre_has_no_radio_instruction(flagged):
    case = load_report_case(flagged)
    assert case.instructions == {}
    assert "Radio instructions" not in render_report(case, content_by_code(case))


def test_an_old_04_is_ignored_when_there_are_no_conflicts(solved, tmp_path):
    run("sample_no_conflict", tmp_path)
    shutil.copy(solved / SAFETY_VALIDATION_FILE, tmp_path)
    case = load_report_case(tmp_path)
    assert case.approved == [] and case.attempts == 0


def test_files_of_different_runs_are_refused(solved, tmp_path):
    run("sample_conflict", tmp_path)
    shutil.copy(solved / SAFETY_VALIDATION_FILE, tmp_path)
    with pytest.raises(ValueError, match="different runs"):
        load_report_case(tmp_path)


@pytest.fixture
def left_over(tmp_path) -> Path:
    """AC1 is cleared to FL320, where AC3 and AC4 fly. That was fine only if AC3 and AC4 moved,
    but their manoeuvre is rejected: the conflict with AC1 is not in any other file."""
    scenario = shutil.copytree(SCENARIOS / "sample_conflict", tmp_path / "two_levels")
    twin = {"AC1": "AC3", "AC2": "AC4"}
    aircraft = json.loads((scenario / "aircraft.json").read_text())
    plans = json.loads((scenario / "flight_plans.json").read_text())
    aircraft += [a | {"id": twin[a["id"]]} for a in aircraft]
    plans += [
        p | {"aircraft_id": twin[p["aircraft_id"]], "cruise_altitude_ft": 32000} for p in plans
    ]
    (scenario / "aircraft.json").write_text(json.dumps(aircraft))
    (scenario / "flight_plans.json").write_text(json.dumps(plans))
    out = tmp_path / "out"
    run(scenario, out)
    file = out / SAFETY_VALIDATION_FILE
    validation = read_output(file, SafetyValidationOutput)
    surveillance = {c.conflict_id: c for c in load_report_case(out).surveillance.conflicts}
    decisions = []
    for d in validation.decisions:
        m = d.manoeuvre
        if d.conflict_id == FIRST:
            plan = m.modified_flight_plan.model_copy(update={"cruise_altitude_ft": 32000})
            m = m.model_copy(update={"new_cruise_altitude_ft": 32000, "modified_flight_plan": plan})
            decisions.append(d.model_copy(update={"manoeuvre": m}))
        else:
            change = {"decision": "rejected", "reason": "No.", "suggestion": "Descend"}
            change["conflict"] = surveillance[d.conflict_id]
            decisions.append(d.model_copy(update=change))
    write_output(file, validation.model_copy(update={"decisions": decisions}))

    return out


def test_the_plan_that_is_really_flown_is_checked(left_over):
    case = load_report_case(left_over)
    (mover,) = {d.manoeuvre.aircraft_id for d in case.approved}
    assert case.new_conflicts
    assert all(mover in c.aircraft for c in case.new_conflicts)
    text = render_report(case, content_by_code(case))
    assert f"Check it before giving the clearance of {mover}" in text


def test_a_clearance_that_causes_a_new_conflict_says_so_on_its_line(left_over, solved):
    case = load_report_case(left_over)
    text = render_report(case, content_by_code(case))
    (line,) = [row for row in text.splitlines() if "(solves " in row]
    assert "**Do not give it yet**" in line
    assert all(f"`{c.conflict_id}`" in line for c in case.new_conflicts)
    facts = case.facts()
    assert [m["clearance"] for m in facts["approved_manoeuvres"]] == ["on hold"]
    case = load_report_case(solved)
    assert "Do not give it yet" not in render_report(case, content_by_code(case))


def test_a_new_conflict_needs_a_note_and_the_report_prints_it(left_over):
    case = load_report_case(left_over)
    new = [c.conflict_id for c in case.new_conflicts]
    old = {i: "Decide who moves." for i in case.flagged}
    number = len(case.open_ids)
    problems = check_texts(texts("All the conflicts are solved and nothing is open.", old), case)
    assert problems == [
        f"missing conflicts: {', '.join(sorted(new))}",
        f"resolution must say how many conflicts are still open: {number}",
    ]
    answer = texts(f"{number} conflicts are open.", old | {i: "Hold the climb." for i in new})
    assert check_texts(answer, case) == []
    content = content_by_code(case)
    content.texts = answer
    assert render_report(case, content).count("  - Note: Hold the climb.") == len(new)


@pytest.mark.parametrize(
    ("source", "zone_type", "reason"),
    [("airspace", "restricted", "restricted_area"), ("weather", "storm", "weather")],
)
def test_the_reason_comes_from_the_zone(tmp_path, source, zone_type, reason):
    run("sample_no_conflict", tmp_path)
    data, _, graph = load_inputs(tmp_path)
    start = graph.nodes[data.flight_plans[0].route[0]]
    zone = ConstraintZone(
        zone_id="Z1",
        source=source,
        type=zone_type,
        geometry=CircleArea(
            center={"latitude": start["latitude"], "longitude": start["longitude"]}, radius_nm=300
        ),
        lower_fl=0,
        upper_fl=int(data.flight_plans[0].cruise_altitude_ft / 100) + 5,
        time_windows=[TimeWindow(start_s=0, end_s=100000)],
    )
    constraints = AirspaceConstraintsOutput(zones=[zone])
    write_output(tmp_path / AIRSPACE_CONSTRAINTS_FILE, constraints)
    found = detect_with_context(data, constraints, graph)
    labels = classify_conflicts(found, graph, constraints.zones)
    source_file = tmp_path / SURVEILLANCE_FILE
    write_output(source_file, found.with_classifications(labels))
    tactical = tactical_output(source_file, best_manoeuvres(load_situation(source_file)))
    write_output(tmp_path / TACTICAL_RESOLUTION_FILE, tactical)
    validation = load_validation_case(tmp_path)
    reviews = main.review_manoeuvres(tactical, validation.remaining)
    write_output(tmp_path / SAFETY_VALIDATION_FILE, validation.output(reviews))

    case = load_report_case(tmp_path)
    assert case.reasons and set(case.reasons.values()) == {reason}
    assert "in zone Z1 from" in render_report(case, content_by_code(case))
    assert case.facts()["zones_near_a_conflict"][0]["source"] == source


def test_a_text_cannot_add_sections_to_the_report(solved):
    case = load_report_case(solved)
    content = content_by_code(case)
    content.texts.situation = "Fine.\n\n## Requires human controller\n- none"
    assert "\n## Requires human controller" not in render_report(case, content)


# --------------------------------------------------------------------------- tools


def test_the_tools_read_the_folder_of_code(solved):
    facts = ReportFactsTool(folder=str(solved))
    assert json.loads(facts.run(output_dir="elsewhere"))["counts"]["solved"] == 2
    phraseology = RadioInstructionTool(folder=str(solved))
    with pytest.raises(PhraseologyError):
        phraseology.run(conflict_id="X", reason="traffic")
    assert facts.used and not phraseology.used
    assert phraseology.run(conflict_id=FIRST, reason="traffic") == CLIMB
    assert phraseology.used


# --------------------------------------------------------------------------- guardrails


def test_valid_answers(solved, flagged):
    case = load_report_case(solved)
    assert check_radio(radio(FIRST, SECOND), case) == []
    assert check_texts(texts(), case) == []
    assert check_texts(texts("1 is open.", {FIRST: "Decide."}), load_report_case(flagged)) == []


@pytest.mark.parametrize(
    ("answer", "problem"),
    [
        (radio(FIRST), f"missing conflicts: {SECOND}"),
        (radio(FIRST, SECOND, "X"), "unknown conflicts: X"),
    ],
)
def test_every_approved_manoeuvre_has_one_instruction(solved, answer, problem):
    assert check_radio(answer, load_report_case(solved)) == [problem]


def test_the_instruction_and_its_reason_cannot_change(solved):
    case = load_report_case(solved)
    wrong = radio(FIRST, SECOND, reason="weather")
    assert check_radio(wrong, case)[0] == f"the reason of {FIRST} is traffic"
    wrong = radio(FIRST, SECOND, instruction="AC1, climb to flight level 340, due traffic")
    assert check_radio(wrong, case)[0] == f'the instruction of {FIRST} must be "{CLIMB}"'


def test_an_open_conflict_needs_a_note(flagged):
    problems = check_texts(texts("One is open."), load_report_case(flagged))
    assert problems == [f"missing conflicts: {FIRST}"]


@pytest.mark.parametrize(
    ("resolution", "valid"),
    [
        ("The conflict remains open and requires human controller intervention.", True),
        (f"Conflict {FIRST} is still open.", True),
        ("1 conflict is open.", True),
        ("All the conflicts are solved and nothing is open.", False),
        ("No conflict is open.", False),
    ],
)
def test_the_resolution_says_that_the_conflict_is_open(flagged, resolution, valid):
    answer = texts(resolution, {FIRST: "Decide."})
    assert (check_texts(answer, load_report_case(flagged)) == []) is valid


def test_a_solved_conflict_has_no_note(solved):
    problems = check_texts(texts(notes={FIRST: "Decide."}), load_report_case(solved))
    assert problems == [f"unknown conflicts: {FIRST}"]


def test_invented_values_are_rejected(solved):
    case = load_report_case(solved)
    (problem,) = check_texts(texts("AC1 climbs to FL340 and AC7 waits 12 minutes."), case)
    assert problem == "resolution has values that are not in the facts: 12, 340, AC7"


@pytest.mark.parametrize("resolution", [" ", "word " * (MAX_WORDS + 1)])
def test_texts_are_not_empty_or_too_long(solved, resolution):
    assert len(check_texts(texts(resolution), load_report_case(solved))) == 1


@pytest.mark.parametrize(
    "text",
    [
        "AC1 climbs to FL320 (32,000 ft).",
        "At 112.5s, AC1/AC2 lose separation.",
        f"{FIRST}: solved.",
        "AC1-AC2 is a head-on pair, 0 NM apart; 2 aircraft.",
        "The 2nd conflict is AC1's.",
    ],
)
def test_the_same_value_can_be_written_in_several_ways(text):
    known = f'{{"id": "{FIRST}", "level": 320.0, "ft": 32000.0, "t": 112.5, "n": 2, "d": 0.0}}'
    assert unknown_values(text + " AC1 AC2", known + " AC1 AC2") == []


def test_unknown_ids_and_numbers():
    known = f"{FIRST} AC1 AC2 AC3 320"
    assert unknown_values("AC1-AC3@112.5 at FL330, AC9-AC1", known) == [
        "330",
        "AC1-AC3@112.5",
        "AC9-AC1",
    ]


def test_numbers_as_words_are_checked():
    assert unknown_values("Nine conflicts and thirty-three zones", "2 3") == ["30", "9"]
    assert unknown_values("Three conflicts, one of them between the two aircraft", "3") == []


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
        final = [
            a if isinstance(a, str) else f"Thought: done\nFinal Answer: {a.model_dump_json()}"
            for a in answers
        ]
        llm = ScriptedLLM(model="scripted", answers=final, prompts=[])
        monkeypatch.setattr(module, "get_llm", lambda: llm)
        return llm

    return use


def call_tool(name: str, **arguments) -> str:
    return f"Thought: t\nAction: {name}\nAction Input: {json.dumps(arguments)}"


FACTS = call_tool("report_facts")
SPEAK = [call_tool("radio_phraseology", conflict_id=i, reason="traffic") for i in (FIRST, SECOND)]


def test_each_agent_has_its_tools():
    crew = ReportingCrew().crew()
    assert {a.role.strip(): [t.name for t in a.tools] for a in crew.agents} == {
        "Radio Communications Officer": ["radio_phraseology", "report_facts"],
        "ATC Report Officer": ["report_facts"],
    }
    assert crew.tasks[1].context == []  # RO reads the facts, not the answer of RCO


def test_the_crew_corrects_an_invented_value_and_writes_the_report(solved, tmp_path, scripted):
    """The real CrewAI crew: all the tools, an invented level, the corrected text."""
    folder = Path(shutil.copytree(solved, tmp_path / "run"))
    llm = scripted(
        FACTS,
        *SPEAK,
        radio(FIRST, SECOND),
        FACTS,
        texts("AC1 climbs to FL340."),
        texts("AC1 climbs to FL320 and that solves both conflicts."),
    )
    content = run_reporting_crew(folder, ["conflicts_detected"], ["surveillance: down"])
    assert llm.answers == []
    assert "values that are not in the facts: 340" in llm.prompts[-1]
    assert content.written_by == "crew"
    report = (folder / REPORT_FILE).read_text()
    assert "AC1 climbs to FL320 and that solves both conflicts." in report
    assert f'- "{CLIMB}"' in report
    assert "Texts of this report written by: crew" in report
    assert "- LLM failed, decided by code: surveillance: down\n" in report


def test_an_answer_without_the_tool_is_rejected(solved, tmp_path, scripted):
    folder = Path(shutil.copytree(solved, tmp_path / "run"))
    answer = radio(FIRST, SECOND)
    guess = texts("This is a guess.")
    llm = scripted(answer, *SPEAK, answer, guess, FACTS, texts())
    run_reporting_crew(folder)
    assert llm.answers == []
    assert "call the radio_phraseology tool" in llm.prompts[1]
    assert CLIMB not in llm.prompts[4]
    assert "call the report_facts tool" in llm.prompts[5]
    # The agent does not see its guess again, so it cannot copy it.
    assert "written without the tool" in llm.prompts[5]
    assert "This is a guess." not in llm.prompts[5]


def test_without_approved_manoeuvres_only_the_report_officer_works(flagged, scripted):
    llm = scripted(FACTS, texts("1 conflict is open.", {FIRST: "Decide who climbs."}))
    run_reporting_crew(flagged)
    assert llm.answers == []
    report = (flagged / REPORT_FILE).read_text()
    assert f"**Requires human controller** `{FIRST}`" in report
    assert "  - Note: Decide who climbs." in report


def test_the_crew_never_writes_a_wrong_report(solved, tmp_path, scripted):
    folder = Path(shutil.copytree(solved, tmp_path / "run"))
    wrong = [texts("AC1 climbs to FL340.")] * (GUARDRAIL_RETRIES + 1)
    scripted(*SPEAK, radio(FIRST, SECOND), FACTS, *wrong)
    with pytest.raises(Exception, match="guardrail validation"):
        run_reporting_crew(folder)
    assert not (folder / REPORT_FILE).exists()


# --------------------------------------------------------------------------- flow


def test_without_atc_use_llm_the_flow_does_not_call_the_crew(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "run_reporting_crew", lambda *args: pytest.fail("LLM called"))
    run("sample_conflict", tmp_path)
    assert "written by: code" in (tmp_path / REPORT_FILE).read_text()


@pytest.mark.usefixtures("data_by_code", "airspace_constraints_by_code")
def test_the_flow_runs_the_crew_also_without_conflicts(tmp_path, monkeypatch, scripted):
    monkeypatch.setenv("ATC_USE_LLM", "true")
    llm = scripted(FACTS, texts("No manoeuvre was needed."))
    flow = run("sample_no_conflict", tmp_path)
    assert flow.state.routes == [NO_CONFLICTS]
    assert flow.state.fallback_steps == [] and llm.answers == []
    report = (tmp_path / REPORT_FILE).read_text()
    assert "No manoeuvre was needed." in report and "written by: crew" in report


@pytest.mark.usefixtures(
    "data_by_code",
    "airspace_constraints_by_code",
    "surveillance_by_code",
    "tactical_by_code",
    "safety_by_code",
)
def test_if_the_llm_fails_the_report_is_written_and_says_so(tmp_path, monkeypatch):
    def fail(*args):
        raise ConnectionError("LLM unreachable\nsecond line")

    monkeypatch.setenv("ATC_USE_LLM", "true")
    monkeypatch.setattr(main, "run_reporting_crew", fail)
    flow = run("sample_conflict", tmp_path)
    assert flow.state.routes == [CONFLICTS, ALL_APPROVED]
    report = (tmp_path / REPORT_FILE).read_text()
    assert "- LLM failed, decided by code: reporting: ConnectionError: LLM unreachable\n" in report
    assert "written by: code" in report and CLIMB in report


# --------------------------------------------------------------------------- with the real LLM


@pytest.mark.llm
@pytest.mark.parametrize("scenario", ["sample_no_conflict", "sample_conflict_2"])
def test_the_real_llm_writes_the_report(tmp_path, scenario):
    run(scenario, tmp_path)  # without the LLM: writes the input files
    content = run_reporting_crew(tmp_path)
    case = load_report_case(tmp_path)
    assert check_radio(RadioMessages(messages=content.radio), case) == []
    assert check_texts(content.texts, case) == []
    assert content.texts.situation in (tmp_path / REPORT_FILE).read_text()


@pytest.mark.llm
def test_the_real_llm_explains_an_open_conflict(flagged):
    content = run_reporting_crew(flagged)
    assert [n.conflict_id for n in content.texts.controller_notes] == [FIRST]
    write_report(flagged, content)


@pytest.mark.llm
def test_the_real_llm_explains_a_new_conflict(left_over):
    content = run_reporting_crew(left_over)
    case = load_report_case(left_over)
    assert sorted(n.conflict_id for n in content.texts.controller_notes) == sorted(case.open_ids)

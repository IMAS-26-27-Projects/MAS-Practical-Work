"""Data Management crew (#43): guardrails, crew and flow. Only the llm test calls a model."""

import json
import shutil
import threading
from pathlib import Path

import pytest
from crewai import BaseLLM

from atc_flow import main
from atc_flow.crews.data_management_crew import DataManagementCrew, run_data_management_crew
from atc_flow.crews.data_management_crew import data_management_crew as module
from atc_flow.crews.data_management_crew.data_management_crew import (
    check_priorities,
    check_scenario,
    check_trajectories,
)
from atc_flow.crews.guardrails import GUARDRAIL_RETRIES
from atc_flow.main import ALL_APPROVED, CONFLICTS, ATCFlow
from atc_flow.models import (
    DATA_MANAGEMENT_FILE,
    DataManagementOutput,
    PriorityAssignment,
    PriorityAssignments,
    ScenarioCheck,
    TrajectoryCheck,
    read_output,
)
from atc_flow.tools.data_management import (
    PriorityRulesTool,
    ScenarioLoaderTool,
    TrajectoryTool,
    prepare_scenario,
)

SCENARIOS = Path(__file__).resolve().parents[1] / "data" / "scenarios"


@pytest.fixture
def mixed(tmp_path) -> Path:
    """sample_conflict with an ambulance, an emergency, an unknown status and rejected plans."""
    folder = shutil.copytree(SCENARIOS / "sample_conflict", tmp_path / "mixed")
    aircraft = [
        {"id": "AC1", "speed_kt": 480},
        {"id": "AC2", "speed_kt": 480, "status": "STS/MEDEVAC"},
        {"id": "AC3", "speed_kt": 450, "status": "7700"},
        {"id": "AC4", "speed_kt": 450, "status": "STS/PIZZA"},
    ]
    plans = json.loads((folder / "flight_plans.json").read_text())
    other = {"departure_time_s": 0, "cruise_altitude_ft": 34000}
    plans += [
        {"aircraft_id": "AC3", "route": ["A", "Z"], **other},  # unknown waypoint
        {"aircraft_id": "AC1", "route": ["A", "B"], **other},  # second plan of AC1
        {"aircraft_id": "GHOST", "route": ["A", "B"], **other},  # unknown aircraft
    ]
    (folder / "aircraft.json").write_text(json.dumps(aircraft))
    (folder / "flight_plans.json").write_text(json.dumps(plans))
    return folder


def right_answers(data: DataManagementOutput) -> dict:
    """The answer of each agent that matches the tools, by role."""
    return {
        "Flight Data Assistant": ScenarioCheck(
            valid_aircraft=[p.aircraft_id for p in data.flight_plans],
            rejected_aircraft=[p.aircraft_id for p in data.rejected_plans],
        ),
        "Trajectory Planner": TrajectoryCheck(
            aircraft_ids=[t.aircraft_id for t in data.trajectories]
        ),
        "Flight Priority Officer": PriorityAssignments(
            priorities=[
                PriorityAssignment(
                    aircraft_id=p.aircraft_id, level=p.level, may_be_moved=p.may_be_moved
                )
                for p in data.priorities
            ]
        ),
    }


# --------------------------------------------------------------------------- guardrails


def test_answers_that_match_the_tools_are_valid(mixed):
    data = prepare_scenario(mixed)
    scenario, trajectories, priorities = right_answers(data).values()
    assert scenario.valid_aircraft == ["AC1", "AC2"]
    assert scenario.rejected_aircraft == ["AC3", "AC1", "GHOST"]
    assert check_scenario(scenario, data) == []
    assert check_trajectories(trajectories, data) == []
    assert check_priorities(priorities, data) == []


def test_a_rejected_plan_cannot_become_valid(mixed):
    answer = ScenarioCheck(valid_aircraft=["AC1", "AC2", "AC3"], rejected_aircraft=["AC1", "GHOST"])
    assert check_scenario(answer, prepare_scenario(mixed)) == [
        "not from the tool, remove from valid_aircraft: AC3",
        "missing in rejected_aircraft: AC3",
    ]


def test_trajectories_must_be_those_of_the_tool(mixed):
    answer = TrajectoryCheck(aircraft_ids=["AC1", "AC9"])
    assert check_trajectories(answer, prepare_scenario(mixed)) == [
        "missing in aircraft_ids: AC2",
        "not from the tool, remove from aircraft_ids: AC9",
    ]


@pytest.mark.parametrize(
    ("position", "change", "problem"),
    [
        (1, {"may_be_moved": True}, "AC2 must have level priority and may_be_moved false"),
        (2, {"level": "normal"}, "AC3 must have level emergency and may_be_moved false"),
        (3, {"level": "priority"}, "AC4 must have level normal and may_be_moved true"),
    ],
)
def test_a_priority_cannot_change(mixed, position, change, problem):
    data = prepare_scenario(mixed)
    answer = right_answers(data)["Flight Priority Officer"]
    answer.priorities[position] = answer.priorities[position].model_copy(update=change)
    (message,) = check_priorities(answer, data)
    assert problem in message


def test_every_aircraft_needs_a_priority(mixed):
    data = prepare_scenario(mixed)
    answer = right_answers(data)["Flight Priority Officer"]
    answer.priorities.pop()
    assert check_priorities(answer, data) == ["missing in priorities: AC4"]


# --------------------------------------------------------------------------- crew


class ScriptedLLM(BaseLLM):
    """Each agent has its own answers, because two of them work at the same time."""

    answers: list[str] = []
    prompts: list[str] = []
    meeting: threading.Barrier | None = None
    """If set, every call waits here for another agent; it fails if none comes."""

    model_config = {"arbitrary_types_allowed": True}

    def call(self, messages, *args, **kwargs):
        self.prompts.append(messages if isinstance(messages, str) else json.dumps(messages))
        if self.meeting is not None:
            self.meeting.wait(timeout=5)
        return self.answers.pop(0)


TOOLS = {
    "Flight Data Assistant": "scenario_loader",
    "Trajectory Planner": "nominal_trajectories",
    "Flight Priority Officer": "priority_rules",
}


def call_tool(role: str, **arguments) -> str:
    return f"Thought: t\nAction: {TOOLS[role]}\nAction Input: {json.dumps(arguments)}"


def final(answer) -> str:
    return f"Thought: I know the answer\nFinal Answer: {answer.model_dump_json()}"


@pytest.fixture
def scripted(monkeypatch):
    """Answers per role. The crew creates its agents in the order FDA, TP, FPO."""

    def use(answers: dict[str, list[str]]) -> dict[str, ScriptedLLM]:
        llms = {
            role: ScriptedLLM(model="scripted", answers=list(answers[role]), prompts=[])
            for role in TOOLS
        }
        order = iter(llms.values())
        monkeypatch.setattr(module, "get_llm", lambda: next(order))
        return llms

    return use


def with_tool_calls(data: DataManagementOutput) -> dict[str, list[str]]:
    return {role: [call_tool(role), final(a)] for role, a in right_answers(data).items()}


def test_each_agent_has_its_tool():
    crew = DataManagementCrew().crew()
    assert {a.role.strip(): [t.name for t in a.tools] for a in crew.agents} == {
        role: [tool] for role, tool in TOOLS.items()
    }


def test_the_planner_and_the_priority_officer_read_the_validation():
    validate, build, assign, wait = DataManagementCrew().crew().tasks
    assert build.context == assign.context == [validate]
    assert [t.async_execution for t in (validate, build, assign, wait)] == [
        False,
        True,
        True,
        False,
    ]


def test_the_guardrails_are_on_with_the_data(mixed):
    assert all(t.guardrail is None for t in DataManagementCrew().crew().tasks)
    for task in DataManagementCrew(prepare_scenario(mixed)).crew().tasks[:3]:
        assert task.guardrail is not None
        assert task.guardrail_max_retries == GUARDRAIL_RETRIES


def test_the_crew_runs_on_its_own_and_writes_01(mixed, tmp_path, scripted):
    """The real CrewAI crew: each agent calls its tool and answers."""
    expected = prepare_scenario(mixed)
    llms = scripted(with_tool_calls(expected))
    output = run_data_management_crew(mixed, tmp_path / "out")
    assert output == expected
    assert read_output(tmp_path / "out" / DATA_MANAGEMENT_FILE, DataManagementOutput) == expected
    assert all(llm.answers == [] for llm in llms.values())
    # The answers of the tools reached the agents, and the validation reached the other two.
    assert "unknown route node: Z" in llms["Flight Data Assistant"].prompts[1]
    assert "time_s" in llms["Trajectory Planner"].prompts[1]
    assert "medical evacuation" in llms["Flight Priority Officer"].prompts[1]
    for role in ("Trajectory Planner", "Flight Priority Officer"):
        assert "rejected_aircraft" in llms[role].prompts[0]


def test_the_planner_and_the_priority_officer_work_at_the_same_time(mixed, tmp_path, scripted):
    """Each of their calls waits for a call of the other: in sequence this would fail."""
    llms = scripted(with_tool_calls(prepare_scenario(mixed)))
    meeting = threading.Barrier(2)
    llms["Trajectory Planner"].meeting = llms["Flight Priority Officer"].meeting = meeting
    run_data_management_crew(mixed, tmp_path / "out")
    assert not meeting.broken


def test_an_agent_corrects_a_wrong_answer(mixed, tmp_path, scripted):
    data = prepare_scenario(mixed)
    answers = with_tool_calls(data)
    wrong = right_answers(data)["Flight Priority Officer"]
    wrong.priorities[1].may_be_moved = True  # the ambulance
    answers["Flight Priority Officer"].insert(1, final(wrong))
    llms = scripted(answers)
    output = run_data_management_crew(mixed, tmp_path / "out")
    assert (
        "AC2 must have level priority and may_be_moved false"
        in (llms["Flight Priority Officer"].prompts[-1])
    )
    assert not output.priorities[1].may_be_moved


@pytest.mark.parametrize("role", list(TOOLS))
def test_an_answer_without_the_tool_is_rejected(mixed, tmp_path, scripted, role):
    """Even if it is right: the real model skipped the tool and copied or guessed the answer."""
    answers = with_tool_calls(prepare_scenario(mixed))
    answers[role].insert(0, answers[role][-1])
    llms = scripted(answers)
    run_data_management_crew(mixed, tmp_path / "out")
    assert llms[role].answers == []
    assert f"call the {TOOLS[role]} tool" in llms[role].prompts[1]


def test_a_failed_call_does_not_count_as_using_the_tool(mixed, tmp_path):
    for tool_class in (ScenarioLoaderTool, TrajectoryTool, PriorityRulesTool):
        broken = tool_class(scenario_dir=str(tmp_path / "missing"))
        with pytest.raises(FileNotFoundError):
            broken.run()
        assert not broken.used
        working = tool_class(scenario_dir=str(mixed))
        working.run()
        assert working.used


def test_a_correction_does_not_need_the_tool_again(mixed, tmp_path, scripted):
    answers = with_tool_calls(prepare_scenario(mixed))
    answers["Trajectory Planner"].insert(1, final(TrajectoryCheck(aircraft_ids=["AC1"])))
    llms = scripted(answers)
    run_data_management_crew(mixed, tmp_path / "out")
    assert len(llms["Trajectory Planner"].prompts) == 3  # tool, wrong answer, right answer


def test_the_agent_cannot_choose_the_scenario(mixed, tmp_path, scripted):
    """Code sets the folder of the tools: a folder written by the agent is ignored."""
    answers = with_tool_calls(prepare_scenario(mixed))
    answers["Flight Data Assistant"][0] = call_tool(
        "Flight Data Assistant", scenario_dir=str(SCENARIOS / "sample_no_conflict")
    )
    llms = scripted(answers)
    run_data_management_crew(mixed, tmp_path / "out")
    assert "GHOST" in llms["Flight Data Assistant"].prompts[1]


@pytest.mark.parametrize("role", list(TOOLS))
def test_the_crew_raises_when_the_retries_are_used_up(mixed, tmp_path, scripted, role):
    """Also in the two parallel tasks: CrewAI must not hide their errors."""
    answers = with_tool_calls(prepare_scenario(mixed))
    wrong = {
        "Flight Data Assistant": ScenarioCheck(valid_aircraft=[], rejected_aircraft=[]),
        "Trajectory Planner": TrajectoryCheck(aircraft_ids=[]),
        "Flight Priority Officer": PriorityAssignments(priorities=[]),
    }
    answers[role] = [final(wrong[role])] * (GUARDRAIL_RETRIES + 1)
    scripted(answers)
    with pytest.raises(Exception, match="guardrail validation"):
        run_data_management_crew(mixed, tmp_path / "out")
    assert not (tmp_path / "out" / DATA_MANAGEMENT_FILE).exists()


# --------------------------------------------------------------------------- flow


def run(scenario: Path, output_dir: Path) -> ATCFlow:
    flow = ATCFlow()
    flow.kickoff(inputs={"scenario_dir": str(scenario), "output_dir": str(output_dir)})
    return flow


def test_without_atc_use_llm_the_flow_does_not_call_the_crew(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "run_data_management_crew", lambda *args: pytest.fail("LLM called"))
    flow = run(SCENARIOS / "sample_conflict", tmp_path)
    assert flow.state.routes == [CONFLICTS, ALL_APPROVED]


@pytest.mark.usefixtures(
    "airspace_constraints_by_code",
    "surveillance_by_code",
    "tactical_by_code",
    "safety_by_code",
    "reporting_by_code",
)
def test_with_atc_use_llm_the_flow_runs_the_crew(mixed, tmp_path, monkeypatch, scripted):
    monkeypatch.setenv("ATC_USE_LLM", "true")
    llms = scripted(with_tool_calls(prepare_scenario(mixed)))
    flow = run(mixed, tmp_path / "out")
    assert all(llm.answers == [] for llm in llms.values())
    assert flow.state.fallback_steps == []
    assert flow.state.routes == [CONFLICTS, ALL_APPROVED]
    (decision,) = flow.state.validation.decisions
    assert decision.manoeuvre.aircraft_id == "AC1"  # AC2 is the ambulance


@pytest.mark.usefixtures(
    "airspace_constraints_by_code",
    "surveillance_by_code",
    "tactical_by_code",
    "safety_by_code",
    "reporting_by_code",
)
def test_if_the_llm_fails_the_flow_goes_on_and_says_so(mixed, tmp_path, monkeypatch, caplog):
    def fail(*args):
        raise ConnectionError("LLM unreachable\nsecond line")

    monkeypatch.setenv("ATC_USE_LLM", "true")
    monkeypatch.setattr(main, "run_data_management_crew", fail)
    flow = run(mixed, tmp_path / "out")
    step = "data_management: ConnectionError: LLM unreachable"
    assert flow.state.fallback_steps == [step]
    assert "LLM unreachable" in caplog.text
    written = read_output(tmp_path / "out" / DATA_MANAGEMENT_FILE, DataManagementOutput)
    assert written == prepare_scenario(mixed)
    report = (tmp_path / "out" / "report.md").read_text()
    assert f"- LLM failed, decided by code: {step}\n" in report


def test_a_wrong_scenario_folder_is_not_blamed_on_the_crew(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("ATC_USE_LLM", "true")
    monkeypatch.setattr(main, "run_data_management_crew", lambda *args: pytest.fail("crew called"))
    with pytest.raises(FileNotFoundError, match="is missing"):
        run(tmp_path / "missing", tmp_path / "out")
    assert "Crew failed" not in caplog.text


# --------------------------------------------------------------------------- with the real LLM


@pytest.mark.llm
def test_crew_with_the_real_llm(tmp_path):
    scenario = SCENARIOS / "sample_conflict_2"
    output = run_data_management_crew(scenario, tmp_path)
    assert read_output(tmp_path / DATA_MANAGEMENT_FILE, DataManagementOutput) == output
    assert output == prepare_scenario(scenario)


@pytest.mark.llm
def test_priorities_and_rejected_plans_with_the_real_llm(mixed, tmp_path):
    output = run_data_management_crew(mixed, tmp_path / "out")
    written = read_output(tmp_path / "out" / DATA_MANAGEMENT_FILE, DataManagementOutput)
    assert written == output == prepare_scenario(mixed)
    assert [p.may_be_moved for p in written.priorities] == [True, False, False, True]

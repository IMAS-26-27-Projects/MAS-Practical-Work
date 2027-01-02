"""Tools of the Data Management crew (no LLM): scenario, trajectories and priorities.

* ``ScenarioLoaderTool`` (Flight Data Assistant) loads and validates the scenario.
* ``TrajectoryTool`` (Trajectory Planner) builds the nominal 4D trajectories.
* ``PriorityRulesTool`` (Flight Priority Officer) turns the status of each aircraft into a
  priority level and handling rules, with the table ``STATUS_RULES``.

Loading, validation and trajectories reuse the functions of the detector, so the crew and the
detector work with the same numbers. The nominal trajectories have no wind: it arrives later, in
``01b``, and the detector applies it. An invalid flight plan is rejected with its reasons
and never repaired.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple, get_args

from crewai.tools import BaseTool
from pydantic import BaseModel, TypeAdapter, ValidationError

from atc_flow.models import (
    AircraftPriority,
    AircraftRecord,
    DataManagementOutput,
    PriorityLevel,
    Trajectory,
)
from atc_flow.tools.conflict_detection import (
    FlightPlan,
    PlanValidationError,
    build_trajectory,
    load_airspace_graph,
    validate_plan,
)

GRAPH_FILE = "airspace.graphml"
AIRCRAFT_FILE = "aircraft.json"
FLIGHT_PLANS_FILE = "flight_plans.json"

# --------------------------------------------------------------------------- scenario


def _normalise_status(status: object) -> str | None:
    """Upper case and single spaces, so ``" sts/hosp"`` and ``7700`` (a number) are accepted."""
    text = " ".join(str(status).upper().split()) if status is not None else ""
    return text or None


def _load_aircraft(path: Path) -> list[AircraftRecord]:
    items = json.loads(path.read_text(encoding="utf-8"))
    aircraft = [
        AircraftRecord(**(item | {"status": _normalise_status(item.get("status"))}))
        for item in items
    ]
    ids = [a.id for a in aircraft]
    if repeated := sorted({i for i in ids if ids.count(i) > 1}):
        raise ValueError(f"{path} has repeated aircraft ids: {', '.join(repeated)}")
    return aircraft


def _reasons(error: ValidationError) -> list[str]:
    return [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()]


def load_scenario(scenario_dir: str | Path) -> DataManagementOutput:
    """Aircraft, valid flight plans and rejected ones; no trajectories or priorities yet.

    A plan is rejected if a field is missing or has an invalid value, if the detector could not
    use it (unknown aircraft, unknown node, missing airway) or if the aircraft already has a
    plan: an aircraft flies one plan, so the first one is kept.
    """
    scenario = Path(scenario_dir)
    files = (GRAPH_FILE, AIRCRAFT_FILE, FLIGHT_PLANS_FILE)
    if missing := [f for f in files if not (scenario / f).exists()]:
        raise FileNotFoundError(f"Scenario {scenario} is missing: {', '.join(missing)}")

    graph = load_airspace_graph(scenario / GRAPH_FILE)
    aircraft = _load_aircraft(scenario / AIRCRAFT_FILE)
    known = {a.id for a in aircraft}
    plans: dict[str, FlightPlan] = {}
    rejected: list[PlanValidationError] = []
    for item in json.loads((scenario / FLIGHT_PLANS_FILE).read_text(encoding="utf-8")):
        aircraft_id = str(item.get("aircraft_id", "unknown"))
        try:
            plan = FlightPlan(**item)
            errors = validate_plan(plan, known, graph)
        except ValidationError as error:
            errors = _reasons(error)
        if not errors and aircraft_id in plans:
            errors = [f"{aircraft_id} already has a flight plan; the first one is kept"]
        if errors:
            rejected.append(PlanValidationError(aircraft_id=aircraft_id, errors=errors))
        else:
            plans[aircraft_id] = plan
    return DataManagementOutput(
        scenario_dir=str(scenario),
        aircraft=aircraft,
        flight_plans=list(plans.values()),
        rejected_plans=rejected,
    )


def build_trajectories(data: DataManagementOutput) -> list[Trajectory]:
    """Nominal trajectory of every valid flight plan, with the function of the detector."""
    graph = load_airspace_graph(Path(data.scenario_dir) / GRAPH_FILE)
    aircraft = {a.id: a for a in data.aircraft}
    return [
        Trajectory(
            aircraft_id=plan.aircraft_id,
            points=build_trajectory(plan, aircraft[plan.aircraft_id], graph),
        )
        for plan in data.flight_plans
    ]


# --------------------------------------------------------------------------- priorities


class StatusRule(NamedTuple):
    """What one status code means for Tactical Resolution."""

    meaning: str
    level: PriorityLevel
    may_be_moved: bool


STATUS_RULES: dict[str, StatusRule] = {
    # Transponder codes (ICAO Doc 4444, "Emergency procedures").
    "7700": StatusRule("emergency", "emergency", False),
    "7600": StatusRule("radio failure, it cannot receive instructions", "emergency", False),
    "7500": StatusRule("unlawful interference", "emergency", False),
    # Medical flights.
    "MEDEVAC": StatusRule("life-critical medical evacuation", "priority", False),
    "HOSP": StatusRule("medical flight", "priority", False),
    # Other reasons for special handling.
    "HEAD": StatusRule("Head of State", "priority", True),
    "STATE": StatusRule("military, customs or police flight", "priority", True),
    "SAR": StatusRule("search and rescue", "priority", True),
    "FFR": StatusRule("fire-fighting", "priority", True),
    "HUM": StatusRule("humanitarian flight", "priority", True),
    "HAZMAT": StatusRule("hazardous material on board", "priority", True),
    "FLTCK": StatusRule("calibration of navigation aids", "priority", True),
    "ALTRV": StatusRule("altitude reservation", "priority", True),
    "ATFMX": StatusRule("exempt from flow management measures", "priority", True),
    "MARSA": StatusRule("military responsible for its own separation", "priority", True),
    "NONRVSM": StatusRule("not approved for reduced vertical separation", "priority", True),
}
"""Status codes: the ``STS/`` indicators of item 18 of the flight plan (ICAO Doc 4444,
Appendix 2) and the emergency transponder codes.

Which flights may be moved is a decision of the team, not of ICAO: emergencies and medical
flights are not moved; the other aircraft is. The rest have priority, but may be moved if there
is no better option."""

_LEVELS: tuple[PriorityLevel, ...] = get_args(PriorityLevel)
"""From the lowest to the highest: normal, priority, emergency."""


def priority_for(aircraft_id: str, status: str | None) -> AircraftPriority:
    """Priority of one aircraft from its status.

    Several codes can come together (``STS/MEDEVAC NONRVSM``): the highest level counts, and one
    code that forbids moving the aircraft is enough. An unknown code gives no priority, but it
    leaves a warning in the rules, so it reaches the report.
    """
    codes = [
        code.removeprefix("STS/")
        for code in re.split(r"[\s,;]+", _normalise_status(status) or "")
        if code.removeprefix("STS/")
    ]
    known = [STATUS_RULES[c] for c in codes if c in STATUS_RULES]
    may_be_moved = all(rule.may_be_moved for rule in known)
    rules = [f"{c}: {STATUS_RULES[c].meaning}" for c in codes if c in STATUS_RULES]
    if not may_be_moved:
        rules.append("Do not move it to separate two aircraft: move the other one")
    elif known:
        rules.append("Move the other aircraft if possible")
    rules += [f"Unknown status {c!r}: no priority given" for c in codes if c not in STATUS_RULES]
    return AircraftPriority(
        aircraft_id=aircraft_id,
        level=max((rule.level for rule in known), key=_LEVELS.index, default="normal"),
        may_be_moved=may_be_moved,
        handling_rules=rules,
    )


def assign_priorities(aircraft: Iterable[AircraftRecord]) -> list[AircraftPriority]:
    return [priority_for(a.id, a.status) for a in aircraft]


def prepare_scenario(scenario_dir: str | Path) -> DataManagementOutput:
    """Complete content of ``01``: the three steps of the crew together."""
    data = load_scenario(scenario_dir)
    return data.model_copy(
        update={
            "trajectories": build_trajectories(data),
            "priorities": assign_priorities(data.aircraft),
        }
    )


# --------------------------------------------------------------------------- tools


class NoArguments(BaseModel):
    """The agent gives nothing: code sets the folder, so an agent cannot read another scenario."""


class ScenarioTool(BaseTool):
    """Base of the three tools."""

    args_schema: type[BaseModel] = NoArguments
    scenario_dir: str = ""
    """Folder of the scenario, set by code."""
    used: bool = False
    """True once a call has worked; the guardrails of the crew require it."""


class ScenarioLoaderTool(ScenarioTool):
    name: str = "scenario_loader"
    description: str = (
        "Loads the scenario and validates its flight plans. It takes no arguments. Returns JSON "
        "with the aircraft, the valid flight plans and the rejected ones with their reasons. "
        "Rejected plans are never repaired. Trajectories and priorities are left empty: other "
        "tools compute them."
    )

    def _run(self) -> str:
        scenario = load_scenario(self.scenario_dir)
        self.used = True
        return scenario.model_dump_json(indent=2)


class TrajectoryTool(ScenarioTool):
    name: str = "nominal_trajectories"
    description: str = (
        "Builds the nominal 4D trajectory of every valid flight plan of the scenario. It takes no "
        "arguments. Returns JSON with one entry per aircraft: waypoint, ETA in seconds, position "
        "in NM and altitude in ft of each point."
    )

    def _run(self) -> str:
        trajectories = build_trajectories(load_scenario(self.scenario_dir))
        self.used = True
        return TypeAdapter(list[Trajectory]).dump_json(trajectories, indent=2).decode()


class PriorityRulesTool(ScenarioTool):
    name: str = "priority_rules"
    description: str = (
        "Turns the status of every aircraft of the scenario (STS/ indicators, emergency "
        "transponder codes) into its priority. It takes no arguments. Returns JSON with one entry "
        "per aircraft: level (normal, priority or emergency), whether it may be moved, and its "
        "handling rules."
    )

    def _run(self) -> str:
        priorities = assign_priorities(load_scenario(self.scenario_dir).aircraft)
        self.used = True
        return TypeAdapter(list[AircraftPriority]).dump_json(priorities, indent=2).decode()

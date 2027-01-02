"""Candidate manoeuvres of Tactical Resolution: limits, simulation and ranking (no LLM).

* ``ManoeuvreSimulatorTool`` is the "what-if" tool: it applies one manoeuvre to a flight plan and
  runs the detector on the result.
* ``ResolutionOptionsTool`` enumerates the allowed manoeuvres of every conflict to solve,
  simulates them and ranks them, so the Executive Controller only chooses one by id. On a retry
  it also returns the supervisor's feedback on the rejected manoeuvres.
* :func:`best_manoeuvres` takes the best option of every conflict without an LLM: it is the step
  of the flow in CI and when the crew fails.

Code gives both tools the file of conflicts of this attempt (``conflicts_file``): ``02`` on the
first attempt and ``04`` on a retry. It is not an argument for the agent, which could ask for the
wrong one or for a ``04`` left by an earlier run. They read ``01`` and ``01b`` from the same
folder. On a retry the manoeuvres already approved are part of the current plans; they are read
from ``04``, which keeps a copy of ``03`` with the decision on each manoeuvre.

**Limits** (report, Table "Manoeuvres"), always from the plan of ``01``:

* level change: steps of ``LEVEL_STEP_FT``, at most ``MAX_LEVEL_CHANGE_FT``;
* speed change: steps of ``SPEED_STEP_KT`` (0.01 Mach at cruise level), at most
  ``MAX_SPEED_CHANGE``; not for weather conflicts;
* delay or hold: whole minutes, at most ``MAX_DELAY_S``; on the ground or at an intermediate
  waypoint;
* reroute: another path of the graph between the same first and last node, without repeated
  waypoints.

**Ranking**: fewest remaining conflicts (so conflict-free first), then the type in the order of
``TYPE_ORDER``, then the smallest change of that type (feet, knots, extra miles or minutes). Ties
go to a flight without priority, then to a climb, a lower speed or a ground delay, and finally to
the id, so the result is always the same.

One aircraft has one plan (``TacticalOutput``), so an aircraft with an approved manoeuvre is not
moved again: its only option for another conflict is that same manoeuvre.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from itertools import islice
from pathlib import Path

import networkx as nx
from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from atc_flow.models import (
    AIRSPACE_CONSTRAINTS_FILE,
    DATA_MANAGEMENT_FILE,
    MAX_DELAY_S,
    MAX_LEVEL_CHANGE_FT,
    SAFETY_VALIDATION_FILE,
    SURVEILLANCE_FILE,
    AirspaceConstraintsOutput,
    ClassifiedConflict,
    ConflictOptions,
    ConstraintZone,
    DataManagementOutput,
    Manoeuvre,
    ManoeuvreChange,
    ManoeuvreOption,
    ManoeuvreType,
    ResolutionOptions,
    SafetyValidationOutput,
    SimulationResult,
    SurveillanceOutput,
    TacticalOutput,
    ValidationDecision,
    read_output,
)
from atc_flow.tools.conflict_detection import (
    Aircraft,
    FlightPlan,
    build_trajectory,
    load_airspace_graph,
    validate_plan,
)
from atc_flow.tools.severity import detect_with_context, never_cache

LEVEL_STEP_FT = 1000.0

SPEED_STEP_KT = 6.0
"""0.01 Mach at our cruise levels; the speeds of the scenarios are in knots."""

MAX_SPEED_CHANGE = 0.05

DELAY_STEP_S = 60

MAX_REROUTES = 5
"""Alternative routes tried per aircraft, the shortest ones."""

OPTIONS_PER_TYPE = 3
"""Options of each manoeuvre type that the agents see per conflict."""

TYPE_ORDER: tuple[ManoeuvreType, ...] = (
    "level_change",
    "speed_change",
    "reroute",
    "delay_or_hold",
)
"""From the most to the least preferred type when two options leave the same conflicts."""

_EPS = 1e-6


class ManoeuvreError(ValueError):
    """The manoeuvre is not allowed; the message says why and which values are."""


# --------------------------------------------------------------------------- current situation


@dataclass(frozen=True)
class Situation:
    """Everything the tools need on one attempt of Tactical Resolution."""

    data: DataManagementOutput
    constraints: AirspaceConstraintsOutput
    graph: nx.Graph
    conflicts: list[ClassifiedConflict]
    """Conflicts to solve: all those of 02, or the rejected ones of 04."""
    approved: dict[str, Manoeuvre] = field(default_factory=dict)
    """Approved manoeuvres by aircraft, already applied to ``plans``."""
    rejected: dict[str, list[Manoeuvre]] = field(default_factory=dict)
    """Manoeuvres already rejected, by conflict id."""
    feedback: dict[str, list[str]] = field(default_factory=dict)
    """What the supervisor said about them, by conflict id."""
    _simulated: dict[str, list[ClassifiedConflict]] = field(default_factory=dict, repr=False)

    @property
    def plans(self) -> dict[str, FlightPlan]:
        """Current plan of every aircraft: 01 plus the approved manoeuvres."""
        plans = {p.aircraft_id: p for p in self.data.flight_plans}
        return plans | {a: m.modified_flight_plan for a, m in self.approved.items()}

    def aircraft(self, aircraft_id: str) -> Aircraft:
        return next(a for a in self.data.aircraft if a.id == aircraft_id)

    def conflict(self, conflict_id: str) -> ClassifiedConflict:
        for conflict in self.conflicts:
            if conflict.conflict_id == conflict_id:
                return conflict
        ids = ", ".join(c.conflict_id for c in self.conflicts) or "none"
        raise ManoeuvreError(f"{conflict_id!r} is not a conflict to solve. Conflicts: {ids}")

    def zone(self, conflict: ClassifiedConflict) -> ConstraintZone | None:
        """Zone of an aircraft-zone conflict, None for two aircraft."""
        if conflict.zone_conflict is None:
            return None
        return next(
            z for z in self.constraints.zones if z.zone_id == conflict.zone_conflict.zone_id
        )

    def conflicts_with(self, plan: FlightPlan | None = None) -> list[ClassifiedConflict]:
        """Every conflict of the scenario if ``plan`` replaces the one of its aircraft."""
        key = plan.model_dump_json() if plan else ""
        if key not in self._simulated:
            plans = self.plans | ({plan.aircraft_id: plan} if plan else {})
            found = detect_with_context(
                self.data, self.constraints, self.graph, list(plans.values())
            )
            self._simulated[key] = found.conflicts
        return self._simulated[key]


def _feedback(decision: ValidationDecision, iteration: int) -> list[str]:
    """One line per rejected manoeuvre of a conflict, oldest first."""
    lines = []
    for attempt in decision.attempts_so_far(iteration):
        what = attempt.manoeuvre.option_id or (
            f"{attempt.manoeuvre.type} of {attempt.manoeuvre.aircraft_id}"
        )
        suggestion = f" (suggestion: {attempt.suggestion})" if attempt.suggestion else ""
        lines.append(f"{what} was rejected: {attempt.reason}{suggestion}")
    return lines


def load_situation(conflicts_file: str | Path) -> Situation:
    """Read the attempt from ``02`` or ``04`` and the files next to it."""
    path = Path(conflicts_file)
    approved: dict[str, Manoeuvre] = {}
    rejected: dict[str, list[Manoeuvre]] = {}
    feedback: dict[str, list[str]] = {}
    if path.name == SURVEILLANCE_FILE:
        conflicts = read_output(path, SurveillanceOutput).conflicts
    elif path.name == SAFETY_VALIDATION_FILE:
        validation = read_output(path, SafetyValidationOutput)
        conflicts = validation.rejected_conflicts
        for decision in validation.decisions:
            if decision.decision == "approved":
                approved[decision.manoeuvre.aircraft_id] = decision.manoeuvre
            else:
                rejected[decision.conflict_id] = [
                    attempt.manoeuvre for attempt in decision.attempts_so_far(validation.iteration)
                ]
                feedback[decision.conflict_id] = _feedback(decision, validation.iteration)
    else:
        raise ManoeuvreError(
            f"conflicts_file must be {SURVEILLANCE_FILE} or {SAFETY_VALIDATION_FILE}, "
            f"not {path.name!r}"
        )
    data = read_output(path.parent / DATA_MANAGEMENT_FILE, DataManagementOutput)
    return Situation(
        data=data,
        constraints=read_output(path.parent / AIRSPACE_CONSTRAINTS_FILE, AirspaceConstraintsOutput),
        graph=load_airspace_graph(Path(data.scenario_dir) / "airspace.graphml"),
        conflicts=conflicts,
        approved=approved,
        rejected=rejected,
        feedback=feedback,
    )


# --------------------------------------------------------------------------- one manoeuvre


def _is_multiple(value: float, step: float) -> bool:
    return abs(value / step - round(value / step)) < _EPS


def _level_change(plan: FlightPlan, new_level_ft: float) -> FlightPlan:
    change = new_level_ft - plan.cruise_altitude_ft
    if not change or not _is_multiple(change, LEVEL_STEP_FT) or abs(change) > MAX_LEVEL_CHANGE_FT:
        raise ManoeuvreError(
            f"level_change: {new_level_ft:g} ft is not allowed. Use steps of {LEVEL_STEP_FT:g} ft, "
            f"at most {MAX_LEVEL_CHANGE_FT:g} ft from the planned {plan.cruise_altitude_ft:g} ft"
        )
    if new_level_ft <= 0:
        raise ManoeuvreError("level_change: the new level must be above the ground")
    return plan.model_copy(update={"cruise_altitude_ft": new_level_ft})


def _speed_change(plan: FlightPlan, planned_kt: float, new_speed_kt: float) -> FlightPlan:
    change = new_speed_kt - planned_kt
    limit = MAX_SPEED_CHANGE * planned_kt
    if not change or not _is_multiple(change, SPEED_STEP_KT) or abs(change) > limit + _EPS:
        raise ManoeuvreError(
            f"speed_change: {new_speed_kt:g} kt is not allowed. Use steps of {SPEED_STEP_KT:g} kt "
            f"(0.01 Mach), at most {MAX_SPEED_CHANGE:.0%} ({limit:g} kt) from the planned "
            f"{planned_kt:g} kt"
        )
    return plan.model_copy(update={"cruise_speed_kt": new_speed_kt})


def _delay_or_hold(plan: FlightPlan, delay_s: float, hold_node: str | None) -> FlightPlan:
    if not 0 < delay_s <= MAX_DELAY_S or not _is_multiple(delay_s, DELAY_STEP_S):
        raise ManoeuvreError(
            f"delay_or_hold: {delay_s:g} s is not allowed. Use whole minutes (multiples of "
            f"{DELAY_STEP_S} s), at most {MAX_DELAY_S} s"
        )
    if hold_node is None:
        return plan.model_copy(update={"departure_time_s": plan.departure_time_s + delay_s})
    if hold_node not in plan.route[1:-1]:
        raise ManoeuvreError(
            f"delay_or_hold: cannot hold at {hold_node!r}. Intermediate waypoints of the route: "
            f"{', '.join(plan.route[1:-1]) or 'none'}. Leave hold_node empty to wait on the ground"
        )
    return plan.model_copy(update={"hold_node": hold_node, "hold_s": float(delay_s)})


def _reroute(plan: FlightPlan, new_route: Sequence[str], graph: nx.Graph) -> FlightPlan:
    new_route = list(new_route)
    if new_route == plan.route:
        raise ManoeuvreError("reroute: the new route is the planned one")
    if len(new_route) < 2 or (new_route[0], new_route[-1]) != (plan.route[0], plan.route[-1]):
        raise ManoeuvreError(
            f"reroute: the route must start at {plan.route[0]} and end at {plan.route[-1]}"
        )
    if len(set(new_route)) != len(new_route):
        raise ManoeuvreError("reroute: the route must not visit a waypoint twice")
    changed = plan.model_copy(update={"route": new_route})
    if errors := validate_plan(changed, {plan.aircraft_id}, graph):
        raise ManoeuvreError("reroute: " + "; ".join(errors))
    return changed


def apply_manoeuvre(
    situation: Situation,
    conflict: ClassifiedConflict,
    aircraft_id: str,
    type: ManoeuvreType,
    *,
    new_cruise_altitude_ft: float | None = None,
    new_speed_kt: float | None = None,
    delay_s: float | None = None,
    hold_node: str | None = None,
    new_route: Sequence[str] | None = None,
) -> ManoeuvreChange:
    """The flight plan after a manoeuvre; raises :class:`ManoeuvreError` if it is not allowed.

    The only place where the limits are checked, for the values proposed by an agent and for
    the candidates of :func:`resolution_options`.
    """
    if aircraft_id not in conflict.aircraft:
        raise ManoeuvreError(
            f"{aircraft_id} is not in conflict {conflict.conflict_id} "
            f"({', '.join(conflict.aircraft)})"
        )
    if aircraft_id not in conflict.movable_aircraft:
        raise ManoeuvreError(
            f"{aircraft_id} may not be moved (flight priority). Aircraft that may be moved: "
            f"{', '.join(conflict.movable_aircraft) or 'none'}"
        )
    if aircraft_id in situation.approved:
        raise ManoeuvreError(
            f"{aircraft_id} already has an approved manoeuvre for "
            f"{situation.approved[aircraft_id].conflict_id} and cannot get a second plan"
        )
    parameters = {
        "level_change": {"new_cruise_altitude_ft": new_cruise_altitude_ft},
        "speed_change": {"new_speed_kt": new_speed_kt},
        "delay_or_hold": {"delay_s": delay_s, "hold_node": hold_node},
        "reroute": {"new_route": new_route},
    }
    own = parameters.pop(type)
    needed = next(iter(own))
    if own[needed] is None:
        raise ManoeuvreError(f"{type} needs {needed}")
    if extra := [k for p in parameters.values() for k, v in p.items() if v is not None]:
        raise ManoeuvreError(f"{type} does not use {', '.join(extra)}")

    plan = situation.plans[aircraft_id]
    if type == "level_change":
        changed = _level_change(plan, new_cruise_altitude_ft)
    elif type == "speed_change":
        zone = situation.zone(conflict)
        if zone is not None and zone.source == "weather":
            raise ManoeuvreError(
                "speed_change is not allowed for a weather conflict: speed control is not "
                "reliable during weather avoidance"
            )
        planned_kt = plan.cruise_speed_kt or situation.aircraft(aircraft_id).speed_kt
        changed = _speed_change(plan, planned_kt, new_speed_kt)
    elif type == "delay_or_hold":
        changed = _delay_or_hold(plan, delay_s, hold_node)
        own["delay_s"] = round(delay_s)
    else:
        changed = _reroute(plan, new_route, situation.graph)
        own["new_route"] = changed.route
    return ManoeuvreChange(aircraft_id=aircraft_id, type=type, modified_flight_plan=changed, **own)


def option_id_for(conflict_id: str, change: ManoeuvreChange) -> str:
    """Stable, readable id: the same manoeuvre has the same id in every call and on every retry,
    so the feedback of the supervisor never refers to a different option."""
    if change.type == "level_change":
        what = f"FL{change.new_cruise_altitude_ft / 100:g}"
    elif change.type == "speed_change":
        what = f"{change.new_speed_kt:g}kt"
    elif change.type == "reroute":
        what = "via-" + "-".join(change.new_route)
    else:
        where = f"hold-{change.hold_node}" if change.hold_node else "delay"
        what = f"{where}-{change.delay_s // 60}min"
    return f"{conflict_id}/{change.aircraft_id}-{what}"


def simulate(
    situation: Situation, conflict: ClassifiedConflict, change: ManoeuvreChange
) -> SimulationResult:
    """Run the detector on the current plans with ``change`` applied.

    What counts is what the manoeuvre is responsible for: the conflicts of the aircraft it moves
    and the new ones it gives to others (e.g. at an airport with reduced capacity). The other
    conflicts of the scenario are solved by their own manoeuvres.
    """
    before = {c.conflict_id for c in situation.conflicts_with()}
    left = [
        c
        for c in situation.conflicts_with(change.modified_flight_plan)
        if change.aircraft_id in c.aircraft or c.conflict_id not in before
    ]
    return SimulationResult(
        **change.model_dump(),
        option_id=option_id_for(conflict.conflict_id, change),
        conflict_free=not left,
        remaining_conflicts=[c.conflict_id for c in left],
        resulting_conflicts=left,
    )


# --------------------------------------------------------------------------- candidates


def _length_nm(route: Sequence[str], graph: nx.Graph) -> float:
    return sum(
        float(graph[a][b]["distance_nm"]) for a, b in zip(route[:-1], route[1:], strict=True)
    )


def alternative_routes(plan: FlightPlan, graph: nx.Graph) -> list[list[str]]:
    """The ``MAX_REROUTES`` shortest paths between the ends of a route, without the route."""
    start, end = plan.route[0], plan.route[-1]
    if start == end:
        return []
    paths = nx.shortest_simple_paths(
        graph, start, end, weight=lambda a, b, edge: float(edge["distance_nm"])
    )
    return list(islice((p for p in paths if p != plan.route), MAX_REROUTES))


def candidate_changes(
    situation: Situation, conflict: ClassifiedConflict, aircraft_id: str
) -> Iterator[ManoeuvreChange]:
    """Every allowed manoeuvre of an aircraft for a conflict: a finite set."""
    if aircraft_id in situation.approved:
        approved = situation.approved[aircraft_id]
        yield ManoeuvreChange(**approved.model_dump(include=set(ManoeuvreChange.model_fields)))
        return

    plan = situation.plans[aircraft_id]
    aircraft = situation.aircraft(aircraft_id)
    zone = situation.zone(conflict)

    def change(type: ManoeuvreType, **parameters) -> ManoeuvreChange:
        return apply_manoeuvre(situation, conflict, aircraft_id, type, **parameters)

    for step in range(1, int(MAX_LEVEL_CHANGE_FT / LEVEL_STEP_FT) + 1):
        for level in (
            plan.cruise_altitude_ft + step * LEVEL_STEP_FT,
            plan.cruise_altitude_ft - step * LEVEL_STEP_FT,
        ):
            if level > 0:
                yield change("level_change", new_cruise_altitude_ft=level)

    if zone is None or zone.source != "weather":
        planned_kt = plan.cruise_speed_kt or aircraft.speed_kt
        for step in range(1, int(MAX_SPEED_CHANGE * planned_kt / SPEED_STEP_KT + _EPS) + 1):
            yield change("speed_change", new_speed_kt=planned_kt - step * SPEED_STEP_KT)
            yield change("speed_change", new_speed_kt=planned_kt + step * SPEED_STEP_KT)

    for route in alternative_routes(plan, situation.graph):
        yield change("reroute", new_route=route)

    # Holding after the conflict cannot solve it, so only the waypoints before it are tried.
    points = build_trajectory(plan, aircraft, situation.graph, wind=situation.constraints.wind)[
        1:-1
    ]
    before = [p.node_id for p in points if p.time_s < conflict.time_to_conflict_s]
    for delay_s in range(DELAY_STEP_S, MAX_DELAY_S + 1, DELAY_STEP_S):
        for hold_node in [None, *dict.fromkeys(before)]:
            yield change("delay_or_hold", delay_s=delay_s, hold_node=hold_node)


def _rank(
    situation: Situation, conflict: ClassifiedConflict, option: ManoeuvreOption
) -> tuple[int, int, float, bool, bool, str]:
    """Sort key of an option (rule in the module docstring)."""
    left = len(option.remaining_conflicts)
    if option.aircraft_id in situation.approved:  # already flown like this: nothing else changes
        return (left, -1, 0.0, False, False, option.option_id)
    plan = situation.plans[option.aircraft_id]
    if option.type == "level_change":
        change = option.new_cruise_altitude_ft - plan.cruise_altitude_ft
        size, second_choice = abs(change), change < 0
    elif option.type == "speed_change":
        planned_kt = plan.cruise_speed_kt or situation.aircraft(option.aircraft_id).speed_kt
        change = option.new_speed_kt - planned_kt
        size, second_choice = abs(change), change > 0
    elif option.type == "reroute":
        graph = situation.graph
        extra = _length_nm(option.new_route, graph) - _length_nm(plan.route, graph)
        size, second_choice = max(0.0, round(extra, 6)), False
    else:
        size, second_choice = option.delay_s, option.hold_node is not None
    return (
        left,
        TYPE_ORDER.index(option.type),
        size,
        option.aircraft_id in conflict.priority_aircraft,
        second_choice,
        option.option_id,
    )


def _shortlist(options: Sequence[ManoeuvreOption], per_type: int) -> list[ManoeuvreOption]:
    """Best options of each type, in the same order; only the conflict-free ones if any."""
    pool = [o for o in options if o.conflict_free] or options
    seen: dict[str, int] = {}
    kept = []
    for option in pool:
        seen[option.type] = seen.get(option.type, 0) + 1
        if seen[option.type] <= per_type:
            kept.append(option)
    return kept


def _note(
    situation: Situation, conflict: ClassifiedConflict, options: Sequence[ManoeuvreOption]
) -> str:
    if not conflict.movable_aircraft:
        return "Neither aircraft may be moved (flight priority): a human controller must decide."
    if any(o.conflict_free for o in options):
        return ""
    fixed = [a for a in conflict.movable_aircraft if a in situation.approved]
    note = "No allowed manoeuvre of one aircraft leaves it without conflicts."
    if fixed:
        note += f" Already moved by an approved manoeuvre: {', '.join(fixed)}."
    return note


def conflict_clusters(situation: Situation) -> list[list[str]]:
    """Independent groups of the conflicts to solve, in their order.

    Two conflicts depend on each other if they share an aircraft (one aircraft has one plan) or
    an airport with reduced capacity (moving one arrival changes which ones are over the limit).
    """
    graph = nx.Graph()
    for conflict in situation.conflicts:
        graph.add_node(conflict.conflict_id)
        shared = [("aircraft", a) for a in conflict.aircraft]
        zone = situation.zone(conflict)
        if zone is not None and zone.type == "reduced_capacity":
            shared.append(("airport", zone.zone_id))
        graph.add_edges_from((conflict.conflict_id, item) for item in shared)
    order = [c.conflict_id for c in situation.conflicts]
    groups = [[i for i in order if i in part] for part in nx.connected_components(graph)]
    return sorted(groups, key=lambda group: order.index(group[0]))


def resolution_options(situation: Situation, per_type: int | None = None) -> ResolutionOptions:
    """Simulated and ranked options of every conflict to solve, and the independent clusters.

    ``per_type`` keeps only the best options of each type (what the agents see). Without it the
    result has every allowed manoeuvre, so code can resolve any id with
    ``Manoeuvre.from_choice``. The manoeuvres already rejected for a conflict are left out.
    """
    entries = []
    for conflict in situation.conflicts:
        already = [m.modified_flight_plan for m in situation.rejected.get(conflict.conflict_id, [])]
        options = [
            ManoeuvreOption(
                **simulate(situation, conflict, change).model_dump(exclude={"resulting_conflicts"})
            )
            for aircraft_id in conflict.movable_aircraft
            for change in candidate_changes(situation, conflict, aircraft_id)
            if change.modified_flight_plan not in already
        ]
        options.sort(key=lambda o: _rank(situation, conflict, o))
        entries.append(
            ConflictOptions(
                conflict_id=conflict.conflict_id,
                options=options if per_type is None else _shortlist(options, per_type),
                note=_note(situation, conflict, options),
                feedback=situation.feedback.get(conflict.conflict_id, []),
            )
        )
    return ResolutionOptions(conflicts=entries, clusters=conflict_clusters(situation))


def best_manoeuvres(situation: Situation) -> list[Manoeuvre]:
    """The best option of every conflict to solve, chosen by code.

    One conflict after another: the aircraft moved for a conflict keeps that plan for the next
    ones, so conflicts that share an aircraft are solved together. A conflict without any allowed
    option gets no manoeuvre.
    """
    current, chosen = situation, []
    for conflict in situation.conflicts:
        now = replace(current, conflicts=[conflict], _simulated={})
        (entry,) = resolution_options(now).conflicts
        if not entry.options:
            continue
        best = entry.options[0]
        left = ", ".join(best.remaining_conflicts)
        manoeuvre = Manoeuvre(
            **best.model_dump(include=set(ManoeuvreChange.model_fields)),
            conflict_id=conflict.conflict_id,
            option_id=best.option_id,
            rationale="Best option of the tool: "
            + (f"it still leaves {left}." if left else "smallest change without conflicts."),
        )
        chosen.append(manoeuvre)
        current = replace(current, approved=current.approved | {best.aircraft_id: manoeuvre})
    return chosen


def tactical_output(conflicts_file: str | Path, manoeuvres: Sequence[Manoeuvre]) -> TacticalOutput:
    """Content of ``03``: on a retry, the manoeuvres approved in ``04`` and then the new ones."""
    path = Path(conflicts_file)
    if path.name != SAFETY_VALIDATION_FILE:
        return TacticalOutput(manoeuvres=list(manoeuvres))
    validation = read_output(path, SafetyValidationOutput)
    kept = [d.manoeuvre for d in validation.decisions if d.decision == "approved"]
    return TacticalOutput(iteration=validation.iteration + 1, manoeuvres=[*kept, *manoeuvres])


# --------------------------------------------------------------------------- tools


class ManoeuvreSimulatorInput(BaseModel):
    conflict_id: str = Field(..., description="Conflict to solve, e.g. AC1-AC2@112.5")
    aircraft_id: str = Field(..., description="Aircraft to move; it must be movable")
    type: ManoeuvreType = Field(
        ..., description="level_change, speed_change, delay_or_hold or reroute"
    )
    new_cruise_altitude_ft: float | None = Field(
        None,
        description=f"level_change only: steps of {LEVEL_STEP_FT:g} ft, at most "
        f"{MAX_LEVEL_CHANGE_FT:g} ft from the planned level",
    )
    new_speed_kt: float | None = Field(
        None,
        description=f"speed_change only: steps of {SPEED_STEP_KT:g} kt, at most "
        f"{MAX_SPEED_CHANGE:.0%} from the planned speed; not for weather conflicts",
    )
    delay_s: float | None = Field(
        None, description=f"delay_or_hold only: whole minutes in seconds, at most {MAX_DELAY_S}"
    )
    hold_node: str | None = Field(
        None, description="delay_or_hold only: waypoint to hold at; empty = wait on the ground"
    )
    new_route: list[str] | None = Field(
        None, description="reroute only: another path between the same first and last waypoint"
    )


class ManoeuvreSimulatorTool(BaseTool):
    name: str = "manoeuvre_simulator"
    description: str = (
        "Tests one manoeuvre: applies it to the flight plan of an aircraft and runs the conflict "
        "detector on the result. Returns JSON with the option id, the modified flight plan, "
        "whether it is conflict-free and the conflicts that remain (aircraft and zones). If the "
        "manoeuvre is not allowed, returns an error with the values that are."
    )
    args_schema: type[BaseModel] = ManoeuvreSimulatorInput
    cache_function: Callable[..., bool] = never_cache
    conflicts_file: str = ""
    """``02`` or ``04``, set by code."""

    def _run(self, conflict_id: str, **manoeuvre) -> str:
        # Agents often send "" or [] for a parameter they do not use.
        manoeuvre = {k: v for k, v in manoeuvre.items() if v not in ("", [])}
        try:
            situation = load_situation(self.conflicts_file)
            conflict = situation.conflict(conflict_id)
            change = apply_manoeuvre(situation, conflict, **manoeuvre)
        except ManoeuvreError as error:
            return ManoeuvreRejected(error=str(error)).model_dump_json(indent=2)
        return simulate(situation, conflict, change).model_dump_json(indent=2, exclude_none=True)


class ManoeuvreRejected(BaseModel):
    """Answer of the simulator to a manoeuvre outside the limits: nothing was simulated."""

    allowed: bool = False
    error: str


class ResolutionOptionsInput(BaseModel):
    """No arguments."""


class ResolutionOptionsTool(BaseTool):
    name: str = "resolution_options"
    description: str = (
        "Lists the allowed manoeuvres for each conflict to solve, already simulated with the "
        "conflict detector. Returns JSON with the best options of each type per conflict, best "
        "first (conflict-free, then the smallest change), each with its option_id, and the "
        "independent clusters of conflicts. Aircraft that may not be moved and manoeuvres "
        "already rejected are never listed; the supervisor's feedback on them is. It takes no "
        "arguments and always returns the same list: call it once."
    )
    args_schema: type[BaseModel] = ResolutionOptionsInput
    cache_function: Callable[..., bool] = never_cache
    conflicts_file: str = ""
    """``02`` or ``04``, set by code."""

    def _run(self) -> str:
        options = resolution_options(load_situation(self.conflicts_file), OPTIONS_PER_TYPE)
        # Not indented: the list is long and the agent has to read all of it.
        return options.model_dump_json(exclude_none=True)

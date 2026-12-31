"""Contract between crews: one Pydantic model per intermediate file in ``output/``.

Every crew reads the files of the previous crews and writes exactly one of these files
(design rule 4, "Files as the interface"). The flow, the tools and the crews (as
``output_pydantic``) all use the models below, so a crew can be developed and tested on its
own as long as it respects them.

- ``01_data_management.json``: :class:`DataManagementOutput` (Data Management)
- ``01b_airspace_constraints.json``: :class:`AirspaceConstraintsOutput` (Airspace Constraints)
- ``02_surveillance.json``: :class:`SurveillanceOutput` (Surveillance & Conflict)
- ``03_tactical_resolution.json``: :class:`TacticalOutput` (Tactical Resolution)
- ``04_safety_validation.json``: :class:`SafetyValidationOutput` (Safety Validation)

Tactical Resolution never reads the raw files (issue #32). ``02`` is its self-contained input on
the first attempt and ``04`` on a retry: code copies into them everything the Resolution
Options Analyst needs (aircraft that may be moved, handling rules, nearby zones, the rejected
manoeuvre, the reason, the remaining conflicts and the earlier rejected attempts).

Agents only add their decisions (rule 3: numbers come from tools, decisions come from agents),
and code merges them with the facts. The Data Management agents return the ids of the valid and
rejected plans, the ids with a trajectory and the priority of each aircraft
(:class:`ScenarioCheck`, :class:`TrajectoryCheck`, :class:`PriorityAssignments`). The Conflict
Analyst returns type, severity and order per
conflict id (:class:`ConflictClassifications`); the Executive Controller returns the id of an
option of ``ResolutionOptionsTool`` (:class:`ManoeuvreChoices`, turned into a
:class:`Manoeuvre` by code); the Verification Officer returns the ids of the remaining
conflicts (:class:`VerificationReport`); the ATC Supervisor returns a :class:`SupervisorReview` per
conflict. No language model writes a number (checked by ``tests/test_models.py``).

The field descriptions are read by the agents when these models are used as structured
outputs, so they must stay short and precise. Units are always explicit in the field name:
seconds from the start of the scenario (``_s``), feet (``_ft``), flight levels (``_fl``,
hundreds of feet), knots (``_kt``) and nautical miles (``_nm``).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, TypeVar

from pydantic import BaseModel, Field, model_validator

from atc_flow.tools.conflict_detection import (
    Aircraft,
    Conflict,
    FlightPlan,
    PlanValidationError,
    TrajectoryPoint,
    ZoneConflict,
)

# --------------------------------------------------------------------------- file names

DATA_MANAGEMENT_FILE = "01_data_management.json"
AIRSPACE_CONSTRAINTS_FILE = "01b_airspace_constraints.json"
SURVEILLANCE_FILE = "02_surveillance.json"
TACTICAL_RESOLUTION_FILE = "03_tactical_resolution.json"
SAFETY_VALIDATION_FILE = "04_safety_validation.json"
REPORT_FILE = "report.md"

# --------------------------------------------------------------------------- closed vocabularies

PriorityLevel = Literal["normal", "priority", "emergency"]
"""``priority``: special handling (STS/HOSP, STS/MEDEVAC...); ``emergency``: squawk 7700."""

ZoneSource = Literal["weather", "airspace", "airport"]

ZoneType = Literal[
    "storm",
    "turbulence",
    "icing",
    "restricted",
    "military",
    "danger",
    "closure",
    "ground_stop",
    "reduced_capacity",
    "works",
    "incident",
]

_ZONE_TYPES_BY_SOURCE: dict[str, set[str]] = {
    "weather": {"storm", "turbulence", "icing"},
    "airspace": {"restricted", "military", "danger"},
    "airport": {"closure", "ground_stop", "reduced_capacity", "works", "incident"},
}

Severity = Literal["low", "medium", "high", "critical"]

ConflictType = Literal["head_on", "crossing", "same_direction", "aircraft_zone", "airport"]

ManoeuvreType = Literal["level_change", "speed_change", "delay_or_hold", "reroute"]
"""The four manoeuvres of the design (Task 1 report, Table "Manoeuvres")."""

MAX_LEVEL_CHANGE_FT = 4000.0
"""Largest level change. The weather snapshot and ``nearby_zones`` cover the same band."""

MAX_DELAY_S = 1800
"""Longest delay or hold. The weather snapshot and ``nearby_zones`` cover the same time."""

Decision = Literal["approved", "rejected"]

# --------------------------------------------------------------------------- shared pieces


class TimeWindow(BaseModel):
    """Closed time interval, in seconds from the start of the scenario."""

    start_s: float = Field(ge=0, description="Start of the window (s from scenario start)")
    end_s: float = Field(ge=0, description="End of the window (s from scenario start)")

    @model_validator(mode="after")
    def _ordered(self) -> TimeWindow:
        if self.end_s < self.start_s:
            raise ValueError("end_s must be greater than or equal to start_s")
        return self


class LatLon(BaseModel):
    """Geographic point in decimal degrees."""

    latitude: float = Field(ge=-90, le=90, description="Latitude in decimal degrees")
    longitude: float = Field(ge=-180, le=180, description="Longitude in decimal degrees")


class CircleArea(BaseModel):
    """Circular area around a point."""

    kind: Literal["circle"] = Field("circle", description="Geometry discriminator")
    center: LatLon = Field(description="Centre of the circle")
    radius_nm: float = Field(gt=0, description="Radius in nautical miles")


class PolygonArea(BaseModel):
    """Closed polygon; the last point is joined to the first one."""

    kind: Literal["polygon"] = Field("polygon", description="Geometry discriminator")
    points: list[LatLon] = Field(min_length=3, description="Vertices in order, at least three")


class NodeArea(BaseModel):
    """A single node of the airspace graph, used for airport constraints."""

    kind: Literal["node"] = Field("node", description="Geometry discriminator")
    node_id: str = Field(description="Airport node of the airspace graph")


ZoneGeometry = Annotated[CircleArea | PolygonArea | NodeArea, Field(discriminator="kind")]


# --------------------------------------------------------------------------- 01 data management


class AircraftRecord(Aircraft):
    """Aircraft after normalisation, with the optional status of its flight plan."""

    status: str | None = Field(
        None,
        description="Special-handling indicator (e.g. STS/HOSP, STS/MEDEVAC) or squawk 7700",
    )


class Trajectory(BaseModel):
    """Nominal 4D trajectory of one valid flight plan."""

    aircraft_id: str = Field(description="Aircraft that flies this trajectory")
    points: list[TrajectoryPoint] = Field(
        description="Position, altitude and ETA at each waypoint, in route order"
    )


class AircraftPriority(BaseModel):
    """Priority level and handling rules assigned by the Flight Priority Officer."""

    aircraft_id: str = Field(description="Aircraft the priority applies to")
    level: PriorityLevel = Field("normal", description="normal, priority or emergency")
    may_be_moved: bool = Field(
        True,
        description="False if Tactical Resolution must move the other aircraft instead; it does "
        "not apply to a conflict with a zone, where there is no other aircraft",
    )
    handling_rules: list[str] = Field(
        default_factory=list, description="Short rules for Tactical Resolution, one per item"
    )


class DataManagementOutput(BaseModel):
    """Content of ``01_data_management.json``: validated, normalised scenario."""

    scenario_dir: str = Field(description="Folder of the scenario input files")
    aircraft: list[AircraftRecord] = Field(description="Every aircraft of the scenario")
    flight_plans: list[FlightPlan] = Field(description="Valid flight plans only")
    rejected_plans: list[PlanValidationError] = Field(
        default_factory=list,
        description="Invalid flight plans with their reasons; never repaired",
    )
    trajectories: list[Trajectory] = Field(
        default_factory=list, description="One nominal trajectory per valid flight plan"
    )
    priorities: list[AircraftPriority] = Field(
        default_factory=list, description="One entry per aircraft"
    )

    @property
    def has_valid_plans(self) -> bool:
        return bool(self.flight_plans)


class ScenarioCheck(BaseModel):
    """Answer of the Flight Data Assistant: which flight plans can be used."""

    valid_aircraft: list[str] = Field(
        description="aircraft_id of every plan in flight_plans of the tool"
    )
    rejected_aircraft: list[str] = Field(
        description="aircraft_id of every plan in rejected_plans of the tool; empty if none"
    )


class TrajectoryCheck(BaseModel):
    """Answer of the Trajectory Planner: which flights have a nominal trajectory."""

    aircraft_ids: list[str] = Field(description="aircraft_id of every trajectory of the tool")


class PriorityAssignment(BaseModel):
    """Priority of one aircraft. Code adds the handling rules of the tool."""

    aircraft_id: str = Field(description="Aircraft the priority applies to")
    level: PriorityLevel = Field(description="normal, priority or emergency")
    may_be_moved: bool = Field(description="false if the other aircraft must be moved instead")


class PriorityAssignments(BaseModel):
    """Answer of the Flight Priority Officer: one entry per aircraft of the scenario."""

    priorities: list[PriorityAssignment] = Field(description="One entry per aircraft")


# --------------------------------------------------------------------------- 01b constraints


class WindSample(BaseModel):
    """Wind at one grid point, hour and flight level of the weather snapshot."""

    position: LatLon = Field(description="Grid point")
    time_s: float = Field(ge=0, description="Time of the sample (s from scenario start)")
    flight_level: int = Field(ge=0, description="Flight level (hundreds of feet)")
    direction_deg: float = Field(
        ge=0, lt=360, description="Direction the wind blows FROM, degrees true"
    )
    speed_kt: float = Field(ge=0, description="Wind speed in knots")


class ConstraintZone(BaseModel):
    """Any restriction of the airspace: weather hazard, restricted area or airport constraint.

    Airport constraints sit on a graph node and have no altitude band; every other zone is an
    area (circle or polygon) with a flight-level band.
    """

    zone_id: str = Field(description="Unique identifier, e.g. WX1, R12, APT-B")
    type: ZoneType = Field(description="Kind of restriction")
    source: ZoneSource = Field(description="weather, airspace or airport")
    geometry: ZoneGeometry = Field(description="circle, polygon, or node for airports")
    lower_fl: int | None = Field(None, ge=0, description="Lower flight level; None for airports")
    upper_fl: int | None = Field(None, ge=0, description="Upper flight level; None for airports")
    time_windows: list[TimeWindow] = Field(
        min_length=1, description="When the zone is active (s from scenario start)"
    )
    severity: Severity = Field("medium", description="low, medium, high or critical")
    affected_movements: Literal["departures", "arrivals", "both"] | None = Field(
        None, description="Airport constraints only: movements affected"
    )
    max_movements_per_hour: int | None = Field(
        None, ge=0, description="Reduced capacity only: maximum movements per hour"
    )
    description: str = Field("", description="One sentence for the report")

    @model_validator(mode="after")
    def _consistent(self) -> ConstraintZone:
        if self.type not in _ZONE_TYPES_BY_SOURCE[self.source]:
            raise ValueError(f"zone type {self.type!r} does not belong to source {self.source!r}")
        is_node = self.geometry.kind == "node"
        if self.source == "airport":
            if not is_node:
                raise ValueError("airport constraints must use a node geometry")
            if self.lower_fl is not None or self.upper_fl is not None:
                raise ValueError("airport constraints have no flight-level band")
            if self.affected_movements is None:
                raise ValueError("airport constraints must state the affected movements")
        else:
            if is_node:
                raise ValueError("only airport constraints can use a node geometry")
            if self.lower_fl is None or self.upper_fl is None:
                raise ValueError("weather and airspace zones need lower_fl and upper_fl")
            if self.upper_fl < self.lower_fl:
                raise ValueError("upper_fl must be greater than or equal to lower_fl")
        if (self.type == "reduced_capacity") != (self.max_movements_per_hour is not None):
            raise ValueError(
                "max_movements_per_hour is required for, and only for, reduced_capacity"
            )
        return self


class AirspaceConstraintsOutput(BaseModel):
    """Content of ``01b_airspace_constraints.json``: wind and constraint zones."""

    wind: list[WindSample] = Field(
        default_factory=list, description="Wind per grid point, hour and flight level"
    )
    zones: list[ConstraintZone] = Field(
        default_factory=list, description="Every active restriction, whatever its source"
    )
    coverage_gaps: list[str] = Field(
        default_factory=list,
        description="Areas, levels or times not covered by the weather snapshot",
    )


# --------------------------------------------------------------------------- 02 surveillance


def conflict_id_for(conflict: Conflict | ZoneConflict) -> str:
    """Stable identifier, the same in every file and on every retry.

    ``AC1-AC2@112.5`` for two aircraft, ``AC1-WX1@300`` for an aircraft and a zone.
    """
    if isinstance(conflict, Conflict):
        return f"{conflict.aircraft_1}-{conflict.aircraft_2}@{conflict.time_s:g}"
    return f"{conflict.aircraft_id}-{conflict.zone_id}@{conflict.entry_time_s:g}"


class ClassifiedConflict(BaseModel):
    """One conflict with everything Tactical Resolution needs to solve it.

    Exactly one of ``aircraft_conflict`` and ``zone_conflict`` is set. Code fills every field
    from the detector, ``01`` and ``01b``; the Conflict Analyst only sets ``conflict_type`` and
    ``severity`` (and the order of the list). The numbers must not be changed.
    """

    conflict_id: str = Field(description="Stable id, see conflict_id_for()")
    aircraft_conflict: Conflict | None = Field(
        None, description="Detector output for an aircraft-aircraft conflict"
    )
    zone_conflict: ZoneConflict | None = Field(
        None, description="Detector output for an aircraft-zone conflict"
    )
    conflict_type: ConflictType | None = Field(
        None, description="Set by the Conflict Analyst; None until classified"
    )
    severity: Severity | None = Field(
        None, description="Set by the Conflict Analyst; None until classified"
    )
    time_to_conflict_s: float = Field(
        ge=0, description="Seconds from scenario start to the first detection of the conflict"
    )
    priority_aircraft: list[str] = Field(
        default_factory=list, description="Aircraft involved with a priority or emergency level"
    )
    movable_aircraft: list[str] = Field(
        default_factory=list,
        description="Aircraft involved that Tactical Resolution may move: the FPO rules of 01 "
        "between two aircraft, always the aircraft in a conflict with a zone",
    )
    handling_rules: dict[str, list[str]] = Field(
        default_factory=dict,
        description="FPO handling rules of the aircraft involved, by aircraft id",
    )
    nearby_zones: list[str] = Field(
        default_factory=list,
        description="Ids of the constraint zones of 01b to keep in mind when solving it",
    )

    @model_validator(mode="after")
    def _exactly_one(self) -> ClassifiedConflict:
        if (self.aircraft_conflict is None) == (self.zone_conflict is None):
            raise ValueError("set exactly one of aircraft_conflict and zone_conflict")
        return self

    @property
    def aircraft(self) -> list[str]:
        if self.aircraft_conflict is not None:
            return [self.aircraft_conflict.aircraft_1, self.aircraft_conflict.aircraft_2]
        return [self.zone_conflict.aircraft_id]

    @classmethod
    def from_detection(
        cls,
        conflict: Conflict | ZoneConflict,
        priorities: Sequence[AircraftPriority] = (),
        nearby_zones: Sequence[str] = (),
    ) -> ClassifiedConflict:
        """Wrap a detector result with the context of ``01`` and ``01b``, not yet classified.

        An aircraft without an entry in ``priorities`` is a normal flight that may be moved.
        ``may_be_moved=False`` means "move the other aircraft", so it only applies between two
        aircraft: a priority flight alone against a zone has to avoid it like any other.
        """
        if isinstance(conflict, Conflict):
            involved = [conflict.aircraft_1, conflict.aircraft_2]
            detection = {"aircraft_conflict": conflict, "time_to_conflict_s": conflict.time_s}
        else:
            involved = [conflict.aircraft_id]
            detection = {"zone_conflict": conflict, "time_to_conflict_s": conflict.entry_time_s}
        by_id = {p.aircraft_id: p for p in priorities}
        own = [by_id.get(a, AircraftPriority(aircraft_id=a)) for a in involved]
        return cls(
            conflict_id=conflict_id_for(conflict),
            **detection,
            priority_aircraft=[p.aircraft_id for p in own if p.level != "normal"],
            movable_aircraft=[
                p.aircraft_id for p in own if p.may_be_moved or isinstance(conflict, ZoneConflict)
            ],
            handling_rules={p.aircraft_id: p.handling_rules for p in own if p.handling_rules},
            nearby_zones=list(nearby_zones),
        )


class SurveillanceOutput(BaseModel):
    """Content of ``02_surveillance.json``: every conflict, sorted by priority.

    Self-contained input of Tactical Resolution on the first attempt.
    """

    conflicts: list[ClassifiedConflict] = Field(
        default_factory=list, description="Conflicts sorted by priority, most urgent first"
    )
    checked_aircraft: list[str] = Field(
        default_factory=list, description="Aircraft with a valid plan, i.e. actually checked"
    )
    lateral_threshold_nm: float = Field(description="Lateral separation minimum used (NM)")
    vertical_threshold_ft: float = Field(description="Vertical separation minimum used (ft)")
    classified_by: Literal["code", "crew", "fallback"] = Field(
        "code",
        description="Who set type, severity and order: code, crew, or fallback (code "
        "because the crew failed)",
    )
    crew_error: str | None = Field(None, description="Error of the crew, if fallback")

    @property
    def has_conflicts(self) -> bool:
        return bool(self.conflicts)

    def with_classifications(self, classifications: ConflictClassifications) -> SurveillanceOutput:
        """Apply the Conflict Analyst's decisions: type, severity and order. The conflicts and
        their numbers are kept as they are; raises if a conflict is missing or unknown."""
        by_id = {c.conflict_id: c for c in self.conflicts}
        ids = [c.conflict_id for c in classifications.classifications]
        if sorted(ids) != sorted(by_id):
            raise ValueError(f"classifications {ids} do not match the conflicts {list(by_id)}")
        conflicts = [
            by_id[c.conflict_id].model_copy(
                update={"conflict_type": c.conflict_type, "severity": c.severity}
            )
            for c in classifications.classifications
        ]
        return self.model_copy(update={"conflicts": conflicts})


class ConflictClassification(BaseModel):
    """Decision of the Conflict Analyst on one conflict, referred to by id."""

    conflict_id: str = Field(description="Conflict being classified")
    conflict_type: ConflictType = Field(description="Type of conflict")
    severity: Severity = Field(description="low, medium, high or critical")


class ConflictClassifications(BaseModel):
    """Structured output of the Conflict Analyst; code applies it to 02."""

    classifications: list[ConflictClassification] = Field(
        default_factory=list, description="One entry per conflict, most urgent first"
    )


# --------------------------------------------------------------------------- 03 tactical


class ManoeuvreChange(BaseModel):
    """What a manoeuvre changes in the flight plan of one aircraft.

    Only the parameter of the chosen ``type`` is set: ``new_cruise_altitude_ft`` for
    level_change, ``new_speed_kt`` for speed_change, ``delay_s`` (and optionally ``hold_node``)
    for delay_or_hold, ``new_route`` for reroute.
    """

    aircraft_id: str = Field(description="Aircraft that is moved")
    type: ManoeuvreType = Field(description="level_change, speed_change, delay_or_hold, reroute")
    new_cruise_altitude_ft: float | None = Field(None, ge=0, description="level_change only")
    new_speed_kt: float | None = Field(None, gt=0, description="speed_change only")
    delay_s: int | None = Field(None, gt=0, description="delay_or_hold only, whole minutes")
    hold_node: str | None = Field(
        None, description="delay_or_hold only: hold at this waypoint; None = ground delay"
    )
    new_route: list[str] | None = Field(None, min_length=2, description="reroute only")
    modified_flight_plan: FlightPlan = Field(description="Flight plan after the manoeuvre")

    @model_validator(mode="after")
    def _parameters_match_type(self) -> ManoeuvreChange:
        params = {
            "level_change": self.new_cruise_altitude_ft,
            "speed_change": self.new_speed_kt,
            "delay_or_hold": self.delay_s,
            "reroute": self.new_route,
        }
        if params[self.type] is None:
            raise ValueError(f"{self.type} needs its parameter")
        extra = [name for name, value in params.items() if name != self.type and value is not None]
        if extra or (self.hold_node is not None and self.type != "delay_or_hold"):
            raise ValueError(f"{self.type} must not set the parameters of other manoeuvres")
        if self.delay_s is not None and self.delay_s % 60:
            raise ValueError("delay_s must be a whole number of minutes")
        if self.modified_flight_plan.aircraft_id != self.aircraft_id:
            raise ValueError("modified_flight_plan belongs to another aircraft")
        return self


class ManoeuvreOption(ManoeuvreChange):
    """A candidate manoeuvre for one conflict, built and simulated by ``ResolutionOptionsTool``.

    Only the tool writes options; agents refer to them by ``option_id``.
    """

    option_id: str = Field(
        description="Conflict and manoeuvre, e.g. AC1-AC2@112.5/AC2-FL320; the same manoeuvre "
        "has the same id on every retry"
    )
    conflict_free: bool = Field(
        description="True if, after it, the aircraft it moves has no conflict and no other "
        "aircraft gets a new one"
    )
    remaining_conflicts: list[str] = Field(
        default_factory=list,
        description="Conflicts found by the detector after it: those of the aircraft it moves "
        "and the new ones. The unrelated conflicts of the scenario are not listed",
    )


class SimulationResult(ManoeuvreOption):
    """Output of ``ManoeuvreSimulatorTool``: the option plus the conflicts it leaves."""

    resulting_conflicts: list[ClassifiedConflict] = Field(
        default_factory=list, description="Detail of remaining_conflicts, with their context"
    )


class ConflictOptions(BaseModel):
    """Simulated options of one conflict, as returned by ``ResolutionOptionsTool``."""

    conflict_id: str = Field(description="Conflict these options solve")
    options: list[ManoeuvreOption] = Field(
        description="Simulated candidates, conflict-free and smallest deviation first"
    )
    note: str = Field("", description="Why there is no option, or no conflict-free option")
    feedback: list[str] = Field(
        default_factory=list,
        description="On a retry: each rejected manoeuvre with the supervisor's reason and "
        "suggestion, oldest first",
    )


class ResolutionOptions(BaseModel):
    """Output of ``ResolutionOptionsTool``: the options of every conflict and the independent
    clusters. Deterministic, so code can resolve the option chosen by the Executive Controller."""

    conflicts: list[ConflictOptions] = Field(
        default_factory=list, description="Options per conflict to solve, in priority order"
    )
    clusters: list[list[str]] = Field(
        default_factory=list,
        description="Independent groups of conflict ids (connected components)",
    )

    def option(self, conflict_id: str, option_id: str) -> ManoeuvreOption:
        """The option ``option_id`` of ``conflict_id``; raises if the tool did not produce it."""
        for entry in self.conflicts:
            if entry.conflict_id == conflict_id:
                for option in entry.options:
                    if option.option_id == option_id:
                        return option
        raise ValueError(f"{option_id!r} is not an option of conflict {conflict_id!r}")


class ConflictBrief(BaseModel):
    """What the Resolution Options Analyst tells the Executive Controller about one conflict.
    Options are referred to by id; their values stay in the tool output."""

    conflict_id: str = Field(description="Conflict this brief is about")
    shortlisted_option_ids: list[str] = Field(
        description="Ids of the options worth considering, best first"
    )
    feedback: str | None = Field(
        None, description="On a retry: why the last manoeuvre was rejected and what to try"
    )
    notes: str = Field("", description="One line per shortlisted option for the controller")


class OptionsBrief(BaseModel):
    """Output of the Resolution Options Analyst, passed to the Executive Controller inside the
    Tactical Resolution crew (it is not an intermediate file)."""

    conflicts: list[ConflictBrief] = Field(
        default_factory=list, description="One entry per conflict to solve, in priority order"
    )


class ManoeuvreChoice(BaseModel):
    """Decision of the Executive Controller on one conflict: an option of the tool, by id."""

    conflict_id: str = Field(description="Conflict to solve")
    option_id: str = Field(description="Id of the chosen option, from the options brief")
    rationale: str = Field(description="One sentence: why this option")


class ManoeuvreChoices(BaseModel):
    """Structured output of the Executive Controller: one choice per conflict."""

    choices: list[ManoeuvreChoice] = Field(
        default_factory=list, description="One choice per conflict of the brief"
    )


class Manoeuvre(ManoeuvreChange):
    """One manoeuvre to solve one conflict, built by code from the option chosen by the
    Executive Controller (:meth:`from_choice`)."""

    conflict_id: str = Field(description="Conflict this manoeuvre solves")
    option_id: str | None = Field(None, description="Option of the tool it comes from")
    rationale: str = Field(description="One sentence: why this manoeuvre")

    @classmethod
    def from_choice(cls, choice: ManoeuvreChoice, options: ResolutionOptions) -> Manoeuvre:
        """Copy the values of the chosen option from the tool output (never from an LLM)."""
        option = options.option(choice.conflict_id, choice.option_id)
        return cls(
            **option.model_dump(include=set(ManoeuvreChange.model_fields)),
            conflict_id=choice.conflict_id,
            option_id=choice.option_id,
            rationale=choice.rationale,
        )


class TacticalOutput(BaseModel):
    """Content of ``03_tactical_resolution.json``: one manoeuvre per conflict to solve."""

    iteration: int = Field(0, ge=0, description="0 on the first attempt, +1 on each retry")
    manoeuvres: list[Manoeuvre] = Field(
        default_factory=list, description="One manoeuvre per conflict"
    )

    @model_validator(mode="after")
    def _one_plan_per_aircraft(self) -> TacticalOutput:
        """Safety Validation applies every manoeuvre to the plans, so two different plans for
        the same aircraft would make one of them be checked against the wrong plan."""
        plans: dict[str, FlightPlan] = {}
        for m in self.manoeuvres:
            if plans.setdefault(m.aircraft_id, m.modified_flight_plan) != m.modified_flight_plan:
                raise ValueError(
                    f"two different flight plans for {m.aircraft_id}: conflicts that share an "
                    "aircraft must be solved together"
                )
        return self


# --------------------------------------------------------------------------- 04 validation


class ManoeuvreVerification(BaseModel):
    """What the Verification Officer found after applying one manoeuvre, by id."""

    conflict_id: str = Field(description="Conflict that the manoeuvre should solve")
    remaining_conflicts: list[str] = Field(
        default_factory=list, description="Ids of the conflicts that remain because of it"
    )
    notes: str = Field("", description="One short line about what remains")


class VerificationReport(BaseModel):
    """Output of the Verification Officer, passed to the ATC Supervisor inside the Safety
    Validation crew (it is not an intermediate file)."""

    checks: list[ManoeuvreVerification] = Field(
        default_factory=list, description="One entry per manoeuvre of 03"
    )


class SupervisorReview(BaseModel):
    """Judgement of the ATC Supervisor on one manoeuvre.

    It is the only part of ``04`` written by a language model; code adds the facts (see
    :class:`ValidationDecision`).
    """

    conflict_id: str = Field(description="Conflict whose manoeuvre is judged")
    decision: Decision = Field(description="approved or rejected")
    reason: str = Field("", description="Why; required when rejected")
    suggestion: str | None = Field(None, description="What to try instead, when rejected")

    @model_validator(mode="after")
    def _rejection_has_reason(self) -> SupervisorReview:
        if self.decision == "rejected" and not self.reason.strip():
            raise ValueError("a rejected manoeuvre needs a reason")
        return self


class SupervisorReviews(BaseModel):
    """Structured output of the ATC Supervisor: one review per manoeuvre."""

    reviews: list[SupervisorReview] = Field(
        default_factory=list, description="One review per manoeuvre of 03"
    )


class RejectedAttempt(BaseModel):
    """A manoeuvre rejected in an earlier iteration, kept so it is not proposed again."""

    iteration: int = Field(ge=0, description="Iteration in which it was rejected")
    manoeuvre: Manoeuvre = Field(description="Manoeuvre that was rejected")
    reason: str = Field(description="Why the supervisor rejected it")
    suggestion: str | None = Field(None, description="What the supervisor suggested instead")


class ValidationDecision(SupervisorReview):
    """One decision of ``04``: the supervisor's review plus the facts copied by code, so that a
    retry of Tactical Resolution needs nothing but ``04``."""

    manoeuvre: Manoeuvre = Field(description="Manoeuvre judged, copied from 03")
    remaining_conflicts: list[ClassifiedConflict] = Field(
        default_factory=list,
        description="Conflicts found by the detector after applying the manoeuvre, with their "
        "context (built by code as in 02), including new ones that are not in 02",
    )
    conflict: ClassifiedConflict | None = Field(
        None, description="Rejected only: the conflict to solve again, copied from 02"
    )
    earlier_attempts: list[RejectedAttempt] = Field(
        default_factory=list,
        description="Manoeuvres rejected for this conflict in earlier iterations, oldest first",
    )

    @model_validator(mode="after")
    def _self_contained(self) -> ValidationDecision:
        if self.manoeuvre.conflict_id != self.conflict_id:
            raise ValueError("the manoeuvre solves another conflict")
        if self.decision == "rejected" and self.conflict is None:
            raise ValueError("a rejected decision must carry the conflict to solve again")
        if self.conflict is not None and self.conflict.conflict_id != self.conflict_id:
            raise ValueError("the conflict context belongs to another conflict")
        return self

    @classmethod
    def from_review(
        cls,
        review: SupervisorReview,
        manoeuvre: Manoeuvre,
        remaining_conflicts: Sequence[ClassifiedConflict],
        conflict: ClassifiedConflict,
        earlier_attempts: Sequence[RejectedAttempt] = (),
    ) -> ValidationDecision:
        """Merge the supervisor's review with the facts; the context is kept only if rejected."""
        return cls(
            **review.model_dump(),
            manoeuvre=manoeuvre,
            remaining_conflicts=list(remaining_conflicts),
            conflict=conflict if review.decision == "rejected" else None,
            earlier_attempts=list(earlier_attempts),
        )

    def attempts_so_far(self, iteration: int) -> list[RejectedAttempt]:
        """History to carry into the next 04: earlier attempts plus this one if rejected."""
        if self.decision == "approved":
            return list(self.earlier_attempts)
        this = RejectedAttempt(
            iteration=iteration,
            manoeuvre=self.manoeuvre,
            reason=self.reason,
            suggestion=self.suggestion,
        )
        return [*self.earlier_attempts, this]


class UnsolvedConflict(BaseModel):
    """A conflict of ``02`` that has no allowed manoeuvre (left), so only a human can solve it."""

    conflict: ClassifiedConflict = Field(description="The conflict, copied from 02")
    earlier_attempts: list[RejectedAttempt] = Field(
        default_factory=list,
        description="Manoeuvres rejected before the options ran out, oldest first",
    )

    @property
    def conflict_id(self) -> str:
        return self.conflict.conflict_id


class SafetyValidationOutput(BaseModel):
    """Content of ``04_safety_validation.json``: one decision per manoeuvre, and the conflicts
    that got no manoeuvre.

    Self-contained input of Tactical Resolution on a retry.
    """

    iteration: int = Field(0, ge=0, description="Same iteration as the manoeuvres judged")
    decisions: list[ValidationDecision] = Field(
        default_factory=list, description="One decision per manoeuvre"
    )
    unsolved: list[UnsolvedConflict] = Field(
        default_factory=list,
        description="Conflicts without any allowed manoeuvre, with their rejected attempts. "
        "They are not solved again on a retry",
    )

    @property
    def all_approved(self) -> bool:
        return all(d.decision == "approved" for d in self.decisions)

    @property
    def rejected_conflict_ids(self) -> list[str]:
        return [d.conflict_id for d in self.decisions if d.decision == "rejected"]

    @property
    def rejected_conflicts(self) -> list[ClassifiedConflict]:
        """Conflicts to solve again on a retry, with their context."""
        return [d.conflict for d in self.decisions if d.conflict is not None]


# --------------------------------------------------------------------------- report

InstructionReason = Literal["traffic", "weather", "restricted_area", "airport"]


class RadioMessage(BaseModel):
    """Radio instruction of one approved manoeuvre."""

    conflict_id: str = Field(description="Conflict that the approved manoeuvre solves")
    reason: InstructionReason = Field(description="Why the manoeuvre is given")
    instruction: str = Field(description="Text of the phraseology tool, without changes")


class RadioMessages(BaseModel):
    """Answer of the Radio Communications Officer."""

    messages: list[RadioMessage] = Field(
        default_factory=list, description="One entry per approved manoeuvre"
    )


class ControllerNote(BaseModel):
    """Note for the human controller on one open conflict."""

    conflict_id: str = Field(description="Conflict that requires a human controller")
    note: str = Field(description="What was tried and what has to be decided")


class ReportTexts(BaseModel):
    """Answer of the ATC Report Officer: the texts of ``report.md``. Code adds the facts."""

    situation: str = Field(description="Traffic, zones and conflicts found")
    resolution: str = Field(description="Approved manoeuvres and what is still open")
    controller_notes: list[ControllerNote] = Field(
        default_factory=list, description="One per conflict that requires a human controller"
    )


class ReportContent(BaseModel):
    """What the Reporting crew (or code, without an LLM) adds to the facts of the report."""

    written_by: Literal["crew", "code"] = Field(description="Who wrote the texts")
    radio: list[RadioMessage] = Field(
        default_factory=list, description="Instructions of the approved manoeuvres"
    )
    texts: ReportTexts = Field(description="Texts of the report")


# --------------------------------------------------------------------------- file helpers

ModelT = TypeVar("ModelT", bound=BaseModel)


def write_output(path: str | Path, model: BaseModel) -> Path:
    """Write ``model`` as indented JSON, creating the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(model.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def read_output(path: str | Path, model: type[ModelT]) -> ModelT:
    """Read and validate an intermediate file; raises if it does not match ``model``."""
    return model.model_validate_json(Path(path).read_text(encoding="utf-8"))

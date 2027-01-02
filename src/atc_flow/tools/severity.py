"""Type, severity and order of the conflicts (deterministic, no LLM).

The Conflict Analyst (Surveillance) and the ATC Supervisor (Safety Validation) use the same
``SeverityTool``, so both judge a conflict with the same rule:

1. **Type** of two aircraft, from the angle between their courses (ICAO Doc 4444 definitions of
   same, reciprocal and crossing tracks): below ``SAME_TRACK_DEG`` same direction, above
   ``RECIPROCAL_TRACK_DEG`` head-on, crossing in between. With a zone: ``airport`` for an airport
   constraint, ``aircraft_zone`` for any other.
2. **Base severity** of two aircraft, from how much of the separation minimum is left
   (:func:`separation_ratio`): at most ``HIGH_RATIO`` high, at most ``MEDIUM_RATIO`` medium, low
   otherwise. With a zone: the severity of the zone itself.
3. **One level more** if the conflict is at most ``IMMINENT_S`` away, and one more if a priority
   or emergency flight is involved, up to critical.
4. **Order**: severity, then the earliest, then the smallest separation, then the id, so there
   are never ties.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import get_args

import networkx as nx
from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from atc_flow.models import (
    AIRSPACE_CONSTRAINTS_FILE,
    DATA_MANAGEMENT_FILE,
    TACTICAL_RESOLUTION_FILE,
    AirspaceConstraintsOutput,
    ClassifiedConflict,
    ConflictClassification,
    ConflictClassifications,
    ConflictType,
    ConstraintZone,
    DataManagementOutput,
    Severity,
    SurveillanceOutput,
    TacticalOutput,
    read_output,
)
from atc_flow.tools.conflict_detection import (
    Conflict,
    FlightPlan,
    build_trajectory,
    detect_conflicts,
    group_encounters,
    load_airspace_graph,
    node_position,
)
from atc_flow.tools.zones import nearby_zones

SAME_TRACK_DEG = 45.0
RECIPROCAL_TRACK_DEG = 135.0

HIGH_RATIO = 1 / 3
MEDIUM_RATIO = 2 / 3

IMMINENT_S = 300.0

SEVERITIES: tuple[Severity, ...] = get_args(Severity)
"""From least to most severe: low, medium, high, critical."""


def course_angle_deg(segment_1: Sequence[str], segment_2: Sequence[str], graph: nx.Graph) -> float:
    """Angle between the courses of two route segments, from 0 (same) to 180 (opposite)."""
    courses = []
    for start, end in (segment_1, segment_2):
        (x0, y0), (x1, y1) = node_position(graph, start), node_position(graph, end)
        courses.append(math.degrees(math.atan2(y1 - y0, x1 - x0)))
    difference = abs(courses[0] - courses[1]) % 360
    return min(difference, 360 - difference)


def conflict_type(
    conflict: ClassifiedConflict, graph: nx.Graph, zones: dict[str, ConstraintZone]
) -> ConflictType:
    if conflict.zone_conflict is not None:
        zone = _zone(conflict, zones)
        return "airport" if zone.source == "airport" else "aircraft_zone"
    pair = conflict.aircraft_conflict
    if pair.segment_1[0] == pair.segment_1[1] or pair.segment_2[0] == pair.segment_2[1]:
        return "crossing"  # an aircraft that holds at a waypoint has no course
    angle = course_angle_deg(pair.segment_1, pair.segment_2, graph)
    if angle < SAME_TRACK_DEG:
        return "same_direction"
    return "head_on" if angle > RECIPROCAL_TRACK_DEG else "crossing"


def separation_ratio(conflict: Conflict, lateral_nm: float, vertical_ft: float) -> float:
    """Separation left as a fraction of the minimum: 0 is a collision, 1 is just at the limit.

    Aircraft are safe if EITHER minimum holds, so the better of the two separations counts.
    """
    return max(
        conflict.horizontal_distance_nm / lateral_nm if lateral_nm else 0.0,
        conflict.vertical_distance_ft / vertical_ft if vertical_ft else 0.0,
    )


def _zone(conflict: ClassifiedConflict, zones: dict[str, ConstraintZone]) -> ConstraintZone:
    zone_id = conflict.zone_conflict.zone_id
    if zone_id not in zones:
        raise ValueError(f"{conflict.conflict_id}: zone {zone_id!r} is not in 01b")
    return zones[zone_id]


def classify_conflicts(
    surveillance: SurveillanceOutput,
    graph: nx.Graph,
    zones: Iterable[ConstraintZone] = (),
) -> ConflictClassifications:
    """Type and severity of every conflict, most urgent first (rule in the module docstring)."""
    by_id = {z.zone_id: z for z in zones}
    ranked = []
    for conflict in surveillance.conflicts:
        if conflict.aircraft_conflict is not None:
            ratio = separation_ratio(
                conflict.aircraft_conflict,
                surveillance.lateral_threshold_nm,
                surveillance.vertical_threshold_ft,
            )
            base = "high" if ratio <= HIGH_RATIO else "medium" if ratio <= MEDIUM_RATIO else "low"
        else:
            ratio = 0.0
            base = _zone(conflict, by_id).severity
        level = SEVERITIES.index(base)
        level += conflict.time_to_conflict_s <= IMMINENT_S
        level += bool(conflict.priority_aircraft)
        level = min(level, len(SEVERITIES) - 1)
        label = ConflictClassification(
            conflict_id=conflict.conflict_id,
            conflict_type=conflict_type(conflict, graph, by_id),
            severity=SEVERITIES[level],
        )
        key = (-level, conflict.time_to_conflict_s, ratio, conflict.conflict_id)
        ranked.append((key, label))
    return ConflictClassifications(
        classifications=[label for _, label in sorted(ranked, key=lambda item: item[0])]
    )


def detect_with_context(
    data: DataManagementOutput,
    constraints: AirspaceConstraintsOutput,
    graph: nx.Graph,
    plans: Sequence[FlightPlan] | None = None,
) -> SurveillanceOutput:
    """Run the detector and add to each conflict the context of 01 and 01b, not yet classified.

    The conflicts between two aircraft come first, then the aircraft inside a constraint zone
    of 01b (one conflict per stay in a zone). The Conflict Analyst sets the final order.

    ``plans`` replaces the plans of 01, to judge the result of a set of manoeuvres.

    Each loss of separation is one conflict, even if it lasts several route segments (see
    :func:`group_encounters`): it keeps the detector result at the closest approach, and
    ``time_to_conflict_s`` is the first time it was detected, which is what makes it urgent.
    """
    plans = data.flight_plans if plans is None else plans
    aircraft = {a.id: a for a in data.aircraft}
    altitude = {p.aircraft_id: p.cruise_altitude_ft for p in plans}
    detection = detect_conflicts(
        data.aircraft, list(plans), graph, zones=constraints.zones, wind=constraints.wind
    )
    in_conflict = {a for c in detection.conflicts for a in (c.aircraft_1, c.aircraft_2)}
    trajectories = {
        p.aircraft_id: build_trajectory(p, aircraft[p.aircraft_id], graph, wind=constraints.wind)
        for p in plans
        if p.aircraft_id in in_conflict
    }
    conflicts = []
    for encounter in group_encounters(detection, trajectories):
        closest = min(encounter, key=lambda c: (c.horizontal_distance_nm, c.time_s))
        near = {
            zone_id
            for c in encounter
            for zone_id in nearby_zones(
                constraints.zones,
                [c.segment_1, c.segment_2],
                c.time_s,
                [altitude[c.aircraft_1], altitude[c.aircraft_2]],
                graph,
            )
        }
        conflict = ClassifiedConflict.from_detection(
            closest, data.priorities, [z.zone_id for z in constraints.zones if z.zone_id in near]
        )
        conflicts.append(conflict.model_copy(update={"time_to_conflict_s": encounter[0].time_s}))
    for zone_conflict in detection.zone_conflicts:
        near = nearby_zones(
            [z for z in constraints.zones if z.zone_id != zone_conflict.zone_id],
            [zone_conflict.segment],
            zone_conflict.entry_time_s,
            [altitude[zone_conflict.aircraft_id]],
            graph,
        )
        conflicts.append(ClassifiedConflict.from_detection(zone_conflict, data.priorities, near))
    return SurveillanceOutput(
        conflicts=conflicts,
        checked_aircraft=[p.aircraft_id for p in plans],
        lateral_threshold_nm=detection.lateral_threshold_nm,
        vertical_threshold_ft=detection.vertical_threshold_ft,
    )


def load_inputs(
    output_dir: str | Path,
) -> tuple[DataManagementOutput, AirspaceConstraintsOutput, nx.Graph]:
    """01, 01b and the airspace graph of the scenario named in 01."""
    folder = Path(output_dir)
    data = read_output(folder / DATA_MANAGEMENT_FILE, DataManagementOutput)
    constraints = read_output(folder / AIRSPACE_CONSTRAINTS_FILE, AirspaceConstraintsOutput)
    graph = load_airspace_graph(Path(data.scenario_dir) / "airspace.graphml")
    return data, constraints, graph


def never_cache(_args: object = None, _result: object = None) -> bool:
    """``cache_function`` of the tools that read the intermediate files: on a retry the path is the
    same but the content is not, so CrewAI must not reuse an old result."""
    return False


class SeverityInput(BaseModel):
    output_dir: str = Field(
        ..., description="Folder with the intermediate files (01, 01b and, if needed, 03)"
    )
    after_manoeuvres: bool = Field(
        False,
        description="True to judge the plans modified by the manoeuvres of 03; "
        "False for the original plans",
    )


class SeverityTool(BaseTool):
    name: str = "conflict_severity"
    description: str = (
        "Classifies the conflicts found by the detector: type, severity (low, medium, high, "
        "critical), priority flights, aircraft that may be moved and nearby constraint zones. "
        "Returns JSON with the conflicts sorted, most urgent first. Set after_manoeuvres to "
        "judge the proposed manoeuvres instead of the original flight plans."
    )
    args_schema: type[BaseModel] = SeverityInput
    cache_function: Callable[..., bool] = never_cache

    def _run(self, output_dir: str, after_manoeuvres: bool = False) -> str:
        folder = Path(output_dir)
        data, constraints, graph = load_inputs(folder)
        plans = {p.aircraft_id: p for p in data.flight_plans}
        if after_manoeuvres:
            tactical = read_output(folder / TACTICAL_RESOLUTION_FILE, TacticalOutput)
            plans |= {m.aircraft_id: m.modified_flight_plan for m in tactical.manoeuvres}
        found = detect_with_context(data, constraints, graph, list(plans.values()))
        labels = classify_conflicts(found, graph, constraints.zones)
        return found.with_classifications(labels).model_dump_json(indent=2)

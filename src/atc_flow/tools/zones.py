"""Geometry of the constraint zones of ``01b`` in the local plane of the detector (no LLM).

Two uses:

* :func:`detect_zone_conflicts` finds the aircraft that are inside an active zone. It is called
  by :func:`atc_flow.tools.conflict_detection.detect_conflicts`, so there is still one single
  detector for every conflict (design rule 2).
* :func:`nearby_zones` tells Tactical Resolution which zones to keep in mind when it solves a
  conflict (``nearby_zones`` of ``02``).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import NamedTuple

import networkx as nx

from atc_flow.models import MAX_DELAY_S, MAX_LEVEL_CHANGE_FT, ConstraintZone
from atc_flow.tools.conflict_detection import (
    FlightPlan,
    Point,
    TrajectoryPoint,
    ZoneConflict,
    node_position,
    project,
)

NEARBY_ZONE_DISTANCE_NM = 20.0
"""A zone is near a conflict if it is at most this far from the conflict segments."""

NEARBY_ZONE_TIME_S = float(MAX_DELAY_S)
"""...and active at most this long before or after the conflict (a delay could reach it)."""

NEARBY_ZONE_ALTITUDE_FT = MAX_LEVEL_CHANGE_FT
"""...and its level band is within the largest level change (a level change could reach it)."""

Segment = tuple[Point, Point]

HOUR_S = 3600.0
"""Window used to count the movements of a reduced-capacity airport."""

BLOCKING_AIRPORT_TYPES = {"closure", "ground_stop", "works", "incident"}
"""Airport constraints that stop every affected movement in their window."""

SAME_TIME_S = 1e-3
"""Two stays closer than this are one (times are rounded to the millisecond)."""

_EPS = 1e-9

Interval = tuple[float, float]
"""Part of a segment as fractions of its length: 0 is the start, 1 is the end."""


def _point_segment_nm(p: Point, segment: Segment) -> float:
    (x0, y0), (x1, y1) = segment
    dx, dy = x1 - x0, y1 - y0
    length2 = dx * dx + dy * dy
    u = 0.0 if length2 == 0 else ((p[0] - x0) * dx + (p[1] - y0) * dy) / length2
    u = min(1.0, max(0.0, u))
    return math.hypot(p[0] - (x0 + u * dx), p[1] - (y0 + u * dy))


def _cross(o: Point, a: Point, b: Point) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _segments_nm(s1: Segment, s2: Segment) -> float:
    """Distance between two segments, 0 if they cross."""
    if _cross(*s1, s2[0]) * _cross(*s1, s2[1]) < 0 and _cross(*s2, s1[0]) * _cross(*s2, s1[1]) < 0:
        return 0.0
    return min(
        *(_point_segment_nm(p, s2) for p in s1),
        *(_point_segment_nm(p, s1) for p in s2),
    )


def _inside(p: Point, polygon: Sequence[Point]) -> bool:
    """Ray casting."""
    inside = False
    for (x0, y0), (x1, y1) in zip(polygon, [*polygon[1:], polygon[0]], strict=True):
        if (y0 > p[1]) != (y1 > p[1]) and p[0] < x0 + (p[1] - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def zone_distance_nm(zone: ConstraintZone, segment: Segment, graph: nx.Graph) -> float:
    """Horizontal distance from a route segment to the area of a zone, 0 if it enters it."""
    geometry = zone.geometry
    if geometry.kind == "node":
        return _point_segment_nm(node_position(graph, geometry.node_id), segment)
    if geometry.kind == "circle":
        center = project(graph, geometry.center.latitude, geometry.center.longitude)
        return max(0.0, _point_segment_nm(center, segment) - geometry.radius_nm)
    polygon = [project(graph, p.latitude, p.longitude) for p in geometry.points]
    if _inside(segment[0], polygon):
        return 0.0
    edges = zip(polygon, [*polygon[1:], polygon[0]], strict=True)
    return min(_segments_nm(segment, edge) for edge in edges)


def nearby_zones(
    zones: Iterable[ConstraintZone],
    segments: Iterable[Sequence[str]],
    time_s: float,
    altitudes_ft: Sequence[float],
    graph: nx.Graph,
) -> list[str]:
    """Ids of the zones that a manoeuvre for this conflict could run into.

    A zone counts if it is within ``NEARBY_ZONE_DISTANCE_NM`` of a conflict segment, active
    within ``NEARBY_ZONE_TIME_S`` of the conflict, and its level band is within
    ``NEARBY_ZONE_ALTITUDE_FT`` of an aircraft involved (airport constraints have no band).
    """
    lines = [(node_position(graph, a), node_position(graph, b)) for a, b in segments]
    near = []
    for zone in zones:
        active = any(
            w.start_s - NEARBY_ZONE_TIME_S <= time_s <= w.end_s + NEARBY_ZONE_TIME_S
            for w in zone.time_windows
        )
        in_band = zone.lower_fl is None or any(
            zone.lower_fl * 100 - NEARBY_ZONE_ALTITUDE_FT
            <= altitude
            <= zone.upper_fl * 100 + NEARBY_ZONE_ALTITUDE_FT
            for altitude in altitudes_ft
        )
        if (
            active
            and in_band
            and any(zone_distance_nm(zone, s, graph) <= NEARBY_ZONE_DISTANCE_NM for s in lines)
        ):
            near.append(zone.zone_id)
    return near


# --------------------------------------------------------------------------- zone conflicts


def _merge(intervals: list[Interval]) -> list[Interval]:
    """Join the intervals that overlap or touch."""
    merged: list[Interval] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1] + _EPS:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _circle_intervals(segment: Segment, center: Point, radius_nm: float) -> list[Interval]:
    """Part of the segment inside a circle.

    A point of the segment is ``start + u * direction``. It is inside the circle when its
    distance to the centre is at most the radius, which gives the quadratic
    ``a*u^2 + b*u + c <= 0``. Its two roots are where the segment enters and leaves.
    """
    (x0, y0), (x1, y1) = segment
    dir_x, dir_y = x1 - x0, y1 - y0
    from_center_x, from_center_y = x0 - center[0], y0 - center[1]
    a = dir_x**2 + dir_y**2
    b = 2 * (from_center_x * dir_x + from_center_y * dir_y)
    c = from_center_x**2 + from_center_y**2 - radius_nm**2
    if a < _EPS:  # zero-length segment: a single point
        return [(0.0, 1.0)] if c <= 0 else []
    discriminant = b * b - 4 * a * c
    if discriminant < 0:  # the line never reaches the circle
        return []
    root = math.sqrt(discriminant)
    enter = max(0.0, (-b - root) / (2 * a))
    leave = min(1.0, (-b + root) / (2 * a))
    return [(enter, leave)] if enter <= leave else []


def _polygon_intervals(segment: Segment, polygon: Sequence[Point]) -> list[Interval]:
    """Parts of the segment inside a polygon (concave ones too).

    Cut the segment wherever it crosses an edge of the polygon. Between two cuts it is either
    fully inside or fully outside, so testing the middle point of each piece is enough.
    """
    (x0, y0), (x1, y1) = segment
    dir_x, dir_y = x1 - x0, y1 - y0
    cuts = {0.0, 1.0}
    for (ex0, ey0), (ex1, ey1) in zip(polygon, [*polygon[1:], polygon[0]], strict=True):
        edge_x, edge_y = ex1 - ex0, ey1 - ey0
        cross = dir_x * edge_y - dir_y * edge_x
        if abs(cross) < _EPS:  # parallel to the edge: the middle-point test decides
            continue
        gap_x, gap_y = ex0 - x0, ey0 - y0
        on_segment = (gap_x * edge_y - gap_y * edge_x) / cross  # 0..1 along the segment
        on_edge = (gap_x * dir_y - gap_y * dir_x) / cross  # 0..1 along the edge
        if -_EPS <= on_segment <= 1 + _EPS and -_EPS <= on_edge <= 1 + _EPS:
            cuts.add(min(1.0, max(0.0, on_segment)))

    ordered = sorted(cuts)
    pieces = []
    for start, end in zip(ordered[:-1], ordered[1:], strict=True):
        middle = (start + end) / 2
        if _inside((x0 + middle * dir_x, y0 + middle * dir_y), polygon):
            pieces.append((start, end))
    return _merge(pieces)


def segment_inside_zone(zone: ConstraintZone, segment: Segment, graph: nx.Graph) -> list[Interval]:
    """Parts of a segment inside the area of a zone (circle or polygon)."""
    geometry = zone.geometry
    if geometry.kind == "circle":
        center = project(graph, geometry.center.latitude, geometry.center.longitude)
        return _circle_intervals(segment, center, geometry.radius_nm)
    if geometry.kind == "polygon":
        polygon = [project(graph, p.latitude, p.longitude) for p in geometry.points]
        return _polygon_intervals(segment, polygon)
    raise ValueError(f"zone {zone.zone_id}: an airport constraint has no area")


def _in_band(zone: ConstraintZone, altitude_ft: float) -> bool:
    """Flight levels are hundreds of feet; both limits are part of the band."""
    return zone.lower_fl * 100 <= altitude_ft <= zone.upper_fl * 100


def _area_conflicts(
    aircraft_id: str, trajectory: Sequence[TrajectoryPoint], zone: ConstraintZone, graph: nx.Graph
) -> list[ZoneConflict]:
    """Times an aircraft is inside the area AND the level band AND an active window of a zone.

    Times inside the zone that touch each other (across consecutive route segments) are one
    conflict, reported on the segment where the aircraft enters. A route that only touches the
    border (no time inside) is not a conflict.
    """
    # (entry time, exit time, segment) of every piece of the route inside the zone.
    pieces: list[tuple[float, float, list[str]]] = []
    for p0, p1 in zip(trajectory[:-1], trajectory[1:], strict=False):
        # The altitude is the cruise altitude on every segment, so one end is enough.
        if not _in_band(zone, p0.altitude_ft):
            continue
        duration = p1.time_s - p0.time_s
        line = ((p0.x_nm, p0.y_nm), (p1.x_nm, p1.y_nm))
        for enter, leave in segment_inside_zone(zone, line, graph):
            enter_s, leave_s = p0.time_s + enter * duration, p0.time_s + leave * duration
            for window in zone.time_windows:
                start, end = max(enter_s, window.start_s), min(leave_s, window.end_s)
                if end - start > _EPS:  # only touching the border is not a conflict
                    pieces.append((start, end, [p0.node_id, p1.node_id]))

    # Pieces that follow each other (across route segments) are one stay in the zone.
    stays: list[tuple[float, float, list[str]]] = []
    for start, end, segment in sorted(pieces, key=lambda piece: piece[0]):
        if stays and start <= stays[-1][1] + SAME_TIME_S:
            first_start, last_end, first_segment = stays[-1]
            stays[-1] = (first_start, max(last_end, end), first_segment)
        else:
            stays.append((start, end, segment))

    return [
        ZoneConflict(
            aircraft_id=aircraft_id,
            zone_id=zone.zone_id,
            entry_time_s=round(start, 3),
            exit_time_s=round(end, 3),
            segment=segment,
        )
        for start, end, segment in stays
    ]


class Movement(NamedTuple):
    """A departure or an arrival at an airport node."""

    time_s: float
    aircraft_id: str
    segment: list[str]


def _movements(
    zone: ConstraintZone,
    plans: Sequence[FlightPlan],
    trajectories: dict[str, Sequence[TrajectoryPoint]],
) -> list[Movement]:
    """Departures and arrivals at the airport node of a zone, in time order.

    Only the first node (departure) and the last node (arrival) of a route are movements: an
    aircraft that flies over the node at cruise level is not affected.
    """
    node = zone.geometry.node_id
    affected = zone.affected_movements
    moves = []
    for plan in plans:
        trajectory = trajectories.get(plan.aircraft_id)
        if not trajectory:
            continue
        if affected in ("departures", "both") and plan.route[0] == node:
            moves.append(Movement(trajectory[0].time_s, plan.aircraft_id, plan.route[:2]))
        if affected in ("arrivals", "both") and plan.route[-1] == node:
            moves.append(Movement(trajectory[-1].time_s, plan.aircraft_id, plan.route[-2:]))
    return sorted(moves)


def _airport_conflicts(
    zone: ConstraintZone,
    plans: Sequence[FlightPlan],
    trajectories: dict[str, Sequence[TrajectoryPoint]],
) -> list[ZoneConflict]:
    """Movements stopped by an airport constraint during one of its windows.

    A closure, ground stop, works or incident stops every affected movement. With reduced
    capacity, a movement is a conflict when it is over ``max_movements_per_hour`` counting the
    movements of the last hour inside the window (itself included), in time order.
    """
    movements = _movements(zone, plans, trajectories)
    stopped: list[Movement] = []
    for window in zone.time_windows:
        in_window = [m for m in movements if window.start_s <= m.time_s <= window.end_s]
        if zone.type in BLOCKING_AIRPORT_TYPES:
            stopped += in_window
        elif zone.type == "reduced_capacity":
            for i, move in enumerate(in_window):
                last_hour = [m for m in in_window[: i + 1] if move.time_s - m.time_s < HOUR_S]
                if len(last_hour) > zone.max_movements_per_hour:
                    stopped.append(move)

    return [
        ZoneConflict(
            aircraft_id=move.aircraft_id,
            zone_id=zone.zone_id,
            entry_time_s=round(move.time_s, 3),
            exit_time_s=round(move.time_s, 3),
            segment=list(move.segment),
        )
        for move in stopped
    ]


def detect_zone_conflicts(
    plans: Sequence[FlightPlan],
    trajectories: dict[str, Sequence[TrajectoryPoint]],
    zones: Iterable[ConstraintZone],
    graph: nx.Graph,
) -> list[ZoneConflict]:
    """Every aircraft inside an active constraint zone, sorted by entry time.

    ``trajectories`` holds the valid plans only (the detector skips the invalid ones). A
    weather or airspace zone needs the aircraft inside its area, inside its level band and
    inside an active time window; an airport constraint only looks at the movements of the node.
    """
    conflicts: list[ZoneConflict] = []
    for zone in zones:
        if zone.geometry.kind == "node":
            conflicts += _airport_conflicts(zone, plans, trajectories)
            continue
        for aircraft_id in sorted(trajectories):
            conflicts += _area_conflicts(aircraft_id, trajectories[aircraft_id], zone, graph)
    return sorted(conflicts, key=lambda c: (c.entry_time_s, c.aircraft_id, c.zone_id))

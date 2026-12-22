"""Geometry of the constraint zones of ``01b`` in the local plane of the detector (no LLM).

Used to tell Tactical Resolution which zones to keep in mind when it solves a conflict
(``nearby_zones`` of ``02``). It does not detect conflicts: that is the job of the detector.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import networkx as nx

from atc_flow.models import ConstraintZone
from atc_flow.tools.conflict_detection import Point, node_position, project

NEARBY_ZONE_DISTANCE_NM = 20.0
"""A zone is near a conflict if it is at most this far from the conflict segments."""

NEARBY_ZONE_TIME_S = 900.0
"""...and active at most this long before or after the conflict (a delay could reach it)."""

NEARBY_ZONE_ALTITUDE_FT = 4000.0
"""...and its level band is within the largest level change of the design (4000 ft)."""

Segment = tuple[Point, Point]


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

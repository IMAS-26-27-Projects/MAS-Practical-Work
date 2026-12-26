"""Deterministic tools for the Airspace Constraints crew (issue #37, no LLM).

Turns the three optional scenario inputs (``weather.json``, ``restricted_zones.json`` and
``airport_constraints.json``) into :class:`AirspaceConstraintsOutput`:

- :class:`WeatherSnapshotTool` (Weather Data Collector): loads ``weather.json`` and checks
  spatial (+20 NM and grid spacing), vertical (cruise level +-4000 ft), temporal (hourly
  coverage up to max ETA + max delay) and actual sample values, returning any gaps.
- :class:`WeatherHazardTool` (Weather Hazard Analyst): applies ``config/hazard_thresholds.yaml``
  to extract wind per flight level and weather hazard zones (storm with 20 NM buffer,
  turbulence, icing), merging neighbouring grid cells and using midpoint FL bands so there
  are no holes between cells or pressure levels.
- :class:`AirspaceRestrictionTool` (Airspace Manager): converts ``restricted_zones.json`` and
  ``airport_constraints.json`` (validating airport nodes against ``airspace.graphml``) into
  :class:`ConstraintZone` entries.

Missing optional files always produce empty lists and never raise. The single Flight Level <->
pressure level mapping lives in :mod:`atc_flow.tools.inputs` so ``scripts/fetch_weather.py``
can import it without loading CrewAI.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from pathlib import Path

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from atc_flow.models import (
    MAX_DELAY_S,
    MAX_LEVEL_CHANGE_FT,
    AirspaceConstraintsOutput,
    CircleArea,
    ConstraintZone,
    LatLon,
    NodeArea,
    PolygonArea,
    Severity,
    TimeWindow,
    WindSample,
)
from atc_flow.tools.conflict_detection import build_trajectory, load_airspace_graph
from atc_flow.tools.data_management import load_scenario
from atc_flow.tools.inputs import (
    DEFAULT_THRESHOLDS_PATH,
    PRESSURE_LEVEL_TO_FL,
    WeatherSnapshot,
    load_airport_constraints,
    load_hazard_thresholds,
    load_restricted_zones,
    load_weather_snapshot,
    pressure_hpa_to_fl,
    pressure_levels_for_altitude_band,
)

DEFAULT_MARGIN_NM = 20.0
DEFAULT_MAX_GRID_STEP_NM = 20.0
DEFAULT_ALTITUDE_MARGIN_FT = MAX_LEVEL_CHANGE_FT
DEFAULT_MAX_DELAY_S = float(MAX_DELAY_S)
DEFAULT_HOUR_DURATION_S = 3600.0
DEFAULT_EDGE_HALF_BAND_FL = 20  # +-2000 ft at the outer boundary of the lowest/highest level

# Fixed convective storm ceiling (FL450 = 45,000 ft, typical mid-latitude cumulonimbus
# tropopause top in ICAO / SKYbrary en-route weather avoidance guidance). Independent of
# which pressure levels happen to be present in a given weather snapshot.
STORM_TOP_FL = 450

__all__ = [
    "PRESSURE_LEVEL_TO_FL",
    "STORM_TOP_FL",
    "AirspaceRestrictionInput",
    "AirspaceRestrictionTool",
    "AirspaceRestrictionsResult",
    "WeatherCoverageReport",
    "WeatherHazardInput",
    "WeatherHazardResult",
    "WeatherHazardTool",
    "WeatherSnapshotInput",
    "WeatherSnapshotTool",
    "analyse_weather_hazards",
    "build_airspace_constraints",
    "build_airspace_restriction_zones",
    "check_weather_snapshot",
    "pressure_hpa_to_fl",
    "pressure_levels_for_altitude_band",
]


# --------------------------------------------------------------------------- Grid & FL helpers


def _grid_spacing(snapshot: WeatherSnapshot) -> tuple[float, float, float, float]:
    """Derive ``(dlat_deg, dlon_deg, dlat_nm, dlon_nm)`` from the snapshot's grid points."""
    lats = sorted({round(gp.position.latitude, 6) for gp in snapshot.grid_points})
    lons = sorted({round(gp.position.longitude, 6) for gp in snapshot.grid_points})
    lat_mid = (lats[0] + lats[-1]) / 2.0
    cos_lat = max(math.cos(math.radians(lat_mid)), 1e-6)

    if len(lats) >= 2:
        dlat_deg = max(b - a for a, b in zip(lats[:-1], lats[1:], strict=True))
    else:
        dlat_deg = DEFAULT_MAX_GRID_STEP_NM / 60.0

    if len(lons) >= 2:
        dlon_deg = max(b - a for a, b in zip(lons[:-1], lons[1:], strict=True))
    else:
        dlon_deg = DEFAULT_MAX_GRID_STEP_NM / (60.0 * cos_lat)

    dlat_nm = dlat_deg * 60.0
    dlon_nm = dlon_deg * 60.0 * cos_lat
    return dlat_deg, dlon_deg, dlat_nm, dlon_nm


def _fl_band_for_level(fl: int, sorted_fls: list[int]) -> tuple[int, int]:
    """Return the vertical FL band for ``fl`` reaching midpoints to adjacent pressure levels.

    Adjacent pressure levels share their exact midpoint (e.g. ``low = (prev + fl) // 2`` and
    ``high = (fl + next) // 2``), leaving zero vertical holes between levels.
    """
    idx = sorted_fls.index(fl)
    if idx > 0:
        low = (sorted_fls[idx - 1] + fl) // 2
    else:
        low = max(0, fl - DEFAULT_EDGE_HALF_BAND_FL)

    if idx < len(sorted_fls) - 1:
        high = (fl + sorted_fls[idx + 1]) // 2
    else:
        high = fl + DEFAULT_EDGE_HALF_BAND_FL
    return low, high


# --------------------------------------------------------------------------- WeatherSnapshotTool


class WeatherCoverageReport(BaseModel):
    """Structured output of :class:`WeatherSnapshotTool`."""

    present: bool = Field(description="True if weather.json exists in the scenario folder")
    scenario_start_utc: str | None = Field(None, description="ISO-8601 UTC start of the snapshot")
    grid_point_count: int = Field(0, ge=0, description="Number of grid points in weather.json")
    pressure_levels_hpa: list[int] = Field(
        default_factory=list, description="Pressure levels present (hPa)"
    )
    hours_s: list[float] = Field(
        default_factory=list, description="Hourly offsets covered (s from scenario start)"
    )
    coverage_gaps: list[str] = Field(
        default_factory=list,
        description="Spatial, vertical, temporal or data gaps detected in weather.json",
    )


def check_weather_snapshot(
    scenario_dir: str | Path,
    *,
    margin_nm: float = DEFAULT_MARGIN_NM,
    max_grid_step_nm: float = DEFAULT_MAX_GRID_STEP_NM,
    altitude_margin_ft: float = DEFAULT_ALTITUDE_MARGIN_FT,
    max_delay_s: float = DEFAULT_MAX_DELAY_S,
) -> WeatherCoverageReport:
    """Load ``weather.json`` and verify spatial, vertical, temporal and sample-value coverage."""
    scenario_path = Path(scenario_dir)
    snapshot = load_weather_snapshot(scenario_path)
    if snapshot is None:
        return WeatherCoverageReport(present=False)

    graph = load_airspace_graph(scenario_path / "airspace.graphml")
    data = load_scenario(scenario_path)
    valid_plans = data.flight_plans
    aircraft_by_id = {ac.id: ac for ac in data.aircraft}

    gaps: list[str] = []

    # 1. Spatial coverage: whole graph + margin_nm on all four sides, and grid spacing.
    node_lats = [float(d["latitude"]) for _, d in graph.nodes(data=True)]
    node_lons = [float(d["longitude"]) for _, d in graph.nodes(data=True)]
    if node_lats:
        lat_mid = (min(node_lats) + max(node_lats)) / 2.0
        cos_lat = max(math.cos(math.radians(lat_mid)), 1e-6)
        req_min_lat = min(node_lats) - margin_nm / 60.0
        req_max_lat = max(node_lats) + margin_nm / 60.0
        req_min_lon = min(node_lons) - margin_nm / (60.0 * cos_lat)
        req_max_lon = max(node_lons) + margin_nm / (60.0 * cos_lat)

        grid_lats = [gp.position.latitude for gp in snapshot.grid_points]
        grid_lons = [gp.position.longitude for gp in snapshot.grid_points]
        tol = 1e-3
        if min(grid_lats) > req_min_lat + tol:
            gaps.append(
                f"spatial south gap: grid min lat {min(grid_lats):.4f} > required {req_min_lat:.4f}"
            )
        if max(grid_lats) < req_max_lat - tol:
            gaps.append(
                f"spatial north gap: grid max lat {max(grid_lats):.4f} < required {req_max_lat:.4f}"
            )
        if min(grid_lons) > req_min_lon + tol:
            gaps.append(
                f"spatial west gap: grid min lon {min(grid_lons):.4f} > required {req_min_lon:.4f}"
            )
        if max(grid_lons) < req_max_lon - tol:
            gaps.append(
                f"spatial east gap: grid max lon {max(grid_lons):.4f} < required {req_max_lon:.4f}"
            )

        _, _, dlat_nm, dlon_nm = _grid_spacing(snapshot)
        spacing_tol = 1.0
        if dlat_nm > max_grid_step_nm + spacing_tol or dlon_nm > max_grid_step_nm + spacing_tol:
            gaps.append(
                f"spatial spacing gap: grid step ({dlat_nm:.1f} x {dlon_nm:.1f} NM) > "
                f"max {max_grid_step_nm:g} NM"
            )

    # 2. Vertical coverage: cruise level +- altitude_margin_ft (using actual sample levels).
    sample_levels = sorted(
        {lvl.pressure_hpa for gp in snapshot.grid_points for h in gp.hourly for lvl in h.levels}
    )
    required_levels: list[int] = []
    if valid_plans:
        altitudes = [p.cruise_altitude_ft for p in valid_plans]
        req_low_ft = max(0.0, min(altitudes) - altitude_margin_ft)
        req_high_ft = max(altitudes) + altitude_margin_ft
        req_low_fl = req_low_ft / 100.0
        req_high_fl = req_high_ft / 100.0
        required_levels = pressure_levels_for_altitude_band(req_low_ft, req_high_ft)

        if not sample_levels:
            gaps.append("vertical gap: no pressure-level samples present in weather.json")
        else:
            covered_fls = [pressure_hpa_to_fl(hpa) for hpa in sample_levels]
            if min(covered_fls) > req_low_fl:
                gaps.append(
                    f"vertical lower gap: lowest covered FL{min(covered_fls)} > "
                    f"required FL{req_low_fl:g}"
                )
            if max(covered_fls) < req_high_fl:
                gaps.append(
                    f"vertical upper gap: highest covered FL{max(covered_fls)} < "
                    f"required FL{req_high_fl:g}"
                )

    # 3. Temporal coverage: every hour in [0, ceil(required_end_s / 3600) * 3600] at every point.
    max_eta_s = 0.0
    for plan in valid_plans:
        trajectory = build_trajectory(plan, aircraft_by_id[plan.aircraft_id], graph)
        if trajectory:
            max_eta_s = max(max_eta_s, trajectory[-1].time_s)

    required_end_s = max_eta_s + max(0.0, max_delay_s)
    required_hours_count = max(1, math.ceil(required_end_s / DEFAULT_HOUR_DURATION_S))
    expected_hours = [i * DEFAULT_HOUR_DURATION_S for i in range(required_hours_count + 1)]

    actual_hours = sorted({h.time_s for gp in snapshot.grid_points for h in gp.hourly})
    if not actual_hours or min(actual_hours) > 0.0:
        first_h = min(actual_hours) if actual_hours else float("inf")
        gaps.append(f"temporal start gap: first weather sample at {first_h:g} s > 0 s")
    if not actual_hours or max(actual_hours) < required_end_s:
        last_h = max(actual_hours) if actual_hours else 0.0
        gaps.append(
            f"temporal end gap: last weather sample at {last_h:g} s < "
            f"required {required_end_s:g} s (max ETA + max delay)"
        )

    # 4. Per-grid-point sample completeness (missing hours, missing levels, null values).
    missing_hour_points = 0
    missing_cape_samples = 0
    missing_level_samples = 0
    missing_wind_samples = 0
    missing_temp_samples = 0

    levels_to_check = [hpa for hpa in required_levels if hpa in sample_levels] or sample_levels
    for gp in snapshot.grid_points:
        by_hour = {h.time_s: h for h in gp.hourly}
        if any(hr not in by_hour for hr in expected_hours):
            missing_hour_points += 1
        for hr in expected_hours:
            sample = by_hour.get(hr)
            if sample is None:
                continue
            if sample.cape_j_kg is None:
                missing_cape_samples += 1
            lvl_by_hpa = {lvl.pressure_hpa: lvl for lvl in sample.levels}
            for hpa in levels_to_check:
                lvl = lvl_by_hpa.get(hpa)
                if lvl is None:
                    missing_level_samples += 1
                    continue
                if lvl.wind_speed_kt is None or lvl.wind_direction_deg is None:
                    missing_wind_samples += 1
                if lvl.temperature_c is None:
                    missing_temp_samples += 1

    if missing_hour_points:
        gaps.append(
            f"temporal hour gap: {missing_hour_points} grid point(s) missing required "
            f"hourly samples in {expected_hours}"
        )
    if missing_cape_samples:
        gaps.append(f"data gap: {missing_cape_samples} hourly sample(s) have null CAPE")
    if missing_level_samples:
        gaps.append(
            f"data gap: {missing_level_samples} pressure-level sample(s) missing from grid points"
        )
    if missing_wind_samples:
        gaps.append(f"data gap: {missing_wind_samples} pressure-level sample(s) have null wind")
    if missing_temp_samples:
        gaps.append(
            f"data gap: {missing_temp_samples} pressure-level sample(s) have null temperature"
        )

    return WeatherCoverageReport(
        present=True,
        scenario_start_utc=snapshot.scenario_start_utc.isoformat(),
        grid_point_count=len(snapshot.grid_points),
        pressure_levels_hpa=sample_levels,
        hours_s=actual_hours,
        coverage_gaps=gaps,
    )


class WeatherSnapshotInput(BaseModel):
    scenario_dir: str = Field(..., description="Path to the scenario folder")


class WeatherSnapshotTool(BaseTool):
    name: str = "weather_snapshot"
    description: str = (
        "Loads weather.json from a scenario folder and checks spatial (+20 NM and spacing), "
        "vertical (cruise +-4000 ft), temporal (scenario + max delay) and sample-value coverage. "
        "Returns JSON with coverage metadata and any coverage_gaps; returns present=false if "
        "weather.json is missing."
    )
    args_schema: type[BaseModel] = WeatherSnapshotInput

    def _run(self, scenario_dir: str) -> str:
        return check_weather_snapshot(scenario_dir).model_dump_json(indent=2)


# --------------------------------------------------------------------------- WeatherHazardTool


class WeatherHazardResult(BaseModel):
    """Structured output of :class:`WeatherHazardTool`."""

    wind: list[WindSample] = Field(
        default_factory=list, description="Wind per grid point, hour and flight level"
    )
    zones: list[ConstraintZone] = Field(
        default_factory=list, description="Weather hazard zones (storm, turbulence, icing)"
    )


def _merge_time_windows(windows: list[TimeWindow]) -> list[TimeWindow]:
    """Merge overlapping or contiguous time windows in chronological order."""
    if not windows:
        return []
    ordered = sorted(windows, key=lambda w: (w.start_s, w.end_s))
    merged = [ordered[0]]
    for current in ordered[1:]:
        prev = merged[-1]
        if current.start_s <= prev.end_s:
            merged[-1] = TimeWindow(start_s=prev.start_s, end_s=max(prev.end_s, current.end_s))
        else:
            merged.append(current)
    return merged


def _merge_fl_bands(bands: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or contiguous flight-level bands."""
    if not bands:
        return []
    ordered = sorted(bands)
    merged = [ordered[0]]
    for low, high in ordered[1:]:
        prev_low, prev_high = merged[-1]
        if low <= prev_high:
            merged[-1] = (prev_low, max(prev_high, high))
        else:
            merged.append((low, high))
    return merged


def _merge_turb_bands(bands: list[tuple[int, int, float]]) -> list[tuple[int, int, float]]:
    """Merge overlapping/contiguous turbulence bands while keeping max wind per band."""
    if not bands:
        return []
    ordered = sorted(bands, key=lambda item: (item[0], item[1]))
    merged = [ordered[0]]
    for low, high, wind in ordered[1:]:
        prev_low, prev_high, prev_wind = merged[-1]
        if low <= prev_high:
            merged[-1] = (prev_low, max(prev_high, high), max(prev_wind, wind))
        else:
            merged.append((low, high, wind))
    return merged


def _connected_grid_components(
    cells: list[tuple[int, int]],
) -> list[list[tuple[int, int]]]:
    """Partition grid cell indices ``(row, col)`` into 8-connected components."""
    remaining = set(cells)
    components: list[list[tuple[int, int]]] = []
    for seed in sorted(cells):
        if seed not in remaining:
            continue
        comp: list[tuple[int, int]] = []
        queue: deque[tuple[int, int]] = deque([seed])
        remaining.remove(seed)
        while queue:
            r, c = queue.popleft()
            comp.append((r, c))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nb = (r + dr, c + dc)
                    if nb in remaining:
                        remaining.remove(nb)
                        queue.append(nb)
        components.append(sorted(comp))
    return components


def _geometry_for_component(
    component_points: list[LatLon],
    zone_type: str,
    storm_buffer_nm: float,
    dlat_deg: float,
    dlon_deg: float,
    dlat_nm: float,
    dlon_nm: float,
) -> CircleArea | PolygonArea:
    """Build a hole-free geometry for a connected component of grid cells.

    A single cell becomes a circle (20 NM buffer for storms; half-diagonal radius for
    turbulence/icing so there are no gaps between cells). Multiple neighbouring cells merge
    into one rectangular polygon covering every cell plus its margin.
    """
    if len(component_points) == 1:
        radius_nm = (
            storm_buffer_nm
            if zone_type == "storm"
            else round(math.hypot(dlat_nm / 2.0, dlon_nm / 2.0), 2)
        )
        return CircleArea(center=component_points[0], radius_nm=radius_nm)

    lats = [p.latitude for p in component_points]
    lons = [p.longitude for p in component_points]
    lat_mid = (min(lats) + max(lats)) / 2.0
    cos_lat = max(math.cos(math.radians(lat_mid)), 1e-6)

    if zone_type == "storm":
        pad_lat = max(dlat_deg / 2.0, storm_buffer_nm / 60.0)
        pad_lon = max(dlon_deg / 2.0, storm_buffer_nm / (60.0 * cos_lat))
    else:
        pad_lat = dlat_deg / 2.0
        pad_lon = dlon_deg / 2.0

    south = round(max(-90.0, min(lats) - pad_lat), 4)
    north = round(min(90.0, max(lats) + pad_lat), 4)
    west = round(max(-180.0, min(lons) - pad_lon), 4)
    east = round(min(180.0, max(lons) + pad_lon), 4)
    return PolygonArea(
        points=[
            LatLon(latitude=south, longitude=west),
            LatLon(latitude=south, longitude=east),
            LatLon(latitude=north, longitude=east),
            LatLon(latitude=north, longitude=west),
        ]
    )


def analyse_weather_hazards(
    scenario_dir: str | Path,
    *,
    thresholds_path: str | Path = DEFAULT_THRESHOLDS_PATH,
    hour_duration_s: float = DEFAULT_HOUR_DURATION_S,
) -> WeatherHazardResult:
    """Apply ``hazard_thresholds.yaml`` to ``weather.json`` and return wind and hazard zones."""
    snapshot = load_weather_snapshot(scenario_dir)
    if snapshot is None:
        return WeatherHazardResult()

    thresholds = load_hazard_thresholds(thresholds_path)
    wind_samples: list[WindSample] = []

    dlat_deg, dlon_deg, dlat_nm, dlon_nm = _grid_spacing(snapshot)
    unique_lats = sorted({round(gp.position.latitude, 6) for gp in snapshot.grid_points})
    unique_lons = sorted({round(gp.position.longitude, 6) for gp in snapshot.grid_points})
    lat_idx_map = {lat: i for i, lat in enumerate(unique_lats)}
    lon_idx_map = {lon: i for i, lon in enumerate(unique_lons)}
    cell_to_point: dict[tuple[int, int], LatLon] = {
        (
            lat_idx_map[round(gp.position.latitude, 6)],
            lon_idx_map[round(gp.position.longitude, 6)],
        ): (gp.position)
        for gp in snapshot.grid_points
    }

    all_hpa = sorted(
        {lvl.pressure_hpa for gp in snapshot.grid_points for h in gp.hourly for lvl in h.levels}
    )
    sorted_fls = sorted({pressure_hpa_to_fl(hpa) for hpa in all_hpa})

    # Per-cell hazard time windows before merging neighbouring cells.
    # Key: (zone_type, row, col, lower_fl, upper_fl, severity, description) -> windows
    per_cell: dict[tuple[str, int, int, int, int, Severity, str], list[TimeWindow]] = defaultdict(
        list
    )

    for gp in snapshot.grid_points:
        row = lat_idx_map[round(gp.position.latitude, 6)]
        col = lon_idx_map[round(gp.position.longitude, 6)]
        for sample in gp.hourly:
            window = TimeWindow(start_s=sample.time_s, end_s=sample.time_s + hour_duration_s)

            # 1. Convective storms (CAPE threshold + 20 NM avoidance buffer, fixed top FL450).
            if (
                sample.cape_j_kg is not None
                and sample.cape_j_kg >= thresholds.convective_storm.cape_j_kg
            ):
                storm_sev: Severity = (
                    "critical"
                    if sample.cape_j_kg >= 2.0 * thresholds.convective_storm.cape_j_kg
                    else "high"
                )
                key = (
                    "storm",
                    row,
                    col,
                    0,
                    STORM_TOP_FL,
                    storm_sev,
                    f"Convective storm (CAPE >= {thresholds.convective_storm.cape_j_kg:g} J/kg, "
                    f"{thresholds.convective_storm.buffer_nm:g} NM buffer)",
                )
                per_cell[key].append(window)

            turb_bands: list[tuple[int, int, float]] = []
            icing_bands: list[tuple[int, int]] = []

            for level in sample.levels:
                fl = pressure_hpa_to_fl(level.pressure_hpa)
                low_fl, high_fl = _fl_band_for_level(fl, sorted_fls)

                # Wind extraction
                if level.wind_speed_kt is not None and level.wind_direction_deg is not None:
                    wind_samples.append(
                        WindSample(
                            position=gp.position,
                            time_s=sample.time_s,
                            flight_level=fl,
                            direction_deg=level.wind_direction_deg % 360.0,
                            speed_kt=level.wind_speed_kt,
                        )
                    )

                # 2. Turbulence (upper-level wind speed threshold, max wind tracked per band).
                if (
                    level.wind_speed_kt is not None
                    and level.wind_speed_kt >= thresholds.turbulence.wind_speed_kt
                ):
                    turb_bands.append((low_fl, high_fl, level.wind_speed_kt))

                # 3. Icing (temperature inside supercooled liquid water band).
                if (
                    level.temperature_c is not None
                    and thresholds.icing.min_temp_c
                    <= level.temperature_c
                    <= thresholds.icing.max_temp_c
                ):
                    icing_bands.append((low_fl, high_fl))

            for low_fl, high_fl, band_max_wind in _merge_turb_bands(turb_bands):
                turb_sev: Severity = (
                    "high"
                    if band_max_wind >= 1.5 * thresholds.turbulence.wind_speed_kt
                    else "medium"
                )
                key = (
                    "turbulence",
                    row,
                    col,
                    low_fl,
                    high_fl,
                    turb_sev,
                    f"Turbulence (wind >= {thresholds.turbulence.wind_speed_kt:g} kt)",
                )
                per_cell[key].append(window)

            for low_fl, high_fl in _merge_fl_bands(icing_bands):
                key = (
                    "icing",
                    row,
                    col,
                    low_fl,
                    high_fl,
                    "medium",
                    f"Icing (temperature {thresholds.icing.min_temp_c:g} to "
                    f"{thresholds.icing.max_temp_c:g} C)",
                )
                per_cell[key].append(window)

    wind_samples.sort(
        key=lambda w: (w.time_s, w.flight_level, w.position.latitude, w.position.longitude)
    )

    # Group cells that share the exact same hazard attributes + merged time windows,
    # then merge neighbouring cells into connected components.
    by_signature: dict[
        tuple[str, int, int, Severity, str, tuple[tuple[float, float], ...]],
        list[tuple[int, int]],
    ] = defaultdict(list)
    for (
        zone_type,
        row,
        col,
        low_fl,
        high_fl,
        severity,
        description,
    ), raw_windows in per_cell.items():
        merged_windows = _merge_time_windows(raw_windows)
        win_sig = tuple((w.start_s, w.end_s) for w in merged_windows)
        by_signature[(zone_type, low_fl, high_fl, severity, description, win_sig)].append(
            (row, col)
        )

    zones: list[ConstraintZone] = []
    zone_idx = 1
    for signature in sorted(by_signature):
        zone_type, low_fl, high_fl, severity, description, win_sig = signature
        time_windows = [TimeWindow(start_s=s, end_s=e) for s, e in win_sig]
        for component in _connected_grid_components(by_signature[signature]):
            points = [cell_to_point[cell] for cell in component]
            geometry = _geometry_for_component(
                points,
                zone_type,
                thresholds.convective_storm.buffer_nm,
                dlat_deg,
                dlon_deg,
                dlat_nm,
                dlon_nm,
            )
            zones.append(
                ConstraintZone(
                    zone_id=f"WX{zone_idx}",
                    type=zone_type,  # type: ignore[arg-type]
                    source="weather",
                    geometry=geometry,
                    lower_fl=low_fl,
                    upper_fl=high_fl,
                    time_windows=time_windows,
                    severity=severity,
                    description=description,
                )
            )
            zone_idx += 1

    return WeatherHazardResult(wind=wind_samples, zones=zones)


class WeatherHazardInput(BaseModel):
    scenario_dir: str = Field(..., description="Path to the scenario folder")


class WeatherHazardTool(BaseTool):
    name: str = "weather_hazards"
    description: str = (
        "Applies hazard_thresholds.yaml to weather.json and returns JSON with wind samples "
        "per flight level and weather hazard zones (storm with 20 NM buffer, turbulence, icing). "
        "Returns empty lists if weather.json is missing."
    )
    args_schema: type[BaseModel] = WeatherHazardInput

    def _run(self, scenario_dir: str) -> str:
        return analyse_weather_hazards(scenario_dir).model_dump_json(indent=2)


# ------------------------------------------------------------------------- AirspaceRestrictionTool


class AirspaceRestrictionsResult(BaseModel):
    """Structured output of :class:`AirspaceRestrictionTool`."""

    zones: list[ConstraintZone] = Field(
        default_factory=list,
        description="Constraint zones from restricted_zones.json and airport_constraints.json",
    )


def build_airspace_restriction_zones(scenario_dir: str | Path) -> list[ConstraintZone]:
    """Convert ``restricted_zones.json`` and ``airport_constraints.json`` into constraint zones."""
    scenario_path = Path(scenario_dir)
    zones: list[ConstraintZone] = []

    for rz in load_restricted_zones(scenario_path):
        zones.append(
            ConstraintZone(
                zone_id=rz.zone_id,
                type=rz.type,
                source="airspace",
                geometry=rz.geometry,
                lower_fl=rz.lower_fl,
                upper_fl=rz.upper_fl,
                time_windows=rz.time_windows,
                severity=rz.severity,
                description=rz.description,
            )
        )

    airport_constraints = load_airport_constraints(scenario_path)
    if airport_constraints:
        graph_path = scenario_path / "airspace.graphml"
        graph = load_airspace_graph(graph_path) if graph_path.exists() else None
        for ac in airport_constraints:
            if graph is not None and ac.airport_node not in graph:
                raise ValueError(
                    f"Unknown airport_node {ac.airport_node!r}: not in {graph_path.name}"
                )
            zones.append(
                ConstraintZone(
                    zone_id=ac.zone_id or f"APT-{ac.airport_node}",
                    type=ac.type,
                    source="airport",
                    geometry=NodeArea(node_id=ac.airport_node),
                    lower_fl=None,
                    upper_fl=None,
                    time_windows=ac.time_windows,
                    severity=ac.severity,
                    affected_movements=ac.affected_movements,
                    max_movements_per_hour=ac.max_movements_per_hour,
                    description=ac.description,
                )
            )

    ids = [z.zone_id for z in zones]
    if len(ids) != len(set(ids)):
        repeated = sorted({zid for zid in ids if ids.count(zid) > 1})
        raise ValueError(f"Repeated zone_id values across airspace/airport inputs: {repeated}")

    zones.sort(key=lambda z: z.zone_id)
    return zones


class AirspaceRestrictionInput(BaseModel):
    scenario_dir: str = Field(..., description="Path to the scenario folder")


class AirspaceRestrictionTool(BaseTool):
    name: str = "airspace_restrictions"
    description: str = (
        "Converts restricted_zones.json (circles/polygons with FL band) and "
        "airport_constraints.json (graph nodes without altitude band) into ConstraintZone JSON. "
        "Missing files produce an empty list."
    )
    args_schema: type[BaseModel] = AirspaceRestrictionInput

    def _run(self, scenario_dir: str) -> str:
        result = AirspaceRestrictionsResult(zones=build_airspace_restriction_zones(scenario_dir))
        return result.model_dump_json(indent=2)


# --------------------------------------------------------------------------- Combined helper


def build_airspace_constraints(
    scenario_dir: str | Path,
    *,
    thresholds_path: str | Path = DEFAULT_THRESHOLDS_PATH,
    margin_nm: float = DEFAULT_MARGIN_NM,
    max_grid_step_nm: float = DEFAULT_MAX_GRID_STEP_NM,
    altitude_margin_ft: float = DEFAULT_ALTITUDE_MARGIN_FT,
    max_delay_s: float = DEFAULT_MAX_DELAY_S,
) -> AirspaceConstraintsOutput:
    """Combine all three Airspace Constraints tools into a validated ``01b`` output."""
    coverage = check_weather_snapshot(
        scenario_dir,
        margin_nm=margin_nm,
        max_grid_step_nm=max_grid_step_nm,
        altitude_margin_ft=altitude_margin_ft,
        max_delay_s=max_delay_s,
    )
    hazards = analyse_weather_hazards(scenario_dir, thresholds_path=thresholds_path)
    restrictions = build_airspace_restriction_zones(scenario_dir)
    combined_zones = [*hazards.zones, *restrictions]

    ids = [z.zone_id for z in combined_zones]
    if len(ids) != len(set(ids)):
        repeated = sorted({zid for zid in ids if ids.count(zid) > 1})
        raise ValueError(f"Repeated zone_id values across constraint zones: {repeated}")

    return AirspaceConstraintsOutput(
        wind=hazards.wind,
        zones=combined_zones,
        coverage_gaps=coverage.coverage_gaps,
    )

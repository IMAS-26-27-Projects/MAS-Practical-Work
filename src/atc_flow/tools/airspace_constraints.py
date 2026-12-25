"""Deterministic tools for the Airspace Constraints crew (issue #37, no LLM).

Turns the three optional scenario inputs (``weather.json``, ``restricted_zones.json`` and
``airport_constraints.json``) into :class:`AirspaceConstraintsOutput`:

- :class:`WeatherSnapshotTool` (Weather Data Collector): loads ``weather.json`` and checks
  spatial (+20 NM), vertical (cruise level +-4000 ft) and temporal (scenario + max delay)
  coverage, returning any gaps.
- :class:`WeatherHazardTool` (Weather Hazard Analyst): applies ``config/hazard_thresholds.yaml``
  to extract wind per flight level and weather hazard zones (storm with 20 NM buffer,
  turbulence, icing).
- :class:`AirspaceRestrictionTool` (Airspace Manager): converts ``restricted_zones.json`` and
  ``airport_constraints.json`` into :class:`ConstraintZone` entries.

Missing optional files always produce empty lists and never raise.

Flight level <-> pressure level mapping
---------------------------------------
In cruise, aircraft fly at pressure altitude (ICAO International Standard Atmosphere, 1013.25 hPa
sea-level datum), so each standard Open-Meteo isobaric level maps to a fixed flight level
(hundreds of feet). :data:`PRESSURE_LEVEL_TO_FL` is the single source of truth used by both
``scripts/fetch_weather.py`` and the Airspace Constraints tools.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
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
    Severity,
    TimeWindow,
    WindSample,
)
from atc_flow.tools.conflict_detection import (
    build_trajectory,
    load_aircraft,
    load_airspace_graph,
    load_flight_plans,
    validate_plan,
)
from atc_flow.tools.inputs import (
    DEFAULT_THRESHOLDS_PATH,
    load_airport_constraints,
    load_hazard_thresholds,
    load_restricted_zones,
    load_weather_snapshot,
)

DEFAULT_MARGIN_NM = 20.0
DEFAULT_ALTITUDE_MARGIN_FT = MAX_LEVEL_CHANGE_FT
DEFAULT_MAX_DELAY_S = float(MAX_DELAY_S)
DEFAULT_HOUR_DURATION_S = 3600.0
DEFAULT_HAZARD_CELL_RADIUS_NM = 10.0
DEFAULT_LEVEL_HALF_BAND_FL = 20  # +-2000 ft around an affected pressure level

# Single source of truth: Open-Meteo isobaric levels (hPa) -> standard ISA flight level (FL,
# hundreds of feet), ordered from highest altitude (lowest pressure) to lowest altitude.
# Source: ICAO Doc 7488 (Manual of the ICAO Standard Atmosphere).
PRESSURE_LEVEL_TO_FL: dict[int, int] = {
    30: 782,
    50: 675,
    70: 606,
    100: 531,
    150: 447,
    200: 387,
    250: 340,
    300: 301,
    400: 236,
    500: 183,
    600: 138,
    700: 99,
    800: 64,
    850: 48,
    900: 32,
    925: 25,
    950: 18,
    975: 11,
    1000: 4,
}


def pressure_hpa_to_fl(pressure_hpa: int) -> int:
    """Map an isobaric pressure level (hPa) to its standard ISA flight level (hundreds of ft)."""
    if pressure_hpa in PRESSURE_LEVEL_TO_FL:
        return PRESSURE_LEVEL_TO_FL[pressure_hpa]
    if pressure_hpa <= 0:
        raise ValueError(f"pressure_hpa must be positive, got {pressure_hpa}")
    # Standard ISA barometric formula fallback for non-table pressure levels.
    alt_ft = 145_366.45 * (1.0 - (pressure_hpa / 1013.25) ** 0.190284)
    return max(0, round(alt_ft / 100.0))


def fl_to_pressure_hpa(flight_level: int, available_hpa: Sequence[int] | None = None) -> int:
    """Return the nearest pressure level (hPa) to ``flight_level``."""
    candidates = list(available_hpa) if available_hpa is not None else list(PRESSURE_LEVEL_TO_FL)
    if not candidates:
        raise ValueError("available_hpa must not be empty")
    return min(candidates, key=lambda hpa: (abs(pressure_hpa_to_fl(hpa) - flight_level), hpa))


def pressure_levels_for_altitude_band(min_alt_ft: float, max_alt_ft: float) -> list[int]:
    """Return sorted standard pressure levels (hPa) bracketing ``[min_alt_ft, max_alt_ft]``."""
    low_fl = max(0.0, min_alt_ft) / 100.0
    high_fl = max(low_fl, max_alt_ft / 100.0)
    ordered = list(PRESSURE_LEVEL_TO_FL.items())

    inside = [i for i, (_, fl) in enumerate(ordered) if low_fl <= fl <= high_fl]
    if inside:
        first = max(0, inside[0] - 1)
        last = min(len(ordered) - 1, inside[-1] + 1)
        return sorted(ordered[i][0] for i in range(first, last + 1))

    ranked = sorted(ordered, key=lambda item: min(abs(item[1] - low_fl), abs(item[1] - high_fl)))
    return sorted(hpa for hpa, _ in ranked[:2])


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
        description="Spatial, vertical or temporal gaps detected in weather.json",
    )


def check_weather_snapshot(
    scenario_dir: str | Path,
    *,
    margin_nm: float = DEFAULT_MARGIN_NM,
    altitude_margin_ft: float = DEFAULT_ALTITUDE_MARGIN_FT,
    max_delay_s: float = DEFAULT_MAX_DELAY_S,
) -> WeatherCoverageReport:
    """Load ``weather.json`` and verify spatial, vertical and temporal coverage."""
    scenario_path = Path(scenario_dir)
    snapshot = load_weather_snapshot(scenario_path)
    if snapshot is None:
        return WeatherCoverageReport(present=False)

    graph = load_airspace_graph(scenario_path / "airspace.graphml")
    aircraft_list = load_aircraft(scenario_path / "aircraft.json")
    plans = load_flight_plans(scenario_path / "flight_plans.json")

    gaps: list[str] = []

    # 1. Spatial coverage: whole graph + margin_nm on all four sides.
    node_lats = [float(data["latitude"]) for _, data in graph.nodes(data=True)]
    node_lons = [float(data["longitude"]) for _, data in graph.nodes(data=True)]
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

    # 2. Vertical coverage: cruise level +- altitude_margin_ft.
    if plans:
        altitudes = [p.cruise_altitude_ft for p in plans]
        req_low_fl = max(0.0, min(altitudes) - altitude_margin_ft) / 100.0
        req_high_fl = (max(altitudes) + altitude_margin_ft) / 100.0
        covered_fls = [pressure_hpa_to_fl(hpa) for hpa in snapshot.pressure_levels_hpa]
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

    # 3. Temporal coverage: [0, max_eta_s + max_delay_s].
    aircraft_by_id = {ac.id: ac for ac in aircraft_list}
    max_eta_s = 0.0
    for plan in plans:
        if validate_plan(plan, set(aircraft_by_id), graph):
            max_eta_s = max(max_eta_s, plan.departure_time_s)
            continue
        trajectory = build_trajectory(plan, aircraft_by_id[plan.aircraft_id], graph)
        if trajectory:
            max_eta_s = max(max_eta_s, trajectory[-1].time_s)

    required_end_s = max_eta_s + max(0.0, max_delay_s)
    if min(snapshot.hours_s) > 0.0:
        gaps.append(
            f"temporal start gap: first weather sample at {min(snapshot.hours_s):g} s > 0 s"
        )
    if max(snapshot.hours_s) < required_end_s:
        gaps.append(
            f"temporal end gap: last weather sample at {max(snapshot.hours_s):g} s < "
            f"required {required_end_s:g} s (max ETA + max delay)"
        )

    return WeatherCoverageReport(
        present=True,
        scenario_start_utc=snapshot.scenario_start_utc.isoformat(),
        grid_point_count=len(snapshot.grid_points),
        pressure_levels_hpa=sorted(snapshot.pressure_levels_hpa),
        hours_s=sorted(snapshot.hours_s),
        coverage_gaps=gaps,
    )


class WeatherSnapshotInput(BaseModel):
    scenario_dir: str = Field(..., description="Path to the scenario folder")
    margin_nm: float = Field(DEFAULT_MARGIN_NM, ge=0, description="Required spatial margin (NM)")
    altitude_margin_ft: float = Field(
        DEFAULT_ALTITUDE_MARGIN_FT, ge=0, description="Required altitude margin around cruise (ft)"
    )
    max_delay_s: float = Field(
        DEFAULT_MAX_DELAY_S, ge=0, description="Maximum allowed delay to cover (s)"
    )


class WeatherSnapshotTool(BaseTool):
    name: str = "weather_snapshot"
    description: str = (
        "Loads weather.json from a scenario folder and checks spatial (+20 NM), vertical "
        "(cruise +-4000 ft) and temporal (scenario + max delay) coverage. Returns JSON with "
        "coverage metadata and any coverage_gaps; returns present=false if weather.json is missing."
    )
    args_schema: type[BaseModel] = WeatherSnapshotInput

    def _run(
        self,
        scenario_dir: str,
        margin_nm: float = DEFAULT_MARGIN_NM,
        altitude_margin_ft: float = DEFAULT_ALTITUDE_MARGIN_FT,
        max_delay_s: float = DEFAULT_MAX_DELAY_S,
    ) -> str:
        report = check_weather_snapshot(
            scenario_dir,
            margin_nm=margin_nm,
            altitude_margin_ft=altitude_margin_ft,
            max_delay_s=max_delay_s,
        )
        return report.model_dump_json(indent=2)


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


def analyse_weather_hazards(
    scenario_dir: str | Path,
    *,
    thresholds_path: str | Path = DEFAULT_THRESHOLDS_PATH,
    hour_duration_s: float = DEFAULT_HOUR_DURATION_S,
    cell_radius_nm: float = DEFAULT_HAZARD_CELL_RADIUS_NM,
) -> WeatherHazardResult:
    """Apply ``hazard_thresholds.yaml`` to ``weather.json`` and return wind and hazard zones."""
    snapshot = load_weather_snapshot(scenario_dir)
    if snapshot is None:
        return WeatherHazardResult()

    thresholds = load_hazard_thresholds(thresholds_path)
    wind_samples: list[WindSample] = []

    # Key: (zone_type, lat, lon, radius_nm, lower_fl, upper_fl, severity, description) -> windows
    grouped_zones: dict[
        tuple[str, float, float, float, int, int, Severity, str], list[TimeWindow]
    ] = defaultdict(list)

    all_covered_fls = [pressure_hpa_to_fl(hpa) for hpa in snapshot.pressure_levels_hpa]
    storm_upper_fl = max(all_covered_fls) if all_covered_fls else 450

    for gp in snapshot.grid_points:
        lat, lon = gp.position.latitude, gp.position.longitude
        for sample in gp.hourly:
            window = TimeWindow(start_s=sample.time_s, end_s=sample.time_s + hour_duration_s)

            # 1. Convective storms (CAPE threshold + 20 NM avoidance buffer).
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
                    lat,
                    lon,
                    thresholds.convective_storm.buffer_nm,
                    0,
                    storm_upper_fl,
                    storm_sev,
                    f"Convective storm (CAPE >= {thresholds.convective_storm.cape_j_kg:g} J/kg, "
                    f"{thresholds.convective_storm.buffer_nm:g} NM buffer)",
                )
                grouped_zones[key].append(window)

            turb_bands: list[tuple[int, int]] = []
            turb_max_wind = 0.0
            icing_bands: list[tuple[int, int]] = []

            for level in sample.levels:
                fl = pressure_hpa_to_fl(level.pressure_hpa)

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

                # 2. Turbulence (upper-level wind speed threshold).
                if (
                    level.wind_speed_kt is not None
                    and level.wind_speed_kt >= thresholds.turbulence.wind_speed_kt
                ):
                    turb_bands.append(
                        (max(0, fl - DEFAULT_LEVEL_HALF_BAND_FL), fl + DEFAULT_LEVEL_HALF_BAND_FL)
                    )
                    turb_max_wind = max(turb_max_wind, level.wind_speed_kt)

                # 3. Icing (temperature inside supercooled liquid water band).
                if (
                    level.temperature_c is not None
                    and thresholds.icing.min_temp_c
                    <= level.temperature_c
                    <= thresholds.icing.max_temp_c
                ):
                    icing_bands.append(
                        (max(0, fl - DEFAULT_LEVEL_HALF_BAND_FL), fl + DEFAULT_LEVEL_HALF_BAND_FL)
                    )

            for low_fl, high_fl in _merge_fl_bands(turb_bands):
                turb_sev: Severity = (
                    "high"
                    if turb_max_wind >= 1.5 * thresholds.turbulence.wind_speed_kt
                    else "medium"
                )
                key = (
                    "turbulence",
                    lat,
                    lon,
                    cell_radius_nm,
                    low_fl,
                    high_fl,
                    turb_sev,
                    f"Turbulence (wind >= {thresholds.turbulence.wind_speed_kt:g} kt)",
                )
                grouped_zones[key].append(window)

            for low_fl, high_fl in _merge_fl_bands(icing_bands):
                key = (
                    "icing",
                    lat,
                    lon,
                    cell_radius_nm,
                    low_fl,
                    high_fl,
                    "medium",
                    f"Icing (temperature {thresholds.icing.min_temp_c:g} to "
                    f"{thresholds.icing.max_temp_c:g} C)",
                )
                grouped_zones[key].append(window)

    wind_samples.sort(
        key=lambda w: (w.time_s, w.flight_level, w.position.latitude, w.position.longitude)
    )

    zones: list[ConstraintZone] = []
    for idx, (key, windows) in enumerate(sorted(grouped_zones.items()), start=1):
        zone_type, lat, lon, radius_nm, low_fl, high_fl, severity, description = key
        zones.append(
            ConstraintZone(
                zone_id=f"WX{idx}",
                type=zone_type,  # type: ignore[arg-type]
                source="weather",
                geometry=CircleArea(
                    center=LatLon(latitude=lat, longitude=lon), radius_nm=radius_nm
                ),
                lower_fl=low_fl,
                upper_fl=high_fl,
                time_windows=_merge_time_windows(windows),
                severity=severity,
                description=description,
            )
        )

    return WeatherHazardResult(wind=wind_samples, zones=zones)


class WeatherHazardInput(BaseModel):
    scenario_dir: str = Field(..., description="Path to the scenario folder")
    thresholds_path: str = Field(
        str(DEFAULT_THRESHOLDS_PATH),
        description="Path to hazard_thresholds.yaml",
    )


class WeatherHazardTool(BaseTool):
    name: str = "weather_hazards"
    description: str = (
        "Applies hazard_thresholds.yaml to weather.json and returns JSON with wind samples "
        "per flight level and weather hazard zones (storm with 20 NM buffer, turbulence, icing). "
        "Returns empty lists if weather.json is missing."
    )
    args_schema: type[BaseModel] = WeatherHazardInput

    def _run(
        self,
        scenario_dir: str,
        thresholds_path: str = str(DEFAULT_THRESHOLDS_PATH),
    ) -> str:
        result = analyse_weather_hazards(scenario_dir, thresholds_path=thresholds_path)
        return result.model_dump_json(indent=2)


# ------------------------------------------------------------------------- AirspaceRestrictionTool


class AirspaceRestrictionsResult(BaseModel):
    """Structured output of :class:`AirspaceRestrictionTool`."""

    zones: list[ConstraintZone] = Field(
        default_factory=list,
        description="Constraint zones from restricted_zones.json and airport_constraints.json",
    )


def build_airspace_restriction_zones(scenario_dir: str | Path) -> list[ConstraintZone]:
    """Convert ``restricted_zones.json`` and ``airport_constraints.json`` into constraint zones."""
    zones: list[ConstraintZone] = []

    for rz in load_restricted_zones(scenario_dir):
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

    for ac in load_airport_constraints(scenario_dir):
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
    altitude_margin_ft: float = DEFAULT_ALTITUDE_MARGIN_FT,
    max_delay_s: float = DEFAULT_MAX_DELAY_S,
) -> AirspaceConstraintsOutput:
    """Combine all three Airspace Constraints tools into a validated ``01b`` output."""
    coverage = check_weather_snapshot(
        scenario_dir,
        margin_nm=margin_nm,
        altitude_margin_ft=altitude_margin_ft,
        max_delay_s=max_delay_s,
    )
    hazards = analyse_weather_hazards(scenario_dir, thresholds_path=thresholds_path)
    restrictions = build_airspace_restriction_zones(scenario_dir)
    return AirspaceConstraintsOutput(
        wind=hazards.wind,
        zones=[*hazards.zones, *restrictions],
        coverage_gaps=coverage.coverage_gaps,
    )

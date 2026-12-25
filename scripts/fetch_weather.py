#!/usr/bin/env python
"""Download a static Open-Meteo weather snapshot for a scenario (issue #33).

Weather is downloaded **once** and saved as ``<scenario_dir>/weather.json``; nothing is
downloaded while the CrewAI flow runs (design rule 5). Running this script twice with
the same arguments produces the exact same file (no hidden ``datetime.now()``).

Run:
    uv run python scripts/fetch_weather.py data/scenarios/sample_conflict \\
        --start 2026-12-17T12:00:00Z
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

import networkx as nx

from atc_flow.models import MAX_DELAY_S, MAX_LEVEL_CHANGE_FT, LatLon, write_output
from atc_flow.tools.conflict_detection import (
    build_trajectory,
    load_aircraft,
    load_airspace_graph,
    load_flight_plans,
    validate_plan,
)
from atc_flow.tools.inputs import (
    WEATHER_FILE,
    PressureLevelSample,
    WeatherGridPoint,
    WeatherHourlySample,
    WeatherSnapshot,
)

DEFAULT_OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
DEFAULT_MARGIN_NM = 20.0
DEFAULT_GRID_STEP_NM = 20.0
DEFAULT_ALTITUDE_MARGIN_FT = MAX_LEVEL_CHANGE_FT
DEFAULT_MAX_DELAY_S = float(MAX_DELAY_S)

# Standard ISA approximate pressure altitudes (ft) for Open-Meteo pressure levels (hPa),
# ordered from highest altitude (lowest pressure) to lowest altitude (highest pressure).
PRESSURE_LEVEL_ALTITUDE_FT: list[tuple[int, float]] = [
    (30, 78_200.0),
    (50, 67_500.0),
    (70, 60_600.0),
    (100, 53_100.0),
    (150, 44_700.0),
    (200, 38_700.0),
    (250, 34_000.0),
    (300, 30_100.0),
    (400, 23_600.0),
    (500, 18_300.0),
    (600, 13_800.0),
    (700, 9_900.0),
    (800, 6_400.0),
    (850, 4_800.0),
    (900, 3_200.0),
    (925, 2_500.0),
    (950, 1_800.0),
    (975, 1_100.0),
    (1000, 360.0),
]


def parse_utc_datetime(raw: str) -> datetime:
    """Parse an ISO-8601 timestamp string and normalise it to UTC."""
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def select_pressure_levels(min_alt_ft: float, max_alt_ft: float) -> list[int]:
    """Return sorted Open-Meteo pressure levels (hPa) bracketing ``[min_alt_ft, max_alt_ft]``."""
    low = max(0.0, min_alt_ft)
    high = max(low, max_alt_ft)

    inside_indices = [
        i for i, (_, alt) in enumerate(PRESSURE_LEVEL_ALTITUDE_FT) if low <= alt <= high
    ]
    if inside_indices:
        first = max(0, inside_indices[0] - 1)
        last = min(len(PRESSURE_LEVEL_ALTITUDE_FT) - 1, inside_indices[-1] + 1)
        return sorted(PRESSURE_LEVEL_ALTITUDE_FT[i][0] for i in range(first, last + 1))

    # Altitude band falls strictly between two adjacent standard levels: pick the two nearest.
    ranked = sorted(
        PRESSURE_LEVEL_ALTITUDE_FT,
        key=lambda item: min(abs(item[1] - low), abs(item[1] - high)),
    )
    return sorted(hpa for hpa, _ in ranked[:2])


def _linspace(start: float, stop: float, step: float) -> list[float]:
    if stop <= start:
        return [round(start, 4)]
    count = max(2, math.ceil((stop - start) / step) + 1)
    delta = (stop - start) / (count - 1)
    return [round(start + i * delta, 4) for i in range(count)]


def build_grid(
    graph: nx.Graph,
    margin_nm: float = DEFAULT_MARGIN_NM,
    step_nm: float = DEFAULT_GRID_STEP_NM,
) -> list[LatLon]:
    """Build a deterministic lat/lon grid covering ``graph`` plus ``margin_nm``."""
    lats = [float(data["latitude"]) for _, data in graph.nodes(data=True)]
    lons = [float(data["longitude"]) for _, data in graph.nodes(data=True)]
    if not lats:
        raise ValueError("Airspace graph contains no nodes")

    lat_mid = (min(lats) + max(lats)) / 2.0
    cos_lat = max(math.cos(math.radians(lat_mid)), 1e-6)

    lat_margin = margin_nm / 60.0
    lon_margin = margin_nm / (60.0 * cos_lat)
    lat_step = max(step_nm / 60.0, 1e-4)
    lon_step = max(step_nm / (60.0 * cos_lat), 1e-4)

    lat_values = _linspace(min(lats) - lat_margin, max(lats) + lat_margin, lat_step)
    lon_values = _linspace(min(lons) - lon_margin, max(lons) + lon_margin, lon_step)

    return [LatLon(latitude=lat, longitude=lon) for lat in lat_values for lon in lon_values]


def compute_scenario_coverage(
    scenario_dir: str | Path,
    *,
    altitude_margin_ft: float = DEFAULT_ALTITUDE_MARGIN_FT,
    max_delay_s: float = DEFAULT_MAX_DELAY_S,
) -> tuple[nx.DiGraph, list[int], int]:
    """Return ``(graph, pressure_levels_hpa, duration_hours)`` required for a scenario."""
    scenario_path = Path(scenario_dir)
    graph = load_airspace_graph(scenario_path / "airspace.graphml")
    aircraft_list = load_aircraft(scenario_path / "aircraft.json")
    plans = load_flight_plans(scenario_path / "flight_plans.json")

    if not plans:
        raise ValueError(f"No flight plans found in {scenario_path / 'flight_plans.json'}")

    altitudes = [plan.cruise_altitude_ft for plan in plans]
    pressure_levels = select_pressure_levels(
        min(altitudes) - altitude_margin_ft,
        max(altitudes) + altitude_margin_ft,
    )

    aircraft_by_id = {ac.id: ac for ac in aircraft_list}
    max_eta_s = 0.0
    for plan in plans:
        if validate_plan(plan, set(aircraft_by_id), graph):
            max_eta_s = max(max_eta_s, plan.departure_time_s)
            continue
        trajectory = build_trajectory(plan, aircraft_by_id[plan.aircraft_id], graph)
        if trajectory:
            max_eta_s = max(max_eta_s, trajectory[-1].time_s)

    total_s = max_eta_s + max(0.0, max_delay_s)
    duration_hours = max(1, math.ceil(total_s / 3600.0))
    return graph, pressure_levels, duration_hours


def build_open_meteo_url(
    point: LatLon,
    start_utc: datetime,
    end_utc: datetime,
    pressure_levels_hpa: list[int],
    api_url: str = DEFAULT_OPEN_METEO_URL,
) -> str:
    """Build the deterministic Open-Meteo hourly forecast query URL for one grid point."""
    hourly_vars = ["cape", "freezing_level_height"]
    for hpa in sorted(pressure_levels_hpa):
        hourly_vars.extend(
            [
                f"wind_speed_{hpa}hPa",
                f"wind_direction_{hpa}hPa",
                f"geopotential_height_{hpa}hPa",
                f"temperature_{hpa}hPa",
            ]
        )

    params = {
        "latitude": f"{point.latitude:.4f}",
        "longitude": f"{point.longitude:.4f}",
        "hourly": ",".join(hourly_vars),
        "wind_speed_unit": "kn",
        "timezone": "UTC",
        "start_hour": start_utc.strftime("%Y-%m-%dT%H:%M"),
        "end_hour": end_utc.strftime("%Y-%m-%dT%H:%M"),
    }
    return f"{api_url}?{urlencode(params)}"


def parse_open_meteo_response(
    payload: dict[str, Any],
    point: LatLon,
    start_utc: datetime,
    pressure_levels_hpa: list[int],
) -> WeatherGridPoint:
    """Convert an Open-Meteo JSON response into a :class:`WeatherGridPoint`."""
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or not hourly.get("time"):
        raise ValueError("Open-Meteo response is missing 'hourly.time'")

    times: list[str] = hourly["time"]
    capes = hourly.get("cape", [None] * len(times))
    freezing_levels = hourly.get("freezing_level_height", [None] * len(times))
    sorted_levels = sorted(pressure_levels_hpa)

    samples: list[WeatherHourlySample] = []
    for idx, raw_time in enumerate(times):
        sample_dt = parse_utc_datetime(raw_time)
        offset_s = (sample_dt - start_utc).total_seconds()
        if offset_s < 0:
            continue

        level_samples = [
            PressureLevelSample(
                pressure_hpa=hpa,
                wind_speed_kt=_at(hourly.get(f"wind_speed_{hpa}hPa"), idx),
                wind_direction_deg=_at(hourly.get(f"wind_direction_{hpa}hPa"), idx),
                geopotential_height_m=_at(hourly.get(f"geopotential_height_{hpa}hPa"), idx),
                temperature_c=_at(hourly.get(f"temperature_{hpa}hPa"), idx),
            )
            for hpa in sorted_levels
        ]
        samples.append(
            WeatherHourlySample(
                time_utc=sample_dt,
                time_s=offset_s,
                cape_j_kg=_at(capes, idx),
                freezing_level_m=_at(freezing_levels, idx),
                levels=level_samples,
            )
        )

    if not samples:
        raise ValueError("Open-Meteo response contained no samples at or after start_utc")

    return WeatherGridPoint(position=point, hourly=samples)


def _at(values: list[Any] | None, idx: int) -> float | None:
    if values is None or idx >= len(values) or values[idx] is None:
        return None
    return float(values[idx])


def _http_get_json(url: str, timeout: float = 30.0) -> dict[str, Any]:
    try:
        with urlopen(url, timeout=timeout) as response:  # noqa: S310
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{exc}: {detail}") from exc


def fetch_weather_snapshot(
    scenario_dir: str | Path,
    start_utc: datetime,
    *,
    margin_nm: float = DEFAULT_MARGIN_NM,
    grid_step_nm: float = DEFAULT_GRID_STEP_NM,
    altitude_margin_ft: float = DEFAULT_ALTITUDE_MARGIN_FT,
    max_delay_s: float = DEFAULT_MAX_DELAY_S,
    api_url: str = DEFAULT_OPEN_METEO_URL,
    timeout: float = 30.0,
    fetcher: Callable[[str], dict[str, Any]] | None = None,
) -> WeatherSnapshot:
    """Download and assemble a deterministic :class:`WeatherSnapshot` for ``scenario_dir``."""
    start_utc = start_utc.astimezone(timezone.utc)
    if start_utc != start_utc.replace(minute=0, second=0, microsecond=0):
        raise ValueError("--start must be a whole hour: Open-Meteo data is hourly")
    graph, pressure_levels, duration_hours = compute_scenario_coverage(
        scenario_dir,
        altitude_margin_ft=altitude_margin_ft,
        max_delay_s=max_delay_s,
    )
    grid = build_grid(graph, margin_nm=margin_nm, step_nm=grid_step_nm)
    end_utc = start_utc + timedelta(hours=duration_hours)
    get_json = fetcher or (lambda url: _http_get_json(url, timeout=timeout))

    grid_points: list[WeatherGridPoint] = []
    for point in grid:
        url = build_open_meteo_url(
            point,
            start_utc=start_utc,
            end_utc=end_utc,
            pressure_levels_hpa=pressure_levels,
            api_url=api_url,
        )
        payload = get_json(url)
        grid_points.append(parse_open_meteo_response(payload, point, start_utc, pressure_levels))

    hours_s = sorted({sample.time_s for gp in grid_points for sample in gp.hourly})
    return WeatherSnapshot(
        scenario_start_utc=start_utc,
        source="open-meteo",
        margin_nm=margin_nm,
        pressure_levels_hpa=sorted(pressure_levels),
        hours_s=hours_s,
        grid_points=grid_points,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download a static Open-Meteo weather snapshot for a scenario."
    )
    parser.add_argument("scenario_dir", type=Path, help="Path to the scenario directory")
    parser.add_argument(
        "--start",
        required=True,
        help="Scenario start timestamp in UTC ISO-8601 format (e.g. 2026-12-17T12:00:00Z)",
    )
    parser.add_argument(
        "--margin-nm",
        type=float,
        default=DEFAULT_MARGIN_NM,
        help=f"Spatial margin around the graph in NM (default: {DEFAULT_MARGIN_NM})",
    )
    parser.add_argument(
        "--grid-step-nm",
        type=float,
        default=DEFAULT_GRID_STEP_NM,
        help=f"Grid spacing in NM (default: {DEFAULT_GRID_STEP_NM})",
    )
    parser.add_argument(
        "--altitude-margin-ft",
        type=float,
        default=DEFAULT_ALTITUDE_MARGIN_FT,
        help=f"Altitude margin around cruise levels in ft (default: {DEFAULT_ALTITUDE_MARGIN_FT})",
    )
    parser.add_argument(
        "--max-delay-s",
        type=float,
        default=DEFAULT_MAX_DELAY_S,
        help=f"Maximum allowed delay in seconds (default: {DEFAULT_MAX_DELAY_S})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Output file path (default: <scenario_dir>/{WEATHER_FILE})",
    )
    parser.add_argument(
        "--api-url",
        default=DEFAULT_OPEN_METEO_URL,
        help=f"Open-Meteo endpoint URL (default: {DEFAULT_OPEN_METEO_URL})",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="HTTP request timeout in seconds (default: 30.0)",
    )
    args = parser.parse_args(argv)

    start_utc = parse_utc_datetime(args.start)
    output_path = args.output or (args.scenario_dir / WEATHER_FILE)

    try:
        snapshot = fetch_weather_snapshot(
            args.scenario_dir,
            start_utc,
            margin_nm=args.margin_nm,
            grid_step_nm=args.grid_step_nm,
            altitude_margin_ft=args.altitude_margin_ft,
            max_delay_s=args.max_delay_s,
            api_url=args.api_url,
            timeout=args.timeout,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Failed to fetch weather snapshot: {exc}", file=sys.stderr)
        return 1

    written = write_output(output_path, snapshot)
    print(
        f"Wrote {written} ({len(snapshot.grid_points)} grid points, "
        f"levels {snapshot.pressure_levels_hpa} hPa, {len(snapshot.hours_s)} hours)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Offline unit tests for optional scenario inputs, hazard thresholds and fetch_weather (issue #33).

No network access is performed in any test.
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
from pydantic import ValidationError

from atc_flow.models import write_output
from atc_flow.tools.inputs import (
    AIRPORT_CONSTRAINTS_FILE,
    RESTRICTED_ZONES_FILE,
    WEATHER_FILE,
    HazardThresholds,
    load_airport_constraints,
    load_hazard_thresholds,
    load_optional_inputs,
    load_restricted_zones,
    load_weather_snapshot,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCENARIOS_DIR = REPO_ROOT / "data" / "scenarios"


def _load_fetch_weather_module():
    script_path = REPO_ROOT / "scripts" / "fetch_weather.py"
    spec = importlib.util.spec_from_file_location("fetch_weather", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- missing files


@pytest.mark.parametrize(
    "scenario_name",
    ["sample_no_conflict", "sample_conflict", "sample_conflict_2"],
)
def test_course_scenarios_missing_optional_files_return_empty(scenario_name: str) -> None:
    scenario_dir = SCENARIOS_DIR / scenario_name
    assert load_weather_snapshot(scenario_dir) is None
    assert load_restricted_zones(scenario_dir) == []
    assert load_airport_constraints(scenario_dir) == []

    bundle = load_optional_inputs(scenario_dir)
    assert bundle.weather is None
    assert bundle.restricted_zones == []
    assert bundle.airport_constraints == []


# --------------------------------------------------------------------------- restricted_zones.json


def test_load_restricted_zones_valid_circle_and_polygon(tmp_path: Path) -> None:
    payload = [
        {
            "zone_id": "R12",
            "type": "restricted",
            "geometry": {
                "kind": "circle",
                "center": {"latitude": 41.0, "longitude": 2.25},
                "radius_nm": 10.0,
            },
            "lower_fl": 280,
            "upper_fl": 340,
            "time_windows": [{"start_s": 0, "end_s": 1800}],
            "severity": "high",
            "description": "Restricted airspace",
        },
        {
            "zone_id": "M01",
            "type": "military",
            "geometry": {
                "kind": "polygon",
                "points": [
                    {"latitude": 40.9, "longitude": 2.1},
                    {"latitude": 41.1, "longitude": 2.1},
                    {"latitude": 41.1, "longitude": 2.4},
                ],
            },
            "lower_fl": 250,
            "upper_fl": 360,
            "time_windows": [{"start_s": 300, "end_s": 1200}],
        },
    ]
    (tmp_path / RESTRICTED_ZONES_FILE).write_text(json.dumps(payload), encoding="utf-8")

    zones = load_restricted_zones(tmp_path)
    assert len(zones) == 2
    assert zones[0].zone_id == "R12"
    assert zones[0].geometry.kind == "circle"
    assert zones[1].geometry.kind == "polygon"
    assert len(zones[1].geometry.points) == 3


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"not": "a list"},
        [
            {
                "zone_id": "R1",
                "type": "restricted",
                "geometry": {
                    "kind": "circle",
                    "center": {"latitude": 41.0, "longitude": 2.0},
                    "radius_nm": 5.0,
                },
                "lower_fl": 340,
                "upper_fl": 280,  # inverted band
                "time_windows": [{"start_s": 0, "end_s": 600}],
            }
        ],
        [
            {
                "zone_id": "R2",
                "type": "storm",  # not a restricted zone type
                "geometry": {
                    "kind": "circle",
                    "center": {"latitude": 41.0, "longitude": 2.0},
                    "radius_nm": 5.0,
                },
                "lower_fl": 280,
                "upper_fl": 320,
                "time_windows": [{"start_s": 0, "end_s": 600}],
            }
        ],
        [
            {
                "zone_id": "R3",
                "type": "danger",
                "geometry": {
                    "kind": "polygon",
                    "points": [
                        {"latitude": 41.0, "longitude": 2.0},
                        {"latitude": 41.1, "longitude": 2.1},
                    ],  # fewer than 3 vertices
                },
                "lower_fl": 280,
                "upper_fl": 320,
                "time_windows": [{"start_s": 0, "end_s": 600}],
            }
        ],
        [
            {
                "zone_id": "R4",
                "type": "restricted",
                "geometry": {
                    "kind": "circle",
                    "center": {"latitude": 41.0, "longitude": 2.0},
                    "radius_nm": 5.0,
                },
                "lower_fl": 280,
                "upper_fl": 320,
                "time_windows": [{"start_s": 0, "end_s": 600}],
                "severty": "low",  # typo in optional field
            }
        ],
        [
            {
                "zone_id": "R1",
                "type": "restricted",
                "geometry": {
                    "kind": "circle",
                    "center": {"latitude": 41.0, "longitude": 2.0},
                    "radius_nm": 5.0,
                },
                "lower_fl": 280,
                "upper_fl": 320,
                "time_windows": [{"start_s": 0, "end_s": 600}],
            },
            {
                "zone_id": "R1",  # duplicate zone_id
                "type": "danger",
                "geometry": {
                    "kind": "circle",
                    "center": {"latitude": 41.2, "longitude": 2.2},
                    "radius_nm": 5.0,
                },
                "lower_fl": 280,
                "upper_fl": 320,
                "time_windows": [{"start_s": 0, "end_s": 600}],
            },
        ],
    ],
)
def test_load_restricted_zones_invalid(tmp_path: Path, bad_payload: Any) -> None:
    (tmp_path / RESTRICTED_ZONES_FILE).write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises((ValidationError, ValueError)):
        load_restricted_zones(tmp_path)


# ------------------------------------------------------------------------ airport_constraints.json


def test_load_airport_constraints_valid(tmp_path: Path) -> None:
    payload = [
        {
            "airport_node": "A",
            "type": "closure",
            "affected_movements": "departures",
            "time_windows": [{"start_s": 0, "end_s": 900}],
            "description": "Runway inspection",
        },
        {
            "airport_node": "B",
            "type": "reduced_capacity",
            "affected_movements": "both",
            "time_windows": [{"start_s": 0, "end_s": 1800}],
            "max_movements_per_hour": 12,
            "severity": "medium",
        },
    ]
    (tmp_path / AIRPORT_CONSTRAINTS_FILE).write_text(json.dumps(payload), encoding="utf-8")

    constraints = load_airport_constraints(tmp_path)
    assert len(constraints) == 2
    assert constraints[0].airport_node == "A"
    assert constraints[0].max_movements_per_hour is None
    assert constraints[1].max_movements_per_hour == 12


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"not": "a list"},
        [
            {
                "airport_node": "B",
                "type": "reduced_capacity",
                "affected_movements": "arrivals",
                "time_windows": [{"start_s": 0, "end_s": 1800}],
                # missing max_movements_per_hour
            }
        ],
        [
            {
                "airport_node": "A",
                "type": "closure",
                "affected_movements": "both",
                "time_windows": [{"start_s": 0, "end_s": 1800}],
                "max_movements_per_hour": 5,  # forbidden for closure
            }
        ],
        [
            {
                "airport_node": "A",
                "type": "ground_stop",
                "affected_movements": "overflights",  # invalid
                "time_windows": [{"start_s": 0, "end_s": 1800}],
            }
        ],
        [
            {
                "airport_node": "A",
                "type": "closure",
                "affected_movements": "both",
                "time_windows": [{"start_s": 0, "end_s": 1800}],
                "severty": "low",  # typo in optional field
            }
        ],
        [
            {
                "airport_node": "A",
                "type": "closure",
                "affected_movements": "departures",
                "time_windows": [{"start_s": 0, "end_s": 600}],
            },
            {
                "airport_node": "A",  # both default to APT-A
                "type": "works",
                "affected_movements": "arrivals",
                "time_windows": [{"start_s": 600, "end_s": 1200}],
            },
        ],
    ],
)
def test_load_airport_constraints_invalid(tmp_path: Path, bad_payload: Any) -> None:
    (tmp_path / AIRPORT_CONSTRAINTS_FILE).write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises((ValidationError, ValueError)):
        load_airport_constraints(tmp_path)


# --------------------------------------------------------------------------- weather.json


def test_load_weather_snapshot_valid_and_normalises_direction(tmp_path: Path) -> None:
    payload = {
        "scenario_start_utc": "2026-12-17T12:00:00Z",
        "source": "open-meteo",
        "margin_nm": 20.0,
        "pressure_levels_hpa": [250, 300],
        "hours_s": [0.0],
        "grid_points": [
            {
                "position": {"latitude": 41.0, "longitude": 2.0},
                "hourly": [
                    {
                        "time_utc": "2026-12-17T12:00:00Z",
                        "time_s": 0.0,
                        "cape_j_kg": 450.0,
                        "freezing_level_m": 3200.0,
                        "levels": [
                            {
                                "pressure_hpa": 250,
                                "wind_speed_kt": 45.0,
                                "wind_direction_deg": 360.0,
                                "geopotential_height_m": 10360.0,
                                "temperature_c": -48.5,
                            },
                            {
                                "pressure_hpa": 300,
                                "wind_speed_kt": 38.0,
                                "wind_direction_deg": 270.0,
                                "geopotential_height_m": 9160.0,
                                "temperature_c": -42.0,
                            },
                        ],
                    }
                ],
            }
        ],
    }
    (tmp_path / WEATHER_FILE).write_text(json.dumps(payload), encoding="utf-8")

    snap = load_weather_snapshot(tmp_path)
    assert snap is not None
    assert snap.scenario_start_utc == datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)
    assert snap.grid_points[0].hourly[0].levels[0].wind_direction_deg == 0.0


def test_load_weather_snapshot_invalid(tmp_path: Path) -> None:
    (tmp_path / WEATHER_FILE).write_text(
        json.dumps({"scenario_start_utc": "2026-12-17T12:00:00Z", "grid_points": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_weather_snapshot(tmp_path)


# --------------------------------------------------------------------------- hazard_thresholds.yaml


def test_load_hazard_thresholds_default_file() -> None:
    thresholds = load_hazard_thresholds()
    assert thresholds.convective_storm.cape_j_kg > 0
    assert thresholds.convective_storm.buffer_nm == 20.0
    assert thresholds.turbulence.wind_speed_kt > 0
    assert thresholds.icing.min_temp_c < thresholds.icing.max_temp_c


def test_hazard_thresholds_rejects_inverted_icing_range() -> None:
    with pytest.raises(ValidationError):
        HazardThresholds.model_validate(
            {
                "convective_storm": {"cape_j_kg": 1000.0, "buffer_nm": 20.0},
                "turbulence": {"wind_speed_kt": 60.0},
                "icing": {"min_temp_c": 5.0, "max_temp_c": -5.0},
            }
        )


# ------------------------------------------------------------------------ scripts/fetch_weather.py


def test_fetch_weather_coverage_grid_and_url() -> None:
    fw = _load_fetch_weather_module()
    scenario_dir = SCENARIOS_DIR / "sample_conflict"

    graph, levels, duration_hours = fw.compute_scenario_coverage(scenario_dir)
    # sample_conflict cruises at 30000 ft; +-4000 ft = [26000, 34000] ft -> brackets 200..400 hPa
    assert 250 in levels and 300 in levels and 400 in levels
    assert duration_hours >= 1

    grid = fw.build_grid(graph, margin_nm=20.0, step_nm=20.0)
    node_lats = [float(d["latitude"]) for _, d in graph.nodes(data=True)]
    node_lons = [float(d["longitude"]) for _, d in graph.nodes(data=True)]
    assert min(p.latitude for p in grid) <= min(node_lats) - 20.0 / 60.0 + 1e-3
    assert max(p.latitude for p in grid) >= max(node_lats) + 20.0 / 60.0 - 1e-3
    assert min(p.longitude for p in grid) < min(node_lons)
    assert max(p.longitude for p in grid) > max(node_lons)

    start = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)
    url = fw.build_open_meteo_url(grid[0], start, start + timedelta(hours=1), levels)
    parsed = parse_qs(urlparse(url).query)
    assert parsed["wind_speed_unit"] == ["kn"]
    assert parsed["timezone"] == ["UTC"]
    assert parsed["start_hour"] == ["2026-12-17T12:00"]
    assert parsed["end_hour"] == ["2026-12-17T13:00"]
    hourly_vars = parsed["hourly"][0].split(",")
    assert "cape" in hourly_vars
    assert "freezing_level_height" in hourly_vars
    assert "wind_speed_300hPa" in hourly_vars
    assert "geopotential_height_300hPa" in hourly_vars


def test_fetch_weather_snapshot_is_deterministic_offline(tmp_path: Path) -> None:
    fw = _load_fetch_weather_module()
    scenario_dir = SCENARIOS_DIR / "sample_conflict"
    start = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)

    def stub_fetcher(url: str) -> dict[str, Any]:
        qs = parse_qs(urlparse(url).query)
        lat = float(qs["latitude"][0])
        lon = float(qs["longitude"][0])
        hourly_vars = qs["hourly"][0].split(",")
        times = ["2026-12-17T12:00", "2026-12-17T13:00"]
        hourly: dict[str, Any] = {"time": times}
        for var in hourly_vars:
            if var == "cape":
                hourly[var] = [120.0, 250.0]
            elif var == "freezing_level_height":
                hourly[var] = [3100.0, 3050.0]
            elif var.startswith("wind_speed_"):
                hourly[var] = [round(30.0 + lat - 40.0, 2), round(32.0 + lon, 2)]
            elif var.startswith("wind_direction_"):
                hourly[var] = [270.0, 275.0]
            elif var.startswith("geopotential_height_"):
                hourly[var] = [9160.0, 9170.0]
            elif var.startswith("temperature_"):
                hourly[var] = [-42.0, -41.5]
        return {"hourly": hourly}

    snap1 = fw.fetch_weather_snapshot(scenario_dir, start, fetcher=stub_fetcher)
    snap2 = fw.fetch_weather_snapshot(scenario_dir, start, fetcher=stub_fetcher)

    out1 = write_output(tmp_path / "run1" / WEATHER_FILE, snap1)
    out2 = write_output(tmp_path / "run2" / WEATHER_FILE, snap2)
    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")

    reloaded = load_weather_snapshot(tmp_path / "run1")
    assert reloaded == snap1
    assert reloaded is not None
    assert reloaded.hours_s == [0.0, 3600.0]


def test_fetch_weather_rejects_a_start_that_is_not_a_whole_hour() -> None:
    fw = _load_fetch_weather_module()
    start = datetime(2026, 12, 17, 12, 30, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="whole hour"):
        fw.fetch_weather_snapshot(SCENARIOS_DIR / "sample_conflict", start, fetcher=lambda url: {})

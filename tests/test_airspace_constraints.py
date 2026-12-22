"""Deterministic unit tests for the Airspace Constraints tools (issue #37, no LLM)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from atc_flow.models import AirspaceConstraintsOutput
from atc_flow.tools.airspace_constraints import (
    AirspaceRestrictionsResult,
    AirspaceRestrictionTool,
    WeatherCoverageReport,
    WeatherHazardResult,
    WeatherHazardTool,
    WeatherSnapshotTool,
    analyse_weather_hazards,
    build_airspace_constraints,
    build_airspace_restriction_zones,
    check_weather_snapshot,
    fl_to_pressure_hpa,
    pressure_hpa_to_fl,
    pressure_levels_for_altitude_band,
)
from atc_flow.tools.inputs import (
    AIRPORT_CONSTRAINTS_FILE,
    RESTRICTED_ZONES_FILE,
    WEATHER_FILE,
)

SCENARIOS_DIR = Path(__file__).resolve().parents[1] / "data" / "scenarios"


def _copy_sample_conflict(tmp_path: Path) -> Path:
    dest = tmp_path / "scenario"
    shutil.copytree(SCENARIOS_DIR / "sample_conflict", dest)
    return dest


def _full_coverage_weather_payload(
    *,
    cape_h0: float = 100.0,
    cape_h1: float = 100.0,
    wind_300: float = 35.0,
    temp_500: float = -25.0,
) -> dict:
    """Hand-made weather.json covering sample_conflict (A: 41.0,2.0; B: 41.0,2.5) + 20 NM."""
    # 20 NM in lat ~= 0.3333 deg; 20 NM in lon at 41 deg ~= 0.4417 deg.
    coords = [
        (40.6, 1.5),
        (40.6, 3.0),
        (41.4, 1.5),
        (41.4, 3.0),
    ]
    grid_points = []
    for idx, (lat, lon) in enumerate(coords):
        # Put hazards only on grid point 0 so expected zones are tiny and exact.
        p_cape_0 = cape_h0 if idx == 0 else 50.0
        p_cape_1 = cape_h1 if idx == 0 else 50.0
        p_wind_300 = wind_300 if idx == 0 else 25.0
        p_temp_500 = temp_500 if idx == 0 else -30.0
        grid_points.append(
            {
                "position": {"latitude": lat, "longitude": lon},
                "hourly": [
                    {
                        "time_utc": "2026-12-17T12:00:00Z",
                        "time_s": 0.0,
                        "cape_j_kg": p_cape_0,
                        "freezing_level_m": 3000.0,
                        "levels": [
                            {
                                "pressure_hpa": 200,
                                "wind_speed_kt": 30.0,
                                "wind_direction_deg": 270.0,
                                "geopotential_height_m": 11800.0,
                                "temperature_c": -55.0,
                            },
                            {
                                "pressure_hpa": 300,
                                "wind_speed_kt": p_wind_300,
                                "wind_direction_deg": 260.0,
                                "geopotential_height_m": 9160.0,
                                "temperature_c": -42.0,
                            },
                            {
                                "pressure_hpa": 500,
                                "wind_speed_kt": 20.0,
                                "wind_direction_deg": 250.0,
                                "geopotential_height_m": 5570.0,
                                "temperature_c": p_temp_500,
                            },
                        ],
                    },
                    {
                        "time_utc": "2026-12-17T13:00:00Z",
                        "time_s": 3600.0,
                        "cape_j_kg": p_cape_1,
                        "freezing_level_m": 3000.0,
                        "levels": [
                            {
                                "pressure_hpa": 200,
                                "wind_speed_kt": 30.0,
                                "wind_direction_deg": 270.0,
                                "geopotential_height_m": 11800.0,
                                "temperature_c": -55.0,
                            },
                            {
                                "pressure_hpa": 300,
                                "wind_speed_kt": 25.0,
                                "wind_direction_deg": 260.0,
                                "geopotential_height_m": 9160.0,
                                "temperature_c": -42.0,
                            },
                            {
                                "pressure_hpa": 500,
                                "wind_speed_kt": 20.0,
                                "wind_direction_deg": 250.0,
                                "geopotential_height_m": 5570.0,
                                "temperature_c": -30.0,
                            },
                        ],
                    },
                ],
            }
        )
    return {
        "scenario_start_utc": "2026-12-17T12:00:00Z",
        "source": "open-meteo",
        "margin_nm": 20.0,
        "pressure_levels_hpa": [200, 300, 500],
        "hours_s": [0.0, 3600.0],
        "grid_points": grid_points,
    }


# ------------------------------------------------------------------------ FL <-> pressure mapping


def test_flight_level_pressure_mapping() -> None:
    assert pressure_hpa_to_fl(300) == 301
    assert pressure_hpa_to_fl(250) == 340
    assert pressure_hpa_to_fl(500) == 183
    assert fl_to_pressure_hpa(300) == 300
    assert fl_to_pressure_hpa(340) == 250
    assert fl_to_pressure_hpa(300, available_hpa=[200, 400]) == 400

    levels = pressure_levels_for_altitude_band(26_000.0, 34_000.0)
    assert levels == [200, 250, 300, 400]

    with pytest.raises(ValueError, match="positive"):
        pressure_hpa_to_fl(0)


# ------------------------------------------------------------------------ missing optional files


@pytest.mark.parametrize(
    "scenario_name",
    ["sample_no_conflict", "sample_conflict", "sample_conflict_2"],
)
def test_missing_optional_files_produce_empty_outputs(scenario_name: str) -> None:
    scenario_dir = SCENARIOS_DIR / scenario_name

    report = check_weather_snapshot(scenario_dir)
    assert report.present is False
    assert report.coverage_gaps == []

    hazards = analyse_weather_hazards(scenario_dir)
    assert hazards.wind == []
    assert hazards.zones == []

    assert build_airspace_restriction_zones(scenario_dir) == []

    output = build_airspace_constraints(scenario_dir)
    assert output == AirspaceConstraintsOutput()


# ------------------------------------------------------------------------ WeatherSnapshotTool


def test_weather_snapshot_full_coverage_has_no_gaps(tmp_path: Path) -> None:
    scenario = _copy_sample_conflict(tmp_path)
    (scenario / WEATHER_FILE).write_text(
        json.dumps(_full_coverage_weather_payload()), encoding="utf-8"
    )

    report = check_weather_snapshot(scenario)
    assert report.present is True
    assert report.grid_point_count == 4
    assert report.coverage_gaps == []


def test_weather_snapshot_detects_spatial_vertical_and_temporal_gaps(tmp_path: Path) -> None:
    scenario = _copy_sample_conflict(tmp_path)
    payload = _full_coverage_weather_payload()
    # Shrink grid to a single point inside the graph, keep only 300 hPa and only hour 0.
    payload["pressure_levels_hpa"] = [300]
    payload["hours_s"] = [0.0]
    payload["grid_points"] = [
        {
            "position": {"latitude": 41.0, "longitude": 2.25},
            "hourly": [payload["grid_points"][0]["hourly"][0]],
        }
    ]
    (scenario / WEATHER_FILE).write_text(json.dumps(payload), encoding="utf-8")

    report = check_weather_snapshot(scenario)
    assert report.present is True
    joined = "\n".join(report.coverage_gaps)
    assert "spatial south gap" in joined
    assert "spatial north gap" in joined
    assert "spatial west gap" in joined
    assert "spatial east gap" in joined
    assert "vertical lower gap" in joined
    assert "vertical upper gap" in joined
    assert "temporal end gap" in joined


# ------------------------------------------------------------------------ WeatherHazardTool


def test_weather_hazards_calm_weather_yields_wind_and_no_zones(tmp_path: Path) -> None:
    scenario = _copy_sample_conflict(tmp_path)
    (scenario / WEATHER_FILE).write_text(
        json.dumps(_full_coverage_weather_payload()), encoding="utf-8"
    )

    result = analyse_weather_hazards(scenario)
    # 4 points * 2 hours * 3 pressure levels = 24 wind samples
    assert len(result.wind) == 24
    assert result.zones == []


def test_weather_hazards_detects_storm_turbulence_and_icing(tmp_path: Path) -> None:
    scenario = _copy_sample_conflict(tmp_path)
    # Storm active in both hours (merged into 0..7200 s), turbulence at FL301, icing at FL183.
    payload = _full_coverage_weather_payload(
        cape_h0=1500.0,
        cape_h1=1500.0,
        wind_300=75.0,
        temp_500=-10.0,
    )
    (scenario / WEATHER_FILE).write_text(json.dumps(payload), encoding="utf-8")

    result = analyse_weather_hazards(scenario)
    by_type = {z.type: z for z in result.zones}
    assert set(by_type) == {"storm", "turbulence", "icing"}

    storm = by_type["storm"]
    assert storm.source == "weather"
    assert storm.geometry.kind == "circle"
    assert storm.geometry.radius_nm == 20.0
    assert storm.lower_fl == 0
    assert storm.upper_fl == 387
    assert storm.severity == "high"
    assert len(storm.time_windows) == 1
    assert storm.time_windows[0].start_s == 0.0
    assert storm.time_windows[0].end_s == 7200.0

    turb = by_type["turbulence"]
    assert turb.lower_fl == 281
    assert turb.upper_fl == 321
    assert turb.severity == "medium"

    icing = by_type["icing"]
    assert icing.lower_fl == 163
    assert icing.upper_fl == 203
    assert icing.severity == "medium"


# ------------------------------------------------------------------------ AirspaceRestrictionTool


def test_airspace_restrictions_convert_zones_and_airports(tmp_path: Path) -> None:
    scenario = _copy_sample_conflict(tmp_path)
    (scenario / RESTRICTED_ZONES_FILE).write_text(
        json.dumps(
            [
                {
                    "zone_id": "R12",
                    "type": "restricted",
                    "geometry": {
                        "kind": "circle",
                        "center": {"latitude": 41.0, "longitude": 2.25},
                        "radius_nm": 8.0,
                    },
                    "lower_fl": 280,
                    "upper_fl": 340,
                    "time_windows": [{"start_s": 0, "end_s": 1800}],
                    "severity": "high",
                    "description": "Restricted area R12",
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
                    "upper_fl": 350,
                    "time_windows": [{"start_s": 300, "end_s": 1200}],
                },
            ]
        ),
        encoding="utf-8",
    )
    (scenario / AIRPORT_CONSTRAINTS_FILE).write_text(
        json.dumps(
            [
                {
                    "airport_node": "A",
                    "type": "closure",
                    "affected_movements": "departures",
                    "time_windows": [{"start_s": 0, "end_s": 600}],
                    "description": "Runway inspection",
                },
                {
                    "airport_node": "B",
                    "type": "reduced_capacity",
                    "affected_movements": "arrivals",
                    "time_windows": [{"start_s": 0, "end_s": 1800}],
                    "max_movements_per_hour": 10,
                    "severity": "medium",
                },
            ]
        ),
        encoding="utf-8",
    )

    zones = build_airspace_restriction_zones(scenario)
    by_id = {z.zone_id: z for z in zones}
    assert set(by_id) == {"APT-A", "APT-B", "M01", "R12"}

    assert by_id["R12"].source == "airspace"
    assert by_id["R12"].geometry.kind == "circle"
    assert by_id["M01"].geometry.kind == "polygon"

    apt_a = by_id["APT-A"]
    assert apt_a.source == "airport"
    assert apt_a.geometry.kind == "node"
    assert apt_a.geometry.node_id == "A"
    assert apt_a.lower_fl is None
    assert apt_a.upper_fl is None
    assert apt_a.affected_movements == "departures"

    apt_b = by_id["APT-B"]
    assert apt_b.max_movements_per_hour == 10


# ------------------------------------------------------------------------ Combined + CrewAI tools


def test_combined_output_validates_and_is_deterministic(tmp_path: Path) -> None:
    scenario = _copy_sample_conflict(tmp_path)
    (scenario / WEATHER_FILE).write_text(
        json.dumps(_full_coverage_weather_payload(cape_h0=2200.0, wind_300=95.0)),
        encoding="utf-8",
    )
    (scenario / AIRPORT_CONSTRAINTS_FILE).write_text(
        json.dumps(
            [
                {
                    "airport_node": "B",
                    "type": "ground_stop",
                    "affected_movements": "departures",
                    "time_windows": [{"start_s": 0, "end_s": 900}],
                }
            ]
        ),
        encoding="utf-8",
    )

    out1 = build_airspace_constraints(scenario)
    out2 = build_airspace_constraints(scenario)
    assert out1 == out2
    assert out1.model_dump_json(indent=2) == out2.model_dump_json(indent=2)

    roundtrip = AirspaceConstraintsOutput.model_validate_json(out1.model_dump_json())
    assert roundtrip == out1
    assert any(z.type == "storm" and z.severity == "critical" for z in roundtrip.zones)
    assert any(z.type == "turbulence" and z.severity == "high" for z in roundtrip.zones)
    assert any(z.zone_id == "APT-B" and z.source == "airport" for z in roundtrip.zones)

    # Verify CrewAI BaseTool wrappers return valid JSON matching each schema.
    snap_json = WeatherSnapshotTool()._run(scenario_dir=str(scenario))
    assert WeatherCoverageReport.model_validate_json(snap_json).present is True

    haz_json = WeatherHazardTool()._run(scenario_dir=str(scenario))
    assert len(WeatherHazardResult.model_validate_json(haz_json).zones) == 2

    res_json = AirspaceRestrictionTool()._run(scenario_dir=str(scenario))
    assert len(AirspaceRestrictionsResult.model_validate_json(res_json).zones) == 1

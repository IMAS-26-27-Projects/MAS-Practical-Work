"""Deterministic unit tests for the Airspace Constraints tools (issue #37, no LLM)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from atc_flow.models import AirspaceConstraintsOutput
from atc_flow.tools.airspace_constraints import (
    STORM_TOP_FL,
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
    pressure_hpa_to_fl,
    pressure_levels_for_altitude_band,
)
from atc_flow.tools.conflict_detection import (
    Aircraft,
    FlightPlan,
    build_trajectory,
    load_airspace_graph,
)
from atc_flow.tools.inputs import (
    AIRPORT_CONSTRAINTS_FILE,
    RESTRICTED_ZONES_FILE,
    WEATHER_FILE,
)
from atc_flow.tools.zones import detect_zone_conflicts

SCENARIOS_DIR = Path(__file__).resolve().parents[1] / "data" / "scenarios"


def _copy_sample_conflict(tmp_path: Path) -> Path:
    dest = tmp_path / "scenario"
    shutil.copytree(SCENARIOS_DIR / "sample_conflict", dest)
    return dest


def _grid_coords_20nm() -> list[tuple[float, float]]:
    """Real <=20 NM step grid covering sample_conflict (A: 41.0,2.0; B: 41.0,2.5) + 20 NM."""
    # 20 NM lat = 0.3333 deg; 20 NM lon at 41 deg = 0.4417 deg.
    # Step 0.23 deg lat (~13.8 NM) and 0.35 deg lon (~15.9 NM), both <= 20 NM.
    lats = [40.66, 40.89, 41.12, 41.35]
    lons = [1.55, 1.90, 2.25, 2.60, 2.95]
    return [(lat, lon) for lat in lats for lon in lons]


def _full_coverage_weather_payload(
    *,
    cape_h0: float = 100.0,
    cape_h1: float = 100.0,
    wind_300: float = 35.0,
    wind_200: float = 30.0,
    wind_500: float = 20.0,
    temp_500: float = -25.0,
    uniform: bool = False,
    pressure_levels: list[int] | None = None,
) -> dict:
    """Hand-made weather.json with a real <=20 NM grid covering sample_conflict."""
    coords = _grid_coords_20nm()
    levels = pressure_levels or [200, 250, 300, 400, 500]
    grid_points = []
    for idx, (lat, lon) in enumerate(coords):
        apply = uniform or idx == 0
        p_cape_0 = cape_h0 if apply else 50.0
        p_cape_1 = cape_h1 if apply else 50.0

        def _make_levels(apply_hazards: bool) -> list[dict]:
            items = []
            for hpa in levels:
                if hpa == 200:
                    wind = wind_200 if apply_hazards else 30.0
                    temp = -55.0
                elif hpa == 300:
                    wind = wind_300 if apply_hazards else 25.0
                    temp = -42.0
                elif hpa == 500:
                    wind = wind_500 if apply_hazards else 20.0
                    temp = temp_500 if apply_hazards else -30.0
                else:
                    wind = wind_300 if (apply_hazards and uniform) else 25.0
                    temp = -35.0
                items.append(
                    {
                        "pressure_hpa": hpa,
                        "wind_speed_kt": wind,
                        "wind_direction_deg": 270.0,
                        "geopotential_height_m": 9000.0,
                        "temperature_c": temp,
                    }
                )
            return items

        grid_points.append(
            {
                "position": {"latitude": lat, "longitude": lon},
                "hourly": [
                    {
                        "time_utc": "2026-12-17T12:00:00Z",
                        "time_s": 0.0,
                        "cape_j_kg": p_cape_0,
                        "freezing_level_m": 3000.0,
                        "levels": _make_levels(apply),
                    },
                    {
                        "time_utc": "2026-12-17T13:00:00Z",
                        "time_s": 3600.0,
                        "cape_j_kg": p_cape_1,
                        "freezing_level_m": 3000.0,
                        "levels": _make_levels(uniform),
                    },
                ],
            }
        )
    return {
        "scenario_start_utc": "2026-12-17T12:00:00Z",
        "source": "open-meteo",
        "margin_nm": 20.0,
        "pressure_levels_hpa": levels,
        "hours_s": [0.0, 3600.0],
        "grid_points": grid_points,
    }


# ------------------------------------------------------------------------ FL <-> pressure mapping


def test_flight_level_pressure_mapping() -> None:
    assert pressure_hpa_to_fl(300) == 301
    assert pressure_hpa_to_fl(250) == 340
    assert pressure_hpa_to_fl(500) == 183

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
    assert report.grid_point_count == len(_grid_coords_20nm())
    assert report.coverage_gaps == []


def test_weather_snapshot_reports_coarse_grid_spacing_as_gap(tmp_path: Path) -> None:
    scenario = _copy_sample_conflict(tmp_path)
    payload = _full_coverage_weather_payload()
    # Keep only the 4 outer corners (>45 NM apart): bounding box is covered, spacing is not.
    corners = {(40.66, 1.55), (40.66, 2.95), (41.35, 1.55), (41.35, 2.95)}
    payload["grid_points"] = [
        gp
        for gp in payload["grid_points"]
        if (gp["position"]["latitude"], gp["position"]["longitude"]) in corners
    ]
    (scenario / WEATHER_FILE).write_text(json.dumps(payload), encoding="utf-8")

    report = check_weather_snapshot(scenario)
    assert any("spatial spacing gap" in g for g in report.coverage_gaps)


def test_weather_snapshot_detects_spatial_vertical_and_temporal_gaps(tmp_path: Path) -> None:
    scenario = _copy_sample_conflict(tmp_path)
    payload = _full_coverage_weather_payload(pressure_levels=[300])
    payload["hours_s"] = [0.0]
    payload["grid_points"] = [
        {
            "position": {"latitude": 41.0, "longitude": 2.25},
            "hourly": [payload["grid_points"][0]["hourly"][0]],
        }
    ]
    (scenario / WEATHER_FILE).write_text(json.dumps(payload), encoding="utf-8")

    report = check_weather_snapshot(scenario)
    joined = "\n".join(report.coverage_gaps)
    assert "spatial south gap" in joined
    assert "spatial north gap" in joined
    assert "spatial west gap" in joined
    assert "spatial east gap" in joined
    assert "vertical lower gap" in joined
    assert "vertical upper gap" in joined
    assert "temporal end gap" in joined


def test_weather_snapshot_reports_null_values_and_skipped_hours_as_gaps(tmp_path: Path) -> None:
    scenario = _copy_sample_conflict(tmp_path)
    payload = _full_coverage_weather_payload()
    # Replace hour 1 (3600 s) with 36000 s (skips required hour 3600 s) and null out values.
    for gp in payload["grid_points"]:
        gp["hourly"][0]["cape_j_kg"] = None
        for lvl in gp["hourly"][0]["levels"]:
            lvl["wind_speed_kt"] = None
            lvl["temperature_c"] = None
        gp["hourly"][1]["time_utc"] = "2026-12-17T22:00:00Z"
        gp["hourly"][1]["time_s"] = 36000.0
    payload["hours_s"] = [0.0, 36000.0]
    (scenario / WEATHER_FILE).write_text(json.dumps(payload), encoding="utf-8")

    report = check_weather_snapshot(scenario)
    joined = "\n".join(report.coverage_gaps)
    assert "temporal hour gap" in joined
    assert "null CAPE" in joined
    assert "null wind" in joined
    assert "null temperature" in joined


def test_weather_snapshot_handles_malformed_flight_plan(tmp_path: Path) -> None:
    scenario = _copy_sample_conflict(tmp_path)
    (scenario / WEATHER_FILE).write_text(
        json.dumps(_full_coverage_weather_payload()), encoding="utf-8"
    )
    plans = json.loads((scenario / "flight_plans.json").read_text(encoding="utf-8"))
    plans.append({"aircraft_id": "BROKEN"})  # missing required fields
    (scenario / "flight_plans.json").write_text(json.dumps(plans), encoding="utf-8")

    report = check_weather_snapshot(scenario)
    assert report.present is True
    assert report.coverage_gaps == []


# ------------------------------------------------------------------------ WeatherHazardTool


def test_weather_hazards_calm_weather_yields_wind_and_no_zones(tmp_path: Path) -> None:
    scenario = _copy_sample_conflict(tmp_path)
    (scenario / WEATHER_FILE).write_text(
        json.dumps(_full_coverage_weather_payload()), encoding="utf-8"
    )

    result = analyse_weather_hazards(scenario)
    # 15 points * 2 hours * 5 pressure levels = 150 wind samples
    assert len(result.wind) == len(_grid_coords_20nm()) * 2 * 5
    assert result.zones == []


def test_weather_hazards_detects_storm_turbulence_and_icing(tmp_path: Path) -> None:
    scenario = _copy_sample_conflict(tmp_path)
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
    assert storm.upper_fl == STORM_TOP_FL
    assert storm.severity == "high"
    assert len(storm.time_windows) == 1
    assert storm.time_windows[0].start_s == 0.0
    assert storm.time_windows[0].end_s == 7200.0

    turb = by_type["turbulence"]
    assert turb.geometry.kind == "circle"
    assert turb.geometry.radius_nm > 10.0  # derived from grid cell half-diagonal
    assert turb.severity == "medium"

    icing = by_type["icing"]
    assert icing.severity == "medium"


def test_uniform_wind_has_no_vertical_or_horizontal_holes_at_fl270(tmp_path: Path) -> None:
    """Uniform 100 kt wind across the grid merges into one zone covering FL270 with no holes."""
    scenario = _copy_sample_conflict(tmp_path)
    payload = _full_coverage_weather_payload(
        wind_200=100.0,
        wind_300=100.0,
        wind_500=100.0,
        uniform=True,
    )
    (scenario / WEATHER_FILE).write_text(json.dumps(payload), encoding="utf-8")

    result = analyse_weather_hazards(scenario)
    # Entire grid merged into 1 single turbulence polygon, with continuous FL band covering FL270.
    assert len(result.zones) == 1
    zone = result.zones[0]
    assert zone.type == "turbulence"
    assert zone.geometry.kind == "polygon"
    assert zone.lower_fl <= 270 <= zone.upper_fl

    # Confirm the detector finds a conflict for a flight at FL270 across the airway.
    graph = load_airspace_graph(scenario / "airspace.graphml")
    plan = FlightPlan(
        aircraft_id="AC1", route=["A", "B"], departure_time_s=0, cruise_altitude_ft=27000
    )
    traj = build_trajectory(plan, Aircraft(id="AC1", speed_kt=480), graph)
    conflicts = detect_zone_conflicts([plan], {"AC1": traj}, [zone], graph)
    assert len(conflicts) == 1


def test_uniform_storm_merges_into_single_polygon_with_fixed_top(tmp_path: Path) -> None:
    scenario = _copy_sample_conflict(tmp_path)
    payload = _full_coverage_weather_payload(cape_h0=1500.0, cape_h1=1500.0, uniform=True)
    (scenario / WEATHER_FILE).write_text(json.dumps(payload), encoding="utf-8")

    result = analyse_weather_hazards(scenario)
    assert len(result.zones) == 1
    assert result.zones[0].type == "storm"
    assert result.zones[0].geometry.kind == "polygon"
    assert result.zones[0].upper_fl == STORM_TOP_FL


def test_turbulence_max_wind_is_tracked_per_band(tmp_path: Path) -> None:
    """95 kt at FL387 (200 hPa) -> high; 61 kt at FL183 (500 hPa) -> medium (separate bands)."""
    scenario = _copy_sample_conflict(tmp_path)
    payload = _full_coverage_weather_payload(wind_200=95.0, wind_300=25.0, wind_500=61.0)
    (scenario / WEATHER_FILE).write_text(json.dumps(payload), encoding="utf-8")

    result = analyse_weather_hazards(scenario)
    turb_zones = sorted(
        (z for z in result.zones if z.type == "turbulence"),
        key=lambda z: z.lower_fl or 0,
    )
    assert len(turb_zones) == 2
    assert turb_zones[0].severity == "medium"  # FL183 band (61 kt)
    assert turb_zones[1].severity == "high"  # FL387 band (95 kt)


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
    assert by_id["M01"].geometry.kind == "polygon"
    assert by_id["APT-A"].source == "airport"
    assert by_id["APT-A"].lower_fl is None
    assert by_id["APT-B"].max_movements_per_hour == 10


def test_unknown_airport_node_raises_clear_error(tmp_path: Path) -> None:
    scenario = _copy_sample_conflict(tmp_path)
    (scenario / AIRPORT_CONSTRAINTS_FILE).write_text(
        json.dumps(
            [
                {
                    "airport_node": "NO_SUCH_NODE",
                    "type": "closure",
                    "affected_movements": "both",
                    "time_windows": [{"start_s": 0, "end_s": 600}],
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown airport_node 'NO_SUCH_NODE'"):
        build_airspace_restriction_zones(scenario)


def test_duplicate_zone_ids_across_files_raise_error(tmp_path: Path) -> None:
    scenario = _copy_sample_conflict(tmp_path)
    (scenario / WEATHER_FILE).write_text(
        json.dumps(_full_coverage_weather_payload(cape_h0=1500.0)), encoding="utf-8"
    )
    (scenario / RESTRICTED_ZONES_FILE).write_text(
        json.dumps(
            [
                {
                    "zone_id": "WX1",  # clashes with weather storm WX1
                    "type": "restricted",
                    "geometry": {
                        "kind": "circle",
                        "center": {"latitude": 41.0, "longitude": 2.25},
                        "radius_nm": 5.0,
                    },
                    "lower_fl": 280,
                    "upper_fl": 340,
                    "time_windows": [{"start_s": 0, "end_s": 600}],
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Repeated zone_id"):
        build_airspace_constraints(scenario)


# ------------------------------------------------------------------------ Combined + CrewAI tools


def test_tools_take_no_arguments() -> None:
    for tool_cls in (WeatherSnapshotTool, WeatherHazardTool, AirspaceRestrictionTool):
        assert tool_cls().args_schema.model_fields == {}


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

    snap_json = WeatherSnapshotTool(scenario_dir=str(scenario)).run()
    assert WeatherCoverageReport.model_validate_json(snap_json).present is True

    haz_json = WeatherHazardTool(scenario_dir=str(scenario)).run()
    assert "wind" not in json.loads(haz_json)  # too much data for an agent; code adds it to 01b
    assert WeatherHazardResult.model_validate_json(haz_json).zones == [
        z for z in out1.zones if z.source == "weather"
    ]
    assert out1.wind

    res_json = AirspaceRestrictionTool(scenario_dir=str(scenario)).run()
    assert len(AirspaceRestrictionsResult.model_validate_json(res_json).zones) == 1

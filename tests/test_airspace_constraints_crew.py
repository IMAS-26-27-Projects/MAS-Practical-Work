"""Tests for the Airspace Constraints crew and flow integration (issue #44).

Unit tests run offline in CI without calling an LLM. The live end-to-end crew test is
marked ``@pytest.mark.llm`` and runs only with ``uv run pytest -m llm``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from atc_flow.crews.airspace_constraints_crew import (
    AirspaceConstraintsCrew,
    WeatherHazardReview,
    merge_crew_outputs,
    run_airspace_constraints_crew,
)
from atc_flow.crews.airspace_constraints_crew.airspace_constraints_crew import (
    check_coverage,
    check_hazard_review,
    check_restrictions,
    invented_numbers,
)
from atc_flow.main import ATCFlow
from atc_flow.models import (
    AIRSPACE_CONSTRAINTS_FILE,
    DATA_MANAGEMENT_FILE,
    AirspaceConstraintsOutput,
    read_output,
    write_output,
)
from atc_flow.tools.airspace_constraints import (
    AirspaceRestrictionsResult,
    WeatherCoverageReport,
    analyse_weather_hazards,
    build_airspace_restriction_zones,
    check_weather_snapshot,
)
from atc_flow.tools.data_management import prepare_scenario
from atc_flow.tools.inputs import (
    AIRPORT_CONSTRAINTS_FILE,
    RESTRICTED_ZONES_FILE,
    WEATHER_FILE,
)

SCENARIOS_DIR = Path(__file__).resolve().parents[1] / "data" / "scenarios"


def _make_scenario_with_optionals(tmp_path: Path) -> Path:
    """Copy sample_conflict and attach minimal weather, restricted and airport files."""
    dest = tmp_path / "scenario_with_optionals"
    shutil.copytree(SCENARIOS_DIR / "sample_conflict", dest)

    # Real <=20 NM step grid covering sample_conflict (A: 41.0,2.0; B: 41.0,2.5) + 20 NM.
    lats = [40.66, 40.89, 41.12, 41.35]
    lons = [1.55, 1.90, 2.25, 2.60, 2.95]
    coords = [(lat, lon) for lat in lats for lon in lons]
    grid_points = []
    for idx, (lat, lon) in enumerate(coords):
        grid_points.append(
            {
                "position": {"latitude": lat, "longitude": lon},
                "hourly": [
                    {
                        "time_utc": "2026-12-17T12:00:00Z",
                        "time_s": 0.0,
                        "cape_j_kg": 1500.0 if idx == 0 else 50.0,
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
                                "wind_speed_kt": 35.0,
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
                    {
                        "time_utc": "2026-12-17T13:00:00Z",
                        "time_s": 3600.0,
                        "cape_j_kg": 50.0,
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
    weather = {
        "scenario_start_utc": "2026-12-17T12:00:00Z",
        "source": "open-meteo",
        "margin_nm": 20.0,
        "pressure_levels_hpa": [200, 300, 500],
        "hours_s": [0.0, 3600.0],
        "grid_points": grid_points,
    }
    (dest / WEATHER_FILE).write_text(json.dumps(weather), encoding="utf-8")
    (dest / RESTRICTED_ZONES_FILE).write_text(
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
                }
            ]
        ),
        encoding="utf-8",
    )
    (dest / AIRPORT_CONSTRAINTS_FILE).write_text(
        json.dumps(
            [
                {
                    "airport_node": "B",
                    "type": "ground_stop",
                    "affected_movements": "departures",
                    "time_windows": [{"start_s": 0, "end_s": 900}],
                    "description": "Ground stop at B",
                }
            ]
        ),
        encoding="utf-8",
    )
    return dest


# ------------------------------------------------------------------------ crew structure (no LLM)


def test_crew_wires_tools_async_context_and_output_pydantic() -> None:
    crew = AirspaceConstraintsCrew().crew()
    by_role = {a.role.strip(): a for a in crew.agents}

    assert {t.name for t in by_role["Airspace Manager"].tools} == {"airspace_restrictions"}
    assert {t.name for t in by_role["Weather Data Collector"].tools} == {"weather_snapshot"}
    assert {t.name for t in by_role["Weather Hazard Analyst"].tools} == {"weather_hazards"}

    load_restrictions, collect_weather, analyse_hazards = crew.tasks
    assert load_restrictions.async_execution is True
    assert load_restrictions.output_pydantic is AirspaceRestrictionsResult
    assert collect_weather.async_execution is True
    assert collect_weather.output_pydantic is WeatherCoverageReport
    assert analyse_hazards.async_execution is False
    assert analyse_hazards.context == [collect_weather]
    assert analyse_hazards.output_pydantic is WeatherHazardReview


# ------------------------------------------------------------------------ guardrails (no LLM)


def test_coverage_check_accepts_matching_and_rejects_invented(tmp_path: Path) -> None:
    scenario = _make_scenario_with_optionals(tmp_path)
    expected = check_weather_snapshot(scenario)
    assert check_coverage(expected, expected) == []

    for changed, field in [
        ({"present": False}, "present"),
        ({"grid_point_count": 99}, "grid_point_count"),
        ({"pressure_levels_hpa": [200]}, "pressure_levels_hpa"),
        ({"coverage_gaps": ["invented gap"]}, "coverage_gaps"),
    ]:
        (problem,) = check_coverage(expected.model_copy(update=changed), expected)
        assert field in problem

    # Other words for the same number of gaps are fine.
    with_gap = expected.model_copy(update={"coverage_gaps": ["data gap: missing CAPE"]})
    rephrased = expected.model_copy(update={"coverage_gaps": ["CAPE missing in hour 0"]})
    assert check_coverage(rephrased, with_gap) == []


def test_hazard_check_rejects_invented_zones(tmp_path: Path) -> None:
    zones = analyse_weather_hazards(_make_scenario_with_optionals(tmp_path)).zones
    assert check_hazard_review(WeatherHazardReview(zone_ids=["WX1"]), zones) == []

    (problem,) = check_hazard_review(WeatherHazardReview(zone_ids=["WX1", "WX99"]), zones)
    assert "zone_ids" in problem
    assert check_hazard_review(WeatherHazardReview(), zones)

    answer = WeatherHazardReview(zone_ids=["WX1"], descriptions={"WX99": "Storm."})
    (problem,) = check_hazard_review(answer, zones)
    assert "WX99" in problem


@pytest.mark.parametrize(
    ("description", "invented"),
    [
        ("Convective storm cell with 20 NM avoidance buffer.", []),
        ("WX1: storm from FL0 to FL450, active 0-3,600 s, high severity.", []),
        ("Storm up to flight level 450.0.", []),
        ("Tornado from FL990 near AC77, 999 kt", ["990", "999", "AC77"]),
        ("Storm near AC1.", ["AC1"]),  # the 1 of WX1 does not make AC1 known
    ],
)
def test_hazard_check_rejects_numbers_that_are_not_in_the_zone(
    tmp_path: Path, description: str, invented: list[str]
) -> None:
    zones = analyse_weather_hazards(_make_scenario_with_optionals(tmp_path)).zones
    assert invented_numbers(description, zones[0]) == invented

    answer = WeatherHazardReview(zone_ids=["WX1"], descriptions={"WX1": description})
    assert bool(check_hazard_review(answer, zones)) == bool(invented)


def test_restrictions_check_rejects_altered_numbers(tmp_path: Path) -> None:
    expected = build_airspace_restriction_zones(_make_scenario_with_optionals(tmp_path))
    assert check_restrictions(AirspaceRestrictionsResult(zones=expected), expected) == []

    tampered = [
        z.model_copy(update={"lower_fl": 100}) if z.zone_id == "R12" else z for z in expected
    ]
    (problem,) = check_restrictions(AirspaceRestrictionsResult(zones=tampered), expected)
    assert "R12" in problem
    assert check_restrictions(AirspaceRestrictionsResult(), expected)


def _right_answers(scenario: Path) -> list[str]:
    """The answer of each task, in the order of the crew."""
    return [
        AirspaceRestrictionsResult(
            zones=build_airspace_restriction_zones(scenario)
        ).model_dump_json(),
        check_weather_snapshot(scenario).model_dump_json(),
        WeatherHazardReview(
            zone_ids=[z.zone_id for z in analyse_weather_hazards(scenario).zones]
        ).model_dump_json(),
    ]


@pytest.mark.parametrize("optionals", [True, False])
def test_guardrails_require_the_tool_call(tmp_path: Path, optionals: bool) -> None:
    """A right answer is only accepted after the call, also "no zones" (it was right by luck)."""
    scenario = (
        _make_scenario_with_optionals(tmp_path) if optionals else SCENARIOS_DIR / "sample_conflict"
    )
    crew = AirspaceConstraintsCrew(scenario).crew()
    for task, answer in zip(crew.tasks, _right_answers(scenario), strict=True):
        (tool,) = task.agent.tools
        ok, message = task.guardrail(SimpleNamespace(raw=answer))
        assert not ok
        assert tool.name in message

        tool.run()
        ok, _ = task.guardrail(SimpleNamespace(raw=answer))
        assert ok


def test_guardrails_reject_missing_scenario_dir() -> None:
    """Without scenario_dir, guardrails must fail instead of accepting invented outputs."""
    answer = WeatherHazardReview(zone_ids=["FAKE1"]).model_dump_json()
    for task in AirspaceConstraintsCrew().crew().tasks:
        ok, message = task.guardrail(SimpleNamespace(raw=answer))
        assert not ok
        assert "scenario_dir" in message


# ------------------------------------------------------------------------ merge & flow fallback


def test_merge_crew_outputs_keeps_tool_facts_and_applies_descriptions(tmp_path: Path) -> None:
    scenario = _make_scenario_with_optionals(tmp_path)
    review = WeatherHazardReview(
        zone_ids=["WX1"],
        descriptions={"WX1": "Severe convective storm cell southwest of A; avoid by 20 NM."},
        summary="Convective activity southwest of the airway.",
    )
    output = merge_crew_outputs(scenario, hazard_review=review)
    by_id = {z.zone_id: z for z in output.zones}
    assert set(by_id) == {"WX1", "R12", "APT-B"}
    assert (
        by_id["WX1"].description == "Severe convective storm cell southwest of A; avoid by 20 NM."
    )
    assert len(output.wind) == 20 * 2 * 3
    assert output.coverage_gaps == []


def test_merge_crew_outputs_rejects_duplicate_zone_ids(tmp_path: Path) -> None:
    scenario = _make_scenario_with_optionals(tmp_path)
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
        merge_crew_outputs(scenario)


@pytest.mark.usefixtures(
    "data_by_code",
    "surveillance_by_code",
    "tactical_by_code",
    "safety_by_code",
    "reporting_by_code",
)
def test_flow_falls_back_and_records_step_when_llm_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("ATC_USE_LLM", "true")
    monkeypatch.setattr(
        "atc_flow.main.run_airspace_constraints_crew",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("LLM server down")),
    )
    scenario = _make_scenario_with_optionals(tmp_path)
    output_dir = tmp_path / "output"

    flow = ATCFlow()
    with caplog.at_level("WARNING"):
        flow.kickoff(inputs={"scenario_dir": str(scenario), "output_dir": str(output_dir)})

    assert any(
        step.startswith("airspace_constraints: RuntimeError: LLM server down")
        for step in flow.state.fallback_steps
    )
    assert any("Crew failed, code decides instead" in rec.message for rec in caplog.records)
    constraints = read_output(output_dir / AIRSPACE_CONSTRAINTS_FILE, AirspaceConstraintsOutput)
    assert {z.zone_id for z in constraints.zones} == {"WX1", "R12", "APT-B"}
    report_text = (output_dir / "report.md").read_text(encoding="utf-8")
    assert "airspace_constraints: RuntimeError: LLM server down" in report_text


def test_flow_deterministic_fallback_reads_optional_inputs_without_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ATC_USE_LLM", "false")
    scenario = _make_scenario_with_optionals(tmp_path)
    output_dir = tmp_path / "output"

    ATCFlow().kickoff(inputs={"scenario_dir": str(scenario), "output_dir": str(output_dir)})

    constraints = read_output(output_dir / AIRSPACE_CONSTRAINTS_FILE, AirspaceConstraintsOutput)
    assert {z.zone_id for z in constraints.zones} == {"WX1", "R12", "APT-B"}
    assert len(constraints.wind) == 20 * 2 * 3
    assert constraints.coverage_gaps == []


# ------------------------------------------------------------------------ live LLM test


@pytest.mark.llm
def test_airspace_constraints_crew_live_on_two_scenarios(tmp_path: Path) -> None:
    """Run AirspaceConstraintsCrew end-to-end with the configured LLM on two scenarios."""
    # Scenario 1: course scenario with no optional files -> empty 01b.
    out_empty = tmp_path / "out_empty"
    scenario_1 = SCENARIOS_DIR / "sample_conflict"
    write_output(out_empty / DATA_MANAGEMENT_FILE, prepare_scenario(scenario_1))

    res_1 = run_airspace_constraints_crew(scenario_1, out_empty)
    on_disk_1 = read_output(out_empty / AIRSPACE_CONSTRAINTS_FILE, AirspaceConstraintsOutput)
    assert on_disk_1 == res_1
    assert res_1.wind == []
    assert res_1.zones == []
    assert res_1.coverage_gaps == []

    # Scenario 2: scenario with weather, restricted zone and airport constraint.
    out_full = tmp_path / "out_full"
    scenario_2 = _make_scenario_with_optionals(tmp_path)
    write_output(out_full / DATA_MANAGEMENT_FILE, prepare_scenario(scenario_2))

    res_2 = run_airspace_constraints_crew(scenario_2, out_full)
    on_disk_2 = read_output(out_full / AIRSPACE_CONSTRAINTS_FILE, AirspaceConstraintsOutput)
    assert on_disk_2 == res_2
    assert {z.zone_id for z in res_2.zones} == {"WX1", "R12", "APT-B"}
    assert len(res_2.wind) == 20 * 2 * 3
    assert res_2.coverage_gaps == []

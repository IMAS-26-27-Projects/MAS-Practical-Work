"""Schemas and loaders for the three optional scenario inputs and hazard thresholds (issue #33).

Optional files inside a scenario directory:

- ``weather.json``: :class:`WeatherSnapshot` (downloaded once via ``scripts/fetch_weather.py``).
- ``restricted_zones.json``: ``list[RestrictedZoneInput]``.
- ``airport_constraints.json``: ``list[AirportConstraintInput]``.

Missing optional files never raise: ``load_restricted_zones`` and ``load_airport_constraints``
return an empty list, and ``load_weather_snapshot`` returns ``None``, so the course scenarios
continue working unchanged.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from atc_flow.models import CircleArea, LatLon, PolygonArea, Severity, TimeWindow

WEATHER_FILE = "weather.json"
RESTRICTED_ZONES_FILE = "restricted_zones.json"
AIRPORT_CONSTRAINTS_FILE = "airport_constraints.json"

DEFAULT_THRESHOLDS_PATH = Path(__file__).resolve().parents[3] / "config" / "hazard_thresholds.yaml"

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


RestrictedZoneType = Literal["restricted", "military", "danger"]
RestrictedZoneGeometry = Annotated[CircleArea | PolygonArea, Field(discriminator="kind")]

AirportConstraintType = Literal["closure", "ground_stop", "reduced_capacity", "works", "incident"]
AffectedMovements = Literal["departures", "arrivals", "both"]


# --------------------------------------------------------------------------- weather.json


class PressureLevelSample(BaseModel):
    """Meteorological values at one pressure level for a grid point and hour."""

    pressure_hpa: int = Field(gt=0, description="Isobaric pressure level in hPa")
    wind_speed_kt: float | None = Field(None, ge=0, description="Wind speed in knots")
    wind_direction_deg: float | None = Field(
        None, ge=0, le=360, description="Direction wind blows FROM, degrees true"
    )
    geopotential_height_m: float | None = Field(
        None, description="Geopotential height of the pressure level in metres"
    )
    temperature_c: float | None = Field(
        None, description="Air temperature at the pressure level in degrees Celsius"
    )

    @field_validator("wind_direction_deg")
    @classmethod
    def _normalise_direction(cls, value: float | None) -> float | None:
        if value is not None and value == 360.0:
            return 0.0
        return value


class WeatherHourlySample(BaseModel):
    """Hourly weather sample at one grid point."""

    time_utc: datetime = Field(description="UTC timestamp of the hourly sample")
    time_s: float = Field(ge=0, description="Offset in seconds from scenario_start_utc")
    cape_j_kg: float | None = Field(
        None, ge=0, description="Convective Available Potential Energy (J/kg)"
    )
    freezing_level_m: float | None = Field(
        None, description="Freezing level height in metres above sea level"
    )
    levels: list[PressureLevelSample] = Field(
        default_factory=list, description="Samples per pressure level"
    )

    @field_validator("time_utc")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class WeatherGridPoint(BaseModel):
    """Hourly weather series at a single latitude/longitude grid point."""

    position: LatLon = Field(description="Grid point coordinates")
    hourly: list[WeatherHourlySample] = Field(
        min_length=1, description="Hourly weather samples, chronological"
    )


class WeatherSnapshot(BaseModel):
    """Content of ``weather.json``: static Open-Meteo snapshot for one scenario."""

    scenario_start_utc: datetime = Field(
        description="Real UTC date and time corresponding to t = 0 s of the scenario"
    )
    source: str = Field("open-meteo", description="Data provider identifier")
    margin_nm: float = Field(20.0, ge=0, description="Spatial margin around the airspace graph")
    pressure_levels_hpa: list[int] = Field(
        min_length=1, description="Pressure levels included in the snapshot (hPa)"
    )
    hours_s: list[float] = Field(
        min_length=1, description="Hourly time offsets covered (s from scenario_start_utc)"
    )
    grid_points: list[WeatherGridPoint] = Field(
        min_length=1, description="Weather grid covering the airspace plus margin"
    )

    @field_validator("scenario_start_utc")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


# --------------------------------------------------------------------------- restricted_zones.json


class RestrictedZoneInput(BaseModel):
    """One entry of ``restricted_zones.json``."""

    model_config = ConfigDict(extra="forbid")

    zone_id: str = Field(min_length=1, description="Unique identifier, e.g. R12, D05")
    type: RestrictedZoneType = Field(description="restricted, military or danger")
    geometry: RestrictedZoneGeometry = Field(description="Circle or polygon area")
    lower_fl: int = Field(ge=0, description="Lower flight level (hundreds of feet)")
    upper_fl: int = Field(ge=0, description="Upper flight level (hundreds of feet)")
    time_windows: list[TimeWindow] = Field(
        min_length=1, description="Active time windows (s from scenario start)"
    )
    severity: Severity = Field("high", description="low, medium, high or critical")
    description: str = Field("", description="Short human-readable description")

    @model_validator(mode="after")
    def _ordered_fl(self) -> RestrictedZoneInput:
        if self.upper_fl < self.lower_fl:
            raise ValueError("upper_fl must be greater than or equal to lower_fl")
        return self


# ------------------------------------------------------------------------ airport_constraints.json


class AirportConstraintInput(BaseModel):
    """One entry of ``airport_constraints.json``."""

    model_config = ConfigDict(extra="forbid")

    airport_node: str = Field(min_length=1, description="Airport waypoint id in airspace.graphml")
    type: AirportConstraintType = Field(
        description="closure, ground_stop, reduced_capacity, works or incident"
    )
    affected_movements: AffectedMovements = Field(description="departures, arrivals or both")
    time_windows: list[TimeWindow] = Field(
        min_length=1, description="Active time windows (s from scenario start)"
    )
    max_movements_per_hour: int | None = Field(
        None, ge=0, description="Required for, and only for, reduced_capacity"
    )
    zone_id: str | None = Field(
        None, description="Optional identifier; defaults to APT-<airport_node> if omitted"
    )
    severity: Severity = Field("high", description="low, medium, high or critical")
    description: str = Field("", description="Short human-readable description")

    @model_validator(mode="after")
    def _consistent_capacity(self) -> AirportConstraintInput:
        if (self.type == "reduced_capacity") != (self.max_movements_per_hour is not None):
            raise ValueError(
                "max_movements_per_hour is required for, and only for, reduced_capacity"
            )
        return self


# --------------------------------------------------------------------------- hazard_thresholds.yaml


class ConvectiveStormThresholds(BaseModel):
    """Thresholds defining a convective storm hazard zone."""

    cape_j_kg: float = Field(gt=0, description="Minimum CAPE (J/kg) for a convective storm")
    buffer_nm: float = Field(ge=0, description="Lateral avoidance buffer around storms (NM)")


class TurbulenceThresholds(BaseModel):
    """Thresholds defining a turbulence hazard zone."""

    wind_speed_kt: float = Field(gt=0, description="Minimum wind speed (kt) for turbulence")


class IcingThresholds(BaseModel):
    """Temperature band defining an icing hazard zone."""

    min_temp_c: float = Field(description="Lower temperature bound for icing (degrees C)")
    max_temp_c: float = Field(description="Upper temperature bound for icing (degrees C)")

    @model_validator(mode="after")
    def _ordered_temps(self) -> IcingThresholds:
        if self.max_temp_c < self.min_temp_c:
            raise ValueError("max_temp_c must be greater than or equal to min_temp_c")
        return self


class HazardThresholds(BaseModel):
    """Validated content of ``config/hazard_thresholds.yaml``."""

    convective_storm: ConvectiveStormThresholds
    turbulence: TurbulenceThresholds
    icing: IcingThresholds


# --------------------------------------------------------------------------- bundle + loaders


class ScenarioOptionalInputs(BaseModel):
    """All three optional inputs loaded from a scenario folder."""

    weather: WeatherSnapshot | None = None
    restricted_zones: list[RestrictedZoneInput] = Field(default_factory=list)
    airport_constraints: list[AirportConstraintInput] = Field(default_factory=list)


def load_weather_snapshot(scenario_dir: str | Path) -> WeatherSnapshot | None:
    """Load ``weather.json`` from ``scenario_dir``; return ``None`` if absent."""
    path = Path(scenario_dir) / WEATHER_FILE
    if not path.exists():
        return None
    return WeatherSnapshot.model_validate_json(path.read_text(encoding="utf-8"))


def load_restricted_zones(scenario_dir: str | Path) -> list[RestrictedZoneInput]:
    """Load ``restricted_zones.json`` from ``scenario_dir``; return ``[]`` if absent."""
    path = Path(scenario_dir) / RESTRICTED_ZONES_FILE
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path} must contain a JSON list of restricted zones")
    zones = [RestrictedZoneInput.model_validate(item) for item in raw]
    ids = [zone.zone_id for zone in zones]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path} has repeated zone_id values: {ids}")
    return zones


def load_airport_constraints(scenario_dir: str | Path) -> list[AirportConstraintInput]:
    """Load ``airport_constraints.json`` from ``scenario_dir``; return ``[]`` if absent."""
    path = Path(scenario_dir) / AIRPORT_CONSTRAINTS_FILE
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path} must contain a JSON list of airport constraints")
    constraints = [AirportConstraintInput.model_validate(item) for item in raw]
    ids = [c.zone_id or f"APT-{c.airport_node}" for c in constraints]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path} has repeated zone ids, set zone_id: {ids}")
    return constraints


def load_optional_inputs(scenario_dir: str | Path) -> ScenarioOptionalInputs:
    """Load all three optional files from ``scenario_dir``."""
    return ScenarioOptionalInputs(
        weather=load_weather_snapshot(scenario_dir),
        restricted_zones=load_restricted_zones(scenario_dir),
        airport_constraints=load_airport_constraints(scenario_dir),
    )


def load_hazard_thresholds(path: str | Path = DEFAULT_THRESHOLDS_PATH) -> HazardThresholds:
    """Load and validate ``config/hazard_thresholds.yaml``."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return HazardThresholds.model_validate(raw)

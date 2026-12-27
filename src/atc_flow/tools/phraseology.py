"""Standard radio instructions for the approved manoeuvres (deterministic, no LLM
decision-making here).

The Radio Communications Officer (Reporting) turns each approved manoeuvre into a radio
instruction. Non-standard phraseology often contributes to incidents (SKYbrary, "Standard
Phraseology"; ICAO Doc 9432), so the instructions are fixed templates and never free text:

1. **Template**: chosen by code from the manoeuvre (:func:`instruction_for`), so it always
   matches what the manoeuvre does. ``level_change`` gives climb or descend (compared with the
   cruise level of ``01``), ``speed_change`` increase or reduce speed (compared with the speed of
   ``01``), ``delay_or_hold`` hold at a waypoint or expect a departure delay (``hold_node`` set
   or not), ``reroute`` proceed direct (the old route with one stretch cut out) or reroute via
   the new route.
2. **Reason**: chosen by the agent from :data:`REASONS` (traffic, weather, restricted area,
   airport).
3. **Values**: copied from the approved manoeuvre in ``04`` (never written by an LLM).

An unknown template or reason, a missing or extra parameter, or a value that cannot be said on
the radio raises :class:`PhraseologyError`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from atc_flow.models import (
    DATA_MANAGEMENT_FILE,
    SAFETY_VALIDATION_FILE,
    DataManagementOutput,
    Manoeuvre,
    SafetyValidationOutput,
    read_output,
)
from atc_flow.tools.conflict_detection import FlightPlan

Template = Literal[
    "climb",
    "descend",
    "increase_speed",
    "reduce_speed",
    "hold",
    "departure_delay",
    "proceed_direct",
    "reroute",
]
Reason = Literal["traffic", "weather", "restricted_area", "airport"]

# Template -> (text, parameters). The aircraft id and the reason are added to every template.
TEMPLATES: dict[str, tuple[str, tuple[str, ...]]] = {
    "climb": ("climb to flight level {flight_level}", ("flight_level",)),
    "descend": ("descend to flight level {flight_level}", ("flight_level",)),
    "increase_speed": ("increase speed to {speed_kt} knots", ("speed_kt",)),
    "reduce_speed": ("reduce speed to {speed_kt} knots", ("speed_kt",)),
    "hold": ("hold at {waypoint}, expect further clearance in {minutes}", ("waypoint", "minutes")),
    "departure_delay": ("expect departure delay {minutes}", ("minutes",)),
    "proceed_direct": ("proceed direct {waypoint}", ("waypoint",)),
    "reroute": ("reroute via {route}", ("route",)),
}

# Reason -> words said after "due".
REASONS: dict[str, str] = {
    "traffic": "traffic",
    "weather": "weather",
    "restricted_area": "restricted area",
    "airport": "airport restrictions",
}

MAX_FLIGHT_LEVEL = 999


class PhraseologyError(ValueError):
    """The instruction cannot be built from a fixed template."""


# --------------------------------------------------------------------------- values


def _positive_int(name: str, value: object) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not float(value).is_integer()
    ):
        raise PhraseologyError(f"{name} must be a whole number, got {value!r}")
    if value <= 0:
        raise PhraseologyError(f"{name} must be positive, got {value!r}")
    return int(value)


def _identifier(name: str, value: object) -> str:
    if not isinstance(value, str) or not value or any(c.isspace() for c in value):
        raise PhraseologyError(f"{name} must be a non-empty id without spaces, got {value!r}")
    return value


def _spoken(name: str, value: object) -> str:
    """The text of one parameter, or :class:`PhraseologyError` if it cannot be said."""
    if name == "flight_level":
        level = _positive_int(name, value)
        if level > MAX_FLIGHT_LEVEL:
            raise PhraseologyError(f"flight level {level} is above {MAX_FLIGHT_LEVEL}")
        return f"{level:03d}"
    if name == "speed_kt":
        return str(_positive_int(name, value))
    if name == "minutes":
        minutes = _positive_int(name, value)
        return f"{minutes} minute" if minutes == 1 else f"{minutes} minutes"
    if name == "waypoint":
        return _identifier(name, value)
    if name == "route":
        if not isinstance(value, list | tuple) or len(value) < 2:
            raise PhraseologyError(f"route must list at least two waypoints, got {value!r}")
        return " ".join(_identifier("route waypoint", w) for w in value)
    raise PhraseologyError(f"unknown parameter {name!r}")  # pragma: no cover - TEMPLATES only


# --------------------------------------------------------------------------- templates


def radio_instruction(template: str, aircraft_id: str, reason: str, **params: object) -> str:
    """Fill one fixed template, e.g. ``AC2, climb to flight level 320, due traffic``.

    Raises :class:`PhraseologyError` for an unknown template or reason, a missing or extra
    parameter, or a value that cannot be said on the radio.
    """
    if template not in TEMPLATES:
        raise PhraseologyError(
            f"unknown template {template!r}; expected one of {', '.join(TEMPLATES)}"
        )
    if reason not in REASONS:
        raise PhraseologyError(f"unknown reason {reason!r}; expected one of {', '.join(REASONS)}")
    text, required = TEMPLATES[template]
    missing = [name for name in required if params.get(name) is None]
    if missing:
        raise PhraseologyError(f"{template} needs {', '.join(missing)}")
    extra = sorted(set(params) - set(required))
    if extra:
        raise PhraseologyError(f"{template} does not take {', '.join(extra)}")
    aircraft = _identifier("aircraft_id", aircraft_id)
    values = {name: _spoken(name, params[name]) for name in required}
    return f"{aircraft}, {text.format(**values)}, due {REASONS[reason]}"


def _direct_to(old_route: list[str], new_route: list[str]) -> str | None:
    """The waypoint flown direct to if ``new_route`` is ``old_route`` with one stretch of
    waypoints cut out (same start and end); otherwise None."""
    if len(new_route) >= len(old_route):
        return None
    for i, (old, new) in enumerate(zip(old_route, new_route, strict=False)):
        if old != new:
            skipped = len(old_route) - len(new_route)
            return new if i > 0 and old_route[i + skipped :] == new_route[i:] else None
    return None  # new_route is a prefix of old_route: the destination changed


def instruction_for(
    manoeuvre: Manoeuvre, original_plan: FlightPlan, current_speed_kt: float, reason: str
) -> str:
    """The radio instruction of one manoeuvre; code picks the template from what it changes.

    ``original_plan`` and ``current_speed_kt`` come from ``01``. A manoeuvre that changes
    nothing has no instruction and raises :class:`PhraseologyError`.
    """
    if original_plan.aircraft_id != manoeuvre.aircraft_id:
        raise PhraseologyError("the original flight plan belongs to another aircraft")
    aircraft = manoeuvre.aircraft_id
    if manoeuvre.type == "level_change":
        new_ft = manoeuvre.new_cruise_altitude_ft
        if new_ft % 100:
            raise PhraseologyError(f"{new_ft:g} ft is not a whole flight level")
        if new_ft == original_plan.cruise_altitude_ft:
            raise PhraseologyError(f"{aircraft} is already at {new_ft:g} ft")
        template = "climb" if new_ft > original_plan.cruise_altitude_ft else "descend"
        return radio_instruction(template, aircraft, reason, flight_level=new_ft / 100)
    if manoeuvre.type == "speed_change":
        new_kt = manoeuvre.new_speed_kt
        if new_kt == current_speed_kt:
            raise PhraseologyError(f"{aircraft} is already at {new_kt:g} knots")
        template = "increase_speed" if new_kt > current_speed_kt else "reduce_speed"
        return radio_instruction(template, aircraft, reason, speed_kt=new_kt)
    if manoeuvre.type == "delay_or_hold":
        minutes = manoeuvre.delay_s // 60
        if manoeuvre.hold_node is None:
            return radio_instruction("departure_delay", aircraft, reason, minutes=minutes)
        return radio_instruction(
            "hold", aircraft, reason, waypoint=manoeuvre.hold_node, minutes=minutes
        )
    new_route = manoeuvre.new_route
    if new_route == original_plan.route:
        raise PhraseologyError(f"the new route of {aircraft} is its current route")
    direct = _direct_to(original_plan.route, new_route)
    if direct is not None:
        return radio_instruction("proceed_direct", aircraft, reason, waypoint=direct)
    return radio_instruction("reroute", aircraft, reason, route=new_route)


# --------------------------------------------------------------------------- CrewAI tool


class PhraseologyInput(BaseModel):
    output_dir: str = Field(..., description="Folder with the intermediate files (01 and 04)")
    conflict_id: str = Field(
        ..., description="Id of the conflict whose approved manoeuvre is turned into a message"
    )
    reason: Reason = Field(
        ...,
        description="Why the manoeuvre is given: traffic (another aircraft), weather, "
        "restricted_area or airport",
    )


class PhraseologyTool(BaseTool):
    name: str = "radio_phraseology"
    description: str = (
        "Writes the standard radio instruction of one approved manoeuvre of "
        "04_safety_validation.json, e.g. 'AC2, climb to flight level 320, due traffic'. Give "
        "the conflict id and the reason (traffic, weather, restricted_area, airport); the "
        "template and the values come from the manoeuvre. Returns the instruction, or an error "
        "if it cannot be built from a standard template."
    )
    args_schema: type[BaseModel] = PhraseologyInput

    def _run(self, output_dir: str, conflict_id: str, reason: str) -> str:
        folder = Path(output_dir)
        validation = read_output(folder / SAFETY_VALIDATION_FILE, SafetyValidationOutput)
        decision = next((d for d in validation.decisions if d.conflict_id == conflict_id), None)
        if decision is None:
            raise PhraseologyError(f"{conflict_id!r} is not in {SAFETY_VALIDATION_FILE}")
        if decision.decision != "approved":
            raise PhraseologyError(
                f"the manoeuvre of {conflict_id!r} was rejected; it has no radio instruction"
            )
        data = read_output(folder / DATA_MANAGEMENT_FILE, DataManagementOutput)
        aircraft = decision.manoeuvre.aircraft_id
        plan = next((p for p in data.flight_plans if p.aircraft_id == aircraft), None)
        speed = next((a.speed_kt for a in data.aircraft if a.id == aircraft), None)
        if plan is None or speed is None:
            raise PhraseologyError(
                f"{aircraft} has no flight plan or speed in {DATA_MANAGEMENT_FILE}"
            )
        return instruction_for(decision.manoeuvre, plan, speed, reason)

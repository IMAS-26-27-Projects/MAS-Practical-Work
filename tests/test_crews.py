"""The six crew skeletons import and build without calling an LLM (issue #13)."""

import re
from pathlib import Path

import pytest
import yaml
from crewai import Process

from atc_flow.crews.airspace_constraints_crew import AirspaceConstraintsCrew
from atc_flow.crews.data_management_crew import DataManagementCrew
from atc_flow.crews.reporting_crew import ReportingCrew
from atc_flow.crews.safety_validation_crew import SafetyValidationCrew
from atc_flow.crews.surveillance_crew import SurveillanceCrew
from atc_flow.crews.tactical_resolution_crew import TacticalResolutionCrew
from atc_flow.models import (
    ConflictClassifications,
    ManoeuvreChoices,
    OptionsBrief,
    SupervisorReviews,
)

CREWS_DIR = Path(__file__).resolve().parents[1] / "src" / "atc_flow" / "crews"

# Inputs that the flow passes to the crew kickoffs.
CREW_INPUTS = {"scenario_dir", "output_dir"}

# crew class, folder, agent roles (Task 1 report, Table "Agents..."), number of tasks
CREWS = [
    (
        DataManagementCrew,
        "data_management_crew",
        {"Flight Data Assistant", "Trajectory Planner", "Flight Priority Officer"},
        4,  # the last one is always skipped: it only waits for the two parallel tasks
    ),
    (
        AirspaceConstraintsCrew,
        "airspace_constraints_crew",
        {"Weather Data Collector", "Weather Hazard Analyst", "Airspace Manager"},
        3,
    ),
    (SurveillanceCrew, "surveillance_crew", {"Radar Controller", "Conflict Analyst"}, 2),
    (
        TacticalResolutionCrew,
        "tactical_resolution_crew",
        {"Resolution Options Analyst", "Executive Controller"},
        2,
    ),
    (
        SafetyValidationCrew,
        "safety_validation_crew",
        {"Verification Officer", "ATC Supervisor"},
        2,
    ),
    (
        ReportingCrew,
        "reporting_crew",
        {"ATC Report Officer", "Radio Communications Officer"},
        2,
    ),
]


@pytest.mark.parametrize(("crew_cls", "folder", "roles", "n_tasks"), CREWS)
def test_crew_builds(crew_cls, folder, roles, n_tasks):
    crew = crew_cls().crew()
    assert crew.process == Process.sequential
    assert {a.role.strip() for a in crew.agents} == roles
    assert len(crew.tasks) == n_tasks
    assert all(t.agent is not None for t in crew.tasks)


@pytest.mark.parametrize(("crew_cls", "folder", "roles", "n_tasks"), CREWS)
def test_yaml_only_uses_flow_inputs(crew_cls, folder, roles, n_tasks):
    """Every {placeholder} in the YAML must be an input that the flow provides."""
    for name in ("agents.yaml", "tasks.yaml"):
        text = (CREWS_DIR / folder / "config" / name).read_text()
        yaml.safe_load(text)
        assert set(re.findall(r"\{(\w+)\}", text)) <= CREW_INPUTS, f"{folder}/{name}"


@pytest.mark.parametrize("crew_cls", [SurveillanceCrew, SafetyValidationCrew])
def test_detection_agents_use_the_detector(crew_cls):
    """Rule 2 of the design: separations always come from ConflictDetectionTool."""
    tools = {t.name for a in crew_cls().crew().agents for t in a.tools}
    assert "conflict_detection" in tools


def test_tactical_resolution_passes_the_brief_to_the_controller():
    """Issue #32: ROA builds the options brief, EC chooses an option by id."""
    brief, choose = TacticalResolutionCrew().crew().tasks
    assert brief.output_pydantic is OptionsBrief
    assert choose.context == [brief]
    assert choose.output_pydantic is ManoeuvreChoices


def test_supervisor_outputs_only_its_reviews():
    """Issue #32: code, not the LLM, merges the reviews with the facts into 04."""
    review = SafetyValidationCrew().crew().tasks[-1]
    assert review.output_pydantic is SupervisorReviews


def test_conflict_analyst_outputs_only_its_classification():
    """Code applies the type, severity and order to 02; the analyst copies no numbers."""
    prioritise = SurveillanceCrew().crew().tasks[-1]
    assert prioritise.output_pydantic is ConflictClassifications

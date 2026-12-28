#!/usr/bin/env python
"""ATC flow: the six crews, the two routers and the bounded retry loop (Task 1 report, 3.4).

    data_management -> airspace_constraints -> surveillance -> Router 1
      Router 1: conflicts    -> tactical_resolution -> safety_validation -> Router 2
                no conflicts -> reporting
      Router 2: all approved                -> reporting
                rejected and iteration < 2  -> tactical_resolution (rejected conflicts only)
                rejected and iteration == 2 -> reporting, flagged "requires human controller"
                no allowed manoeuvre        -> reporting, flagged as well

Each step is a deterministic placeholder (marked ``TODO(crew)``) until its crew issue
(#43-#48) replaces it with the crew kickoff. A step whose crew is ready runs the crew only when
``ATC_USE_LLM=true``; otherwise it keeps the deterministic code, so the flow runs end to end
without an LLM (CI), the routers decide on real data and ``crewai flow plot`` draws the whole
design. Ready: Data Management (#43), Surveillance & Conflict (#45) and Tactical Resolution (#46).
If the LLM fails, the step uses the deterministic code and says so in the report: Surveillance
records it in ``02``, the others in ``state.fallback_steps``. Every step reads and writes its
intermediate file in ``output/`` with the models of ``models.py``.

Tactical Resolution reads only ``02`` on the first attempt and only ``04`` on a retry; both
files are self-contained (#32). The iteration counter lives in the flow state, so no agent can
skip the retry limit.

Run:
    crewai run                                  # default scenario
    ATC_SCENARIO=data/scenarios/sample_no_conflict crewai run
    ATC_USE_LLM=true crewai run                 # run the crews that are ready (needs an LLM)
    crewai flow plot                            # opens the diagram, copied to docs/task2/
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

from crewai.flow import Flow, listen, or_, router, start
from pydantic import BaseModel, Field

from atc_flow.crews.data_management_crew import run_data_management_crew
from atc_flow.crews.surveillance_crew.surveillance_crew import run_surveillance
from atc_flow.crews.tactical_resolution_crew import run_tactical_crew
from atc_flow.llm import llm_enabled
from atc_flow.models import (
    AIRSPACE_CONSTRAINTS_FILE,
    DATA_MANAGEMENT_FILE,
    REPORT_FILE,
    SAFETY_VALIDATION_FILE,
    SURVEILLANCE_FILE,
    TACTICAL_RESOLUTION_FILE,
    AirspaceConstraintsOutput,
    ClassifiedConflict,
    DataManagementOutput,
    SafetyValidationOutput,
    SupervisorReview,
    SupervisorReviews,
    SurveillanceOutput,
    TacticalOutput,
    UnsolvedConflict,
    ValidationDecision,
    write_output,
)
from atc_flow.tools.conflict_detection import (
    load_airspace_graph,
)
from atc_flow.tools.data_management import prepare_scenario
from atc_flow.tools.manoeuvres import best_manoeuvres, load_situation, tactical_output
from atc_flow.tools.severity import classify_conflicts, detect_with_context

DEFAULT_SCENARIO = "data/scenarios/sample_conflict"

# Copy of the `crewai flow plot` diagram kept in the repository (Task 2 delivery, #15).
PLOT_DIR = Path(__file__).resolve().parents[2] / "docs" / "task2" / "flow_plot"

# Router labels. They must differ from the names of the methods that listen to them.
CONFLICTS = "conflicts_detected"
NO_CONFLICTS = "no_conflicts"
ALL_APPROVED = "all_approved"
RETRY = "retry_rejected"
FLAGGED = "requires_human_controller"

MAX_RETRIES = 2
"""Times the flow may go back to Tactical Resolution; at most MAX_RETRIES + 1 attempts."""

logger = logging.getLogger(__name__)


class ATCState(BaseModel):
    scenario_dir: str = Field(default_factory=lambda: os.getenv("ATC_SCENARIO", DEFAULT_SCENARIO))
    output_dir: str = Field(default_factory=lambda: os.getenv("ATC_OUTPUT", "output"))
    data: DataManagementOutput | None = None
    constraints: AirspaceConstraintsOutput | None = None
    surveillance: SurveillanceOutput | None = None
    tactical: TacticalOutput | None = None
    validation: SafetyValidationOutput | None = None
    iteration: int = 0
    tactical_inputs: list[str] = Field(
        default_factory=list, description="File read by Tactical Resolution on each attempt"
    )
    routes: list[str] = Field(default_factory=list, description="Labels returned by the routers")
    flagged_conflicts: list[str] = Field(
        default_factory=list, description="Conflicts that require a human controller"
    )
    fallback_steps: list[str] = Field(
        default_factory=list,
        description="Steps where the LLM failed and code decided instead, each with its error",
    )


def review_manoeuvres(
    tactical: TacticalOutput, remaining: dict[str, list[ClassifiedConflict]]
) -> SupervisorReviews:
    """TODO(crew): ATC Supervisor. Reject a manoeuvre if its aircraft is still in conflict.

    Module-level so that the tests can force rejections.
    """
    reviews = []
    for manoeuvre in tactical.manoeuvres:
        left = remaining[manoeuvre.conflict_id]
        if left:
            reviews.append(
                SupervisorReview(
                    conflict_id=manoeuvre.conflict_id,
                    decision="rejected",
                    reason=f"{manoeuvre.aircraft_id} still in conflict: "
                    + ", ".join(c.conflict_id for c in left),
                    suggestion="Try another level or a reroute",
                )
            )
        else:
            reviews.append(SupervisorReview(conflict_id=manoeuvre.conflict_id, decision="approved"))
    return SupervisorReviews(reviews=reviews)


class ATCFlow(Flow[ATCState]):
    def _path(self, name: str) -> Path:
        return Path(self.state.output_dir) / name

    def _graph(self):
        return load_airspace_graph(Path(self.state.data.scenario_dir) / "airspace.graphml")

    @start()
    def data_management(self):
        """Data Management Crew (#43), or the functions of its tools without an LLM.

        Both ways write the same 01: the guardrails only accept answers that match the tools.
        """
        # Before the crew: an error in the input files stops the flow and is not blamed on the LLM.
        by_code = prepare_scenario(self.state.scenario_dir)
        self.state.data = self._data_management_crew() if llm_enabled() else None
        if self.state.data is None:
            self.state.data = by_code
            write_output(self._path(DATA_MANAGEMENT_FILE), self.state.data)

    def _data_management_crew(self) -> DataManagementOutput | None:
        """The crew's 01, or None if the LLM failed."""
        try:
            return run_data_management_crew(self.state.scenario_dir, self.state.output_dir)
        except Exception as error:  # connection, timeout or guardrail retries used up
            self._record_fallback("data_management", error)
            return None

    def _record_fallback(self, step: str, error: Exception) -> None:
        """Log that code decides instead of the crew, and keep it for the report."""
        logger.warning("Crew failed, code decides instead. %s: %s", step, error)
        # Only the first line: some errors have many and would break the list of the report.
        summary = (str(error).strip().splitlines() or [""])[0]
        self.state.fallback_steps.append(f"{step}: {type(error).__name__}: {summary}")

    @listen(data_management)
    def airspace_constraints(self):
        """TODO(crew): Airspace Constraints Crew - wind and constraint zones.

        The optional inputs (weather, restricted zones, airport constraints) are not read yet,
        so the file has no wind and no zones, as for the course scenarios.
        """
        self.state.constraints = AirspaceConstraintsOutput()
        write_output(self._path(AIRSPACE_CONSTRAINTS_FILE), self.state.constraints)

    @listen(airspace_constraints)
    def surveillance(self):
        """Surveillance & Conflict Crew (#45).

        Code adds to each conflict the context of 01 and 01b, so 02 is self-contained. The
        Conflict Analyst only returns type, severity and order by conflict id; code applies them.
        Without ATC_USE_LLM (or with no conflicts) the code classification is used directly;
        if the crew fails it is the fallback, recorded in 02.
        """
        self.state.surveillance = run_surveillance(self.state.output_dir, use_crew=llm_enabled())

    # `emit` declares the possible outcomes so that `crewai flow plot` can draw every branch.
    @router(surveillance, emit=[CONFLICTS, NO_CONFLICTS])
    def route_on_conflicts(self) -> str:
        """Router 1 (mandatory): Tactical Resolution only when there are conflicts."""
        label = CONFLICTS if self.state.surveillance.has_conflicts else NO_CONFLICTS
        self.state.routes.append(label)
        return label

    @listen(or_(CONFLICTS, RETRY))
    def tactical_resolution(self):
        """Tactical Resolution Crew (#46), or the best option of the tool without an LLM.

        Reads only 02 on the first attempt and only 04 on a retry. On a retry only the rejected
        conflicts are solved again; the approved manoeuvres are kept.
        """
        first = self.state.iteration == 0
        source = self._path(SURVEILLANCE_FILE if first else SAFETY_VALIDATION_FILE)
        self.state.tactical_inputs.append(source.name)
        self.state.tactical = self._tactical_crew(source) if llm_enabled() else None
        if self.state.tactical is None:
            self.state.tactical = tactical_output(source, best_manoeuvres(load_situation(source)))
            write_output(self._path(TACTICAL_RESOLUTION_FILE), self.state.tactical)

    def _tactical_crew(self, source: Path) -> TacticalOutput | None:
        """The crew's 03, or None if the LLM failed: the flow then decides without it."""
        try:
            return run_tactical_crew(source)
        except Exception as error:  # connection, timeout or guardrail retries used up
            self._record_fallback(f"tactical_resolution, attempt {self.state.iteration + 1}", error)
            return None

    @listen(tactical_resolution)
    def safety_validation(self):
        """TODO(crew): Safety Validation Crew.

        VO: run the detector on the modified plans (already the real detector). SUP: review
        each manoeuvre (placeholder rule). Code merges the reviews with the detector result and
        the conflicts of 02, so 04 is self-contained for a retry (#32).
        """
        data, tactical = self.state.data, self.state.tactical
        plans = {p.aircraft_id: p for p in data.flight_plans}
        for manoeuvre in tactical.manoeuvres:
            # One plan per aircraft is guaranteed by TacticalOutput, so nothing is overwritten.
            plans[manoeuvre.aircraft_id] = manoeuvre.modified_flight_plan
        # Remaining conflicts with their context, also the new ones that are not in 02.
        constraints, graph = self.state.constraints, self._graph()
        after = detect_with_context(data, constraints, graph, list(plans.values()))
        after = after.with_classifications(classify_conflicts(after, graph, constraints.zones))
        remaining = {
            m.conflict_id: [c for c in after.conflicts if m.aircraft_id in c.aircraft]
            for m in tactical.manoeuvres
        }
        reviews = review_manoeuvres(tactical, remaining)
        manoeuvres = {m.conflict_id: m for m in tactical.manoeuvres}
        conflicts = {c.conflict_id: c for c in self.state.surveillance.conflicts}
        # History of rejected attempts, so a retry never proposes them again and the report can
        # explain a conflict that ran out of options.
        previous = self.state.validation
        earlier = {}
        if previous is not None:
            earlier = {
                d.conflict_id: d.attempts_so_far(previous.iteration) for d in previous.decisions
            } | {u.conflict_id: u.earlier_attempts for u in previous.unsolved}
        self.state.validation = SafetyValidationOutput(
            iteration=self.state.iteration,
            decisions=[
                ValidationDecision.from_review(
                    review,
                    manoeuvres[review.conflict_id],
                    remaining[review.conflict_id],
                    conflicts[review.conflict_id],
                    earlier.get(review.conflict_id, []),
                )
                for review in reviews.reviews
            ],
            unsolved=[
                UnsolvedConflict(conflict=conflict, earlier_attempts=earlier.get(conflict_id, []))
                for conflict_id, conflict in conflicts.items()
                if conflict_id not in manoeuvres
            ],
        )
        write_output(self._path(SAFETY_VALIDATION_FILE), self.state.validation)

    @router(safety_validation, emit=[ALL_APPROVED, RETRY, FLAGGED])
    def route_on_validation(self) -> str:
        """Router 2: report, retry the rejected conflicts, or flag them after the last retry.
        A conflict without any allowed manoeuvre is always flagged."""
        validation = self.state.validation
        unsolved = [u.conflict_id for u in validation.unsolved]
        if validation.all_approved and not unsolved:
            label = ALL_APPROVED
        elif not validation.all_approved and self.state.iteration < MAX_RETRIES:
            self.state.iteration += 1
            label = RETRY
        else:
            self.state.flagged_conflicts = validation.rejected_conflict_ids + unsolved
            label = FLAGGED
        self.state.routes.append(label)
        return label

    @listen(or_(NO_CONFLICTS, ALL_APPROVED, FLAGGED))
    def reporting(self):
        """TODO(crew): Reporting Crew - write the ATC report in Markdown."""
        data, surveillance = self.state.data, self.state.surveillance
        lines = [
            "# ATC Report (placeholder)",
            "",
            f"- Scenario: `{self.state.scenario_dir}`",
            f"- Routes taken: {' -> '.join(f'`{r}`' for r in self.state.routes)}",
            f"- Attempts of Tactical Resolution: {len(self.state.tactical_inputs)}",
            f"- Invalid flight plans: {len(data.rejected_plans)}",
        ]
        if not data.flight_plans:
            lines.append("- **No valid flight plan: there was nothing to check.**")
        else:
            lines.append(f"- Conflicts detected: {len(surveillance.conflicts)}")
            classified = surveillance.classified_by
            if surveillance.crew_error:
                classified += f" (crew failed: {surveillance.crew_error})"
            lines.append(f"- Conflicts classified by: {classified}")
        lines.append("")
        for conflict in surveillance.conflicts:
            c = conflict.aircraft_conflict
            if c is None:  # aircraft-zone conflicts arrive with #38
                continue
            lines.append(
                f"- `{conflict.conflict_id}`: {c.aircraft_1} vs {c.aircraft_2} at t={c.time_s} s, "
                f"{c.horizontal_distance_nm} NM / {c.vertical_distance_ft} ft "
                f"(segments {'-'.join(c.segment_1)} / {'-'.join(c.segment_2)}), "
                f"{conflict.conflict_type}, severity {conflict.severity}"
            )
        if self.state.validation is not None:
            lines.append("")
            for d in self.state.validation.decisions:
                m = d.manoeuvre
                if d.decision == "approved":
                    lines.append(
                        f"- Approved `{d.conflict_id}`: {m.aircraft_id} {m.type}, "
                        f"cruise {m.modified_flight_plan.cruise_altitude_ft:g} ft"
                    )
                else:
                    lines.append(
                        f"- **Requires human controller** `{d.conflict_id}`: last manoeuvre "
                        f"{m.aircraft_id} {m.type}, rejected because: {d.reason} "
                        f"({len(d.earlier_attempts) + 1} attempts)"
                    )
            for u in self.state.validation.unsolved:
                line = f"- **Requires human controller** `{u.conflict_id}`: no allowed manoeuvre"
                if u.earlier_attempts:
                    last = u.earlier_attempts[-1]
                    line += (
                        f" left, last manoeuvre {last.manoeuvre.aircraft_id} "
                        f"{last.manoeuvre.type}, rejected because: {last.reason} "
                        f"({len(u.earlier_attempts)} attempts)"
                    )
                lines.append(line)
        lines += [f"- LLM failed, decided by code: {step}" for step in self.state.fallback_steps]
        for rejected in data.rejected_plans:
            errors = "; ".join(rejected.errors)
            lines.append(f"- Rejected plan {rejected.aircraft_id} (not checked): {errors}")
        path = self._path(REPORT_FILE)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Report written to {path}")


def kickoff():
    ATCFlow().kickoff()


def plot(target_dir: Path = PLOT_DIR, show: bool = True) -> Path:
    """Entry point of `crewai flow plot`.

    CrewAI writes the diagram (HTML, CSS and JS) to a temporary folder, so a copy is kept in
    ``docs/task2/flow_plot/``. Returns the copied HTML file.
    """
    html = Path(ATCFlow().plot(show=show))
    target_dir.mkdir(parents=True, exist_ok=True)
    for file in html.parent.iterdir():
        shutil.copy2(file, target_dir / file.name)
    print(f"Flow plot copied to {target_dir}")
    return target_dir / html.name


if __name__ == "__main__":
    kickoff()

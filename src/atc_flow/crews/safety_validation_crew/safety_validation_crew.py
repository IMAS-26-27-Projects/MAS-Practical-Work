"""Safety Validation crew (issue #47).

Check every proposed manoeuvre again and approve or reject it with structured feedback. The
Verification Officer (VO) runs the detector on the modified flight plans and the ATC Supervisor
(SUP) decides from that evidence.

Input: ``01``, ``01b``, ``02`` and ``03``; on a retry also the ``04`` of the previous attempt, for
the history of rejected manoeuvres. The agents only write ids, decisions and short texts: code
merges them with the facts (``ValidationCase.output``) and :func:`run_safety_crew` writes
``04_safety_validation.json``.

The guardrails compare the answers with the detector, and each agent must have called its tool. VO
must report exactly the conflicts that remain. SUP cannot approve a manoeuvre that leaves a
conflict, must keep an approved manoeuvre that is still safe, must decide the same for the same
manoeuvre and must give a suggestion with a rejection. SUP may reject a safe manoeuvre if it gives
a reason.
"""

from __future__ import annotations

from pathlib import Path

from crewai import Agent, Crew, Process, Task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.project import CrewBase, agent, crew, task

from atc_flow.crews.guardrails import (
    GUARDRAIL_RETRIES,
    check_ids,
    make_guardrail,
    parse_answer,
    require_tool,
)
from atc_flow.llm import get_llm
from atc_flow.models import (
    SAFETY_VALIDATION_FILE,
    SafetyValidationOutput,
    SupervisorReview,
    SupervisorReviews,
    VerificationReport,
    write_output,
)
from atc_flow.tools.validation import (
    ManoeuvreCheckTool,
    ManoeuvreSeverityTool,
    ValidationCase,
    load_validation_case,
)

# --------------------------------------------------------------------------- checks


def check_report(report: VerificationReport, case: ValidationCase) -> list[str]:
    """What is wrong with the report of VO. Empty list = valid."""
    problems = check_ids([c.conflict_id for c in report.checks], case.remaining, case.remaining)
    for check in report.checks:
        if check.conflict_id not in case.remaining:  # already reported as unknown
            continue
        found = [c.conflict_id for c in case.remaining[check.conflict_id]]
        if set(check.remaining_conflicts) != set(found):
            problems.append(
                f"after the manoeuvre for {check.conflict_id} the tool finds "
                f"{', '.join(found) or 'no conflict'}, not "
                f"{', '.join(check.remaining_conflicts) or 'no conflict'}"
            )
    return problems


def check_reviews(reviews: SupervisorReviews, case: ValidationCase) -> list[str]:
    """What is wrong with the reviews of SUP. Empty list = valid."""
    problems = check_ids([r.conflict_id for r in reviews.reviews], case.remaining, case.remaining)
    if problems:
        return problems
    for review in reviews.reviews:
        left = ", ".join(c.conflict_id for c in case.remaining[review.conflict_id])
        if review.decision == "approved":
            if left:
                problems.append(
                    f"{review.conflict_id} cannot be approved: the detector still finds {left}"
                )
            continue
        if review.conflict_id in case.kept and not left:
            problems.append(
                f"{review.conflict_id} was approved in the previous attempt and is still safe: "
                "approve it"
            )
        if not (review.suggestion or "").strip():
            problems.append(f"{review.conflict_id} is rejected without a suggestion")
    return problems or _check_same_manoeuvre(reviews, case)


def _check_same_manoeuvre(reviews: SupervisorReviews, case: ValidationCase) -> list[str]:
    """One aircraft has one plan. If only one of its conflicts is approved, that plan is fixed and
    the other conflict may have no option left on the retry."""
    problems = []
    first: dict[str, SupervisorReview] = {}
    for review in reviews.reviews:
        aircraft_id = case.manoeuvres[review.conflict_id].aircraft_id
        other = first.setdefault(aircraft_id, review)
        if other.decision != review.decision:
            problems.append(
                f"{other.conflict_id} and {review.conflict_id} are solved with the same manoeuvre "
                f"of {aircraft_id}: approve both or reject both"
            )
    return problems


# --------------------------------------------------------------------------- crew


@CrewBase
class SafetyValidationCrew:
    """Check every proposed manoeuvre again and approve or reject it with structured feedback.

    ``case`` (the facts of this attempt) turns on the guardrails. ``output_dir`` is the folder
    that the tools read.
    """

    agents: list[BaseAgent]
    tasks: list[Task]

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    def __init__(self, case: ValidationCase | None = None, output_dir: str | Path = "") -> None:
        self.case = case
        self.output_dir = str(output_dir)

    def _guardrail(self, model, check, tool):
        return make_guardrail(model, require_tool(tool, check), self.case) if self.case else None

    @agent
    def verification_officer(self) -> Agent:
        return Agent(
            config=self.agents_config["verification_officer"],  # type: ignore[index]
            tools=[ManoeuvreCheckTool(folder=self.output_dir)],
            llm=get_llm(),
        )

    @agent
    def atc_supervisor(self) -> Agent:
        return Agent(
            config=self.agents_config["atc_supervisor"],  # type: ignore[index]
            tools=[ManoeuvreSeverityTool(folder=self.output_dir)],
            llm=get_llm(),
        )

    @task
    def verify_manoeuvres(self) -> Task:
        return Task(
            config=self.tasks_config["verify_manoeuvres"],  # type: ignore[index]
            output_pydantic=VerificationReport,
            guardrail=self._guardrail(
                VerificationReport, check_report, self.verification_officer().tools[0]
            ),
            guardrail_max_retries=GUARDRAIL_RETRIES,
        )

    @task
    def review_manoeuvres(self) -> Task:
        return Task(
            config=self.tasks_config["review_manoeuvres"],  # type: ignore[index]
            output_pydantic=SupervisorReviews,
            guardrail=self._guardrail(
                SupervisorReviews, check_reviews, self.atc_supervisor().tools[0]
            ),
            guardrail_max_retries=GUARDRAIL_RETRIES,
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )


def run_safety_crew(output_dir: str | Path) -> SafetyValidationOutput:
    """Run the crew on the files of ``output_dir`` and write ``04`` there.

    Raises if the LLM fails or an answer is still wrong after the guardrail retries; ``04`` is not
    changed then. The LLM is not called if there is no manoeuvre to judge.
    """
    folder = Path(output_dir)
    case = load_validation_case(folder)
    reviews = SupervisorReviews()
    if case.tactical.manoeuvres:
        result = SafetyValidationCrew(case, folder).crew().kickoff()
        reviews = parse_answer(result.raw, SupervisorReviews)
        if problems := check_reviews(reviews, case):
            raise ValueError("ATC Supervisor answer rejected: " + "; ".join(problems))
        order = list(case.remaining)
        reviews.reviews.sort(key=lambda r: order.index(r.conflict_id))
    output = case.output(reviews)
    write_output(folder / SAFETY_VALIDATION_FILE, output)
    return output

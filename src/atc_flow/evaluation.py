"""End-to-end evaluation of the flow on every scenario (issue #49).

Runs :class:`~atc_flow.main.ATCFlow` on each scenario ``N`` times and records, per run: the
route taken by the routers, conflicts, manoeuvres, approvals, retries, flagged conflicts,
runtime, LLM tokens, the crews that fell back to code and the error if the run failed. Each run
writes its intermediate files in its own folder, so a failed run can be inspected afterwards.

**Safety check** (:func:`residual_conflicts`): the deterministic detector is run again on the
flight plans of the scenario with the approved manoeuvres of ``04`` applied. A run fails the
check if any conflict is left that was not flagged for a human controller, whoever was moved.
The only exception is a conflict that appears because a rejected manoeuvre is not flown, if
``report.md`` gives it to the human controller.
Plans and zones come from the scenario files, not from the output of the crews.

The crews run only with ``ATC_USE_LLM=true`` (``--llm``); otherwise each step is the
deterministic code, so the evaluation also works in CI. Tokens are counted from CrewAI's
``LLMCallCompletedEvent`` and are 0 without an LLM. If a crew fails the flow decides by code and
goes on, so such a run can be ok without being a result of the LLM: see ``RunResult.llm_only``.

Run: ``uv run python scripts/evaluate.py --help``.
"""

from __future__ import annotations

import csv
import os
import re
import statistics
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from crewai.events import LLMCallCompletedEvent, crewai_event_bus

from atc_flow.llm import llm_enabled
from atc_flow.main import ATCFlow
from atc_flow.models import (
    AIRSPACE_CONSTRAINTS_FILE,
    DATA_MANAGEMENT_FILE,
    REPORT_FILE,
    SAFETY_VALIDATION_FILE,
    SURVEILLANCE_FILE,
    TACTICAL_RESOLUTION_FILE,
    SafetyValidationOutput,
    SurveillanceOutput,
    ValidationDecision,
    read_output,
)
from atc_flow.tools.airspace_constraints import build_airspace_constraints
from atc_flow.tools.conflict_detection import load_airspace_graph
from atc_flow.tools.data_management import prepare_scenario
from atc_flow.tools.severity import detect_with_context

SCENARIOS_DIR = Path(__file__).resolve().parents[2] / "data" / "scenarios"
RESULTS_CSV = "results.csv"
RESULTS_MD = "results.md"
USE_LLM_ENV = "ATC_USE_LLM"

RUN_FILES = (
    DATA_MANAGEMENT_FILE,
    AIRSPACE_CONSTRAINTS_FILE,
    SURVEILLANCE_FILE,
    TACTICAL_RESOLUTION_FILE,
    SAFETY_VALIDATION_FILE,
    REPORT_FILE,
)
"""Files the flow writes, deleted before each run so that an old one is never read."""


# --------------------------------------------------------------------------- errors

HIDDEN = "[hidden]"
_SECRET_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD)$", re.IGNORECASE)
_SECRET_TEXT = (
    re.compile(r"()\bsk-[\w.*\-]+"),
    re.compile(r"(\bbearer\s+)[^\s'\",}]+", re.IGNORECASE),
    re.compile(r"(\bapi[ _-]?key\b[^:=\n]{0,20}[:=]\s*['\"]?)[^\s'\",}]+", re.IGNORECASE),
    re.compile(r"(\bkey hash\b[^:=\n]{0,20}[:=]\s*['\"]?)[^\s'\",}]+", re.IGNORECASE),
)


def hide_secrets(text: str) -> str:
    """Hide API keys in an error message: the results are committed to a public repository.

    Hides the values of the environment variables that hold a secret and anything that looks
    like a key, also a shortened one. Read the errors anyway before committing them.
    """
    for name, value in os.environ.items():
        if _SECRET_NAME.search(name) and len(value) >= 8:
            text = text.replace(value, HIDDEN)
    for pattern in _SECRET_TEXT:
        text = pattern.sub(rf"\g<1>{HIDDEN}", text)
    return text


def _describe(error: Exception) -> str:
    return hide_secrets(f"{type(error).__name__}: {error}")


def _first_line(text: str) -> str:
    return (text.strip().splitlines() or [""])[0]


# --------------------------------------------------------------------------- results


@dataclass
class RunResult:
    """One run of the flow on one scenario: one row of ``results.csv``."""

    scenario: str
    run: int
    status: str = "ok"
    """ok, error (the flow raised) or residual_conflict (the safety check failed)."""
    route: str = ""
    conflicts: int = 0
    manoeuvres: int = 0
    approved: int = 0
    retries: int = 0
    flagged: int = 0
    residual_conflicts: str = ""
    """Ids of the conflicts left and not flagged, separated by spaces."""
    runtime_s: float = 0.0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm: bool = False
    """True if the crews were asked to use the LLM (``--llm``)."""
    fallbacks: str = ""
    """Steps where the crew failed and code decided, with the error, separated by `` | ``."""
    error: str = ""
    output_dir: str = ""

    @property
    def llm_only(self) -> bool:
        """Passed with the LLM and without any fallback: a success of the crews."""
        return self.status == "ok" and self.llm and self.llm_calls > 0 and not self.fallbacks


@dataclass
class TokenCounter:
    """Adds up the token usage of every LLM call while it is attached to the event bus."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    _handler: Callable[..., None] | None = field(default=None, repr=False)

    def add(self, usage: dict[str, Any] | None) -> None:
        """Count one LLM call; providers that report no usage count as a call with 0 tokens."""
        usage = usage or {}
        self.calls += 1
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += int(usage.get("total_tokens") or prompt + completion)

    def __enter__(self) -> TokenCounter:
        def on_llm_call(_source: Any, event: LLMCallCompletedEvent) -> None:
            self.add(event.usage)

        self._handler = on_llm_call
        crewai_event_bus.on(LLMCallCompletedEvent)(on_llm_call)
        return self

    def __exit__(self, *_exc: object) -> None:
        crewai_event_bus.flush()  # handlers may run on another thread
        if self._handler is not None:
            crewai_event_bus.off(LLMCallCompletedEvent, self._handler)
            self._handler = None


# --------------------------------------------------------------------------- safety check


def _pair_and_time(conflict_id: str) -> tuple[str, float]:
    """``AC1-AC2@112.5`` -> ``("AC1-AC2", 112.5)``; the pair can be an aircraft and a zone."""
    pair, _, time_s = conflict_id.rpartition("@")
    return pair, float(time_s)


def _not_flagged(remaining: Sequence[str], validation: SafetyValidationOutput) -> list[str]:
    """Ids of the ``remaining`` conflicts that ``04`` does not leave to a human controller.

    A manoeuvre can change the time of a conflict, and so its id. So each remaining conflict is
    matched, one to one, with the closest one in time that ``04`` has for the same pair. It is
    excused only if that one was flagged: a flagged conflict never hides another one of the same
    pair, nor one whose manoeuvre was approved.
    """
    flagged = {d.conflict_id: d.decision == "rejected" for d in validation.decisions}
    flagged |= {u.conflict_id: True for u in validation.unsolved}
    candidates = []
    for left in remaining:
        pair, time_s = _pair_and_time(left)
        for known in flagged:
            known_pair, known_time_s = _pair_and_time(known)
            if known_pair == pair:
                candidates.append((abs(time_s - known_time_s), left, known))
    match: dict[str, str] = {}
    for _, left, known in sorted(candidates):
        if left not in match and known not in match.values():
            match[left] = known
    return [left for left in remaining if left not in match or not flagged[match[left]]]


def residual_conflicts(scenario_dir: str | Path, output_dir: str | Path) -> list[str]:
    """Ids of the conflicts left with the approved manoeuvres of ``04`` that nobody reported.

    Every conflict counts, whoever was moved, except those flagged for a human controller
    (rejected at the last attempt, or without any allowed manoeuvre). Without a ``04`` the
    original flight plans are checked, so a missed conflict is found too. The plans and the zones
    are rebuilt from the scenario: ``01`` and ``01b`` are written by the crews under evaluation.

    An approved manoeuvre can be safe only together with a rejected one, which is not flown. The
    final check of Reporting finds the conflict that this leaves and ``report.md`` gives it to the
    human controller, so it does not count. A conflict that is left also with all the manoeuvres
    always counts: its manoeuvre should not have been approved.
    """
    data = prepare_scenario(scenario_dir)
    constraints = build_airspace_constraints(scenario_dir)
    graph = load_airspace_graph(Path(scenario_dir) / "airspace.graphml")
    path = Path(output_dir) / SAFETY_VALIDATION_FILE
    validation = (
        read_output(path, SafetyValidationOutput) if path.exists() else SafetyValidationOutput()
    )

    def conflicts_after(decisions: Iterable[ValidationDecision]) -> list[str]:
        plans = {p.aircraft_id: p for p in data.flight_plans}
        for d in decisions:
            plans[d.manoeuvre.aircraft_id] = d.manoeuvre.modified_flight_plan
        after = detect_with_context(data, constraints, graph, list(plans.values()))
        return [c.conflict_id for c in after.conflicts]

    approved = [d for d in validation.decisions if d.decision == "approved"]
    left = _not_flagged(conflicts_after(approved), validation)
    report = Path(output_dir) / REPORT_FILE
    if not left or len(approved) == len(validation.decisions) or not report.exists():
        return left
    with_all = {_pair_and_time(c)[0] for c in conflicts_after(validation.decisions)}
    text = report.read_text(encoding="utf-8")
    return [
        c
        for c in left
        if _pair_and_time(c)[0] in with_all or f"**Requires human controller** `{c}`" not in text
    ]


# --------------------------------------------------------------------------- runs


def find_scenarios(root: str | Path = SCENARIOS_DIR) -> list[Path]:
    """Every folder under ``root`` with an ``airspace.graphml``, sorted by name."""
    return sorted(p.parent for p in Path(root).glob("*/airspace.graphml"))


def _fallbacks(flow: ATCFlow) -> list[str]:
    """Steps decided by code because the crew failed. Surveillance records its own in ``02``."""
    steps = list(flow.state.fallback_steps)
    surveillance = flow.state.surveillance
    if (
        surveillance is not None
        and surveillance.classified_by == "fallback"
        and not any(step.startswith("surveillance") for step in steps)
    ):
        steps.append(f"surveillance: {surveillance.crew_error}")
    return [_first_line(hide_secrets(step)) for step in steps]


def _read_counts(result: RunResult, flow: ATCFlow, output_dir: Path) -> None:
    """Fill the counts from the flow state and, if the state is incomplete, from the files."""
    state = flow.state
    result.route = " -> ".join(state.routes)
    result.retries = state.iteration
    result.flagged = len(state.flagged_conflicts)
    result.fallbacks = " | ".join(_fallbacks(flow))
    surveillance = state.surveillance
    if surveillance is None and (output_dir / SURVEILLANCE_FILE).exists():
        surveillance = read_output(output_dir / SURVEILLANCE_FILE, SurveillanceOutput)
    result.conflicts = len(surveillance.conflicts) if surveillance is not None else 0
    if state.tactical is not None:
        result.manoeuvres = len(state.tactical.manoeuvres)
    if state.validation is not None:
        result.approved = sum(d.decision == "approved" for d in state.validation.decisions)


def run_once(
    scenario_dir: str | Path,
    output_dir: str | Path,
    run: int = 1,
    flow_factory: Callable[[], ATCFlow] = ATCFlow,
) -> RunResult:
    """Run the flow once on one scenario and check its result; never raises."""
    scenario_dir, output_dir = Path(scenario_dir), Path(output_dir)
    result = RunResult(
        scenario=scenario_dir.name, run=run, llm=llm_enabled(), output_dir=str(output_dir)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in RUN_FILES:
        (output_dir / name).unlink(missing_ok=True)
    flow = flow_factory()
    start = time.perf_counter()
    with TokenCounter() as tokens:
        try:
            flow.kickoff(inputs={"scenario_dir": str(scenario_dir), "output_dir": str(output_dir)})
        except Exception as exc:  # a failed run is a result of the evaluation
            result.status = "error"
            result.error = _describe(exc)
    result.runtime_s = round(time.perf_counter() - start, 2)
    result.llm_calls = tokens.calls
    result.prompt_tokens = tokens.prompt_tokens
    result.completion_tokens = tokens.completion_tokens
    result.total_tokens = tokens.total_tokens
    try:
        _read_counts(result, flow, output_dir)
        if result.status == "ok":
            residual = residual_conflicts(scenario_dir, output_dir)
            if residual:
                result.status = "residual_conflict"
                result.residual_conflicts = " ".join(residual)
    except Exception as exc:  # unreadable output files are a failure of the run too
        result.status = "error"
        result.error = result.error or _describe(exc)
    return result


def evaluate(
    scenarios: Iterable[str | Path],
    runs: int,
    runs_dir: str | Path,
    use_llm: bool = False,
    flow_factory: Callable[[], ATCFlow] = ATCFlow,
    progress: Callable[[RunResult], None] | None = None,
) -> list[RunResult]:
    """Run every scenario ``runs`` times; run ``k`` of scenario ``s`` writes to
    ``runs_dir/s/run_k``. ``use_llm`` sets ``ATC_USE_LLM`` for the duration of the call.
    ``progress`` is called after each run, e.g. to save the results so far."""
    if runs < 1:
        raise ValueError("runs must be at least 1")
    previous = os.environ.get(USE_LLM_ENV)
    os.environ[USE_LLM_ENV] = "true" if use_llm else "false"
    results = []
    try:
        for scenario in scenarios:
            scenario = Path(scenario)
            for run in range(1, runs + 1):
                output_dir = Path(runs_dir) / scenario.name / f"run_{run}"
                result = run_once(scenario, output_dir, run, flow_factory)
                results.append(result)
                if progress is not None:
                    progress(result)
    finally:
        if previous is None:
            os.environ.pop(USE_LLM_ENV, None)
        else:
            os.environ[USE_LLM_ENV] = previous
    return results


# --------------------------------------------------------------------------- reports


def write_csv(results: Sequence[RunResult], path: str | Path) -> Path:
    """One row per run, with the columns of :class:`RunResult`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[f.name for f in fields(RunResult)])
        writer.writeheader()
        writer.writerows(asdict(r) for r in results)
    return path


def _mean(values: Sequence[float]) -> str:
    return f"{statistics.fmean(values):.1f}" if values else "-"


def summary_markdown(results: Sequence[RunResult], title: str = "Evaluation results") -> str:
    """Summary table per scenario, then the failed runs and those not decided by the LLM only.

    Errors are cut to their first line; the CSV has the full text."""
    lines = [
        f"# {title}",
        "",
        "| Scenario | Runs | OK | OK, LLM only | Errors | Residual | Most common route | "
        "Conflicts | Approved | Retries | Flagged | Runtime (s) | Tokens |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    by_scenario: dict[str, list[RunResult]] = {}
    for r in results:
        by_scenario.setdefault(r.scenario, []).append(r)
    for scenario, rows in by_scenario.items():
        status = Counter(r.status for r in rows)
        routes = Counter(r.route for r in rows if r.route)
        route = routes.most_common(1)[0][0] if routes else "-"
        ok = [r for r in rows if r.status != "error"]
        llm_only = sum(r.llm_only for r in rows) if any(r.llm for r in rows) else "-"
        lines.append(
            f"| {scenario} | {len(rows)} | {status['ok']} | {llm_only} | {status['error']} | "
            f"{status['residual_conflict']} | `{route}` | "
            f"{_mean([r.conflicts for r in ok])} | {_mean([r.approved for r in ok])} | "
            f"{_mean([r.retries for r in ok])} | {_mean([r.flagged for r in ok])} | "
            f"{_mean([r.runtime_s for r in rows])} | {_mean([r.total_tokens for r in rows])} |"
        )
    lines += [
        "",
        "Conflicts, approved, retries and flagged are means over the runs that did not raise; "
        "runtime and tokens over all runs. *OK, LLM only* leaves out the runs without LLM calls "
        "and those where a crew failed and code decided.",
    ]
    failed = [r for r in results if r.status != "ok"]
    if failed:
        lines += ["", "## Failed runs", ""]
        for r in failed:
            detail = _first_line(r.error) or f"residual conflicts: {r.residual_conflicts}"
            lines.append(f"- {r.scenario} run {r.run} ({r.status}): {detail}")
    by_code = [r for r in results if r.llm and (r.fallbacks or not r.llm_calls)]
    if by_code:
        lines += ["", "## Runs not decided by the LLM only", ""]
        for r in by_code:
            calls = "" if r.llm_calls else "no LLM call completed; "
            lines.append(
                f"- {r.scenario} run {r.run}: {calls}{r.fallbacks or 'no fallback recorded'}"
            )
    return "\n".join(lines) + "\n"


def write_markdown(results: Sequence[RunResult], path: str | Path, title: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(summary_markdown(results, title), encoding="utf-8")
    return path

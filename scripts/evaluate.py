#!/usr/bin/env python
"""Evaluate the flow on every scenario N times and write the results tables (issue #49).

Run:
    uv run python scripts/evaluate.py                       # every scenario once, no LLM
    uv run python scripts/evaluate.py --runs 5 --llm        # crews with the LLM of .env
    uv run python scripts/evaluate.py --scenario data/scenarios/sample_conflict --runs 3
    uv run python scripts/evaluate.py --runs 5 --llm --out docs/final/results

Writes ``results.csv`` (one row per run) and ``results.md`` (summary per scenario) to
``--out``, and the intermediate files of each run to ``--runs-dir/<scenario>/run_<k>/``.
``results.csv`` is saved after each run, so an interrupted evaluation keeps the finished ones.
Exits with 1 if any run failed (error or residual conflict), 130 if interrupted.

Read the errors in both tables before committing them: API keys are hidden, but the repository
is public.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from atc_flow import llm as _llm  # noqa: F401  (loads .env, as every crew does)
from atc_flow.evaluation import (
    RESULTS_CSV,
    RESULTS_MD,
    SCENARIOS_DIR,
    RunResult,
    evaluate,
    find_scenarios,
    write_csv,
    write_markdown,
)


def _print_run(result: RunResult) -> None:
    print(
        f"{result.scenario} run {result.run}: {result.status}, route {result.route or '-'}, "
        f"{result.runtime_s} s, {result.total_tokens} tokens",
        flush=True,
    )
    if result.fallbacks:
        print(f"  WARNING: a crew failed and code decided: {result.fallbacks}", file=sys.stderr)
    if result.llm and not result.llm_calls:
        print("  WARNING: --llm, but no LLM call completed in this run", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the ATC flow on every scenario N times and write the results tables."
    )
    parser.add_argument(
        "--scenario",
        action="append",
        type=Path,
        help="Scenario folder; repeat to run several (default: every folder of data/scenarios)",
    )
    parser.add_argument("--runs", type=int, default=1, help="Runs per scenario (default: 1)")
    parser.add_argument(
        "--llm",
        action="store_true",
        help="Run the crews that are ready with the LLM of .env (sets ATC_USE_LLM=true)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("output/evaluation"),
        help="Folder for results.csv and results.md (default: output/evaluation)",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("output/evaluation/runs"),
        help="Folder for the intermediate files of each run (default: output/evaluation/runs)",
    )
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    scenarios = args.scenario or find_scenarios(SCENARIOS_DIR)
    if not scenarios:
        parser.error(f"no scenario found in {SCENARIOS_DIR}")
    missing = [s for s in scenarios if not (s / "airspace.graphml").exists()]
    if missing:
        parser.error(f"not a scenario folder (no airspace.graphml): {', '.join(map(str, missing))}")

    mode = f"LLM {os.getenv('MODEL', '<MODEL not set>')}" if args.llm else "no LLM"
    print(f"Evaluating {len(scenarios)} scenario(s) x {args.runs} run(s), {mode}", flush=True)
    results: list[RunResult] = []

    def save(result: RunResult) -> None:
        results.append(result)
        _print_run(result)
        try:
            write_csv(results, args.out / RESULTS_CSV)
        except OSError as error:  # e.g. open in Excel: keep running, it is written again later
            print(f"  WARNING: results not saved yet: {error}", file=sys.stderr)

    interrupted = False
    try:
        evaluate(scenarios, args.runs, args.runs_dir, args.llm, progress=save)
    except KeyboardInterrupt:
        interrupted = True
        print(f"Interrupted: keeping the {len(results)} finished run(s)", file=sys.stderr)

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    title = f"Evaluation results ({mode}, {args.runs} run(s) per scenario, {stamp})"
    if interrupted:
        title += ", interrupted"
    md_path = write_markdown(results, args.out / RESULTS_MD, title)
    csv_path = write_csv(results, args.out / RESULTS_CSV)
    print(f"Results written to {csv_path} and {md_path}")

    if interrupted:
        return 130
    failed = [r for r in results if r.status != "ok"]
    if failed:
        print(f"{len(failed)} of {len(results)} run(s) failed; see {md_path}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

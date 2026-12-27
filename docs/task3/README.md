# Final delivery - Report

**Deadline:** 10/01/2027 (Campus Virtual). The sources in `sections/` start as a copy of the
Task 1 report (`docs/task1/sections/`) and are updated as the implementation changes the
design. `docs/task1/` stays as it was delivered.

Build the PDF from `sections/` with any LaTeX distribution, for example:

```bash
cd docs/task3/sections && tectonic main.tex
```

## Changes since the Task 1 report

| Change | Sections | Issue |
|---|---|---|
| Resolution Options Analyst (ROA) added to Tactical Resolution (lecturer feedback, option 2) | 3.1 (proposals table, new paragraph), 3.2 (crews table, single decision maker), 3.3 (roles table, tools), 3.4 (figure, Router 2, worked example), 4 (properties, architecture, types, agentification), 5 | #32 |
| `02` and `04` are the only, self-contained inputs of Tactical Resolution; agents write only their decisions and code merges them with the facts | 3.1, 3.2, 3.3, 3.4 | #32 |
| Airspace Constraints crew implemented with `async_execution=True` on both Airspace Manager and Weather Data Collector (true `AM ‖ WDC → WHA` parallelism in CrewAI 1.15.22), `output_pydantic` guardrails checking tool outputs so no numbers are invented (comparing `coverage_gaps` count rather than exact wording), `WeatherHazardReview` merged on top of `build_airspace_constraints()` (enforcing unique `zone_id`s), and deterministic fallback for CI (`ATC_USE_LLM=false`) or runtime LLM/guardrail failures (logged and recorded in `state.fallback_steps`). Live testing also showed two CrewAI/model pitfalls fixed in code: guardrails must parse `result.raw` (since `result.pydantic` may not yet be populated) and agent-facing tool schemas should expose only `scenario_dir` so models do not invent custom margin/delay arguments on retries. | 3.2, 3.3 | #44 |

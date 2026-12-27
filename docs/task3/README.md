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
| Surveillance & Conflict crew implemented. The Radar Controller runs the detector on the validated plans of `01`, the Conflict Analyst returns only type, severity and order by conflict id, and code writes `02`. The guardrail rejects a missing, invented or repeated conflict, a changed type, a severity more than one level from the SeverityTool value and an order that does not follow severity. If the crew fails, the tool classification is kept and `02` says `classified_by: fallback`. Tested with the URV model (Qwen3.6-35B-A3B) on two scenarios: same result as the tool, about 10 s per scenario. Problems found: the detection tool first read the raw scenario files, so the two agents could see different traffic; and an LLM error stopped the whole flow. Both fixed in the review of #69. | 3.2, 3.3 | #45 |
| Tactical Resolution crew implemented. ROA shortlists option ids and EC chooses one per conflict; guardrails check that each id exists, that no conflict is missing, that no aircraft gets two flight plans, that EC chooses from the shortlist of ROA and that it takes a conflict-free option if the shortlists allow it. On a retry the options tool also returns the supervisor's feedback, because ROA has no tool to read `04`. If the LLM fails, code takes the best option of the tool and the report says so. A conflict without any allowed manoeuvre goes to a human controller; `04` keeps it in `unsolved` with its rejected attempts. Tested with the URV model (Qwen3.6-35B-A3B) on two scenarios and a retry: 3 passed in 49 s and no answer rejected by the guardrails. Problem found: the model makes tool calls that it does not need (it asked for the options twice, tried the simulator on a first attempt, and once opened `04` when there was no retry). The results did not change, but an old `04` could confuse it, so now code gives the tools the file to read | 3.2, 3.3, 3.4 | #46 |
| Data Management crew implemented. FDA lists the valid and the rejected plans, then TP lists the flights with a trajectory and FPO gives the priority of each aircraft, in parallel. The agents only write aircraft ids and priority labels; the guardrails compare them with the tools, so an ambulance cannot lose its protection and a rejected plan cannot come back. Code merges the results of the three tools, so `01` has the same values with and without the LLM. If the crew fails, code does the step and the report says so. CrewAI does not accept a crew that ends with two asynchronous tasks, so a last task that is always skipped (no LLM call) waits for TP and FPO. Tested with the URV model (Qwen3.6-35B-A3B) on two scenarios, one of them with an ambulance, an emergency, an unknown status and three rejected plans (4 s and 7 s), and in the full flow: every answer matched the tools. Problem found: the model sometimes skips its tool. TP copied the list of FDA, and FPO assumed that two flights were normal. Both answers were right by luck, so now the guardrails also require that the agent has called its tool. In the full flow TP skipped it again, the guardrail rejected the answer and the second one was correct | 3.2, 3.3 | #43 |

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
| Tactical Resolution crew implemented. ROA shortlists option ids and EC chooses one per conflict; guardrails check that each id exists, that no conflict is missing and that no aircraft gets two flight plans. On a retry the options tool also returns the supervisor's feedback, because ROA has no tool to read `04`. If the LLM fails, code takes the best option of the tool and the report says so. A conflict without any allowed manoeuvre goes to a human controller | 3.2, 3.3, 3.4 | #46 |

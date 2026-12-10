# Task 2 - Flow skeleton

**Deadline:** 16/12/2026 (Campus Virtual). **Weight:** 5%.
**Deliverable:** a ZIP with the CrewAI project skeleton: a folder per crew with its agents and
tasks (they do not need to be complete), `main.py` with the flow, and the plot of
`crewai flow plot`.

## What is delivered

- `src/atc_flow/main.py`: the complete flow of the design (Task 1 report, Section 3.4): six
  crews, Router 1 (conflicts or not), Router 2 (approved, retry, or flagged for a human
  controller) and the retry loop, bounded by `MAX_RETRIES = 2` in the flow state. Each step is
  a deterministic placeholder, so the flow runs end to end without an LLM.
- `src/atc_flow/crews/`: the six crews (`agents.yaml`, `tasks.yaml`, `@CrewBase` class).
- `src/atc_flow/models.py`: the Pydantic models of the intermediate files.
- `flow_plot/crewai_flow.html`: the plot (open it in a browser; it needs the `.css` and `.js`
  files next to it and an internet connection for the fonts and icons).

## Conditional routing and why

Both routers are plain Python methods of the flow (`route_on_conflicts` and
`route_on_validation` in `main.py`), not agents. Router 1 decides on the detector's output;
Router 2 on the supervisor's decisions in `04`. Counting the retries and enforcing the limit is
always code. Both declare their outcomes with `emit=[...]` so that the plot draws every branch.

| Router | After | Outcomes | Why it is needed |
|---|---|---|---|
| **Router 1** (mandatory) | Surveillance & Conflict | `conflicts_detected` → Tactical Resolution; `no_conflicts` → Reporting | With no conflict there is nothing to solve or validate: skipping two crews (four agents) saves their LLM calls and time, and the report is the same. The decision comes from the detector's output in `02`, never from an LLM. |
| **Router 2** | Safety Validation | `all_approved` → Reporting; `retry_rejected` → Tactical Resolution; `requires_human_controller` → Reporting | Proposing a manoeuvre and approving it are separate roles, as in real ATC. A manoeuvre can solve its conflict and still create a new one, enter a constraint zone or move a priority flight. Router 2 makes sure no manoeuvre reaches the report without an independent check, and that a rejection leads to a new proposal and not to a dead end. |

Design choices behind Router 2:

- **Only the rejected conflicts are solved again.** Approved manoeuvres are kept and checked
  again together with the new ones, so a retry costs less than the first attempt and a new
  manoeuvre cannot silently break an approved one.
- **The retry has everything it needs in `04`**: the conflict, the conflicts that remain after
  the rejected manoeuvre (also new ones), the supervisor's reason and suggestion, and the
  earlier rejected attempts, so the next proposal can avoid them.
- **The limit lives in the flow state, not in an agent.** `iteration` is increased by the router
  and compared with `MAX_RETRIES = 2`, so at most three attempts are made and the flow always
  ends: no LLM can skip the limit or loop forever.
- **After the last retry the conflict goes to a human.** It is reported as *requires human
  controller* with the last manoeuvre and the reason it was rejected. As in real ATC, the
  system advises and the controller keeps the final decision.

Every branch is tested in `tests/test_flow.py` without an LLM (the supervisor is replaced by a
stub that forces rejections):

| Branch | Test |
|---|---|
| No conflicts → Reporting | `test_router_1_branches` |
| All approved at the first attempt | `test_all_approved_at_the_first_attempt` |
| Approved after one retry | `test_approved_after_one_retry` |
| Still rejected at iteration 2 → requires human controller | `test_still_rejected_at_iteration_2_is_flagged` |
| A retry only solves the rejected conflicts | `test_retry_only_solves_the_rejected_conflicts` |
| Tactical Resolution reads `02`, then `04` | `test_tactical_reads_only_02_then_04` |

## Regenerate the plot

```bash
uv run crewai flow plot      # opens the diagram and copies it to docs/task2/flow_plot/
```

## Build the ZIP

From an up-to-date `main`, so that only committed files are included (no `.venv`, `.env` or
`output/`):

```bash
git switch main && git pull
git archive --format=zip --prefix=MAS-Practical-Work/ --output ../Team11_Task2.zip HEAD
```

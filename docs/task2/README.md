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

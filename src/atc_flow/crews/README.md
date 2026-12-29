# Crews

One folder per crew, with the CrewAI layout:

```
crews/<crew_name>/
├── __init__.py          # exports the crew class
├── config/
│   ├── agents.yaml      # role, goal, backstory per agent
│   └── tasks.yaml       # description, expected_output, agent per task
└── <crew_name>.py       # @CrewBase class: one @agent / @task per YAML key, and @crew
```

| Folder | Class | Agents | Writes |
|---|---|---|---|
| `data_management_crew` | `DataManagementCrew` | Flight Data Assistant, Trajectory Planner, Flight Priority Officer | `01_data_management.json` |
| `airspace_constraints_crew` * | `AirspaceConstraintsCrew` | Weather Data Collector, Weather Hazard Analyst, Airspace Manager | `01b_airspace_constraints.json` |
| `surveillance_crew` | `SurveillanceCrew` | Radar Controller, Conflict Analyst | `02_surveillance.json` |
| `tactical_resolution_crew` | `TacticalResolutionCrew` | Resolution Options Analyst, Executive Controller | `03_tactical_resolution.json` |
| `safety_validation_crew` * | `SafetyValidationCrew` | Verification Officer, ATC Supervisor | `04_safety_validation.json` |
| `reporting_crew` | `ReportingCrew` | Radio Communications Officer, ATC Report Officer | `report.md` |

\* Additional crews of our design; the other four are mandatory.

**Status.** Data Management (#43), Surveillance & Conflict (#45), Tactical Resolution (#46),
Safety Validation (#47) and Reporting (#48) are complete and run with `ATC_USE_LLM=true`.
Airspace Constraints (#44) is still a skeleton (#13) in the flow, which uses a deterministic
step; its issue replaces the placeholder in `main.py`.

Rules agreed for all crews:

- Each crew writes its result to an intermediate file in `output/` and reads its input
  from the previous crew's file, so it can be run and tested on its own.
- The only `{placeholders}` allowed in the YAML are the kickoff inputs that the flow passes:
  `{scenario_dir}` and `{output_dir}` (checked by `tests/test_crews.py`). Data Management,
  Tactical Resolution, Safety Validation and Reporting need none: code gives their tools the folder or the
  file to read, so the agent cannot choose the wrong one.
- Data Management: the Trajectory Planner and the Flight Priority Officer run in parallel. CrewAI
  does not accept a crew that ends with two asynchronous tasks, so the last task is a
  `ConditionalTask` that is always skipped: it calls no LLM and only waits for both.
- With an `openai/` model, `get_llm()` makes an agent with tools call one before it answers
  (`tool_choice="required"` until the first result): with `auto`, the URV model skipped the tool
  in half of the answers. It also repeats a call that gets no answer in 30 seconds.
- `guardrails.py` has the guardrail that the crews can share: it reads the JSON of the answer and
  runs a check function that compares it with the result of the tools. `require_tool` also rejects
  an answer if the agent did not call its tool (Data Management, Safety
  Validation and Reporting). That answer is a guess, so it is removed from the next attempt:
  the real model copied it.
- Tactical Resolution reads only `02` (first attempt) or `04` (retry). Both are
  self-contained: code copies into them the context of each conflict, so the agents never read
  the raw files. Agents output only their decisions; code merges them with the tool results.
- Safety Validation: the ATC Supervisor cannot approve a manoeuvre if the detector still finds a
  conflict because of it, and an approved manoeuvre that is still safe stays approved. If two
  conflicts are solved with the same flight plan of the same aircraft, the ATC Supervisor must
  approve both or reject both. Otherwise the approved one fixes the plan of that aircraft and
  the rejected conflict may have no option left on the retry. The guardrail of the reviews
  checks it.
- Reporting: the agents choose the reason of each radio instruction and write short texts; code
  writes every fact of `report.md`. A guardrail rejects a text with a number or an id that is not
  in the facts. Before the report, code runs the detector with only the approved manoeuvres: a
  conflict that nobody flagged goes to the human controller.
- Structured outputs use Pydantic models (`output_pydantic`). Reuse the models in
  `models.py` (#30) and `tools/conflict_detection.py`.
- Agents never compute separations by themselves: they call `ConflictDetectionTool`.
- Sequential process, no manager agent: what runs next is decided by the routers of the flow.
- Method names in `<crew_name>.py` must match the YAML keys exactly.

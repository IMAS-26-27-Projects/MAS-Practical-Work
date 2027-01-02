# ATC Conflict Detection and Resolution with CrewAI

**A multi-agent system that reads an air traffic scenario, detects every loss of separation, proposes and verifies resolution manoeuvres, and writes an ATC report.**

[![CI](https://github.com/IMAS-26-27-Projects/MAS-Practical-Work/actions/workflows/ci.yml/badge.svg)](https://github.com/IMAS-26-27-Projects/MAS-Practical-Work/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%E2%80%93%203.13-3776AB)
![CrewAI](https://img.shields.io/badge/CrewAI-1.15.22-FF5A50)
![Separation](https://img.shields.io/badge/separation-5%20NM%20%2F%201000%20ft-2E5F8A)
![Status](https://img.shields.io/badge/status-final%20delivery-2E8B57)

Practical work of *Introduction to Multi-Agent Systems* (IMAS), Master in Artificial Intelligence, ETSE-URV, 2026-27. **Team 11**.

---

## Highlights

- **Six crews, two deterministic routers.** The four crews required by the assignment (Data Management, Surveillance & Conflict, Tactical Resolution, Reporting) plus two of our own: **Airspace Constraints** (weather, restricted zones, airport constraints) and **Safety Validation** (an independent check of every manoeuvre).
- **Numbers come from tools, decisions come from agents.** Separations, trajectories and hazard zones are computed by deterministic tools; the language models interpret, prioritise and decide, but never compute a distance.
- **One detector, one source of truth.** Every conflict, aircraft-aircraft or aircraft-zone, is found by the same function, ported from the course notebook and covered by tests.
- **A bounded feedback loop.** Rejected manoeuvres go back to Tactical Resolution at most twice; the counter lives in the flow state, so no model can skip it. What is still unsafe after that is flagged for a human controller.
- **Every crew can be run and tested alone.** Crews communicate only through typed intermediate files in `output/`.
- **Runs without an LLM in CI.** The flow also runs end to end with deterministic code, so the structure and the routers are tested on every pull request.

## Table of contents

- [Highlights](#highlights)
- [The problem](#the-problem)
- [Design principles](#design-principles)
- [Architecture](#architecture)
- [Project status and roadmap](#project-status-and-roadmap)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Inputs and outputs](#inputs-and-outputs)
- [Testing and quality](#testing-and-quality)
- [Repository structure](#repository-structure)
- [Contributing](#contributing)
- [Deliveries](#deliveries)
- [Team](#team)
- [References](#references)
- [License and acknowledgements](#license-and-acknowledgements)

## The problem

En-route air traffic control keeps aircraft apart. Given a scenario, the system must find every pair of aircraft whose planned trajectories come too close, propose manoeuvres that remove the conflicts, and report the result. It is not a real-time system: it reads the inputs, analyses them, writes the report and ends.

| | |
|---|---|
| **Inputs** | An airspace graph (waypoints and airways), the aircraft and their speeds, and one flight plan per aircraft (route, departure time, cruise altitude). Optionally, a weather snapshot, restricted zones and airport constraints. |
| **Conflict** | Two aircraft simultaneously within **5 NM** horizontally **and** **1000 ft** vertically (ICAO Doc 4444 en-route minima). With the optional inputs, also an aircraft inside an active constraint zone. |
| **Manoeuvres** | Level change (1000 ft steps, ±4000 ft), speed change (0.01 Mach steps, at most ±5%), ground delay or hold (whole minutes), reroute (another path of the graph between the same endpoints). |
| **Output** | `report.md`: situation, conflicts, approved manoeuvres with standard radio instructions, conflicts that require a human controller, and rejected flight plans with their reasons. |

The assignment fixes the four mandatory crews and one rule for the flow: **Tactical Resolution runs only when conflicts are detected**.

## Design principles

These five rules guided every design decision (Task 1 report, Section 3):

1. **A new crew only for a new step in the flow.** An idea that only adds information to an existing step becomes an agent in that crew.
2. **One detector.** No crew checks separations with its own logic.
3. **Numbers come from tools, decisions come from agents.**
4. **Files as the interface.** Each crew reads the files of the previous crews and writes one intermediate file validated by a Pydantic model.
5. **Static inputs.** Everything is given as files at the start; nothing is downloaded while the system runs. Real weather is downloaded once and stored in the scenario.

## Architecture

```mermaid
flowchart TD
    IN[/"airspace.graphml<br/>aircraft.json<br/>flight_plans.json"/] --> DM[Data Management]
    CIN[/"weather.json<br/>restricted_zones.json<br/>airport_constraints.json"/] --> AC
    DM -->|01_data_management.json| AC[Airspace Constraints *]
    AC -->|01b_airspace_constraints.json| SC[Surveillance & Conflict]
    SC -->|02_surveillance.json| R1{Router 1<br/>conflicts?}
    R1 -->|yes| TR[Tactical Resolution]
    R1 -->|no| RP[Reporting]
    TR -->|03_tactical_resolution.json| SV[Safety Validation *]
    SV -->|04_safety_validation.json| R2{Router 2<br/>all approved?}
    R2 -->|"rejected, iteration < 2"| TR
    R2 -->|"approved, or still rejected<br/>at iteration 2 (flagged)"| RP
    RP --> OUT[/report.md/]
```

\* Additional crews proposed by the team. Every crew can also read the earlier intermediate files.

### Crews and agents

Each agent is inspired by a real role in air traffic management. All crews use a sequential process; independent tasks run asynchronously and are merged by deterministic code.

| Crew | Agents | Purpose | Tools |
|---|---|---|---|
| **Data Management** | Flight Data Assistant, Trajectory Planner, Flight Priority Officer | Validate and normalise the inputs, build the 4D trajectories, mark priority flights (`STS/MEDEVAC`, `7700`, ...) | `ScenarioLoaderTool`, `TrajectoryTool`, `PriorityRulesTool` |
| **Airspace Constraints \*** | Weather Data Collector, Weather Hazard Analyst, Airspace Manager | Turn weather, restricted zones and airport constraints into wind per level and *constraint zones* | `WeatherSnapshotTool`, `WeatherHazardTool`, `AirspaceRestrictionTool` |
| **Surveillance & Conflict** | Radar Controller, Conflict Analyst | Detect every loss of separation and order the conflicts by severity | `ConflictDetectionTool`, `SeverityTool` |
| **Tactical Resolution** | Resolution Options Analyst, Executive Controller | Prepare the simulated options for each conflict, then choose one manoeuvre per conflict | `ResolutionOptionsTool`, `ManoeuvreSimulatorTool` |
| **Safety Validation \*** | Verification Officer, ATC Supervisor | Re-run the detector on the modified plans; approve or reject with structured feedback | `ConflictDetectionTool`, `SeverityTool` |
| **Reporting** | ATC Report Officer, Radio Communications Officer | Write the Markdown report and the standard radio instructions | `ReportFactsTool`, `PhraseologyTool` |

**Change after Task 1.** Following the lecturer's feedback on the design presentation, the Tactical Resolution crew gets a second agent that preprocesses the incoming data, so the Executive Controller only chooses among options that a tool has already simulated. Its tool also groups the conflicts into independent clusters, which is what a future parallel resolution per cluster would need ([#32](../../issues/32)).

To keep the new agent's input small, Tactical Resolution never reads the raw files. **`02_surveillance.json` is its self-contained input on the first attempt**: code adds to each conflict the aircraft that may be moved, their handling rules and the nearby constraint zones. **`04_safety_validation.json` is its self-contained input on a retry**: code merges the supervisor's review with the rejected manoeuvre, the conflicts that remain after it (with their context, also new ones), the conflict copied from `02` and the manoeuvres rejected in earlier attempts. The flow picks the file from the iteration counter, and the options tool reads `01`, `01b` and, on a retry, the approved manoeuvres of `04` from disk to simulate the candidates. No agent writes numbers: the options and the clusters come from the tool, the Conflict Analyst, the Executive Controller and the ATC Supervisor return only labels, ids and explanations, and code merges them with the facts (checked by a test).

### Routers

Both routers are plain Python functions of the flow, not agents:

- **Router 1** goes to Tactical Resolution if `02_surveillance.json` contains at least one conflict; otherwise straight to Reporting.
- **Router 2** goes to Reporting when every manoeuvre is approved. Otherwise it sends **only the rejected conflicts** back to Tactical Resolution with the supervisor's feedback, at most twice (`MAX_RETRIES = 2`). A conflict still rejected after that is reported as *requires human controller*, together with the last manoeuvre and the reason it was rejected.

**Worked example** (`sample_conflict`): AC1 and AC2 fly the same airway in opposite directions at FL300. The detector finds a head-on conflict at t = 112.5 s, Router 1 sends it to Tactical, the Executive Controller climbs AC1 to FL320, the Verification Officer finds no remaining conflict (2000 ft vertical), the supervisor approves, and the report reads *"AC1, climb to flight level 320, due traffic"*.

## Project status and roadmap

The full design is documented in the report ([`docs/task3/`](docs/task3/)). Every item is a GitHub issue on the [project board](https://github.com/orgs/IMAS-26-27-Projects/projects/1).

| Component | Status |
|---|---|
| Deterministic conflict detector (aircraft, constraint zones and wind) and `ConflictDetectionTool` | ✅ Implemented and tested |
| Complete flow: six crews, both routers, bounded retry loop, running without an LLM | ✅ Task 2 · [#31](../../issues/31) |
| CI: lint, tests and a flow run on every scenario | ✅ Running |
| Pydantic models of the intermediate files | ✅ Task 2 · [#30](../../issues/30) |
| Skeletons of the six crews | ✅ Task 2 · [#13](../../issues/13) |
| Second Tactical Resolution agent, self-contained `02` and `04` | ✅ Task 2 · [#32](../../issues/32) |
| Flow plot ([`docs/task2/flow_plot/`](docs/task2/flow_plot/)) and Task 2 ZIP | ✅ Task 2 · [#15](../../issues/15) |
| Optional inputs and Open-Meteo snapshot script | ✅ Final · [#33](../../issues/33) |
| Own scenarios | 🔄 Final · [#34](../../issues/34) |
| Custom tools (zones, severity, simulator, phraseology, ...) | ✅ Final · [#36](../../issues/36)–[#42](../../issues/42) |
| Full agents and tasks of each crew | ✅ Final · [#43](../../issues/43)–[#48](../../issues/48) |
| End-to-end evaluation with the LLM, final report and slides | 🔄 Final · [#49](../../issues/49)–[#51](../../issues/51) |

## Getting started

**Prerequisites**

- Python 3.10-3.13 and [uv](https://docs.astral.sh/uv/).
- To run the agents, one of:
  - [Ollama](https://ollama.com) with the model used in the course labs (`qwen3.5:4b`), or
  - the department LLM at `ia.deim.urv.cat`, reachable through the URV VPN (`scripts/vpn.sh` on Linux, `scripts/vpn_mac.sh` on a Mac; both need `openfortivpn`).

The CI and the default test suite need **no LLM**.

**Installation**

```bash
git clone https://github.com/IMAS-26-27-Projects/MAS-Practical-Work.git
cd MAS-Practical-Work
uv sync                      # creates .venv with crewai 1.15.22 and the dev tools
cp .env.example .env         # choose the model and the scenario
uv run pre-commit install    # git hooks: ruff on every commit (once per clone)
```

**Configuration** (`.env`, never committed):

Every crew obtains its LLM through `get_llm()` (`src/atc_flow/llm.py`), so you can switch between local Ollama and the department LLM only by editing `.env`.

| Variable | Purpose | Default |
|---|---|---|
| `MODEL` | Model in CrewAI `provider/model` format | `ollama/qwen3.5:4b` |
| `API_BASE` | Endpoint URL for Ollama (or fallback base URL) | `http://localhost:11434` |
| `OPENAI_BASE_URL` | Endpoint URL for the department LLM (`https://ia.deim.urv.cat:4000/v1`) | empty |
| `OPENAI_API_KEY` | API key for the department LLM (`ia.deim.urv.cat`) | empty |
| `LLM_TEMPERATURE` | Sampling temperature passed to `crewai.LLM` | `0.2` |
| `LLM_TIMEOUT_S` | Seconds to wait for one answer of the LLM before the call is repeated (two times at most) | `30` (`120` with Ollama) |
| `ATC_SCENARIO` | Scenario folder used by `crewai run` | `data/scenarios/sample_conflict` |
| `ATC_OUTPUT` | Folder for the intermediate files and the report | `output` |
| `ATC_USE_LLM` | `true` runs the crews with the LLM; otherwise each step runs deterministic code (no LLM, as in CI) | `false` |
| `VPN_USER` | URV username for `scripts/vpn.sh` and `scripts/vpn_mac.sh` (never commit) | empty |

**Switching between LLM backends**

1. **Local Ollama (default, same as the course labs):**
   Make sure Ollama is running (`ollama serve`) and the model is pulled (`ollama pull qwen3.5:4b`), then keep Option 1 active in `.env`:
   ```dotenv
   MODEL=ollama/qwen3.5:4b
   API_BASE=http://localhost:11434
   ```
2. **Department LLM (`ia.deim.urv.cat`, through the URV VPN):**
   - Connect directly to the URV network or to the URV VPN at `https://accesremot.urv.cat/ESTUDIANTS` using FortiClient ([URV VPN manual](https://www.urv.cat/html/sritic/seguretat/Manual_Instalacio_i_config_VPN_client_Linux.pdf)) or `openfortivpn` via `scripts/vpn.sh` (Linux) or `scripts/vpn_mac.sh` (Mac) (set `VPN_USER=<your-urv-username>` in `.env`).
   - Comment out Option 1 in `.env`, uncomment Option 2, and paste your API key from the Campus Virtual (*LLM API* task). Keep quotes around `MODEL` because of the spaces:
   ```dotenv
   MODEL="openai/Fast (Qwen3.6-35B-A3B)"
   OPENAI_BASE_URL=https://ia.deim.urv.cat:4000/v1
   OPENAI_API_KEY=<your-api-key>
   VPN_USER=<your-urv-username>
   ```
   *(If embeddings are needed later, the same endpoint serves `Embeddings (nomic-embed-text-v2-moe)` with provider `openai`.)*

**Check the installation**

```bash
uv run pytest -q                    # unit & flow tests (no LLM needed)
uv run kickoff                      # runs the flow on the default scenario
uv run python scripts/check_llm.py  # verifies connectivity with the LLM in .env
uv run pytest -m llm                # runs the live LLM connectivity test
```

## Usage

**Run the flow**

```bash
uv run crewai run                                          # default scenario
ATC_SCENARIO=data/scenarios/sample_no_conflict uv run crewai run
ATC_SCENARIO=data/scenarios/sample_conflict_2 ATC_OUTPUT=output/c2 uv run kickoff
```

The intermediate files and `report.md` are written to `ATC_OUTPUT`.

By default no LLM is called. To run the crews with the LLM of `.env`:

```bash
ATC_USE_LLM=true uv run crewai run
```

If the LLM fails, the step uses its deterministic code and the report says so. `02_surveillance.json` has `classified_by: "fallback"` and the error, and the report shows it. Some crews also run on their own. Data Management reads a scenario and writes `01_data_management.json` in the output folder; Tactical Resolution reads the files of an earlier run and writes `03_tactical_resolution.json` next to them:

```bash
uv run python -c "from atc_flow.crews.data_management_crew import run_data_management_crew as run; run('data/scenarios/sample_conflict', 'output')"
uv run python -c "from atc_flow.crews.tactical_resolution_crew import run_tactical_crew as run; run('output/02_surveillance.json')"
```

Safety Validation works in the same way: it reads the files of the folder and writes `04_safety_validation.json`:

```bash
uv run python -c "from atc_flow.crews.safety_validation_crew import run_safety_crew as run; run('output')"
```

Reporting reads the files of a finished run and writes `report.md`:

```bash
uv run python -c "from atc_flow.crews.reporting_crew import run_reporting_crew as run; run('output')"
```

**Plot the flow**

```bash
uv run crewai flow plot      # opens an interactive HTML diagram of the flow
```

CrewAI writes the diagram to a temporary folder; `plot()` in `main.py` also copies it to [`docs/task2/flow_plot/`](docs/task2/flow_plot/), the version delivered with Task 2.

**Use the detector from Python**

```python
from atc_flow.tools.conflict_detection import detect_conflicts_in_scenario

result = detect_conflicts_in_scenario("data/scenarios/sample_conflict")
for c in result.conflicts:
    print(c.aircraft_1, c.aircraft_2, c.time_s, c.horizontal_distance_nm, c.vertical_distance_ft)
# AC1 AC2 112.5 0.0 0.0
```

The same function is exposed to the agents as `ConflictDetectionTool` (`src/atc_flow/tools/conflict_tool.py`), with optional custom thresholds.

**Try the manoeuvres** on the output of a run (no LLM either):

```python
from atc_flow.tools.manoeuvres import load_situation, resolution_options

situation = load_situation("output/02_surveillance.json")  # 04_safety_validation.json on a retry
for conflict in resolution_options(situation, per_type=3).conflicts:
    for option in conflict.options:
        print(option.option_id, option.conflict_free)
# AC1-AC2@112.5/AC1-FL320 True
# AC1-AC2@112.5/AC2-FL320 True
# ...
```

The agents use the same functions through `ResolutionOptionsTool` and `ManoeuvreSimulatorTool`. The limits and the ranking rule are documented in `src/atc_flow/tools/manoeuvres.py`.

**Evaluate the flow on every scenario**

```bash
uv run python scripts/evaluate.py                                  # every scenario once, no LLM
uv run python scripts/evaluate.py --runs 5 --llm                   # crews with the LLM of .env
uv run python scripts/evaluate.py --runs 5 --llm --out docs/final/results
```

Each run writes its intermediate files to `output/evaluation/runs/<scenario>/run_<k>/`. The script writes `results.csv` (one row per run: route, conflicts, manoeuvres, approvals, retries, flagged conflicts, runtime, tokens, fallbacks, error) and `results.md` (summary per scenario, then the failed runs) to `--out`. The CSV is saved after each run, so Ctrl+C keeps the finished ones. It exits with 1 if any run failed.

- **Safety check.** After each run the detector checks the plans and zones of the scenario again, with the approved manoeuvres of `04` applied. A run fails if any conflict is left that was not flagged for a human controller. The only exception is a conflict that appears because a rejected manoeuvre is not flown, if the report gives it to the human controller.
- **LLM results.** `--llm` sets `ATC_USE_LLM=true`, so the crews use the LLM. If a crew fails, code decides and the run goes on: the column *OK, LLM only* leaves those runs out, and the runs without any LLM call.
- **Before committing results**, read the errors in both tables: API keys are hidden, but the repository is public.

**Observability.** To inspect what each agent decided, which tool it called and with which arguments, enable CrewAI traces with `uv run crewai traces enable`; the run prints a link to its trace. Traces may contain prompts and outputs: check them before sharing a link.

## Inputs and outputs

A scenario is a folder in `data/scenarios/`. All times are seconds from the start of the scenario.

| File | Required | Content |
|---|:---:|---|
| `airspace.graphml` | ✅ | Directed graph. Nodes = waypoints (`latitude`, `longitude`); edges = airways (`distance_nm`). |
| `aircraft.json` | ✅ | `[{"id": "AC1", "speed_kt": 480}, ...]`, with an optional `status` (`STS/HOSP`, `STS/MEDEVAC`, `7700`; all the codes are in `STATUS_RULES`, in `src/atc_flow/tools/data_management.py`). |
| `flight_plans.json` | ✅ | `[{"aircraft_id": "AC1", "route": ["A", "B"], "departure_time_s": 0, "cruise_altitude_ft": 30000}, ...]`. The first and last waypoints are the airports. |
| `weather.json` | — | Open-Meteo snapshot, downloaded once: wind, geopotential height, CAPE and freezing level per grid point, hour and pressure level. |
| `restricted_zones.json` | — | Restricted, military and danger areas: shape, flight-level band and active time windows. |
| `airport_constraints.json` | — | Closures, ground stops, reduced capacity: airport node, movements affected and time window. |

Missing optional files are read as empty lists (`None` for `weather.json`), so the course scenarios work unchanged. Invalid flight plans (unknown aircraft, node or airway) are rejected with their reason and never repaired. All optional schemas and loaders live in `src/atc_flow/tools/inputs.py`, and weather hazard thresholds live in `config/hazard_thresholds.yaml`.

**Optional file formats**

- **`weather.json`** — downloaded once with `scripts/fetch_weather.py` (never fetched during a flow run):
  ```bash
  uv run python scripts/fetch_weather.py data/scenarios/sample_conflict \
      --start 2026-12-17T12:00:00Z
  ```
  Covers the airspace graph bounding box + **20 NM** margin, every pressure level around the cruise levels (±4000 ft) and the scenario time window including the maximum allowed delay (`--max-delay-s`, default 1800 s). Structure: `scenario_start_utc`, `source`, `margin_nm`, `pressure_levels_hpa`, `hours_s`, and `grid_points` (`position` + hourly `time_utc`, `time_s`, `cape_j_kg`, `freezing_level_m`, and per-level `pressure_hpa`, `wind_speed_kt`, `wind_direction_deg`, `geopotential_height_m`, `temperature_c`).
- **`restricted_zones.json`** — JSON array of airspace restrictions:
  ```json
  [
    {
      "zone_id": "R12",
      "type": "restricted",
      "geometry": {"kind": "circle", "center": {"latitude": 41.0, "longitude": 2.25}, "radius_nm": 10.0},
      "lower_fl": 280,
      "upper_fl": 340,
      "time_windows": [{"start_s": 0, "end_s": 1800}],
      "severity": "high",
      "description": "Military exercise area"
    }
  ]
  ```
  `type` is `restricted`, `military` or `danger`; `geometry` is a `circle` (`center`, `radius_nm`) or `polygon` (`points`: at least 3 `{latitude, longitude}`).
- **`airport_constraints.json`** — JSON array of airport restrictions (no altitude band):
  ```json
  [
    {
      "airport_node": "B",
      "type": "reduced_capacity",
      "affected_movements": "arrivals",
      "time_windows": [{"start_s": 0, "end_s": 1800}],
      "max_movements_per_hour": 10,
      "severity": "medium",
      "description": "Single runway operations"
    }
  ]
  ```
  `type` is `closure`, `ground_stop`, `reduced_capacity`, `works` or `incident`; `affected_movements` is `departures`, `arrivals` or `both`; `max_movements_per_hour` is required for (and only for) `reduced_capacity`.

**Included scenarios**

| Scenario | Description | Expected result |
|---|---|---|
| `sample_no_conflict` | Opposite directions, 2000 ft apart | No conflict, straight to Reporting |
| `sample_conflict` | Head-on on the same airway and level | 1 conflict at t = 112.5 s |
| `sample_conflict_2` | Head-on, both aircraft fly the airway twice | 2 conflicts, at t = 112.5 s and t = 337.5 s |
| `no_conflict_real_weather` | Traffic between Barcelona, Palma and Ibiza | No conflict, straight to Reporting |
| `head_on_level_change` | Head-on, with traffic at the level above | Solved at the first attempt: AC1 descends to FL280 |
| `priority_flight` | A `STS/MEDEVAC` and a `7700` flight, each in conflict with a normal one | 2 conflicts, the other aircraft are moved |
| `invalid_plans` | Unknown node, missing airway and unknown aircraft | 3 plans rejected and reported, no conflict |
| `retry_then_flag` | Head-on on one long airway, with traffic at the other levels | 2 retries, then *requires human controller* |
| `wind_conflict` | Crossing airways with a 50 kt east wind | 1 conflict at t = 540 s, which does not exist without wind |

The three `sample_*` scenarios come from the course. `wind_conflict` is synthetic. The others use real airport coordinates and a real weather snapshot. Each of our scenarios has a `README.md` with its purpose and expected result.

**Outputs** (in `ATC_OUTPUT`)

| File | Written by |
|---|---|
| `01_data_management.json` | Data Management |
| `01b_airspace_constraints.json` | Airspace Constraints |
| `02_surveillance.json` | Surveillance & Conflict |
| `03_tactical_resolution.json` | Tactical Resolution (only if there are conflicts) |
| `04_safety_validation.json` | Safety Validation (only if there are conflicts) |
| `report.md` | Reporting |

## Testing and quality

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest -q
```

- **No test calls an LLM by default.** Tests that need one are marked `@pytest.mark.llm` and run only with `uv run pytest -m llm`.
- **The detector is tested against the course notebook** on the three sample scenarios, and the flow is tested on every branch of the router.
- **CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs ruff, pytest and the flow on every scenario for each pull request and push to `main`, and uploads `output/` as an artefact.
- **Pre-commit hooks** lint and format every commit.

## Repository structure

```
.
├── README.md
├── pyproject.toml                  dependencies (crewai pinned to 1.15.22), ruff, pytest
├── uv.lock
├── .env.example                    model, scenario and output configuration
├── config/
│   └── hazard_thresholds.yaml      weather hazard thresholds with aviation references
├── src/atc_flow/
│   ├── main.py                     the flow, its state and the routers
│   ├── evaluation.py               end-to-end evaluation: runs, safety check, results tables
│   ├── llm.py                      shared get_llm() loader from .env
│   ├── models.py                   Pydantic models of the intermediate files (the contract)
│   ├── crews/                      one folder per crew: config/agents.yaml, config/tasks.yaml, <crew>.py;
│   │                               guardrails.py checks their answers
│   └── tools/
│       ├── airspace_constraints.py WeatherSnapshotTool, WeatherHazardTool, AirspaceRestrictionTool
│       ├── conflict_detection.py   deterministic detector (no LLM), Pydantic models
│       ├── conflict_tool.py        CrewAI BaseTool wrapper of the detector
│       ├── data_management.py      ScenarioLoaderTool, TrajectoryTool and PriorityRulesTool
│       ├── inputs.py               schemas and loaders for optional scenario inputs
│       ├── manoeuvres.py           ManoeuvreSimulatorTool and ResolutionOptionsTool
│       ├── phraseology.py          PhraseologyTool: standard radio instruction of each approved manoeuvre
│       ├── report.py               ReportFactsTool, final check and Markdown of report.md
│       ├── severity.py             SeverityTool: type, severity and order of the conflicts
│       ├── validation.py           facts of Safety Validation: what each manoeuvre leaves behind
│       └── zones.py                conflicts with the constraint zones, nearby zones
├── data/scenarios/                 one folder per scenario
├── tests/                          pytest suite (no LLM unless marked)
├── scripts/
│   ├── bootstrap_github.sh         labels, milestones, branch protection
│   ├── check_llm.py                LLM connectivity check against .env
│   ├── evaluate.py                 runs the flow on every scenario N times, writes results.csv/md
│   ├── fetch_weather.py            one-shot Open-Meteo snapshot downloader
│   ├── vpn.sh                      URV VPN on Linux, to reach the department LLM
│   └── vpn_mac.sh                  the same on a Mac
├── docs/
│   ├── task1/                      Task 1 report (LaTeX) and outline
│   ├── task2/                      Task 2 delivery: flow plot and how to build the ZIP
│   ├── task3/                      final report (LaTeX), updated from the Task 1 report
│   ├── minutes/                    meeting agendas and minutes
│   └── reference/                  original course notebook
└── .github/                        CI, PR checks, bots, issue and PR templates
```

## Contributing

1. **Every piece of work is an issue.** Comment `request` on an issue to assign it to yourself (`/unassign` to drop it).
2. **Branch from an up-to-date `main`:** `git switch main && git pull && git switch -c feat/<short-name>`.
3. **Small commits** in the imperative mood (`feat: add SeverityTool`). The pre-commit hooks lint and format.
4. **Open a pull request** with `Closes #n`. It is merged when the CI is green and a teammate has reviewed it. `main` is protected: nobody pushes to it directly.

Conventions:

- CrewAI is pinned to **1.15.22**, the course version. Do not upgrade it without a team decision.
- Agents never compute separations: they call `ConflictDetectionTool`.
- Every crew reads its input from, and writes its output to, an intermediate file in `output/`.
- Agents and tasks are defined in YAML; crew classes stay minimal.

**Automation**

| Bot | When | What it does |
|---|---|---|
| CI | Every PR and push to `main` | Ruff, pytest, a flow run on every scenario; uploads `output/`. |
| PR checks | Every PR | Warns if no issue is linked; labels by folder and size (S/M/L). |
| Stale reminder | Weekdays | Comments on PRs idle for 2 days (never closes them). Label `wip` or draft to skip. |
| Daily digest | Weekdays 09:00 | Updates the *Team digest* issue with open PRs and the next milestone. |
| Self-assign | Issue comments | `request` assigns you, `/unassign` removes you. |

Meeting agendas and minutes are kept in [`docs/minutes/`](docs/minutes/) and in the team forum of the Campus Virtual.

## Deliveries

| Milestone | Deadline | Weight | Content |
|---|---|---:|---|
| Task 1 - Design | 22/11/2026 | 15% | Report and 8-10 slides |
| Task 2 - Flow skeleton | 16/12/2026 | 5% | Project ZIP and flow plot |
| Final delivery | 10/01/2027 | 35% | Code ZIP, report and 10-12 slides |
| Teamwork | continuous | 5% | Meeting minutes and Git usage |

## Team

| Member | GitHub | Role |
|---|---|---|
| Pol Marsol | [@polMarsol](https://github.com/polMarsol) | Coordinator |
| David Fernández | [@davifergo](https://github.com/davifergo) | Secretary |
| Arnau Martínez | [@arnaumartinezz](https://github.com/arnaumartinezz) | Slides editor |
| Enric Ferrera | [@enricferrera](https://github.com/enricferrera) | |
| Miguel Ruiz | [@MRH73](https://github.com/MRH73) | |
| Samir Hamada | [@hsameer31](https://github.com/hsameer31) | |

All members co-edit the reports.

## References

- Universitat Rovira i Virgili. *MAS Practical Work 2026-2027: ATC Conflict Detection and Resolution System.* Course assignment.
- ICAO. *Doc 4444, Procedures for Air Navigation Services — Air Traffic Management (PANS-ATM)*, 2016.
- ICAO. *Doc 9432, Manual of Radiotelephony*, 2007.
- EUROCONTROL. *ERNIP Part 3: Airspace Management Handbook* (Flexible Use of Airspace), 2024.
- SKYbrary Aviation Safety. Articles on Medium Term Conflict Detection, executive and planner controllers, weather avoidance, speed control and standard phraseology. [skybrary.aero](https://skybrary.aero)
- N. Durand, J.-M. Alliot, O. Chansou. *Optimal Resolution of En Route Conflicts.* Air Traffic Control Quarterly 3(3), 1995. [doi:10.2514/atcq.3.3.139](https://doi.org/10.2514/atcq.3.3.139)
- CrewAI documentation: agents, tasks, crews, flows and tools. [docs.crewai.com](https://docs.crewai.com)
- Open-Meteo. *Weather Forecast API documentation.* [open-meteo.com](https://open-meteo.com/en/docs)
- M. Wooldridge. *An Introduction to MultiAgent Systems*, 2nd ed. Wiley, 2009.

The complete bibliography is in [`docs/task3/sections/references.bib`](docs/task3/sections/references.bib).

## License and acknowledgements

This repository is coursework for the IMAS course at URV. The conflict detection algorithm and the three sample scenarios are adapted from the course materials (`docs/reference/ConflictDetection.ipynb`). No open-source license has been chosen yet, so all rights remain with the authors.

We thank the IMAS teaching staff for the assignment, the course notebook and the feedback on our design.

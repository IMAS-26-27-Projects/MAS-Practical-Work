# head_on_level_change

**Tests:** a conflict solved at the first attempt, where climbing is not the answer. AC1 and AC2 fly
Barcelona - Palma in opposite directions at FL300. AC3 flies above AC1 at FL320.

**Expected result**

- One head-on conflict, `AC1-AC2` at about t = 447 s.
- FL320 is taken by AC3, so without an LLM AC1 descends to FL280.
- Route: `conflicts_detected -> all_approved`.

Airport coordinates are real (LEBL Barcelona, LEPA Palma, LEIB Ibiza, LEGE Girona, LEMD Madrid);
the `WP` waypoints and the traffic are invented. `weather.json` is a real Open-Meteo snapshot with
start 2026-10-16T08:00Z (a day with weak winds, so no hazard zone crosses the flights), downloaded
once with `scripts/fetch_weather.py`.

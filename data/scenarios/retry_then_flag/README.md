# retry_then_flag

**Tests:** the retry loop, and a conflict that only a human controller can solve. AC1 and AC2 fly
Barcelona - Madrid in opposite directions at FL300. AC3 to AC6 fly together with AC1, at FL320,
FL340, FL280 and FL260.

No allowed manoeuvre solves the conflict:

- **Level change** (at most 4000 ft): every level is taken by AC3 to AC6, or 1000 ft from one.
- **Speed change, delay or hold:** there is one airway, and the flight takes longer than the maximum
  delay (30 minutes), so AC1 and AC2 always meet.
- **Reroute:** there is no other path.

**Expected result**

- One conflict at first: `AC1-AC2` at about t = 1075 s.
- The first manoeuvre moves AC1 to FL320 and creates a new conflict with AC3, so it is rejected.
  The two retries are rejected too.
- Route: `conflicts_detected -> retry_rejected -> retry_rejected -> requires_human_controller`.
- `AC1-AC2` is in the report as a conflict that requires a human controller.

An LLM can choose other manoeuvres, but the final result must be the same.

Airport coordinates are real (LEBL Barcelona, LEPA Palma, LEIB Ibiza, LEGE Girona, LEMD Madrid);
the `WP` waypoints and the traffic are invented. `weather.json` is a real Open-Meteo snapshot with
start 2026-10-16T08:00Z (a day with weak winds, so no hazard zone crosses the flights), downloaded
once with `scripts/fetch_weather.py`.

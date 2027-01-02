# priority_flight

**Tests:** the handling of flights with a special status. AC1 is a medical evacuation
(`STS/MEDEVAC`) and AC3 declares an emergency (`7700`). Each one has a conflict with a normal flight.

**Expected result**

- Two conflicts: `AC3-AC4` at about t = 445 s, critical, and `AC1-AC2` at about
  t = 934 s, high.
- Only AC2 and AC4 may be moved. Without an LLM, AC2 climbs to FL320 and AC4 to FL380.
- AC1 and AC3 keep their flight plans. Without their status, they would be the ones moved.
- Route: `conflicts_detected -> all_approved`.

Airport coordinates are real (LEBL Barcelona, LEPA Palma, LEIB Ibiza, LEGE Girona, LEMD Madrid);
the `WP` waypoints and the traffic are invented. `weather.json` is a real Open-Meteo snapshot with
start 2026-10-16T08:00Z (a day with weak winds, so no hazard zone crosses the flights), downloaded
once with `scripts/fetch_weather.py`.

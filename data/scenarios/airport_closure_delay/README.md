# airport_closure_delay

**Tests:** a destination that is closed for a time. Palma (`LEPA`) accepts no arrivals from t = 600 s
to t = 1260 s.

**Expected result**

- One airport conflict, `AC1-APT-LEPA` at about t = 872 s, when AC1 would land.
- AC2 takes off from Palma during the closure and AC3 lands after it: no conflict.
- Another level does not help, the largest speed change is too small and there is no other path.
  Without an LLM, AC1 waits 7 minutes on the ground in Barcelona.
- Route: `conflicts_detected -> all_approved`.

Airport coordinates are real (LEBL Barcelona, LEPA Palma); the `WP` waypoints, the traffic and the
closure are invented. `weather.json` is a real Open-Meteo snapshot with start
2026-10-16T08:00Z (a day with weak winds, so no hazard zone crosses the flights), downloaded once
with `scripts/fetch_weather.py`.

# restricted_zone_active_window

**Tests:** a zone that is active only part of the time. Three aircraft fly between Barcelona and
Palma through the military zone `MIL1` (6 NM around a point north of Palma, up to FL460), which is
active until t = 662 s.

| Aircraft | In the zone |
|---|---|
| AC1 (FL300) | Enters at about t = 652 s, just before the zone closes: conflict |
| AC2 (FL300, same route, 10 minutes later) | After the window: no conflict |
| AC3 (FL320, opposite direction) | After the window: no conflict |

**Expected result**

- One aircraft-zone conflict, `AC1-MIL1` at about t = 652 s.
- No level change is enough, and there is no other path. Without an LLM, AC1 flies a little slower
  and arrives when the zone is no longer active.
- Route: `conflicts_detected -> all_approved`.

Airport coordinates are real (LEBL Barcelona, LEPA Palma); the `WP` waypoints, the traffic and the
military zone are invented. `weather.json` is a real Open-Meteo snapshot with start
2026-10-16T08:00Z (a day with weak winds, so no hazard zone crosses the flights), downloaded once
with `scripts/fetch_weather.py`.

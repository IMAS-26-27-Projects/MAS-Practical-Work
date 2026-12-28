# invalid_plans

**Tests:** wrong flight plans are rejected with their reason and never repaired.

| Plan | Error |
|---|---|
| AC3 | `WP9` is not in the airspace, so its two airways are missing too |
| AC4 | There is no direct airway from LEBL to LEIB |
| AC99 | It is not in `aircraft.json` |

**Expected result**

- The three plans are rejected and listed in `report.md`. Only AC1 and AC2 are checked.
- AC1 and AC2 are 2000 ft apart, so there is no conflict. Route: `no_conflicts`.

Airport coordinates are real (LEBL Barcelona, LEPA Palma, LEIB Ibiza, LEGE Girona, LEMD Madrid);
the `WP` waypoints and the traffic are invented. `weather.json` is a real Open-Meteo snapshot with
start 2026-10-16T08:00Z (a day with weak winds, so no hazard zone crosses the flights), downloaded
once with `scripts/fetch_weather.py`.

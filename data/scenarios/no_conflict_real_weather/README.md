# no_conflict_real_weather

**Tests:** normal traffic between Barcelona, Palma and Ibiza with real weather. The aircraft that
share an airway are at least 2000 ft apart, except AC1 and AC5: same level, 10 minutes apart.

**Expected result**

- No conflict, and no weather hazard zone at the cruise levels.
- Route: `no_conflicts`, straight to Reporting. There is no `03` or `04`.

Airport coordinates are real (LEBL Barcelona, LEPA Palma, LEIB Ibiza, LEGE Girona, LEMD Madrid);
the `WP` waypoints and the traffic are invented. `weather.json` is a real Open-Meteo snapshot with
start 2026-10-16T08:00Z (a day with weak winds, so no hazard zone crosses the flights), downloaded
once with `scripts/fetch_weather.py`.

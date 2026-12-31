# storm_reroute

**Tests:** a conflict with a weather zone. AC1 flies Girona - Valencia at FL320 along the coast
(`WP6`), through a real storm over Barcelona. AC2 flies the other way at FL340, already inland.

**Expected result**

- One aircraft-zone conflict, `AC1-WX1` at about t = 132 s. `WX1` is the storm: 20 NM around the
  weather point with CAPE >= 1000 J/kg, up to FL450, during the whole flight.
- No level change is enough (at most 4000 ft), and speed changes are not allowed for weather.
- Without an LLM, AC1 is rerouted inland: `LEGE WP7 WP8 LEVC`. The offshore route (`WP9`) is also
  free, but longer.
- Route: `conflicts_detected -> all_approved`.

Airport coordinates are real (LEGE Girona, LEVC Valencia); the `WP` waypoints and the traffic are
invented. `weather.json` is a real Open-Meteo snapshot with start 2026-10-17T15:00Z, downloaded once
with `scripts/fetch_weather.py`. `WP7` and `WP9` are placed so that a point of the weather grid is
in the storm.

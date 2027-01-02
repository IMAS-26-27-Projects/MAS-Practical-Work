# `wind_conflict` — Wind-induced crossing conflict (issue #39)

A synthetic scenario demonstrating how wind-corrected ETAs change conflict detection.

## Geometry and flight plans

- Crossing airways intersecting at waypoint `X` (`41.0 N, 2.5 E`), with 60 NM legs (`W -> X -> E` and `S -> X -> N`).
- **AC1**: TAS 450 kt, route `W -> X -> E`, departure `t = 0 s`, FL300.
- **AC2**: TAS 450 kt, route `S -> X -> N`, departure `t = 60 s`, FL300.
- **Wind (`weather.json`)**: uniform **50 kt from East (`090°`)** at FL300 (below the 60 kt turbulence threshold, so no weather hazard zone is created).

## Expected behaviour

| Condition | AC1 GS / ETA at `X` | AC2 GS / ETA at `X` | Closest separation | Result |
|---|---|---|---|---|
| **No wind** | 450 kt / `480.0 s` | 450 kt / `540.0 s` | `5.303 NM` (at `t = 510 s`) | **No conflict** (> 5 NM) |
| **With 50 kt East wind** | 400 kt / `540.0 s` (pure headwind) | 450 kt / `540.0 s` (pure crosswind) | `0.0 NM` (at `t = 540 s`) | **1 crossing conflict** (`AC1-AC2@540`) |

## Simplifications

- Constant wind over each route segment (nearest grid point to segment midpoint, cruise flight level, segment departure time).
- No climb or descent phases; aircraft fly the entire route at cruise altitude.
- Only the along-track wind component is applied (`GS = TAS + wind_along`).

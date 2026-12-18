# Events and detection model (Task 4)

Code: `envs/ceps/events.py`, `envs/ceps/detection.py`. All values live in `CEPSConfig` and are marked TBD until Phase 1.

## Events
| Choice | Value | Why |
|---|---|---|
| Arrivals | Poisson, 0.01/s site-wide (~6 per 10-min episode) | Memoryless arrivals are the standard intrusion model; the rate gives several events per episode without saturating three UAVs |
| Location | cell ∝ zone weight; never no-fly | Same priority belief as the reward (gate/substation 3×, buffer 1×) |
| Duration | uniform 2–8 min | 2 min is the shortest event assumed in the FOV sweep argument (camera_fov.md, R3) |
| Outcomes | confirmed / screened-only / missed / ongoing | Gives time-to-screen and time-to-confirm metrics for H1–H4 |

## Detection
P_d = sigmoid((px − p50)/slope) · exp(−blur_px / 2), with px = s·W / (2h·tanθ) (same formula as camera_fov.md).

| Operating point | px on a 0.5 m target | P_d |
|---|---|---|
| L0, 60 m, hovering | 11.4 | 0.85 |
| L0, 60 m, 10 m/s cruise | 11.4 (0.46 px blur) | 0.67 |
| L1, 20 m, hovering (valid look) | 34.3 | 0.93 |

- Each step, each covered event cell is one independent try. Consecutive frames are really correlated; the 1 s step makes this roughly acceptable, and Phase 1 can replace it with a per-pass probability.
- L0 false alarms: 2·10⁻⁴ per covered cell per step. Each screener covers ~81 cells, which gives ~15–20 false alarms per episode for two screeners. Higher values (e.g. the earlier 2·10⁻³) gave >150 per episode, which no team could check.
- L1 has no false confirmations, and runs only on valid looks (N2).

## First observation (scripted demo, 600 s, 6 seeds)
About 5 events against about 17 false alarms. A greedy responder that always checks the nearest alarm spends most of its time on false alarms, so typically only 1–2 events get confirmed. This is the trade-off the learned policy must handle: which alarms are worth a close look, and when.

# Observations and communication (Task 6)

Code: `envs/ceps/comms.py`, `envs/ceps/observation.py`.

## Who knows what
| | Source | Used by |
|---|---|---|
| Ground truth (ages, alarms, hidden events) | `AoIState`, `EventProcess` | reward, centralised critic (training only) |
| Belief of UAV i | own camera + radio | actor of UAV i (training and deployment) |

Actors never read the ground truth after t = 0. At t = 0 the whole team shares the current map (mission briefing).

## Belief and radio
- A belief stores **timestamps** per cell (last screened, last verified, last alarm), not ages. Merging is an element-wise max, so it doesn't matter who talks to whom first, and merging twice changes nothing. A cell is alarmed when its last alarm is newer than its last verification.
- Links: 3D distance ≤ 150 m (TBD), optional random link loss (`comm_drop_prob`, default 0). One exchange per 1 s step, using what neighbours knew before the step, so information relays drone to drone, one hop per step.
- Teammate states (position, altitude, battery, time heard) are relayed the same way; the newest report wins.
- Bandwidth is not modelled: a full map is 3 × 1600 timestamps (~20 kB), well within Wi-Fi/mesh links at 1 Hz. If needed later, sending only cells changed since the last contact makes it much smaller.

## Actor observation (817 values for 3 UAVs)
| Part | Size | Content |
|---|---|---|
| Own | 8 | x, y, h, speed, battery, mode (mission / returning / swapping) |
| Local window | 11×11×5 = 605 | screened age, verified age, alarm, zone weight, valid cell; 110 m wide, larger than the 84 m screening footprint |
| Coarse site map | 8×8×3 = 192 | block means (50 m) of the two ages and the alarm share: where the stale areas are, far away |
| Teammates | 6 × (N−1) | dx, dy, h, battery, staleness, in range now |

Only the teammate part grows with team size (+6 per UAV), so the same shared actor network can run 3, 4 or 6 UAVs if the teammate part is padded to the largest team.

## Critic state (8024 values)
Ground-truth maps (two ages, alarms, weights, active events; 5 × 40 × 40) + every UAV's own part. Seeing hidden events is allowed for the critic (CTDE), never for actors.

## First observation (scripted demo, 4 seeds × 600 s)
| Radio range | Map error (mean, s) | Alarms the responder knows |
|---|---|---|
| unlimited | 0.0 | 100 % |
| 150 m | 32 | 80 % |
| 100 m | 79 | 58 % |
| 60 m | 163 | 32 % |

Unlimited range reproduces the ground truth exactly (a correctness check). At 150 m, a fifth of open alarms never reach the responder; a learned policy can respond by staying closer to teammates or flying to share news.

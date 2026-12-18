# Macro-actions (Task 7a)

Code: `envs/ceps/actions.py`, `envs/ceps/uav.py` (kinematics moved out of the viewer so env, viewer and baselines fly the same model).

## Action menu (13 discrete actions)
| Id | Action | Plan | Typical duration |
|---|---|---|---|
| 0 | STAY | hold at 60 m for 5 s | 5 s |
| 1–8 | MOVE_N … MOVE_NW | fly to the neighbouring 50 m block at 60 m | 5 s (straight), 8 s (diagonal) |
| 9–11 | VERIFY_0…2 | fly at 60 m to the k-th nearest alarm in the UAV's own belief, descend to 20 m, hover 6 s, climb to 60 m | ~32 s + transit |
| 12 | RETURN_HOME | fly home, land, swap battery (120 s), take off | transit + ~140 s |

Why this menu:
- **50 m steps** match the 8×8 coarse observation blocks, so "where to go" and "what I see" use the same scale.
- **All transit at 60 m**: moving always screens; only VERIFY goes low, so the screen-vs-verify choice is one explicit decision, not a by-product of altitude control.
- **VERIFY by slot (nearest first)**, not by absolute cell: the action space stays small and the same for any map size; the slot's target appears in the local window or coarse map.
- **Hover 6 s at 20 m** gives ≥ 3 valid L1 frames (dwell ≥ 3 s), i.e. three detection tries at P_d ≈ 0.93.

## Masks
- MOVE: target inside the site and straight path clear of no-fly cells.
- VERIFY_k: at least k+1 known alarms and a clear straight path. An alarm behind a no-fly zone becomes reachable after a MOVE; the policy learns the detour.
- RETURN_HOME: only at or below 50 % charge (TBD), so exploration does not waste whole minutes on early trips home. If the policy waits too long, the reserve rule forces the same trip and that counts as the battery cost (see reward_and_env.md).
- STAY is always allowed. While returning or swapping, STAY is the only allowed action and is ignored: the reserve rule (Task 5) is in control.

## Semi-MDP
A UAV decides only when its macro ends; durations differ, so Task 7b discounts each decision by γ^duration and accumulates reward over the macro. A VERIFY whose alarm is cleared in the UAV's belief (a teammate verified it) before the descent starts is aborted, so no time is wasted flying to a solved alarm.

## Kinematics fix found by the tests
Reaching a waypoint used to cost one extra 1 s step before the next one started. Every MOVE was 6 s instead of 5 s. Fixed: a waypoint with no hover advances in the step it is reached.

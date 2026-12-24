# Reward, constraints and the training interface (Task 7b)

Code: `envs/ceps/sim.py` (world tick, reward, costs), `envs/ceps/env.py` (semi-MDP interface), `experiments/random_rollout.py` (smoke test).

## Reward (proposal Sec. 5), per second, shared by the team
r_t = − Σ_c w_c [β·Ãˢ_c + (1−β)(1 + κ·α_c)·Ãᵛ_c] / Σ_c w_c  +  r_conf · Σ_e w_e / w_max
- Ã = age / A_max, so the age part lies in [−(β + (1−β)(1+κ)), 0] = [−2.4, 0] with β = 0.3, κ = 2. Dividing by Σ w keeps the scale independent of grid size.
- r_conf = 5 per confirmed true event, scaled by its zone weight (gate/substation 5, buffer 1.7). With a typical age penalty of ~0.7 per second (random policy), a gate confirmation is worth ~7 s of it and a buffer one ~2 s: enough to be felt, small enough that the policy does not ignore freshness to hunt events. TBD; tune once a policy trains.
- False alarms are not penalised directly: a VERIFY on a false alarm costs time and energy and yields no r_conf, which is the trade-off to learn.

## Constraints (MAPPO-Lagrangian)
| Cost | Per UAV | Constraint |
|---|---|---|
| g_bat | 1 each time the reserve rule takes over (forced return: the policy did not choose RETURN_HOME in time) | E[g_bat] ≤ 0.01 per team episode (`bat_budget`; was 0 until trial 10, see `battery_budget.md`) |
| g_cmp | 1 per second L1 runs, i.e. airborne at h ≤ h_v = 25 m | E[g_cmp] ≤ b_cmp = 0.05 (placeholder) |

Why these definitions (first version had both constraints inactive):
- *Below-reserve seconds* were always 0 because the reserve rule rescues every time, so a multiplier on them never moves. *Every return* cannot be the cost either: a UAV starting at 35 % must go home within 10 min whatever it does, so E[g] ≤ 0 would be infeasible and the multiplier would grow without bound. Counting only **interventions** is feasible (returning a bit earlier always avoids it) and makes the policy plan its energy. This is the shield-with-intervention-cost pattern from safe RL; the count is also the proposal's "shield interventions" metric.
- *Valid L1 frames only* gave at most 9 % duty even for an always-verify policy, below the old 30 % budget. L1 actually runs whenever the UAV is low (YOLO is already on during the low part of the descent and climb), so g_cmp and the Jetson's L1 power now both use h ≤ h_v.

Measured (20 episodes each):

| Policy | L1 duty | Forced returns / episode | Chosen returns / episode |
|---|---|---|---|
| random, 13 actions | 0.11 | 0 | 2.3 |
| random, never RETURN | 0.11 | 0.75 | 0 |
| always verify, never RETURN | 0.17 | 0.85 | 0 |
| always verify, RETURN when offered | 0.15 | 0 | 2.7 |

b_cmp = 0.05 allows ~30 s of L1 per UAV per episode, i.e. about three close looks, against ~20 false alarms and ~6 events: the team must choose which alarms to look at. 0.05 is a placeholder; Phase 1 sets it from the Jetson's measured power/thermal limit. Seconds below the reserve are still logged and stay 0.

## Semi-MDP interface
- Agents decide asynchronously, only when their macro-action ends (MacDec-POMDP). `step(actions)` uses the entries of ready agents, then advances 1 s ticks until someone is ready again or the episode ends.
- Each agent receives, at its next decision: discounted team reward R = Σ γ^k r, discounted costs, and the duration τ. The learner bootstraps with γ^τ·V(s'). γ = 0.995 per second (~200 s horizon) because a VERIFY lasts ~40 s.
- Agents that are returning/swapping are not ready; their window grows to include the forced return.
- Episode: 600 s time limit (truncation), all agents ready at the end.
- Checked by a test: with γ = 1 the agents' windows tile the episode exactly and their sums equal the per-second reward total.

## Start state
Mid-operation: random ages, random battery charge (35–100 %), UAVs at random flyable cells at 60 m (`random_start`). Home start is available for evaluation.

## Fix found here
The return-energy estimate assumed the UAV was already at transit altitude. A UAV turning back from 20 m first climbs 40 m (~1.3 % battery), so it could land below the reserve. The estimate now includes that climb, as PX4 RTL also climbs to its return altitude first.

## Speed
Random masked policy: 600 s episode in ~0.27 s on one CPU core (~2,200× real time), ~140 decisions per episode. Vectorising across episodes (PyTorch, Phase 2) is only needed if training is too slow at this rate.

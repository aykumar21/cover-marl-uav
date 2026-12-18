# Reward, constraints and the training interface (Task 7b)

Code: `envs/ceps/sim.py` (world tick, reward, costs), `envs/ceps/env.py` (semi-MDP interface), `experiments/random_rollout.py` (smoke test).

## Reward (proposal Sec. 5), per second, shared by the team
r_t = − Σ_c w_c [β·Ãˢ_c + (1−β)(1 + κ·α_c)·Ãᵛ_c] / Σ_c w_c  +  r_conf · Σ_e w_e / w_max
- Ã = age / A_max, so the age part lies in [−(β + (1−β)(1+κ)), 0] = [−2.4, 0] with β = 0.3, κ = 2. Dividing by Σ w keeps the scale independent of grid size.
- r_conf = 5 per confirmed true event, scaled by its zone weight (gate/substation 5, buffer 1.7). With a typical age penalty of ~0.7 per second (random policy), a gate confirmation is worth ~7 s of it and a buffer one ~2 s: enough to be felt, small enough that the policy does not ignore freshness to hunt events. TBD; tune once a policy trains.
- False alarms are not penalised directly: a VERIFY on a false alarm costs time and energy and yields no r_conf, which is the trade-off to learn.

## Constraints (MAPPO-Lagrangian)
| Cost | Per UAV per second | Constraint |
|---|---|---|
| g_bat | 1 if airborne below the 10 % reserve | E[g_bat] ≤ 0 |
| g_cmp | 1 while running L1 (valid look) | E[g_cmp] ≤ b_cmp = 0.3 (TBD) |

The reserve rule (Task 5) acts as a safety layer, so g_bat stays at 0 in practice (random policies: 0 s below reserve in 40 episodes after the fix below). Two options for the thesis: keep g_bat as specified (the multiplier then stays inactive, and the rule is the guarantee), or replace it by the number of forced returns, so the policy learns to plan its energy instead of being rescued. Decide when training starts; the proposal already lists shield interventions as a metric.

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

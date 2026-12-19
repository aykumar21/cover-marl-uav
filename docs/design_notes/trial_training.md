# CPU trial training (2026-12-19)

Code: `cover/mappo_lagrangian.py` (MAPPO-Lagrangian, written directly on `CEPSEnv`), `experiments/train.py`, `experiments/plot_training.py`; trained actor evaluated with `experiments/evaluate.py`.
Run: 240 iterations × 8 episodes = 1,920 episodes, 454,821 decisions, 22 min on 2 CPU cores (placeholder detection curves; development only, not a thesis result).

![curves](../trial_training_curves.png)

## Held-out evaluation (30 seeds, IQM, greedy actor)
| | SSP | Auction | Trial actor |
|---|---|---|---|
| screened AoI (s) | 202 | 179 | **167** |
| critical verified AoI (s) | 531 | **479** | 551 |
| confirmed rate | 0.42 | **0.47** | 0.00 |
| L1 duty (budget 0.05) | **0.03** | 0.11 | 0.01 |
| forced returns / episode | 0 | 0 | 0.50 |
| episode return | −443 | **−413** | −441 |

## What worked
- Pipeline end to end: asynchronous macro-actions, semi-MDP GAE (γ^τ), centralised critic with reward + 2 cost heads, PPO, dual ascent. No crashes, ~0.7 s per episode including learning.
- **Compute constraint learned**: L1 duty 0.15 → at the 0.05 budget within ~300 episodes; λ_cmp switches on whenever duty exceeds the budget and back off below it.
- Return improved (≈ −435 → −415), close to the auction baseline; screening became the best of all methods.

## What did not, and why
1. **The reward does not pay for looking closer.** The policy raises return by screening, while confirmations fall to ~0.1–0.2 during training and 0 for the greedy actor. Cause: the verified-age term is saturated (Task 8 finding), most alarms are false (~20 vs ~6 real), and r_conf = 5 × w/3 is small against ~33 s away from screening plus λ_cmp. Learning confirms the Task 8 analysis: this needs a reward decision, not more training.
2. **Battery constraint not learned** (λ_bat at its cap 10, ~0.5 forced returns per episode). The forced return is charged to whatever macro was running when the rule fired, often unrelated to the real cause (not returning several decisions earlier); and the actor has to infer its energy margin from SoC and position.
3. **Greedy vs sampled**: the stochastic training policy keeps L1 ≈ 0.04 and some confirmations; argmax collapses to the most common action (screening).
4. Scale: ~0.5 M decisions is a few % of a normal run; no hyperparameter tuning.

## Fixes before server runs (proposed)
- Reward: make verification of *real* threats worth it: larger r_conf, and/or move the (1−β)·Ãᵛ weight to alarmed and critical cells (Task 8 option 2).
- Observation: add the energy margin to the forced-return threshold and time to home as explicit features; optionally a shaped penalty that rises as the margin shrinks.
- Evaluate both greedy and sampled policies.
- Domain-randomised detection curves from the start (perception Track B).


---

# Trial 2 (same budget: 240 × 8 episodes, 22 min)

Changes after trial 1:
1. **Reward**: verified term weighted by m_c (1 on critical or alarmed cells, `verified_quiet_weight` = 0.1 elsewhere), each age term normalised by its own weight sum; `conf_reward` 5 → 20. With `verified_quiet_weight = 1` the proposal's original formula is recovered (test).
2. **Observation**: own state + energy margin before the reserve rule fires (0 exactly at the trigger) + time to home (obs 940, state 8030).
3. **Evaluation**: greedy and sampled policies.
4. **Domain randomisation** during training: L0/L1 p50 × U(0.75, 1.25), false-alarm × logU(1/2, 2), own RNG stream so the rest of the episode is unchanged.

Baseline returns under the new reward (behaviour unchanged): auction −373, lawnmower −380, random −408, SSP −433.

![trial 2](../trial2_training_curves.png)

| 30 held-out seeds (IQM) | Trial 1 greedy | Trial 2 greedy | Trial 2 sampled | SSP |
|---|---|---|---|---|
| confirmed rate | 0.00 | 0.12 | 0.29 | **0.42** |
| missed-event rate | 0.99 | 0.75 | 0.47 | **0.36** |
| screened AoI (s) | 167 | 139 | **125** | 202 |
| critical verified AoI (s) | 551 | 538 | **531** | 531 |
| L1 duty (budget 0.05) | 0.01 | 0.04 | 0.07 | 0.03 |
| forced returns / episode | 0.50 | 0.44 | 0.56 | **0** |

Reading: the reward fixes work in the intended direction (confirmations up, screening best of all methods, return still rising at the end: −460 → −395, above SSP), but confirmations oscillate with λ_cmp (dual step too large) and forced returns did not move.

## Diagnosis of the battery constraint
- Ablation with the battery multiplier off (`constraints=cmp`, 120 iterations): forced returns identical (0.48–0.61 vs 0.49–0.56), return slightly worse. The multiplier neither helped nor diluted the reward.
- Trained actor, 20 held-out episodes: RETURN_HOME offered in 1,608 decisions, chosen **once**; P(RETURN) ≤ 0.001 even at margin ≤ 0.02.
- Cause: **exploration collapse.** Early, a near-random policy picks RETURN ~1/14 of the time whenever it is offered (≤ 50 % charge); most such trips are premature (> 2 min away) while λ_bat ≈ 0, so RETURN gets a strongly negative advantage and its probability goes to ~0 before the battery cost matters. Later the action is never sampled, so its value is never re-learned.
- Where UAVs are caught: the macro running at forced returns was VERIFY_0 in 19 of 42 cases, i.e. a long trip started with too little energy.

## Proposed fixes for trial 3
1. Offer RETURN_HOME only inside an energy band (margin ≤ ~0.08 instead of charge ≤ 50 %): no premature trips to learn from, and when offered it is nearly always the right choice. The learnable part of the battery constraint is then "do not start a long VERIFY with a thin margin".
2. Dual step for the compute multiplier 5 → 1 (or a PID Lagrangian) to damp the oscillation.


---

# Trial 3 (same budget: 240 × 8 episodes, 21 min)

Changes after trial 2:
1. RETURN_HOME offered when the energy margin before a forced return is ≤ `return_band` = 0.08 (was: charge ≤ 50 %). The margin is computed by one function (`energy.energy_margin`) shared by the mask, the observation and the reserve rule. Baselines still never get forced.
2. Dual step for λ_cmp 5 → 1.

![trial 3](../trial3_training_curves.png)

| 30 held-out seeds (IQM) | SSP | Trial 2 sampled | Trial 3 greedy | Trial 3 sampled |
|---|---|---|---|---|
| forced returns / episode | 0 | 0.56 | 0.12 | **0.00** |
| L1 duty (budget 0.05) | 0.03 | 0.07 | 0.03 | 0.05 |
| screened AoI (s) | 202 | 125 | 114 | **110** |
| critical verified AoI (s) | 531 | 531 | 532 | **527** |
| confirmed rate | **0.42** | 0.29 | 0.05 | 0.14 |
| missed-event rate | **0.36** | 0.47 | 0.86 | 0.72 |
| episode return | −433 | −407 | −419 | **−406** |

RETURN_HOME, sampled policy, 15 held-out episodes: offered 106 times, chosen 10 (mean P = 0.07). It is no longer suppressed, and together with avoiding long trips on thin margins this removes forced returns.

## Reading
- **Battery constraint: fixed.** Forced returns 0.5 → 0 (sampled), both constraints are now met by the sampled policy, and screening is far better than every baseline.
- **Oscillation: slowed, not removed.** λ_cmp now swings with a ~450-episode period; L1 duty and confirmations follow it. Plain dual ascent does this; a PID Lagrangian (Stooke, Achiam & Abbeel, ICML 2020) adds the damping term.
- **Reward ranks methods differently from the headline metrics.** Within the compute budget, the trained policy has a higher return than SSP (−406 vs −433) while confirming a third as many events (0.14 vs 0.42). So the reward, as tuned, prefers "screen everything, rarely confirm" over SSP's selective confirmation. A policy optimising it will not win H1 on confirmation latency / missed events, however long it trains. Options: (a) a ground-truth *threat-exposure* term in the reward, −Σ_{active unconfirmed events} w_e / w_max per second (dense, uses privileged information only in training, aligned with latency and missed-event metrics); (b) larger r_conf; (c) warm-start the actor by imitating SSP, then fine-tune with RL.


---

# Reward-ranking check and trial 4 (same budget, 23 min)

## Reward-ranking check (`experiments/reward_check.py`, 20 held-out seeds)
Rule policies behave the same under any reward, so their episodes' reward components (age penalty, confirmation bonus, threat exposure) are recorded once and re-weighted offline.

| threat_weight | SSP − screen-only | SSP − trial-3 policy |
|---|---|---|
| 0 | +57 | **−17** |
| 0.25 | +165 | +37 |
| **0.5** | +271 | **+90** |
| 1.0 | +487 | +200 |

Correction to the trial-3 reading: even without the threat term the reward ranks SSP above a policy that never verifies. What it under-valued was confirming *relative to screening*: the trial-3 policy screens far better (108 s vs 199 s) and confirms a little, which outscored SSP. threat_weight = 0.5 is the smallest round value at which SSP clearly out-ranks it, while the exposure part (~230 per episode for SSP) stays below the age penalty (~430).

## Trial 4 changes
1. Threat-exposure term: −0.5 · Σ_{active unconfirmed real events} w_e / w_max per second (ground truth, training only).
2. PID Lagrangian (Stooke et al. 2020): Ki = old dual step, Kp = 10 (compute) / 5 (battery), cost EMA 0.7.

![trial 4](../trial4_training_curves.png)

| 30 held-out seeds (IQM) | SSP | Trial 4 greedy | Trial 4 sampled |
|---|---|---|---|
| episode return (threat 0.5) | **−621** | −840 | −704 |
| confirmed rate | **0.42** | 0.00 | 0.12 |
| missed-event rate | **0.36** | 1.00 | 0.75 |
| L1 duty (budget 0.05) | 0.03 | 0.00 | 0.06 |
| forced returns / episode | **0** | 0.31 | 0.44 |

**Gate 3 failed.** The reward now ranks SSP first (as intended), but the policy does not improve under it: the return is flat for the whole run. The PID terms did damp the L1-duty swings (0.03–0.07 instead of 0.01–0.08); forced returns are noisy (λ_bat at its cap again).

## Root cause: the policy cannot see the alarms it chooses between
VERIFY_k targets the k-th nearest alarm in the UAV's belief, but the actor sees alarms only as pixels of its 11 × 11 (110 m) local window. Measured over 10 episodes: **72 % of VERIFY-slot targets are outside the window**, and so are 72 % of the *repeated* alarms (the ones SSP verifies). SSP decides per candidate from exactly that evidence (repeated? am I the closest UAV?); the actor cannot. This also explains why no reward change raised confirmations, and it would defeat an SSP-imitation warm start too (the imitated decisions depend on unobserved inputs).

## Fix for trial 5 (last CPU trial)
Target-centric slot features in the actor observation: for each VERIFY slot k, [present, dx, dy, travel time, repeated-alarm flag, zone weight, alarm age, a closer teammate is known]. The action menu stays the same; slot k's features describe exactly the target that VERIFY_k flies to.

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


---

# Trial 5 (last CPU trial; same budget, 29 min)

Change: target-centric slot features in the actor observation (obs 964): for each VERIFY slot k, [present, dx, dy, travel time, repeated alarm, zone weight, alarm age, a recently heard teammate is closer], computed by the same `nearest_alarms()` call as the action.

![trial 5](../trial5_training_curves.png)

| 30 held-out seeds (IQM, sampled) | SSP | T2 | T3 | T4 | **T5** |
|---|---|---|---|---|---|
| confirmed rate | 0.42 [0.34, 0.50] | 0.29 | 0.14 | 0.12 | **0.35** [0.29, 0.43] |
| missed-event rate | 0.36 [0.25, 0.45] | 0.47 | 0.72 | 0.75 | **0.41** [0.31, 0.52] |
| forced returns / episode | 0 | 0.56 | **0.00** | 0.44 | 0.38 [0.06, 0.69] |
| L1 duty (budget 0.05) | 0.03 | 0.07 | 0.05 | 0.06 | 0.07 |
| screened AoI (s) | 202 | 125 | 110 | 157 | 228 |
| return (threat 0.5) | −621 | | | −704 | −693 |

Training curve: confirmed rate 0.15 → 0.25 (first vs last 40 iterations), return −786 → −757; trial 4 under the same reward: 0.15 → 0.16, −771 → −781. Greedy (argmax) evaluation still collapses (0.06 confirmed): the policy is far from converged, so evaluation should use the stochastic policy until full-length runs.

## Gates
1. Forced returns ≈ 0: **fail** (0.38; λ_bat sits at its cap of 10 from ~1000 episodes on).
2. L1 duty near the budget without large swings: **partial** (training mean ≈ 0.05, swings damped; sampled evaluation 0.07).
3. Confirmations above trial 2 (0.29) and rising: **pass** (0.35, rising during training).

## Conclusion of the CPU trials
The decisive blocker (actor blind to the VERIFY targets) is fixed: with slot features, verification is learned, and the sampled policy is within SSP's confidence interval on confirmations and missed events after ~2 % of a normal run. CPU trials stop here, as planned. Carried to the server:
- Battery: λ_bat saturating at its cap means the cap (or the battery cost scale) is too small for the constraint to bind against the threat term; raise `lambda_max` / `cost_scale` for the battery and include it in the first sweep.
- Report stochastic and greedy policies until runs converge.
- Full-length runs, 5 seeds, parallel environments, hyperparameter sweep (Task 9).

## Design changes that came out of trials 1–5 (all kept)
| Trial | Finding | Change |
|---|---|---|
| 1 | Reward did not pay for looking closer | verified term focused on critical/alarmed cells; r_conf 5 → 20 |
| 1 | Energy margin had to be inferred | margin + time-to-home features |
| 2 | RETURN_HOME exploration collapse | offered only inside an energy band |
| 2 | Dual oscillation | smaller step, then PID Lagrangian |
| 3 | Reward ranked "screen well, rarely confirm" above SSP | threat-exposure term (weight from reward_check) |
| 4 | 72 % of VERIFY targets invisible to the actor | slot features |


---

# Trial 6: hybrid CoVeR (SSP advice + kickstarting), vs trial 5 at equal budget (31 min)

Only change from trial 5: (A) SSP's recommended action as a one-hot actor input (obs + 14), (B) kickstarting loss −β·log π(a_SSP | o), β = 1 → 0 linearly over the first 120 of 240 iterations (Schmitt et al. 2018); the second half is pure MAPPO-Lagrangian. SSP was made stateless (its refresh timer reads the UAV's true last L1 time) so it can advise without side effects; its baseline results are unchanged (confirmed 0.42, missed 0.36, L1 0.03, latency 56 s).

![trial 6](../trial6_training_curves.png)

Training, trial 5 → trial 6 (means per 30 iterations):

| iterations | β | agree with SSP | confirmed T5 / T6 | forced T5 / T6 | return T5 / T6 |
|---|---|---|---|---|---|
| 0–30 | 0.88 | 0.60 | 0.17 / 0.45 | 0.17 / 0.13 | −771 / −615 |
| 60–90 | 0.38 | 0.99 | 0.13 / 0.46 | 0.11 / 0.03 | −776 / −615 |
| 120–150 | 0 | 0.68 | 0.20 / 0.53 | 0.17 / 0.15 | −776 / −591 |
| 210–240 | 0 | 0.55 | 0.29 / **0.59** | 0.29 / 0.25 | −737 / **−581** |

Three phases: (1) the policy becomes a near-copy of SSP (entropy → ~0, 99 % agreement); (2) at β = 0 entropy recovers to ~1.2 and agreement falls to 55 %; (3) confirmations and return keep improving past SSP, while forced returns reappear (~0.2, λ_bat back at its cap).

## Held-out evaluation (30 seeds, IQM [95 % bootstrap CI])
| | SSP | T5 sampled | **T6 sampled** | T6 greedy |
|---|---|---|---|---|
| confirmed rate | 0.42 [0.34, 0.50] | 0.29 | **0.51** [0.44, 0.57] | 0.52 [0.42, 0.62] |
| missed-event rate | 0.36 [0.25, 0.44] | 0.52 | **0.16** [0.05, 0.30] | 0.17 [0.06, 0.32] |
| screened AoI (s) | 202 [187, 220] | 227 | **140** [134, 148] | 170 |
| critical verified AoI (s) | 531 [528, 534] | 536 | 525 [519, 531] | 540 |
| confirmation latency (s) | **56** [42, 76] | 112 | 71 [59, 89] | 62 |
| L1 duty (budget 0.05) | 0.03 | 0.07 | 0.05 | **0.02** |
| forced returns / episode | **0** | 0.25 | **0.00** [0.00, 0.06] | 0.25 |
| team energy (kJ) | **254** | 285 | 271 | 263 |
| return (threat 0.5) | −621 [−670, −580] | −686 | **−555** [−592, −523] | −573 |

## Reading
- The hybrid beats SSP on confirmations (+21 %), missed events (−56 %), screened AoI (−31 %) and return, within both constraints (sampled policy). After the teacher was switched off, the policy moved away from SSP (55 % agreement) *and* improved, so the gain is not SSP plus noise.
- It is worse than SSP on confirmation latency (71 vs 56 s; CIs overlap) and energy (+7 %). Part of the latency difference is selection: the hybrid confirms more events, including later-detected ones, which raises the mean over confirmed events. To be checked with a latency metric that charges missed events (e.g. time-to-confirm with misses at the event duration).
- Greedy evaluation no longer collapses (0.52 confirmed), unlike trials 1–5.
- Battery: forced returns return once the teacher fades (training 0.25, greedy 0.25, sampled 0.00 with a wide CI). Same open item as trial 5: λ_bat saturates at its cap.

## Caveats
One training seed; ~2 % of a normal run; placeholder detection curves; CIs are over evaluation episodes, not training seeds; several metrics compared without multiple-comparison correction. This is evidence that the hybrid is worth carrying to the server as a method, not a thesis result.


---

# Trial 7: trial 6 repeated on the server with the parallel trainer (5 min)

Same settings, training seed and budget as trial 6 (240 × 8 episodes). Intended differences: actions are sampled from per-episode random streams, and the update runs on the GPU (Task 9a, `parallel_training.md`). So this is a repeat of trial 6 with different randomness, not a new method.

![trial 7](../trial7_training_curves.png)

| iterations | β | agree with SSP | confirmed | forced | return | λ_bat |
|---|---|---|---|---|---|---|
| 0–30 | 0.88 | 0.59 | 0.43 | 0.15 | −635 | 1.4 |
| 60–90 | 0.38 | 0.98 | 0.46 | 0.01 | −613 | 1.9 |
| 120–150 | 0 | 0.63 | 0.57 | 0.20 | −590 | 3.3 |
| 210–240 | 0 | 0.55 | 0.54 | 0.21 | −629 | 8.6 |

## Evaluation (30 seeds, IQM [95 % bootstrap CI], sampled policy)
| | SSP | T6 | **T7** |
|---|---|---|---|
| confirmed rate | 0.42 [0.34, 0.50] | 0.51 [0.44, 0.57] | 0.46 [0.36, 0.56] |
| missed-event rate | 0.36 [0.25, 0.44] | 0.16 [0.05, 0.30] | 0.22 [0.12, 0.35] |
| screened AoI (s) | 202 [187, 220] | 140 [134, 148] | **154** [144, 165] |
| critical verified AoI (s) | **531** [528, 534] | 525 [519, 531] | 537 [533, 541] |
| confirmation latency (s) | **56** [42, 76] | 71 [59, 89] | 87 [74, 104] |
| L1 duty (budget 0.05) | 0.03 | 0.05 | 0.04 |
| forced returns / episode | 0 | 0.00 | 0.00 |
| team energy (kJ) | **254** [250, 257] | 271 | 261 [257, 264] |
| return (threat 0.5) | −621 [−670, −580] | −555 [−592, −523] | −606 [−640, −565] |

## Reading
- **Weaker than trial 6.** Only the screened-AoI gain over SSP (−24 %) is clear. Missed events look better but the CIs overlap; confirmations and return show no clear difference. Latency (+56 %), critical verified AoI and energy (+3 %) are worse than SSP.
- The training pattern of trial 6 repeats (copy SSP, then move away from it), but the return does not keep improving: −590 just after the teacher is off, −629 at the end.
- Two runs with the same settings differ by as much as the claimed gain on confirmations. The size of the gain needs several training seeds; trial 6 should not be quoted alone.
- Battery: forced returns stay near 0.2 in training after the teacher fades and λ_bat climbs to 9.6, close to its cap of 10.
- SSP's scores are identical to the trial 6 table, so Task 9a did not change the simulator or the metrics.

## The evaluation seeds were also training seeds (trials with 240 × 8 episodes, including 5, 6 and 7)
Training uses environment seeds 0–1919 and evaluation 1000–1029, so the evaluation episodes above are **not held out**, although earlier sections call them so. Each was seen once in training (with randomised detection parameters), so the effect is probably small, but it has not been measured. Fixed after trial 7: training seeds now start at 1,000,000 (`train_seed_offset`), so later runs are evaluated on held-out seeds. Trials 1–7 were not rerun. SSP does not learn and is not affected.

## Caveats
As for trial 6: one training seed, ~2 % of a full run, placeholder detection curves, CIs over evaluation episodes only, several metrics compared without correction.


---

# Trial 8: hybrid with 5 training seeds, first held-out evaluation (12 min)

Same settings as trials 6 and 7, training seeds 0–4, run with `experiments.launch` at commit `14032f0`. Training episodes no longer overlap the evaluation ones. 100 held-out episodes per policy (1000–1099), sampled policy, `experiments.compare`: IQM [95 % CI over training seeds and episodes], differences paired by episode.

| | SSP | Hybrid | Hybrid − SSP | per training seed |
|---|---|---|---|---|
| confirmed rate | 0.44 [0.40, 0.48] | **0.56** [0.52, 0.60] | +0.12 [+0.07, +0.17] | 0.52 0.61 0.55 0.55 0.57 |
| missed-event rate | 0.32 [0.24, 0.37] | **0.17** [0.11, 0.23] | −0.15 [−0.22, −0.06] | 0.20 0.10 0.24 0.16 0.15 |
| screened AoI (s) | 202 [194, 212] | **156** [143, 165] | −46 [−62, −35] | 161 132 168 157 158 |
| critical verified AoI (s) | 531 [529, 533] | 527 [520, 532] | −4 [−12, +1] | 525 534 530 514 528 |
| confirmation latency (s) | **59** [48, 72] | 80 [73, 87] | +21 [+7, +33] | 77 83 75 85 79 |
| team energy (kJ) | **253** [252, 255] | 270 [266, 275] | +16 [+12, +21] | 271 263 268 278 272 |
| return (threat 0.5) | −596 [−616, −578] | **−566** [−583, −550] | +30 [+11, +50] | −573 −555 −574 −565 −563 |
| L1 duty, mean (budget 0.05) | 0.03 | 0.05 | | 0.05 0.04 0.04 **0.07** 0.05 |
| forced returns / episode, **mean** | **0.00** | 0.38 | | 0.30 0.31 0.41 0.39 0.49 |
| episodes with a forced return | **0 %** | 35 % | | 29 % 29 % 38 % 36 % 45 % |

## Reading
- **The gain on detection holds up:** all 5 training runs beat SSP on confirmations, missed events, screened AoI and return, and the intervals exclude zero.
- **The battery constraint is not met.** About a third of the episodes contain a forced return, in every run; SSP has none. The hybrid is therefore not yet a fair win: part of its gain may come from flying closer to the battery limit. One run (seed 3) also exceeds the L1 budget.
- **IQM hid this.** It drops the highest quarter of episodes, so rare violations vanish. Constraint metrics should be read as means; the "0.00 forced returns" of trials 6 and 7 are IQMs and do not show that the constraint was met.
- In training, forced returns rise after the teacher fades (0.02 → 0.27) while λ_bat climbs to 7.5–10 without stopping them.
- Return peaks around iterations 120–150 (−577) and is lower at the end (−597).
- Worse than SSP on latency (+21 s, partly because it confirms more events) and energy (+6 %). Critical verified AoI shows no clear difference.

## Caveats
~2 % of a full run; placeholder detection curves; 5 training seeds, so the intervals are probably somewhat too narrow; several metrics compared without correction.


---

# Trial 9: battery penalty sweep (Task 9d, 15 runs, 35 min)

Hybrid, 240 × 8 episodes, training seeds 0–2 per setting. `fast` = the battery multiplier reacts 5× faster (`eta_bat` 5, `kp_bat` 25). The number is its cap (`lambda_max`). `fade` = share of training over which the teacher fades (`kickstart_frac`, otherwise 0.5). `current` reuses trial 8, seeds 0–2.

Why the cap could matter: a forced return costs λ × 0.1, so 1.0 at λ = 10, about as much as one ordinary decision (0.3–2.5).

Rule fixed before the results: mean forced returns closest to 0 with mean L1 duty within 0.05, then best detection. **100 validation episodes (50,000+)**, not the test episodes.

| | mean forced returns | episodes with one | mean L1 duty | confirmed rate | missed rate | return |
|---|---|---|---|---|---|---|
| SSP | 0.000 | 0 % | 0.029 | 0.42 | 0.36 | −604 |
| current | 0.433 | 37 % | 0.044 | 0.59 | 0.18 | −571 |
| fast10 | 0.217 | 20 % | 0.048 | 0.56 | 0.16 | −577 |
| **fast30** | **0.003** | **0.3 %** | **0.046** | 0.51 [0.45, 0.59] | 0.18 [0.13, 0.25] | −582 |
| fast100 | 0.037 | 4 % | 0.053 | 0.54 | 0.18 | −578 |
| fast100-fade25 | 0.060 | 6 % | 0.055 | 0.59 | 0.17 | −562 |
| fast100-fade75 | 0.167 | 14 % | 0.045 | 0.54 | 0.17 | −579 |

(means for the constraints, IQM for the rest)

## Reading
- **fast30 is chosen by the rule:** one forced return in 300 episodes, L1 duty within budget.
- Both changes are needed: the faster penalty with the old cap (fast10) only halves the forced returns.
- **The constraint costs some detection:** confirmed rate 0.59 → 0.51, lower in all 3 training seeds. Missed events do not change (0.18). Against SSP the gain on confirmations remains, +0.10 [+0.02, +0.19]; on return it is no longer clear, +22 [−5, +49].
- **fast30 and fast100 are not separated.** For seeds 1 and 2 the multiplier stayed below 30, so the runs are identical; the whole difference between them is seed 0.
- A longer teacher (fade75) violates the constraint more; a shorter one (fade25) gives the best return but is slightly over both constraints.
- In training λ_bat was still rising at the end (fast30: 24 on average) and already reached the cap of 30 in seed 0, so full-length runs may be limited by the cap again. Watch this.

## Caveats
3 training seeds; six settings compared, so the winner's numbers are probably a little optimistic. It needs a run with 5 seeds on the test episodes. Defaults in `TrainConfig` are not changed yet. Otherwise as for trial 8.


---

# Trial 10: fast30 with 5 training seeds on the test episodes

Trial 9's chosen setting (`eta_bat=5,kp_bat=25,lambda_max=30`), otherwise as trial 8. Seeds 0–2 are the trial 9 runs, seeds 3–4 are new. The same 100 test episodes as trial 8 (1000–1099).

| | SSP | Trial 8 (old penalty) | **fast30** | fast30 − SSP | fast30 per training seed |
|---|---|---|---|---|---|
| episodes with a forced return | 0 % | 35 % | **0.4 %** (2 of 500) | | 1 0 1 0 0 % |
| L1 duty, mean (budget 0.05) | 0.029 | 0.051 | 0.047 | | 0.048 0.049 0.039 **0.051** 0.047 |
| confirmed rate | 0.44 | 0.56 | 0.51 [0.45, 0.57] | +0.06 [−0.01, +0.14] | 0.49 0.61 0.52 0.46 0.45 |
| missed-event rate | 0.32 | 0.17 | 0.23 [0.16, 0.31] | −0.09 [−0.17, +0.02] | 0.26 0.17 0.15 0.25 0.33 |
| screened AoI (s) | 202 | 156 | **162** [148, 178] | −41 [−57, −23] | 165 149 142 174 187 |
| critical verified AoI (s) | 531 | 527 | 532 [529, 536] | +1 [−3, +5] | 532 532 538 529 530 |
| confirmation latency (s) | **59** | 80 | 77 [69, 86] | +18 [+4, +32] | 90 79 78 72 68 |
| team energy (kJ) | **253** | 270 | 263 [260, 265] | +9 [+7, +11] | 264 263 259 263 264 |
| return (threat 0.5) | −596 | −566 | −591 [−619, −562] | +5 [−25, +38] | −618 −551 −575 −600 −614 |

(means for the constraints, IQM for the rest)

## Reading
- **The battery fix is confirmed.** Forced returns fall from 35 % to 0.4 % of episodes. Mean L1 duty is within budget, although seed 3 is marginally over (0.051).
- **The detection gain over SSP is not confirmed.** Confirmed and missed rates lean the right way, but both intervals include zero. Only screened AoI is clearly better.
- **The two new seeds alone** show almost no gain: confirmed +0.01 [−0.05, +0.08], missed −0.02 [−0.12, +0.08]; screened AoI −21 [−35, −9]. Seeds 0–2, which were used to choose the setting, give +0.10 and −0.13. Two seeds are too few to say whether that is selection or ordinary seed variation.
- **Meeting the constraint costs confirmations:** fast30 − trial 8 = −0.06 [−0.11, −0.00], paired by episode. Part of trial 8's gain therefore probably depended on violating the battery constraint.
- Latency and energy remain worse than SSP.
- λ_bat was still rising at the end in most runs (20–30) and sat at the cap in seed 0.

## Caveats
As for trials 8 and 9. The policy trains without the teacher for only 120 iterations, so this does not show what a longer run would reach. Defaults in `TrainConfig` are not changed.


---

# Trial 11: 1 % battery allowance (short check, 5 seeds)

`bat_budget = 0.01` and a capped integral (`battery_budget.md`), otherwise as trial 10. **300 validation episodes** (50,000+), so the numbers differ from trial 10's test table.

| | SSP | fast30 (trial 10 runs) | **fast30 + 1 % allowance** | − SSP |
|---|---|---|---|---|
| episodes with a forced return | 0 % | 0.5 % | **3.6 %** (11, 0, 25, 18, 0 of 300) | |
| L1 duty, mean (budget 0.05) | 0.030 | 0.048 | 0.047 | |
| confirmed rate | 0.45 | 0.52 | 0.57 [0.54, 0.60] | +0.12 [+0.08, +0.16] |
| missed-event rate | 0.32 | 0.20 | 0.16 [0.11, 0.20] | −0.16 [−0.22, −0.11] |
| screened AoI (s) | 204 | 160 | 144 [135, 153] | −59 [−70, −50] |
| confirmation latency (s) | **54** | 79 | 81 [77, 86] | +27 [+20, +33] |
| team energy (kJ) | **255** | 264 | 266 [263, 269] | +11 [+8, +14] |
| return | −615 | −590 | −574 [−591, −559] | +40 [+21, +60] |

## Reading
- **It fails the rule fixed beforehand** (at most 1 % of episodes): 3.6 %, from 3 of the 5 seeds. L1 duty is within budget.
- λ_bat did not settle: still rising at the end in most seeds, at the cap in seed 1.
- Detection is clearly better than SSP here, but with the battery limit exceeded this is not a fair win.
- fast30 itself is clearly better than SSP on these 300 episodes (confirmed +0.07 [+0.02, +0.12], missed −0.12 [−0.18, −0.06]) while meeting 1 %. The 100 test episodes of trial 10 were inconclusive. Seeds 0–2 were chosen on the first 100 of these validation episodes, so this is slightly optimistic.
- Whether the allowance itself caused the violations is open: fast30's own snapshots violated in 9–11 % of episodes at iterations 125 and 175, so the value at the last iteration is partly luck.


---

# Trial 12: first training with the PX4-like flight model (short check, 5 seeds)

Flight model of `flight_model.md` (1.5 m/s descent), `bat_budget = 0.01`, `eta_bat=5,kp_bat=25,lambda_max=30`, 240 × 8 episodes, training seeds 0–4. 300 validation episodes (50,000+).

**Rule fixed before the results:** forced returns in at most 1 % of episodes, mean L1 duty at most 0.05, and confirmed and missed rates both clearly better than SSP (95 % intervals excluding 0).

| | SSP | Hybrid | Hybrid − SSP | per training seed |
|---|---|---|---|---|
| episodes with a forced return | **0 %** | **11.6 %** | | 6 9 5 0 **38** % |
| L1 duty, mean (budget 0.05) | 0.035 | 0.041 | | 0.041 0.039 **0.059** 0.035 0.033 |
| confirmed rate | 0.40 [0.37, 0.43] | 0.41 [0.37, 0.46] | +0.01 [−0.04, +0.06] | 0.36 0.46 0.45 0.35 0.43 |
| missed-event rate | 0.38 [0.36, 0.42] | 0.31 [0.25, 0.38] | −0.07 [−0.14, +0.00] | 0.35 0.24 0.29 0.42 0.27 |
| screened AoI (s) | 219 [213, 225] | **170** [159, 181] | −48 [−61, −37] | 186 151 178 176 164 |
| critical verified AoI (s) | 534 | 535 | +2 [−4, +6] | 533 538 525 539 539 |
| confirmation latency (s) | **70** [65, 75] | 101 [95, 108] | +31 [+23, +39] | 93 107 97 109 100 |
| team energy (kJ) | 276 | 277 | +1 [−2, +5] | 278 275 284 273 277 |
| return (threat 0.5) | −645 | −644 | +1 [−20, +22] | −655 −634 −620 −669 −642 |

## Reading
- **It fails the rule:** too many forced returns, and no clear gain on confirmed or missed events. Mean L1 duty passes (seed 2 is over).
- **Only screened AoI is clearly better than SSP;** latency is clearly worse.
- λ_bat reached its cap of 30 in all 5 seeds around iterations 150–180 and stayed there, without stopping the forced returns (0.02–0.2 per episode in the last 40 iterations).
- **The forced returns are refusals, not bad luck** (150 episodes per seed, 116 forced returns): RETURN_HOME had been offered before every one of them, at 3 or more decisions in a row in 112 cases. Seed 4 alone caused 79. So the action mask gives enough warning; the policy does not learn from the penalty reliably.

## Possible next step (changes the method, needs Ayush's agreement)
Last-chance mask: when the energy margin falls below a small value, RETURN_HOME is the only allowed action. SSP already has such a rule (`should_return`). The policy still decides whether to go earlier. Hypothesis to test: with λ_bat no longer at its cap, the reward counts for more in the update and detection improves. Price: the battery limit is then kept by a rule, not learned.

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

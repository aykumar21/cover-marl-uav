# Battery constraint: 1 % allowance

Approved by Ayush on 2026-12-24. The constraint is E[forced returns per team episode] ≤ `bat_budget` = 0.01, i.e. about 1 % of episodes; before it was ≤ 0. The value is a choice, not a measurement (`# TBD` in `config.py`).

**Why not 0.** The cost can never be below 0, so the error J − d is never negative and the integral part of λ_bat can only rise: every rare forced return raises the penalty for good. In trial 10 it ended at 20–30 in all 5 runs. In seed 0 the integral had reached 38 behind a cap of 30, so λ would have stayed at the cap for a while even with a negative error.

**What changed**
- d_bat = `bat_budget` / number of UAVs (the cost is counted per UAV).
- The integral is clipped to [0, `lambda_max`] for both constraints (anti-windup).

**It falls slowly.** With `eta_bat=5` and 3 UAVs, an iteration without forced returns lowers λ by 0.017; one forced return in 8 episodes raises it by about 0.2. So 240 iterations can lower it by at most 4, and 1200 by at most 20. This follows from the small allowance: λ balances when the rate is exactly 1 %.

**Alternatives not taken**
- Keep 0: in practice a fixed penalty near its cap.
- A larger allowance (5 %): faster recovery, but hard to defend as a safety limit.
- A leaking integral or a faster falling rate: extra parameters, and λ would no longer balance at the stated budget.

The reserve rule itself is unchanged: a UAV still never runs out of battery. The proposal text must say "at most 1 % of episodes" instead of "never".

**Check fixed before the results (trial 11):** 5 training seeds, 240 iterations, `eta_bat=5,kp_bat=25,lambda_max=30`, on 300 validation episodes next to the trial 10 runs. It passes if at most 1 % of episodes contain a forced return and mean L1 duty is at most 0.05. For the longer run after it, confirmed and missed rates must also both be clearly better than SSP (95 % intervals excluding 0).

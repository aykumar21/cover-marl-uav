"""Reward-ranking check: does the reward rank methods the way the headline metrics do?

A cheap gate before training. Rule policies behave the same under any reward, so each
episode's reward components (age penalty, confirmation bonus, threat exposure) are
recorded once and the return is recomputed for every candidate weight.

Requirement: within the compute budget, the reward must rank a method that confirms
real intruders (SSP) above one that never looks closer (screen-only). Otherwise a
policy maximising the reward will learn not to verify.

Usage (repo root): python -m experiments.reward_check [seeds]
"""

from __future__ import annotations

import sys



from envs.ceps.config import CEPSConfig
from envs.ceps.env import CEPSEnv
from experiments.evaluate import iqm, make_policy, run_episode

METHODS = ["auction_screen_only", "auction_ssp", "auction_always_l1", "lawnmower_always_l1", "random"]
WEIGHTS = [0.0, 0.25, 0.5, 1.0, 2.0]


def collect(seeds: int, cfg: CEPSConfig) -> dict:
    env, out = CEPSEnv(cfg), {}
    for m in METHODS:
        pol = make_policy(m)
        out[m] = [run_episode(env, pol, 1000 + s) for s in range(seeds)]
    return out


def main(seeds: str = "20") -> None:
    cfg = CEPSConfig()
    data = collect(int(seeds), cfg)
    print(f"{'method':22s}{'conf':>6s}{'missed':>8s}{'L1':>7s}" + "".join(f"{'w=' + str(w):>10s}" for w in WEIGHTS))
    for m, eps in data.items():
        row = f"{m:22s}{iqm([e['confirmed_rate'] for e in eps]):6.2f}{iqm([e['missed_rate'] for e in eps]):8.2f}"
        row += f"{iqm([e['l1_duty'] for e in eps]):7.3f}"
        for w in WEIGHTS:
            rets = [-e["return_parts"]["age_penalty"] + cfg.conf_reward * e["return_parts"]["conf_bonus"]
                    - w * e["return_parts"]["exposure"] for e in eps]
            row += f"{iqm(rets):10.1f}"
        print(row)
    print(f"\nwithin budget ({cfg.cmp_budget}): SSP must beat screen-only. Margin (SSP - screen-only):")
    for w in WEIGHTS:
        f = lambda m: iqm([-e["return_parts"]["age_penalty"] + cfg.conf_reward * e["return_parts"]["conf_bonus"]
                           - w * e["return_parts"]["exposure"] for e in data[m]])
        print(f"  threat_weight {w:4}: {f('auction_ssp') - f('auction_screen_only'):+8.1f}")


if __name__ == "__main__":
    main(*sys.argv[1:])

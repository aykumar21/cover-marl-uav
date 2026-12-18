"""Run CEPSEnv with a uniformly random *masked* policy: a smoke test and a
speed check of the training interface (no learning).

Usage (repo root):  python -m experiments.random_rollout [episodes] [seed]
"""

from __future__ import annotations

import sys
import time

import numpy as np

from envs.ceps.env import CEPSEnv


def rollout(env: CEPSEnv, seed: int, rng: np.random.Generator) -> dict:
    obs, info = env.reset(seed)
    decisions, ret, cost = 0, 0.0, np.zeros(2)
    done = False
    while not done:
        acts = np.zeros(env.n_agents, dtype=int)
        for i in np.flatnonzero(info["ready"]):
            acts[i] = rng.choice(np.flatnonzero(info["mask"][i]))
            decisions += 1
        obs, r, c, tau, done, info = env.step(acts)
        ret += r[info["ready"]].sum()
        cost += c[info["ready"]].sum(axis=0)
    s = env.summary()
    s["decisions"] = decisions
    return s


def main(episodes: str = "3", seed: str = "0") -> None:
    env, rng = CEPSEnv(), np.random.default_rng(int(seed))
    for ep in range(int(episodes)):
        t0 = time.perf_counter()
        s = rollout(env, int(seed) + ep, rng)
        dt = time.perf_counter() - t0
        print(f"episode {ep}: {env.sim.t} s simulated in {dt:.2f} s ({env.sim.t / dt:.0f}x real time), "
              f"{s['decisions']} decisions, age penalty {s['mean_age_penalty']}, "
              f"confirmed {s['confirmed']}/{s['events']}, L1 duty {s['l1_duty']}, "
              f"forced returns {s['forced_returns']}, chosen {s['returns_home'] - s['forced_returns']}")


if __name__ == "__main__":
    main(*sys.argv[1:])

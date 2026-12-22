"""Evaluate a policy on CEPS over many seeds; report IQM with 95% bootstrap CIs.

Usage (repo root):
    python -m experiments.evaluate                       # all rule baselines + random, 30 seeds
    python -m experiments.evaluate auction_ssp 50        # one method, 50 seeds
    python -m experiments.evaluate auction_ssp,runs/trial/actor.pt 30   # baseline vs trained (greedy)
    python -m experiments.evaluate runs/trial/actor.pt:sample 30         # trained, sampled actions

Writes results/eval_<method>.json (per-episode metrics) and prints a table.
IQM = mean of the middle 50 % of episodes (robust to outliers); the CI is a
percentile bootstrap over episodes (Agarwal et al., NeurIPS 2021). For learned
methods the same functions are applied over (training seed x episode) runs.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from baselines.common import Policy
from baselines.rules import BASELINES, REFERENCE
from envs.ceps.config import CEPSConfig
from envs.ceps.env import CEPSEnv

METRICS = [  # (key, label, lower is better)
    ("w_verified_aoi_s", "verified AoI (s, w)", True),
    ("critical_verified_aoi_s", "verified AoI critical", True),
    ("w_screened_aoi_s", "screened AoI (s, w)", True),
    ("mean_time_to_confirm_s", "confirm latency (s)", True),
    ("missed_rate", "missed-event rate", True),
    ("confirmed_rate", "confirmed rate", False),
    ("redundant_look_rate", "redundant looks", True),
    ("team_energy_kj", "team energy (kJ)", True),
    ("l1_duty", "L1 duty", True),
    ("forced_returns", "forced returns", True),
    ("episode_return", "episode return", False),
]


class RandomMasked(Policy):
    name = "random"

    def reset(self, env) -> None:
        self.rng = np.random.default_rng(12345)

    def decide(self, i, uav, belief, mask, env) -> int:
        return int(self.rng.choice(np.flatnonzero(mask)))


class LearnedPolicy(Policy):
    """Trained shared actor (experiments/train.py). Greedy over allowed actions."""
    name = "cover_learned"

    def __init__(self, path: str = "runs/trial/actor.pt", greedy: bool = True):
        import torch
        from cover.mappo_lagrangian import Actor
        ck = torch.load(path, weights_only=False)
        self.torch = torch
        self.actor = Actor(ck["obs_dim"], ck["n_actions"], ck["hidden"])
        self.actor.load_state_dict(ck["actor"])
        self.actor.eval()
        self.greedy = greedy
        self.advice = bool(ck.get("advice", False))
        if self.advice:
            from cover.advice import SSPAdvisor
            self.advisor = SSPAdvisor()
        self.name = f"cover_learned({path})"

    def reset(self, env) -> None:
        if self.advice:
            self.advisor.reset(env)

    def act(self, env, info) -> np.ndarray:
        torch = self.torch
        acts = np.zeros(env.n_agents, dtype=int)
        ready = np.flatnonzero(info["ready"])
        if ready.size:
            obs = np.stack([env.sim.obs(i) for i in range(env.n_agents)])
            if self.advice:
                from cover.advice import augment
                obs = augment(obs, self.advisor.onehot(env, self.advisor.actions(env, info)))
            obs = torch.as_tensor(obs[ready])
            with torch.no_grad():
                d = self.actor.dist(obs, torch.as_tensor(info["mask"][ready]))
                a = d.probs.argmax(-1) if self.greedy else d.sample()
            acts[ready] = a.numpy()
        return acts


METHODS = {"random": RandomMasked, **BASELINES}


def iqm(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean()) if hi > lo else float(x.mean())


EVAL_SEED_START = 1000      # held out: training uses TrainConfig.train_seed_offset (1,000,000) and up


def bootstrap_ci(x, stat=iqm, reps: int = 2000, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    stats = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(reps)]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def run_episode(env: CEPSEnv, policy: Policy, seed: int) -> dict:
    obs, info = env.reset(seed)
    policy.reset(env)
    done = False
    while not done:
        obs, r, c, tau, done, info = env.step(policy.act(env, info))
    s = env.summary()
    ended = s["confirmed"] + s["screened_only"] + s["missed"]
    s["missed_rate"] = (s["screened_only"] + s["missed"]) / ended if ended else 0.0
    s["confirmed_rate"] = s["confirmed"] / s["events"] if s["events"] else 0.0
    return s


def make_policy(method: str) -> Policy:
    path, _, mode = method.partition(":")
    if path.endswith(".pt"):
        return LearnedPolicy(path, greedy=(mode != "sample"))
    return {**METHODS, **REFERENCE}[method]()


def evaluate(method: str, seeds: int, cfg: CEPSConfig | None = None, out_dir: str = "results") -> dict:
    env, policy = CEPSEnv(cfg), make_policy(method)
    if ".pt" in method:
        path, _, mode = method.partition(":")
        method = f"{Path(path).parent.name}_{Path(path).stem}_{mode or 'greedy'}"
    t0 = time.perf_counter()
    episodes = [run_episode(env, policy, EVAL_SEED_START + s) for s in range(seeds)]     # held-out seeds
    agg = {"method": method, "episodes": seeds, "wall_s": round(time.perf_counter() - t0, 1)}
    for key, _, _ in METRICS:
        vals = np.array([e[key] for e in episodes if e[key] is not None], dtype=float)
        if vals.size:
            lo, hi = bootstrap_ci(vals)
            agg[key] = {"iqm": round(iqm(vals), 3), "ci95": [round(lo, 3), round(hi, 3)], "n": int(vals.size)}
    Path(out_dir).mkdir(exist_ok=True)
    with open(Path(out_dir) / f"eval_{method}.json", "w") as f:
        json.dump({"aggregate": agg, "episodes": episodes}, f, indent=1, default=float)
    return agg


def table(aggs: list[dict]) -> str:
    head = f"{'metric':22s}" + "".join(f"{a['method']:>26s}" for a in aggs)
    lines = [head, "-" * len(head)]
    for key, label, _ in METRICS:
        row = f"{label:22s}"
        for a in aggs:
            m = a.get(key)
            row += f"{m['iqm']:>10.2f} [{m['ci95'][0]:.2f},{m['ci95'][1]:.2f}]".rjust(26) if m else " " * 26
        lines.append(row)
    return "\n".join(lines)


def main(method: str = "all", seeds: str = "30") -> None:
    names = list(METHODS) if method == "all" else method.split(",")
    aggs = [evaluate(m, int(seeds)) for m in names]
    print(table(aggs))
    print("\n" + "  ".join(f"{a['method']}: {a['wall_s']} s" for a in aggs))


if __name__ == "__main__":
    main(*sys.argv[1:])

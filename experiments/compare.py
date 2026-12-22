"""Compare trained methods with SSP over training seeds and held-out episodes.

Usage (repo root):
    python -m experiments.compare runs/check 100         # every <method>_s<seed> run, 100 episodes each
    python -m experiments.compare runs/sweep 100 validation   # to choose settings: other episodes than the final ones

All policies fly the same held-out episodes. Learned policies sample their actions, from a
stream fixed by the episode seed, so the numbers are reproducible. Value: IQM over all
(training seed x episode) results. CI: 95 % percentile bootstrap that resamples training seeds
and episodes; the same episodes are drawn for SSP, so "minus SSP" is a paired comparison.
With only 5 training seeds such an interval tends to be somewhat too narrow.
Writes results/compare_<folder>_<split>.json.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from envs.ceps.env import CEPSEnv
from experiments.evaluate import EVAL_SEED_START, METRICS, iqm, make_policy, run_episode

REPS = 2000
# Settings are chosen on "validation" and reported on "test"; both are apart from the training seeds.
FIRST_SEED = {"test": EVAL_SEED_START, "validation": 50_000}
CONSTRAINTS = ("forced_returns", "l1_duty")      # also shown as means: IQM hides rare violations


def _episodes(job: tuple[str, range]) -> list[dict]:
    import torch
    torch.set_num_threads(1)
    method, seeds = job
    env, policy, out = CEPSEnv(), make_policy(method), []
    for s in seeds:
        torch.manual_seed(s)
        out.append(run_episode(env, policy, s))
    return out


def find_runs(folder: Path) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {}
    for actor in sorted(folder.glob("*_s*/actor.pt")):
        if m := re.fullmatch(r"(.+)_s\d+", actor.parent.name):
            groups.setdefault(m[1], []).append(actor)
    return groups


def pooled_iqm(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]              # e.g. no latency in an episode without a confirmation
    return iqm(x) if x.size else float("nan")


def paired(x: np.ndarray, ref: np.ndarray, reps: int = REPS, seed: int = 0) -> dict:
    """x: (training seeds, episodes) of one metric; ref: (1, episodes) of SSP."""
    rng = np.random.default_rng(seed)
    n_run, n_ep = x.shape
    val, diff = np.empty(reps), np.empty(reps)
    for b in range(reps):
        ep = rng.integers(0, n_ep, n_ep)
        val[b] = pooled_iqm(x[rng.integers(0, n_run, n_run)][:, ep])
        diff[b] = val[b] - pooled_iqm(ref[:, ep])
    ci = lambda v: np.nanpercentile(v, [2.5, 97.5]).tolist()
    return {"iqm": pooled_iqm(x), "ci95": ci(val), "minus_ssp": pooled_iqm(x) - pooled_iqm(ref),
            "minus_ssp_ci95": ci(diff), "per_seed": [pooled_iqm(r) for r in x]}


def main(folder: str, episodes: str = "100", split: str = "test", procs: str = "20") -> None:
    groups = {"ssp": ["auction_ssp"]} | {m: [f"{p}:sample" for p in ps] for m, ps in find_runs(Path(folder)).items()}
    if len(groups) == 1:
        raise SystemExit(f"no finished <method>_s<seed> runs in {folder}")
    n, step = int(episodes), 10
    seeds = range(FIRST_SEED[split], FIRST_SEED[split] + n)
    chunks = [seeds[i:i + step] for i in range(0, n, step)]
    policies = [p for ps in groups.values() for p in ps]
    with ProcessPoolExecutor(int(procs), mp_context=mp.get_context("spawn")) as ex:
        parts = list(ex.map(_episodes, [(p, c) for p in policies for c in chunks]))
    k = len(chunks)
    data = {p: sum(parts[i * k:(i + 1) * k], []) for i, p in enumerate(policies)}

    result: dict = {"episodes": n, "split": split, "groups": groups, "metrics": {}}
    for key, label, _ in METRICS:
        x = {g: np.array([[np.nan if e[key] is None else e[key] for e in data[p]] for p in ps], dtype=float)
             for g, ps in groups.items()}
        result["metrics"][key] = {g: paired(v, x["ssp"]) for g, v in x.items()}
        print(f"\n{label}")
        for g, r in result["metrics"][key].items():
            line = f"  {g:24s} {r['iqm']:8.2f} [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]"
            if g != "ssp":
                line += (f"   minus SSP {r['minus_ssp']:+.2f} [{r['minus_ssp_ci95'][0]:+.2f}, "
                         f"{r['minus_ssp_ci95'][1]:+.2f}]   per seed " + " ".join(f"{v:.2f}" for v in r["per_seed"]))
            print(line)
            if key in CONSTRAINTS:
                r["mean"], r["share_nonzero"] = float(x[g].mean()), float((x[g] > 0).mean())
                r["mean_per_seed"] = x[g].mean(axis=1).tolist()
                print(f"  {'':24s} mean {r['mean']:.3f}, above 0 in {r['share_nonzero']:.0%} of episodes, "
                      "mean per seed " + " ".join(f"{v:.2f}" for v in r["mean_per_seed"]))
    out = Path("results") / f"compare_{Path(folder).name}_{split}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result | {"raw": data}, indent=1, default=float))
    print(f"\n{n} {split} episodes per policy; written to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])

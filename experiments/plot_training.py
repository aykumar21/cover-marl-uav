"""Plot learning curves from a training log against baseline reference lines.

Usage (repo root): python -m experiments.plot_training runs/trial/log.jsonl docs/trial_training_curves.png
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# 30-seed IQMs of the baselines (docs/design_notes/baselines.md); returns under the current reward
# (focused verified term, r_conf = 20). Trial 1 used the earlier reward (SSP -443, auction -413).
REFS = {"return": [(-433, "SSP"), (-373, "Auction")], "confirmed_rate": [(0.42, "SSP"), (0.47, "Auction")],
        "crit_verified_aoi_s": [(531, "SSP"), (479, "Auction")]}
PANELS = [("return", "Episode return (higher = better)", None), ("l1_duty", "L1 duty", 0.05),
          ("forced_returns", "Forced returns / episode", 0.0), ("confirmed_rate", "Confirmed-event rate", None),
          ("crit_verified_aoi_s", "Critical-zone verified AoI (s)", None), ("entropy", "Policy entropy", None)]


def smooth(x: np.ndarray, w: int = 10) -> np.ndarray:
    x = np.where(np.isfinite(x), x, np.nanmean(x))
    return np.array([x[max(0, i - w + 1):i + 1].mean() for i in range(len(x))])   # trailing mean, no edge padding


def main(log: str = "runs/trial/log.jsonl", out: str = "docs/trial_training_curves.png", refs: str = "current") -> None:
    global REFS
    if refs == "threat0.5":     # reward with threat_weight 0.5 (experiments/reward_check.py, 20 seeds)
        REFS = dict(REFS, **{"return": [(-656, "SSP"), (-545, "Auction")]})
    if refs == "trial1":
        REFS = dict(REFS, **{"return": [(-443, "SSP"), (-412.5, "Auction")]})
    rows = [json.loads(line) for line in open(log)]
    ep = np.array([r["episodes"] for r in rows])
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.5))
    for a, (k, title, budget) in zip(ax.flat, PANELS):
        raw = np.array([r[k] for r in rows], float)
        a.plot(ep, raw, color="#b8c4d6", lw=0.8)
        a.plot(ep, smooth(raw), color="#1f3a5f", lw=2)
        if budget is not None:
            a.axhline(budget, color="#d9534f", ls="--", lw=1.2, label="budget")
        for v, name in REFS.get(k, []):
            a.axhline(v, ls=":", lw=1.2, color="#e08a1e" if name == "SSP" else "#4a9a5b", label=name)
        a.set_title(title, fontsize=10)
        a.set_xlabel("training episodes", fontsize=8)
        a.tick_params(labelsize=8)
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=7, loc="best")
    for panel, key, label in ((1, "lambda_cmp", "λ_cmp"), (2, "lambda_bat", "λ_bat")):
        tw = ax.flat[panel].twinx()
        tw.plot(ep, [r[key] for r in rows], color="#7b4fa0", lw=1)
        tw.set_ylabel(label, color="#7b4fa0", fontsize=8)
        tw.tick_params(labelsize=8)
    n_dec = sum(r["transitions"] for r in rows)
    fig.suptitle(f"MAPPO-Lagrangian on CEPS: {ep[-1]:,} episodes, {n_dec:,} decisions, "
                 f"{rows[-1]['wall_s'] / 60:.0f} min", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=120)


if __name__ == "__main__":
    main(*sys.argv[1:])

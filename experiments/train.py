"""Train CoVeR (MAPPO-Lagrangian) on CEPS.

Usage (repo root):
    python -m experiments.train                      # defaults (TrainConfig)
    python -m experiments.train 150 8 runs/trial     # iterations, episodes/iter, out dir
    python -m experiments.train 120 8 runs/diag 0 cmp   # seed, learned constraints (ablation)
    python -m experiments.train 240 8 runs/hybrid 0 bat,cmp both   # hybrid: SSP advice + kickstarting
    python -m experiments.train 240 8 runs/hybrid 0 bat,cmp both 5 cuda   # same, 5 worker processes, update on the GPU

Writes <out>/log.jsonl (one line per iteration) and <out>/actor.pt (+ checkpoints).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

from cover.mappo_lagrangian import MAPPOLagrangian, TrainConfig
from envs.ceps.config import CEPSConfig


def main(iterations: str = "150", episodes: str = "8", out: str = "runs/trial", seed: str = "0",
         constraints: str = "bat,cmp", hybrid: str = "none", workers: str = "0", device: str = "cpu") -> None:
    if int(workers) > 0:                     # the update runs while the workers wait: same cores
        torch.set_num_threads(int(workers))
    tc = TrainConfig(iterations=int(iterations), episodes_per_iter=int(episodes), seed=int(seed),
                     constraints=constraints, workers=int(workers), device=device,
                     advice=hybrid in ("advice", "both"),
                     kickstart_coef=1.0 if hybrid in ("kickstart", "both") else 0.0)
    algo = MAPPOLagrangian(CEPSConfig(randomize_detection=True), tc)   # train on randomised P_d
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        with open(out_dir / "log.jsonl", "w") as log:
            for it in range(tc.iterations):
                row = algo.train_iteration(it)
                row["wall_s"] = round(time.perf_counter() - t0, 1)
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(f"it {it:4d} ep {row['episodes']:5d} | return {row['return']:8.1f} | L1 {row['l1_duty']:.3f} "
                      f"| forced {row['forced_returns']:.2f} | conf {row['confirmed_rate']:.2f} "
                      f"| crit vAoI {row['crit_verified_aoi_s']:5.0f} | lam {row['lambda_bat']:.2f}/{row['lambda_cmp']:.2f} "
                      f"| ent {row['entropy']:.2f} | ssp {row['ssp_agree']:.2f} b {row['beta_kick']:.2f} "
                      f"| {row['wall_s']:6.0f}s", flush=True)
                if (it + 1) % 25 == 0:
                    algo.save(str(out_dir / f"actor_it{it + 1}.pt"))
        algo.save(str(out_dir / "actor.pt"))
    finally:
        algo.close()


if __name__ == "__main__":
    main(*sys.argv[1:])

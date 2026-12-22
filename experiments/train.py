"""Train CoVeR (MAPPO-Lagrangian) on CEPS.

Usage (repo root):
    python -m experiments.train                      # defaults (TrainConfig)
    python -m experiments.train 150 8 runs/trial     # iterations, episodes/iter, out dir
    python -m experiments.train 120 8 runs/diag 0 cmp   # seed, learned constraints (ablation)
    python -m experiments.train 240 8 runs/hybrid 0 bat,cmp both   # hybrid: SSP advice + kickstarting
    python -m experiments.train 240 8 runs/hybrid 0 bat,cmp both 5 cuda   # same, 5 worker processes, update on the GPU
    ... --resume                                     # same command again: continue an interrupted run
    ... --set lambda_max=30 --set kickstart_frac=0.25   # any other TrainConfig field
Several seeds or methods at once: experiments/launch.py.

Writes to <out>: config.json (all settings, git commit), log.jsonl (one line per iteration),
checkpoint.pt (latest full state, for --resume), actor_it*.pt (10 snapshots), actor.pt (final).
"""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import time
from dataclasses import asdict, fields
from pathlib import Path

import torch

from cover.mappo_lagrangian import MAPPOLagrangian, TrainConfig
from envs.ceps.config import CEPSConfig

CHECKPOINT_EVERY = 25       # iterations
MAY_DIFFER = ("workers",)   # settings that do not change the result, so a resume may change them


def git_state() -> dict:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=Path(__file__).parent, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"),
            "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no"))}


def overrides(pairs: list[str]) -> dict:
    """['lambda_max=30'] -> {'lambda_max': 30.0}, typed like the TrainConfig default."""
    defaults = {f.name: f.default for f in fields(TrainConfig)}
    out = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        if key not in defaults:
            raise SystemExit(f"--set: TrainConfig has no field '{key}'")
        kind = type(defaults[key])
        out[key] = value.lower() in ("1", "true") if kind is bool else kind(value)
    return out


def prepare(out: Path, settings: dict, resume: bool) -> None:
    """Record the settings, or on resume check that they are the ones the run started with."""
    path = out / "config.json"
    if not resume:
        if (out / "log.jsonl").exists() or path.exists():
            raise SystemExit(f"{out} already holds a run: add --resume to continue it, or choose another folder")
        out.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings | {"git": git_state(), "torch": torch.__version__}, indent=1))
        return
    if not path.exists():
        raise SystemExit(f"{out} has no config.json, cannot resume")
    saved = json.loads(path.read_text())
    now = json.loads(json.dumps(settings))                    # tuples -> lists, as in the file
    diff = [f"{part}.{k}: {saved[part].get(k)} -> {now[part].get(k)}" for part in ("train", "env")
            for k in saved[part].keys() | now[part].keys()
            if k not in MAY_DIFFER and saved[part].get(k) != now[part].get(k)]
    if diff:
        raise SystemExit(f"cannot resume {out}, settings changed: " + "; ".join(sorted(diff)))
    if saved["git"]["commit"] != git_state()["commit"]:
        print(f"warning: {out} was started at commit {saved['git']['commit'][:7]}, the code has changed since")
    saved.setdefault("resumed", []).append(git_state())
    path.write_text(json.dumps(saved, indent=1))


def train(tc: TrainConfig, cfg: CEPSConfig, out: Path, resume: bool = False) -> None:
    prepare(out, {"train": asdict(tc), "env": asdict(cfg)}, resume)
    if tc.workers > 0:                       # the update runs while the workers wait: same cores
        torch.set_num_threads(tc.workers)
    algo = MAPPOLagrangian(cfg, tc)
    try:
        ckpt, log_path, first, rows = out / "checkpoint.pt", out / "log.jsonl", 0, []
        if resume and ckpt.exists():         # no checkpoint yet: start again from iteration 0
            first = algo.restore(str(ckpt))
            rows = log_path.read_text().splitlines()[:first]      # drop iterations that will be redone
            print(f"resuming {out} at iteration {first}", flush=True)
        t0 = time.perf_counter() - (json.loads(rows[-1])["wall_s"] if rows else 0.0)
        snapshot_every = max(CHECKPOINT_EVERY, -(-tc.iterations // 10))
        with open(log_path, "w") as log:
            log.writelines(r + "\n" for r in rows)
            log.flush()
            for it in range(first, tc.iterations):
                row = algo.train_iteration(it)
                row["wall_s"] = round(time.perf_counter() - t0, 1)
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(f"it {it:4d} ep {row['episodes']:5d} | return {row['return']:8.1f} | L1 {row['l1_duty']:.3f} "
                      f"| forced {row['forced_returns']:.2f} | conf {row['confirmed_rate']:.2f} "
                      f"| crit vAoI {row['crit_verified_aoi_s']:5.0f} | lam {row['lambda_bat']:.2f}/{row['lambda_cmp']:.2f} "
                      f"| ent {row['entropy']:.2f} | ssp {row['ssp_agree']:.2f} b {row['beta_kick']:.2f} "
                      f"| {row['wall_s']:6.0f}s", flush=True)
                if (it + 1) % snapshot_every == 0:
                    algo.save(str(out / f"actor_it{it + 1}.pt"))
                if (it + 1) % CHECKPOINT_EVERY == 0 or it + 1 == tc.iterations:
                    algo.checkpoint(str(ckpt), it + 1)
        algo.save(str(out / "actor.pt"))
    finally:
        algo.close()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Train CoVeR on CEPS")
    p.add_argument("iterations", nargs="?", type=int, default=150)
    p.add_argument("episodes", nargs="?", type=int, default=8)
    p.add_argument("out", nargs="?", default="runs/trial")
    p.add_argument("seed", nargs="?", type=int, default=0)
    p.add_argument("constraints", nargs="?", default="bat,cmp")
    p.add_argument("hybrid", nargs="?", default="none", choices=("none", "advice", "kickstart", "both"))
    p.add_argument("workers", nargs="?", type=int, default=0)
    p.add_argument("device", nargs="?", default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE")
    a = p.parse_args(argv)
    kw = dict(iterations=a.iterations, episodes_per_iter=a.episodes, seed=a.seed, constraints=a.constraints,
              workers=a.workers, device=a.device, advice=a.hybrid in ("advice", "both"),
              kickstart_coef=1.0 if a.hybrid in ("kickstart", "both") else 0.0)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # so that the workers are closed too
    train(TrainConfig(**(kw | overrides(a.set))),
          CEPSConfig(randomize_detection=True), Path(a.out), a.resume)     # train on randomised P_d


if __name__ == "__main__":
    main()

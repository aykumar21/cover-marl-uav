"""Train several seeds and methods, a few runs at a time.

Usage (repo root):
    python -m experiments.launch runs/check --methods hybrid --seeds 0-4 --iterations 240
    python -m experiments.launch runs/main --methods hybrid,mappo --seeds 0-4 --iterations 12500
    python -m experiments.launch runs/sweep --seeds 0-2 --variant cap30:lambda_max=30 --variant slow:eta_bat=0.5,kp_bat=2
        (each variant = the method with other TrainConfig values, in <out>/<method>-<variant>_s<seed>)
Same command again: finished runs are skipped, interrupted ones continue.
To keep it running after logging out: nohup python -m experiments.launch ... > launch.log 2>&1 &

Each run is `experiments.train` in <out>/<method>_s<seed>, its output in train.log there.
Default 5 runs x 5 workers, the fastest layout measured (docs/design_notes/parallel_training.md).
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

METHODS = {"hybrid": "both", "hybrid_nokick": "advice", "mappo": "none"}     # name -> train.py's `hybrid`


def parse_seeds(text: str) -> list[int]:
    """'0-2,7' -> [0, 1, 2, 7]"""
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def command(a: argparse.Namespace, method: str, seed: int, variant: str = "") -> tuple[Path, list[str]]:
    """variant: 'name:field=value,field=value', or '' for the method as it is."""
    label, _, changes = variant.partition(":")
    run = Path(a.out) / f"{method}{'-' + label if label else ''}_s{seed}"
    cmd = [sys.executable, "-m", "experiments.train", str(a.iterations), str(a.episodes), str(run), str(seed),
           "bat,cmp", METHODS[method], str(a.workers), a.device]
    for pair in a.set + [c for c in changes.split(",") if c]:
        cmd += ["--set", pair]
    return run, cmd + (["--resume"] if (run / "config.json").exists() else [])


def stop(procs, grace_s: float = 20.0) -> None:
    """End each run together with its worker processes. Only the trainer gets the signal and
    closes its own workers: signalling the workers as well can kill one in the middle of a
    message, and the trainer then waits for it forever."""
    for p in procs:
        if p.poll() is None:
            p.terminate()
    deadline = time.time() + grace_s
    for p in procs:
        try:
            p.wait(max(0.0, deadline - time.time()))
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(p.pid, signal.SIGKILL)        # whatever is left of the run
        except ProcessLookupError:
            pass
        p.wait()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train several seeds and methods")
    ap.add_argument("out")
    ap.add_argument("--methods", default="hybrid", help=",".join(METHODS))
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--iterations", type=int, default=240)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=5, help="runs at a time")
    ap.add_argument("--workers", type=int, default=5, help="episode workers per run")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE")
    ap.add_argument("--variant", action="append", default=[], metavar="NAME:FIELD=VALUE,...")
    a = ap.parse_args(argv)
    methods = a.methods.split(",")
    if unknown := set(methods) - set(METHODS):
        ap.error(f"unknown method {', '.join(sorted(unknown))}; choose from {', '.join(METHODS)}")

    for sig in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(sig) != signal.SIG_IGN:           # nohup ignores SIGHUP: leave that alone
            signal.signal(sig, lambda *_: sys.exit(1))
    # seed by seed, so that every method has some finished runs early
    queue = [command(a, m, s, v) for s in parse_seeds(a.seeds) for m in methods for v in a.variant or [""]]
    running: dict[subprocess.Popen, Path] = {}
    failed, t0 = [], time.time()
    say = lambda text: print(f"[{time.time() - t0:7.0f}s] {text}", flush=True)
    try:
        while queue or running:
            while queue and len(running) < a.jobs:
                run, cmd = queue.pop(0)
                if (run / "actor.pt").exists():
                    say(f"{run}: already finished, skipped")
                    continue
                run.mkdir(parents=True, exist_ok=True)
                with open(run / "train.log", "a") as log:
                    running[subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)] = run
                say(f"{run}: {'resumed' if '--resume' in cmd else 'started'}")
            time.sleep(0.5)
            for p in [p for p in running if p.poll() is not None]:
                run = running.pop(p)
                if p.returncode:
                    failed.append(run)
                    say(f"{run}: FAILED (exit {p.returncode}), see {run / 'train.log'}")
                else:
                    say(f"{run}: finished")
    finally:
        stop(list(running))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

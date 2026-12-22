import json
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cover.mappo_lagrangian import MAPPOLagrangian, TrainConfig
from envs.ceps.config import CEPSConfig
from experiments import train as T
from experiments.compare import FIRST_SEED, find_runs, paired
from experiments.launch import command, main as launch, parse_seeds

CFG = CEPSConfig(randomize_detection=True)
TC = TrainConfig(iterations=4, episodes_per_iter=1, advice=True, kickstart_coef=1.0)
TIMES = ("wall_s", "collect_s", "update_s")


def rows(run):
    return [{k: v for k, v in json.loads(l).items() if k not in TIMES} for l in open(run / "log.jsonl")]


def test_resumed_run_equals_uninterrupted_run(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "CHECKPOINT_EVERY", 2)
    T.train(TC, CFG, tmp_path / "full")

    step = MAPPOLagrangian.train_iteration
    def dies(self, it):
        if it == 3:                                  # one iteration after the checkpoint
            raise KeyboardInterrupt
        return step(self, it)
    with monkeypatch.context() as m:
        m.setattr(MAPPOLagrangian, "train_iteration", dies)
        with pytest.raises(KeyboardInterrupt):
            T.train(TC, CFG, tmp_path / "cut")
    assert len(rows(tmp_path / "cut")) == 3 and not (tmp_path / "cut" / "actor.pt").exists()
    torch.manual_seed(999)                           # a new process has another global RNG state
    T.train(TC, CFG, tmp_path / "cut", resume=True)

    assert str(rows(tmp_path / "full")) == str(rows(tmp_path / "cut"))        # str: nan == nan
    a, b = (torch.load(tmp_path / d / "actor.pt", weights_only=False) for d in ("full", "cut"))
    for net in ("actor", "critic"):
        assert all(torch.equal(a[net][k], b[net][k]) for k in a[net])


def test_existing_run_is_protected_and_settings_are_checked(tmp_path):
    settings = lambda **kw: {"train": T.asdict(T.TrainConfig(**kw)), "env": T.asdict(CFG)}
    T.prepare(tmp_path, settings(), resume=False)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert len(saved["git"]["commit"]) == 40 and saved["train"]["lambda_max"] == 10.0
    with pytest.raises(SystemExit, match="already holds a run"):
        T.prepare(tmp_path, settings(), resume=False)
    with pytest.raises(SystemExit, match="lambda_max"):
        T.prepare(tmp_path, settings(lambda_max=30.0), resume=True)
    T.prepare(tmp_path, settings(workers=3), resume=True)       # does not change the result


def test_overrides_are_typed():
    assert T.overrides(["lambda_max=30", "advice=true", "hidden=64"]) == {"lambda_max": 30.0, "advice": True, "hidden": 64}
    with pytest.raises(SystemExit):
        T.overrides(["lamda_max=30"])


def test_launcher_runs_skips_and_reports_failure(tmp_path):
    args = [str(tmp_path), "--seeds", "0-1", "--iterations", "1", "--episodes", "1", "--workers", "0", "--device", "cpu"]
    assert launch(args) == 0
    assert [p.parent.name for p in find_runs(tmp_path)["hybrid"]] == ["hybrid_s0", "hybrid_s1"]
    before = (tmp_path / "hybrid_s0" / "actor.pt").stat().st_mtime_ns
    assert launch(args) == 0
    assert (tmp_path / "hybrid_s0" / "actor.pt").stat().st_mtime_ns == before
    assert launch(args + ["--methods", "mappo", "--set", "nonsense=1"]) == 1


def test_variants_get_their_own_folder_and_settings(tmp_path):
    a = SimpleNamespace(out=tmp_path, iterations=1, episodes=1, workers=0, device="cpu", set=["hidden=64"])
    run, cmd = command(a, "hybrid", 2, "fast:eta_bat=5,lambda_max=30")
    assert run.name == "hybrid-fast_s2"
    assert cmd[-6:] == ["--set", "hidden=64", "--set", "eta_bat=5", "--set", "lambda_max=30"]
    assert command(a, "hybrid", 2)[0].name == "hybrid_s2"


def test_validation_test_and_training_seeds_are_apart():
    first = sorted([*FIRST_SEED.values(), TrainConfig.train_seed_offset])
    assert first[0] == FIRST_SEED["test"] and min(b - a for a, b in zip(first, first[1:])) >= 10_000


def test_seed_ranges():
    assert parse_seeds("0-2,7") == [0, 1, 2, 7]


def test_paired_comparison():
    ssp = np.random.default_rng(0).normal(0, 10, (1, 60))
    r = paired(np.repeat(ssp, 3, axis=0) + 1.0, ssp, reps=200)      # SSP + 1 in every episode
    assert r["minus_ssp"] == pytest.approx(1.0, abs=0.3)
    assert r["minus_ssp_ci95"][1] - r["minus_ssp_ci95"][0] < 1.0    # pairing removes the episode noise
    assert r["ci95"][1] - r["ci95"][0] > 2.0
    same = paired(ssp, ssp, reps=50)
    assert same["minus_ssp"] == 0.0 and same["minus_ssp_ci95"] == [0.0, 0.0]


def test_stopping_the_launcher_leaves_no_processes(tmp_path):
    cmd = [sys.executable, "-m", "experiments.launch", str(tmp_path), "--seeds", "0", "--iterations", "500",
           "--episodes", "2", "--workers", "2", "--device", "cpu"]
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL)
    log = tmp_path / "hybrid_s0" / "log.jsonl"
    try:
        for _ in range(600):
            if log.exists() and log.read_text().count("\n") >= 2:
                break
            time.sleep(0.1)
        trainer = int(subprocess.run(["pgrep", "-P", str(p.pid)], capture_output=True, text=True).stdout)
        p.terminate()
        assert p.wait(30) == 1
        assert subprocess.run(["pgrep", "-g", str(trainer)], capture_output=True).stdout == b""
    finally:
        p.kill()

import numpy as np
import pytest
import torch

from cover.mappo_lagrangian import Buffer, MAPPOLagrangian, TrainConfig
from envs.ceps.config import CEPSConfig


def make(workers, seed=0, device="cpu"):
    return MAPPOLagrangian(CEPSConfig(randomize_detection=True),
                           TrainConfig(iterations=4, episodes_per_iter=3, advice=True, kickstart_coef=1.0,
                                       workers=workers, seed=seed, device=device))


def test_parallel_training_equals_serial():
    """More episodes than workers, two iterations: also covers reuse and weight refresh."""
    serial, par = make(0), make(2)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        a, b = Buffer(), Buffer()
        sa = [serial.collect_episode(s, a) for s in range(3)]
        sb = par.pool.collect(par.actor, par.critic, range(3), b)
        assert sa == sb
        a, b = a.stacked(), b.stacked()
        for k in a:
            assert a[k].dtype == b[k].dtype, k
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        for algo in (serial, par):
            torch.manual_seed(0)                   # minibatch shuffling uses the global stream
            for it in range(2):
                algo.train_iteration(it)
        for p, q in zip([*serial.actor.parameters(), *serial.critic.parameters()],
                        [*par.actor.parameters(), *par.critic.parameters()]):
            assert torch.equal(p, q)
        assert (serial.lam == par.lam).all() and serial.episodes_done == par.episodes_done == 6
    finally:
        torch.set_num_threads(threads)
        par.close()


def test_training_seed_changes_the_sampled_actions():
    a, b = make(0, seed=0), make(0, seed=1)
    b.actor.load_state_dict(a.actor.state_dict())
    x, y = Buffer(), Buffer()
    a.collect_episode(5, x), b.collect_episode(5, y)
    assert x.act != y.act


def test_worker_error_reaches_the_trainer():
    par = make(1)
    try:
        with pytest.raises(ValueError):
            par.pool.collect(par.actor, par.critic, [-1], Buffer())     # invalid env seed
    finally:
        par.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_update_matches_cpu(tmp_path):
    cpu, gpu = make(0), make(1, device="cuda")
    try:
        for algo in (cpu, gpu):
            torch.manual_seed(0)
            algo.train_iteration(0)
        for p, q in zip([*cpu.actor.parameters(), *cpu.critic.parameters()],
                        [*gpu.actor.parameters(), *gpu.critic.parameters()]):
            torch.testing.assert_close(p, q.cpu(), rtol=0, atol=1e-4)
        gpu.save(str(tmp_path / "a.pt"))
        saved = torch.load(tmp_path / "a.pt", weights_only=False)
        assert all(v.device.type == "cpu" for v in saved["actor"].values())
    finally:
        gpu.close()


def test_gpu_without_workers_is_refused():
    with pytest.raises(ValueError):
        make(0, device="cuda")

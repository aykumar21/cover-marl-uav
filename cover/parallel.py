"""Parallel episode collection: whole episodes farmed out to worker processes.

Each worker holds its own trainer object (env, SSP advisor, actor, critic) and runs
`collect_episode`, i.e. exactly the serial code, with the weights of the current
iteration. Results come back in episode order, and an episode's randomness depends only
on (training seed, episode seed), so the buffer does not depend on the worker count.
Why whole episodes and not a lock-step vector env: docs/design_notes/parallel_training.md.
"""

from __future__ import annotations

import multiprocessing as mp
import pickle
import signal
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import torch

_algo = None            # this worker's trainer
_version = None         # iteration whose weights it holds


def _init(cfg, tc) -> None:
    global _algo
    from cover.mappo_lagrangian import MAPPOLagrangian
    torch.set_num_threads(1)
    signal.signal(signal.SIGINT, signal.SIG_IGN)        # Ctrl-C: the trainer stops and closes the pool
    _algo = MAPPOLagrangian(cfg, replace(tc, workers=0, device="cpu"))


def _run(job):
    global _version
    from cover.mappo_lagrangian import Buffer
    version, weights, seed = job
    if version != _version:
        for net, sd in zip((_algo.actor, _algo.critic), pickle.loads(weights)):
            net.load_state_dict({k: torch.from_numpy(v) for k, v in sd.items()})
        _version = version
    buf = Buffer()
    summary = _algo.collect_episode(seed, buf)
    return buf.stacked(), summary


class EpisodePool:
    def __init__(self, cfg, tc):
        # spawn, not fork: forking a process that already runs torch threads can deadlock
        self._ex = ProcessPoolExecutor(tc.workers, mp_context=mp.get_context("spawn"),
                                       initializer=_init, initargs=(cfg, tc))
        self._version = 0

    def collect(self, actor, critic, seeds, buf) -> list[dict]:
        """Run one episode per seed and append them to `buf` in seed order."""
        self._version += 1
        weights = pickle.dumps([{k: v.cpu().numpy() for k, v in net.state_dict().items()}
                                for net in (actor, critic)], protocol=5)
        summaries = []
        for arrays, summary in self._ex.map(_run, [(self._version, weights, s) for s in seeds]):
            buf.extend(arrays)
            summaries.append(summary)
        return summaries

    def close(self) -> None:
        self._ex.shutdown(cancel_futures=True)

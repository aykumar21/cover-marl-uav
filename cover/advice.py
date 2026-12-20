"""SSP as a teacher for the learned policy (hybrid CoVeR, options A + B).

A  advice input   SSP's recommended action for each ready UAV, one-hot, appended to
                  the actor's observation. The policy may follow or ignore it.
B  kickstarting   an auxiliary loss  -beta_t * log pi(a_SSP | o)  with beta_t fading
                  to 0, so the final policy is pure RL (Schmitt et al. 2018).

SSP (baselines/rules.py: AuctionSSP) decides from the same per-UAV information an actor
has: its own state, its own belief and the VERIFY-slot evidence (repeated alarm, closer
teammate), so its advice is reproducible from the actor's side at deployment.
"""

from __future__ import annotations

import numpy as np

from baselines.rules import AuctionSSP
from envs.ceps.actions import STAY


class SSPAdvisor:
    def __init__(self):
        self.ssp = AuctionSSP()

    def reset(self, env) -> None:
        self.ssp.reset(env)

    def actions(self, env, info) -> np.ndarray:
        """SSP's choice for every *ready* UAV (STAY for the others or if masked)."""
        out = np.full(env.n_agents, STAY, dtype=int)
        sim = env.sim
        for i in np.flatnonzero(info["ready"]):
            a = self.ssp.decide(i, sim.uavs[i], sim.beliefs[i], info["mask"][i], env)
            out[i] = a if info["mask"][i][a] else STAY
        return out

    def onehot(self, env, actions: np.ndarray) -> np.ndarray:
        oh = np.zeros((env.n_agents, env.n_actions), dtype=np.float32)
        oh[np.arange(env.n_agents), actions] = 1.0
        return oh


def augment(obs: np.ndarray, advice_onehot: np.ndarray) -> np.ndarray:
    return np.concatenate([obs, advice_onehot], axis=1)

"""Multi-agent semi-MDP training interface for CEPS.

Each UAV picks a macro-action (Task 7a) only when its previous one has ended,
so agents decide asynchronously (MacDec-POMDP style). `step()` takes one action
per agent (only *ready* agents' entries are used), then advances the world
second by second until at least one agent is ready again or the episode ends.

For every agent, the env accumulates since that agent's last decision:
    R_i   = sum_k gamma^k r_{t0+k}            shared team reward (sim.py)
    Cb_i  = sum_k gamma^k cost_bat_i          below-reserve seconds
    Cc_i  = sum_k gamma^k cost_cmp_i          L1 seconds (compute duty)
    tau_i = k                                 macro duration in seconds
and reports them when the agent becomes ready. A learner bootstraps with
gamma^tau_i * V(next obs). Agents that are returning home or swapping are not
ready (the reserve rule is flying); their window simply grows.

reset() / step() return
    obs   (N, obs_dim) float32     every agent's current observation
    info  dict: state (state_dim,), mask (N, n_actions) bool, ready (N,) bool
step() also returns rewards (N,), costs (N, 2) [bat, cmp], durations (N,),
and done (bool, time limit reached; all agents are then ready).
"""

from __future__ import annotations

import numpy as np

from .actions import action_mask, apply_action, macro_done, n_actions
from .config import CEPSConfig
from .observation import obs_dim, state_dim
from .sim import CEPSSim


class CEPSEnv:
    def __init__(self, cfg: CEPSConfig | None = None):
        self.cfg = cfg or CEPSConfig()
        self.n_agents = self.cfg.n_uavs
        self.obs_dim = obs_dim(self.cfg)
        self.state_dim = state_dim(self.cfg)
        self.n_actions = n_actions(self.cfg)
        self.sim: CEPSSim | None = None

    # --------------------------------------------------------------------------
    def reset(self, seed: int = 0):
        self.sim = CEPSSim(self.cfg, seed)
        n = self.n_agents
        self._ret = np.zeros(n)
        self._cost = np.zeros((n, 2))
        self._k = np.zeros(n, dtype=int)
        self._ready = np.ones(n, dtype=bool)
        return self._observe(), self._info()

    def step(self, actions):
        sim, cfg = self.sim, self.cfg
        if sim is None or sim.done:
            raise RuntimeError("call reset() first")
        actions = np.asarray(actions, dtype=int)
        for i in np.flatnonzero(self._ready):
            apply_action(sim.uavs[i], int(actions[i]), sim.beliefs[i], sim.site, cfg)
            self._ret[i], self._cost[i], self._k[i] = 0.0, 0.0, 0
        while True:
            res = sim.tick()
            disc = cfg.gamma ** self._k
            self._ret += disc * res.reward
            self._cost[:, 0] += disc * res.cost_bat
            self._cost[:, 1] += disc * res.cost_cmp
            self._k += 1
            ready = np.array([macro_done(u, b) for u, b in zip(sim.uavs, sim.beliefs)])
            if sim.done:
                ready[:] = True
            if ready.any():
                break
        self._ready = ready
        return (self._observe(), self._ret.copy(), self._cost.copy(), self._k.copy(), sim.done, self._info())

    # --------------------------------------------------------------------------
    def _observe(self) -> np.ndarray:
        return np.stack([self.sim.obs(i) for i in range(self.n_agents)])

    def _info(self) -> dict:
        sim = self.sim
        masks = np.stack([action_mask(u, b, sim.site, self.cfg) for u, b in zip(sim.uavs, sim.beliefs)])
        return {"state": sim.state(), "mask": masks, "ready": self._ready.copy(), "t": sim.t}

    def summary(self) -> dict:
        return self.sim.summary()

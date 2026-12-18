"""Shared pieces for the rule-based baselines.

All baselines act through the same 14 macro-actions and masks as the learned
policies, and each UAV decides from *its own* state and belief only (the same
information an actor gets), so the comparison is like-for-like.
"""

from __future__ import annotations

import numpy as np

from envs.ceps.actions import (DIRECTIONS, MOVE, STAY, block_m, home_xy, nearest_alarms, return_action,
                               verify_actions)
from envs.ceps.comms import Belief
from envs.ceps.config import CEPSConfig
from envs.ceps.energy import return_energy_j
from envs.ceps.site import SiteMap
from envs.ceps.uav import UAV

TEAM_FRESH_S = 30.0          # a teammate report older than this is not used for deconfliction
RETURN_MARGIN = 1.6          # baselines go home a bit before the reserve rule would force them
RETURN_SLACK_J = 10_000.0    # ~ one more macro-action (a close look is ~7 kJ)


class Policy:
    """Decentralised rule policy: one decision per *ready* agent."""
    name = "policy"

    def reset(self, env) -> None:
        pass

    def decide(self, i: int, uav: UAV, belief: Belief, mask: np.ndarray, env) -> int:
        raise NotImplementedError

    def act(self, env, info) -> np.ndarray:
        acts = np.zeros(env.n_agents, dtype=int)
        sim = env.sim
        for i in np.flatnonzero(info["ready"]):
            a = self.decide(i, sim.uavs[i], sim.beliefs[i], info["mask"][i], env)
            acts[i] = a if info["mask"][i][a] else STAY
        return acts


def should_return(uav: UAV, mask: np.ndarray, site: SiteMap, cfg: CEPSConfig) -> bool:
    """Go home voluntarily once energy only covers the trip with some slack,
    so the reserve rule (and the battery cost) is never needed."""
    if not mask[return_action(cfg)]:
        return False
    hx, hy = home_xy(site)
    need = (uav.battery.reserve_j(cfg) + RETURN_MARGIN * return_energy_j(np.hypot(uav.x - hx, uav.y - hy), uav.h, cfg)
            + RETURN_SLACK_J)
    return uav.battery.energy_j <= need


def move_toward(uav: UAV, tx: float, ty: float, mask: np.ndarray, cfg: CEPSConfig) -> int | None:
    """Allowed MOVE that ends closest to (tx, ty); None if no move gets closer."""
    b = block_m(cfg)
    best, best_d = None, np.hypot(tx - uav.x, ty - uav.y) - 1e-6
    for name, (dx, dy) in DIRECTIONS.items():
        a = MOVE[name]
        d = np.hypot(tx - uav.x - dx * b, ty - uav.y - dy * b)
        if mask[a] and d < best_d:
            best, best_d = a, d
    return best


def teammates(i: int, belief: Belief, t: int) -> list[tuple[float, float]]:
    """Last-known positions of teammates heard within TEAM_FRESH_S."""
    out = []
    for j, (x, y, h, soc, t_seen) in enumerate(belief.team):
        if j != i and t - t_seen <= TEAM_FRESH_S:
            out.append((x, y))
    return out


def wins(i: int, x: float, y: float, tx: float, ty: float, belief: Belief, t: int) -> bool:
    """Single-item auction with distance bids, resolved locally from shared state:
    UAV i wins target (tx, ty) if no recently-heard teammate is closer."""
    d = np.hypot(tx - x, ty - y)
    return all(np.hypot(tx - mx, ty - my) >= d for mx, my in teammates(i, belief, t))


def alarm_slot_won(i: int, uav: UAV, belief: Belief, mask: np.ndarray, env, only=None) -> int | None:
    """Nearest allowed VERIFY slot whose alarm UAV i wins. `only` filters cells."""
    site, cfg, t = env.sim.site, env.cfg, env.sim.t
    cells = nearest_alarms(belief, uav.x, uav.y, site, cfg.n_alarm_slots)
    for a, cell in zip(verify_actions(cfg), cells):
        if not mask[a] or (only is not None and not only[cell]):
            continue
        tx, ty = (cell[1] + 0.5) * site.cell_size_m, (cell[0] + 0.5) * site.cell_size_m
        if wins(i, uav.x, uav.y, tx, ty, belief, t):
            return a
    return None


def block_centres(site: SiteMap, cfg: CEPSConfig) -> np.ndarray:
    """(B, B, 2) centres (x, y) of the 50 m blocks."""
    b, n = block_m(cfg), cfg.obs_coarse_blocks
    c = (np.arange(n) + 0.5) * b
    xs, ys = np.meshgrid(c, c)
    return np.stack([xs, ys], axis=-1)


def block_value(belief: Belief, site: SiteMap, cfg: CEPSConfig, t: int) -> np.ndarray:
    """(B, B) priority-weighted staleness of each block from the UAV's own belief
    (same weighting as the reward, without the alarm term)."""
    a_s, a_v = belief.ages(t)
    per_cell = site.weight * (cfg.beta * a_s + (1 - cfg.beta) * a_v) / belief.max_age
    per_cell = np.where(site.flyable, per_cell, 0.0)
    n, k = cfg.obs_coarse_blocks, cfg.grid_n // cfg.obs_coarse_blocks
    return per_cell.reshape(n, k, n, k).sum(axis=(1, 3))

"""Rule-based baselines from the proposal (Sec. 6.1, items 1-3).

B1  LawnmowerAlwaysL1   each UAV sweeps its own horizontal strip block by block
                        (boustrophedon at 60 m); every known alarm gets an
                        immediate close look (no gating, no coordination).
B2  AuctionAlwaysL1     greedy priority-AoI auction: each UAV flies to the block
                        with the highest weighted staleness per travel time that
                        no recently-heard teammate is closer to; alarms are
                        auctioned the same way (distance bids) and the winner
                        verifies every one immediately.
B3  AuctionSSP          B2's allocation + the SSP cascade gate from SAR Drone,
                        translated to CEPS (see docs/design_notes/baselines.md):
                          R1 classifier + calibrated threshold -> verify only
                             *repeated* alarms (two L0 hits at different times)
                          R3 periodic refresh -> INSPECT a top-priority cell
                             when this UAV has not used L1 for T_ref seconds,
                             T_ref set by the L1 duty budget like SSP's K
                          (R2, hysteresis, has no counterpart: events are static)
All three return home voluntarily before the reserve rule would force them.
"""

from __future__ import annotations

import numpy as np

from envs.ceps.actions import STAY, inspect_action, return_action, verify_actions

from .common import (Policy, alarm_slot_won, block_centres, block_value, move_toward, should_return,
                     teammates)



def look_l1_s(cfg) -> float:
    """L1 seconds of one close look: the part of a VERIFY/INSPECT flown at or below h_v."""
    down = cfg.climb_speed_mps if cfg.flight_model == "instant" else cfg.descend_speed_mps
    low = cfg.h_v_m - cfg.verify_altitude_m
    return low / down + cfg.verify_hover_s + low / cfg.climb_speed_mps



class LawnmowerAlwaysL1(Policy):
    name = "lawnmower_always_l1"

    def reset(self, env) -> None:
        cfg, site = env.cfg, env.sim.site
        centres = block_centres(site, cfg)
        n = cfg.obs_coarse_blocks
        rows = np.array_split(np.arange(n), env.n_agents)
        self.route, self.idx = [], [0] * env.n_agents
        for strip in rows:
            pts = []
            for k, r in enumerate(strip):
                cols = range(n) if k % 2 == 0 else range(n - 1, -1, -1)
                for c in cols:
                    x, y = centres[r, c]
                    if site.flyable[site.cell_of(x, y)]:
                        pts.append((x, y))
            self.route.append(pts)

    def decide(self, i, uav, belief, mask, env) -> int:
        cfg = env.cfg
        if should_return(uav, mask, env.sim.site, cfg):
            return return_action(cfg)
        for a in verify_actions(cfg):                    # always-L1: nearest known alarm, no gating
            if mask[a]:
                return a
        route = self.route[i]
        for _ in range(len(route)):
            tx, ty = route[self.idx[i] % len(route)]
            if np.hypot(tx - uav.x, ty - uav.y) < 1.0:
                self.idx[i] += 1
                continue
            a = move_toward(uav, tx, ty, mask, cfg)
            if a is not None:
                return a
            self.idx[i] += 1                             # unreachable by a straight step: skip it
        return STAY


class AuctionAlwaysL1(Policy):
    name = "auction_always_l1"
    travel_tau_s = 30.0          # utility discount: value / (1 + travel_time / tau)

    def reset(self, env) -> None:
        self.centres = block_centres(env.sim.site, env.cfg).reshape(-1, 2)

    def gate(self, i, uav, belief, mask, env) -> int | None:
        return alarm_slot_won(i, uav, belief, mask, env)  # always-L1 on every alarm it wins

    def decide(self, i, uav, belief, mask, env) -> int:
        cfg, sim = env.cfg, env.sim
        if should_return(uav, mask, sim.site, cfg):
            return return_action(cfg)
        a = self.gate(i, uav, belief, mask, env)
        if a is not None:
            return a
        return self.goto_best_block(i, uav, belief, mask, env)

    def goto_best_block(self, i, uav, belief, mask, env) -> int:
        cfg, sim = env.cfg, env.sim
        value = block_value(belief, sim.site, cfg, max(sim.t - 1, 0)).ravel()
        d = np.hypot(self.centres[:, 0] - uav.x, self.centres[:, 1] - uav.y)
        mates = teammates(i, belief, sim.t)
        for mx, my in mates:                             # blocks a teammate is closer to are theirs
            value = np.where(np.hypot(self.centres[:, 0] - mx, self.centres[:, 1] - my) < d, 0.0, value)
        value = np.where(d < 1.0, 0.0, value)            # already here: pick somewhere else
        utility = value / (1.0 + d / cfg.cruise_speed_mps / self.travel_tau_s)
        for k in np.argsort(-utility):
            if utility[k] <= 0:
                break
            a = move_toward(uav, *self.centres[k], mask, cfg)
            if a is not None:
                return a
        return STAY


class AuctionSSP(AuctionAlwaysL1):
    name = "auction_ssp"

    def reset(self, env) -> None:
        super().reset(env)
        cfg = env.cfg
        # SSP duty bound 1/K <= budget, here: refresh looks use at most half the L1 budget
        self.t_ref = look_l1_s(cfg) / (0.5 * cfg.cmp_budget)

    def gate(self, i, uav, belief, mask, env) -> int | None:
        """Stateless: the refresh timer reads the UAV's true last L1 time, so the same
        object can act as a baseline or advise another policy (cover/advice.py)."""
        sim, cfg = env.sim, env.cfg
        a = alarm_slot_won(i, uav, belief, mask, env, only=belief.repeated_alarm())   # R1
        if a is not None:
            return a
        r, c = sim.site.cell_of(uav.x, uav.y)                                        # R3
        top = sim.site.weight[r, c] >= sim.site.weight.max()
        if top and sim.t - uav.last_l1_t >= self.t_ref and mask[inspect_action(cfg)]:
            return inspect_action(cfg)
        return None


class AuctionScreenOnly(AuctionAlwaysL1):
    """Reference for reward checks (not a proposal baseline): B2's movement, never looks closer."""
    name = "auction_screen_only"

    def gate(self, i, uav, belief, mask, env) -> int | None:
        return None


BASELINES = {p.name: p for p in (LawnmowerAlwaysL1, AuctionAlwaysL1, AuctionSSP)}
REFERENCE = {AuctionScreenOnly.name: AuctionScreenOnly}

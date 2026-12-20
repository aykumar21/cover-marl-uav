"""CEPS world simulator: advances everything by one sim_dt_s tick.

It does not choose actions. Whoever owns the UAVs (the RL env, a baseline or
the scripted viewer) sets their plans; `tick()` then

  1. spawns events,
  2. applies the reserve rule (safety layer), moves each UAV, drains batteries,
  3. senses: L0 screen (hits + false alarms) or a valid L1 look (confirmations),
  4. updates the ground truth (ages, alarms, event outcomes) and each UAV's belief,
  5. exchanges beliefs over the radio links,
  6. returns this tick's team reward and constraint costs.

Reward (proposal, Sec. 5, with the verified term focused after the first trial):
    r_t = - beta       * sum_c w_c As_c / sum_c w_c
          - (1 - beta) * sum_c w_c m_c (1 + kappa * alarm_c) Av_c / sum_c w_c m_c
          + conf_reward * sum_{confirmed true events e} w_e / w_max
          - threat_weight * sum_{active, unconfirmed true events e} w_e / w_max   (threat exposure)
with As, Av the ages normalised by A_max, and m_c = 1 on critical (top-weight) or alarmed
cells, verified_quiet_weight elsewhere: verified freshness counts where a threat is
plausible. Each term is normalised by its own weight sum, so the age part lies in
[-(beta + (1-beta)(1+kappa)), 0]. With verified_quiet_weight = 1 this is the proposal's
original formula. Threat exposure uses ground truth (hidden events): allowed in the reward
because only training sees it (CTDE); it makes the reward dense in exactly what the
confirmation-latency and missed-event metrics measure.
Costs per UAV per tick (constraints of MAPPO-Lagrangian):
    bat = 1 on the tick the reserve rule takes over (a forced return: the policy
          did not choose RETURN_HOME in time). Feasible at 0: returning a little
          earlier always avoids it.
    cmp = 1 while L1 runs, i.e. whenever the UAV is airborne at or below h_v
          (YOLO runs during the low part of the descent and climb too, not only
          on valid frames). The Jetson draws L1 power for the same seconds.
Seconds airborne below the reserve are still counted as a metric (should stay 0).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .aoi import AoIState, footprint_mask, l1_valid
from .comms import Belief, gossip, links
from .config import CEPSConfig
from .detection import screen, verify
from .energy import Battery, compute_power_w, propulsion_power_w
from .events import EventProcess
from .observation import actor_obs, global_state, own_features
from .site import SiteMap, build_primary_site
from .uav import UAV


def verified_focus(aoi: AoIState, site: SiteMap, cfg: CEPSConfig) -> np.ndarray:
    """m_c: 1 on critical or alarmed cells, verified_quiet_weight elsewhere."""
    w = site.weight
    focus = (w >= w.max()) | aoi.alarm
    return np.where(focus, 1.0, cfg.verified_quiet_weight)


def age_penalty(aoi: AoIState, site: SiteMap, cfg: CEPSConfig) -> float:
    a_s, a_v = aoi.normalised()
    w = site.weight
    wm = w * verified_focus(aoi, site, cfg)
    screened = (w * a_s).sum() / w.sum()
    verified = (wm * (1.0 + cfg.kappa * aoi.alarm) * a_v).sum() / wm.sum()
    return float(cfg.beta * screened + (1.0 - cfg.beta) * verified)


def randomized_detection(cfg: CEPSConfig, seed: int) -> CEPSConfig:
    """Per-episode detection parameters for domain randomisation (own RNG stream,
    so the episode's events, ages and batteries stay the same as without it)."""
    r = np.random.default_rng([seed, 0xD3])
    f = cfg.dr_p50_frac
    fa = cfg.dr_false_alarm_factor
    return replace(cfg,
                   l0_p50_px=cfg.l0_p50_px * r.uniform(1 - f, 1 + f),
                   l1_p50_px=cfg.l1_p50_px * r.uniform(1 - f, 1 + f),
                   l0_false_alarm=cfg.l0_false_alarm * float(np.exp(r.uniform(-np.log(fa), np.log(fa)))),
                   randomize_detection=False)


@dataclass
class TickResult:
    reward: float
    age_penalty: float
    n_confirmed: int
    cost_bat: np.ndarray          # (N,) 0/1
    cost_cmp: np.ndarray          # (N,) 0/1
    adj: np.ndarray               # (N, N) radio links after this tick


@dataclass
class Metrics:
    energy_kj: dict = field(default_factory=lambda: {"l0_kj": 0.0, "l1_kj": 0.0, "transit_kj": 0.0})
    forced_returns: int = 0
    steps_below_reserve: int = 0
    l1_steps: int = 0
    false_alarms: int = 0
    belief_err: list = field(default_factory=list)
    age_penalty: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    conf_bonus_sum: float = 0.0       # reward components, to re-weight offline (experiments/reward_check.py)
    exposure_sum: float = 0.0
    w_verified_age: list = field(default_factory=list)   # priority-weighted mean verified age (steps)
    w_screened_age: list = field(default_factory=list)
    crit_verified_age: list = field(default_factory=list)  # mean verified age over top-weight cells
    looks: int = 0                    # close looks (first valid L1 frame of each hover)
    look_cells: int = 0               # cells under those looks
    redundant_cells: int = 0          # ... verified < redundant_window_s before the look began
    link_steps: int = 0               # radio links in range, summed over ticks


class CEPSSim:
    def __init__(self, cfg: CEPSConfig | None = None, seed: int = 0, uavs: list[UAV] | None = None):
        cfg = cfg or CEPSConfig()
        if cfg.randomize_detection:
            cfg = randomized_detection(cfg, seed)
        self.cfg = cfg
        self.rng = rng = np.random.default_rng(seed)
        self.site = build_primary_site(cfg)
        self.aoi = AoIState.initial(self.site, cfg, rng)
        self.events = EventProcess(self.site, cfg, rng)
        self.uavs = uavs if uavs is not None else self._spawn_uavs()
        for u in self.uavs:
            u.battery = Battery.initial(cfg, rng)
        r0, c0 = self.site.home_cell
        self.home = ((c0 + 0.5) * cfg.cell_size_m, (r0 + 0.5) * cfg.cell_size_m)
        self.beliefs = [Belief.from_truth(self.aoi, len(self.uavs)) for _ in self.uavs]
        self.false_seen = np.zeros_like(self.aoi.alarm)
        self.adj = np.zeros((len(self.uavs),) * 2, dtype=bool)
        self.was_valid = [False] * len(self.uavs)
        self.metrics = Metrics()
        self.t = 0

    def _spawn_uavs(self) -> list[UAV]:
        cfg, site = self.cfg, self.site
        if cfg.random_start:
            cells = np.argwhere(site.flyable)
            picks = cells[self.rng.choice(len(cells), cfg.n_uavs, replace=False)]
        else:
            picks = [site.home_cell] * cfg.n_uavs
        return [UAV.from_config(f"UAV-{i + 1}", cfg, x=(c + 0.5) * cfg.cell_size_m,
                                y=(r + 0.5) * cfg.cell_size_m, h=cfg.screen_altitude_m)
                for i, (r, c) in enumerate(picks)]

    @property
    def done(self) -> bool:
        return self.t >= self.cfg.n_steps

    def tick(self) -> TickResult:
        cfg, site, aoi, rng, t, m = self.cfg, self.site, self.aoi, self.rng, self.t, self.metrics
        n = len(self.uavs)
        self.events.step(t)
        active = self.events.active_mask(t)
        screened, verified = np.zeros_like(aoi.alarm), np.zeros_like(aoi.alarm)
        new_alarms, confirmed = np.zeros_like(aoi.alarm), np.zeros_like(aoi.alarm)
        cost_bat, cost_cmp = np.zeros(n), np.zeros(n)
        hx, hy = self.home
        recent = aoi.verified_age < cfg.redundant_window_s       # before this tick's looks
        for i, d in enumerate(self.uavs):
            d.update_mode(cfg)
            if d.mode == "mission" and d.battery.must_return(float(np.hypot(d.x - hx, d.y - hy)), d.h, cfg):
                d.go_home(hx, hy)                        # shield intervention
                m.forced_returns += 1
                cost_bat[i] = 1.0
            d.step(cfg.sim_dt_s)
            valid = d.sensing and l1_valid(d.h, d.speed, d.dwell, cfg)
            l1_on = d.sensing and d.h <= cfg.h_v_m
            if d.mode != "swapping":
                p = propulsion_power_w(d.speed, d.vz) + compute_power_w("l1" if l1_on else "l0", cfg)
                used = d.battery.drain(p, cfg.sim_dt_s) / 1000.0
                key = "l1_kj" if l1_on else ("transit_kj" if d.mode == "returning" else "l0_kj")
                m.energy_kj[key] += used
                m.steps_below_reserve += int(d.battery.below_reserve(cfg) and d.h > 1.0)
            cost_cmp[i] = float(l1_on)
            if l1_on:
                d.last_l1_t = t
            new_look = valid and not self.was_valid[i]
            self.was_valid[i] = valid
            self.beliefs[i].report_self(i, t, d.x, d.y, d.h, d.battery.soc)
            if not d.sensing:
                continue
            fp = footprint_mask(site, d.x, d.y, d.h, cfg.camera_half_fov_deg)
            none = np.zeros_like(fp)
            if valid:
                if new_look:                             # first valid frame of a hover
                    m.looks += 1
                    m.look_cells += int(fp.sum())
                    m.redundant_cells += int((fp & recent).sum())
                verified |= fp
                confirmed |= verify(fp, active, d.h, d.speed, cfg, rng)
                self.beliefs[i].observe(t, none, fp, none)
            else:
                screened |= fp
                hits, false = screen(fp, active, d.h, d.speed, cfg, rng)
                new_alarms |= hits | false
                self.false_seen |= false
                m.false_alarms += int((false & ~aoi.alarm).sum())
                self.beliefs[i].observe(t, fp, none, hits | false)
        conf_bonus, n_conf, exposure = 0.0, 0, 0.0
        for e in self.events.events:
            if e.active(t):
                if new_alarms[e.row, e.col] and e.t_screened is None:
                    e.t_screened = t
                if confirmed[e.row, e.col]:
                    e.t_confirmed = t
                    e.t_screened = t if e.t_screened is None else e.t_screened
                    conf_bonus += site.weight[e.row, e.col] / site.weight.max()
                    n_conf += 1
                else:
                    exposure += site.weight[e.row, e.col] / site.weight.max()
        aoi.step(screened, verified)                     # valid looks clear alarms ...
        aoi.raise_alarms(new_alarms & ~verified)         # ... then this tick's L0 hits raise new ones
        self.false_seen &= aoi.alarm
        positions = np.array([(d.x, d.y, d.h) for d in self.uavs])
        self.adj = links(positions, cfg.comm_range_m, cfg.comm_drop_prob, rng)
        gossip(self.beliefs, self.adj)
        pen = age_penalty(aoi, site, cfg)
        fly = site.flyable
        m.belief_err.append(np.mean([np.abs(b.ages(t)[0] - aoi.screened_age)[fly].mean() for b in self.beliefs]))
        m.age_penalty.append(pen)
        w = site.weight
        m.w_verified_age.append(float((w * aoi.verified_age).sum() / w.sum()))
        m.w_screened_age.append(float((w * aoi.screened_age).sum() / w.sum()))
        m.crit_verified_age.append(float(aoi.verified_age[w >= w.max()].mean()))
        m.link_steps += int(np.triu(self.adj).sum())
        m.l1_steps += int(cost_cmp.sum())
        self.t += 1
        reward = -pen + cfg.conf_reward * conf_bonus - cfg.threat_weight * exposure
        m.conf_bonus_sum += conf_bonus
        m.exposure_sum += exposure
        m.rewards.append(reward)
        return TickResult(reward, pen, n_conf, cost_bat, cost_cmp, self.adj)

    # --- views -------------------------------------------------------------------
    def obs(self, i: int) -> np.ndarray:
        d = self.uavs[i]
        return actor_obs(i, self.beliefs[i], self.site, self.cfg, max(self.t - 1, 0), d.speed, d.mode)

    def state(self) -> np.ndarray:
        own = [own_features(d.x, d.y, d.h, d.speed, d.battery.soc, d.mode, self.cfg, self.site) for d in self.uavs]
        a = self.aoi
        return global_state(a.screened_age, a.verified_age, a.alarm, self.events.active_mask(max(self.t - 1, 0)),
                            self.site, self.cfg, own)

    def summary(self) -> dict:
        m, cfg = self.metrics, self.cfg
        s = self.events.summary(self.t)
        s["false_alarms"] = m.false_alarms
        s["energy_kj"] = {k: round(v, 1) for k, v in m.energy_kj.items()}
        s["returns_home"] = sum(u.trips_home for u in self.uavs)    # forced + chosen
        s["forced_returns"] = m.forced_returns
        s["steps_below_reserve"] = m.steps_below_reserve
        s["l1_duty"] = round(m.l1_steps / max(1, self.t * len(self.uavs)), 3)
        s["belief_error_s"] = round(float(np.mean(m.belief_err)) * cfg.sim_dt_s, 1) if m.belief_err else None
        s["mean_age_penalty"] = round(float(np.mean(m.age_penalty)), 4) if m.age_penalty else None
        dt = cfg.sim_dt_s
        s["w_verified_aoi_s"] = round(float(np.mean(m.w_verified_age)) * dt, 1) if m.w_verified_age else None
        s["critical_verified_aoi_s"] = (round(float(np.mean(m.crit_verified_age)) * dt, 1)
                                        if m.crit_verified_age else None)
        s["w_screened_aoi_s"] = round(float(np.mean(m.w_screened_age)) * dt, 1) if m.w_screened_age else None
        s["close_looks"] = m.looks
        s["redundant_look_rate"] = round(m.redundant_cells / m.look_cells, 3) if m.look_cells else 0.0
        s["episode_return"] = round(float(np.sum(m.rewards)), 2)
        s["return_parts"] = {"age_penalty": round(float(np.sum(m.age_penalty)), 3),
                             "conf_bonus": round(m.conf_bonus_sum, 4), "exposure": round(m.exposure_sum, 3)}
        s["team_energy_kj"] = round(sum(m.energy_kj.values()), 1)
        s["mean_links"] = round(m.link_steps / max(1, self.t), 2)
        return s

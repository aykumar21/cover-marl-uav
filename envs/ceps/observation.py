"""Actor observations (from each UAV's own belief) and the critic's global state.

Actor observation for UAV i, a flat float32 vector of four parts:

  own (10)       x, y, h, speed, battery, mode one-hot (mission/returning/swapping),
                 energy margin before the reserve rule forces a return, time to home
  local (K*K*6)  egocentric window from i's belief, K = obs_window_cells:
                 screened age, verified age, alarm, repeated alarm,
                 zone weight, valid cell
  coarse (B*B*3) whole site from i's belief, averaged over B x B blocks:
                 screened age, verified age, share of alarmed cells
  team (6*(N-1)) last-known teammate states, in id order:
                 dx, dy, h, battery, staleness, in-range now
  slots (8*K)    one row per VERIFY slot k (K = n_alarm_slots), describing exactly the
                 alarm VERIFY_k flies to (same nearest_alarms() call as the action):
                 present, dx, dy, travel time, repeated alarm, zone weight, alarm age,
                 a recently heard teammate is closer. Added after trial 4: 72 % of slot
                 targets were outside the local window, so the actor could not see what
                 it was choosing between.

Everything is scaled to roughly [0, 1] (positions to [-1, 1]). Cells outside
the site or in no-fly zones are zero with valid = 0.

Global state (critic only, training time): ground-truth maps (ages, alarms,
weights, *active events*) plus every UAV's own part. The critic may see
privileged information such as hidden events; actors never do.
"""

from __future__ import annotations

import numpy as np

from .comms import NEVER, Belief
from .config import CEPSConfig
from .energy import capacity_j, energy_margin
from .site import SiteMap

MODES = ("mission", "returning", "swapping")
OWN_DIM = 5 + len(MODES) + 2
HOME_TIME_SCALE_S = 60.0
TEAM_DIM = 6
SLOT_DIM = 8
TEAM_FRESH_S = 30.0          # same as the auction baselines' deconfliction window
LOCAL_CHANNELS = 6


def own_features(x, y, h, speed, soc, mode, cfg: CEPSConfig, site: SiteMap) -> np.ndarray:
    """Own state. The last two make the battery constraint learnable without the
    actor having to rebuild the reserve rule from SoC and position:
      margin  = (E - E_force) / capacity, E_force = reserve + return_margin * E_return
                (the reserve rule fires at margin <= 0)
      t_home  = cruise time home / 60 s"""
    onehot = [float(mode == m) for m in MODES]
    r, c = site.home_cell
    hx, hy = (c + 0.5) * site.cell_size_m, (r + 0.5) * site.cell_size_m
    dist = float(np.hypot(x - hx, y - hy))
    margin = float(np.clip(energy_margin(soc * capacity_j(cfg), dist, h, cfg), -1.0, 1.0))
    t_home = min(dist / cfg.cruise_speed_mps / HOME_TIME_SCALE_S, 1.0)
    return np.array([x / cfg.site_size_m, y / cfg.site_size_m, h / cfg.screen_altitude_m,
                     speed / cfg.cruise_speed_mps, soc, *onehot, margin, t_home], dtype=np.float32)


def obs_dim(cfg: CEPSConfig) -> int:
    k, b = cfg.obs_window_cells, cfg.obs_coarse_blocks
    return (OWN_DIM + k * k * LOCAL_CHANNELS + b * b * 3 + TEAM_DIM * (cfg.n_uavs - 1)
            + SLOT_DIM * cfg.n_alarm_slots)


def slot_features(i: int, belief: Belief, site: SiteMap, cfg: CEPSConfig, t: int) -> np.ndarray:
    """(n_alarm_slots, SLOT_DIM) features of the VERIFY targets, nearest first."""
    from .actions import nearest_alarms             # local import: actions imports this package too
    x, y = belief.team[i, 0], belief.team[i, 1]
    out = np.zeros((cfg.n_alarm_slots, SLOT_DIM), dtype=np.float32)
    repeated = belief.repeated_alarm()
    mates = [(mx, my) for j, (mx, my, _, _, tj) in enumerate(belief.team) if j != i and t - tj <= TEAM_FRESH_S]
    for k, (r, c) in enumerate(nearest_alarms(belief, x, y, site, cfg.n_alarm_slots)):
        tx, ty = (c + 0.5) * site.cell_size_m, (r + 0.5) * site.cell_size_m
        d = float(np.hypot(tx - x, ty - y))
        closer = any(np.hypot(tx - mx, ty - my) < d for mx, my in mates)
        out[k] = (1.0, (tx - x) / cfg.site_size_m, (ty - y) / cfg.site_size_m,
                  min(d / cfg.cruise_speed_mps / HOME_TIME_SCALE_S, 1.0), float(repeated[r, c]),
                  site.weight[r, c] / site.weight.max(),
                  min((t - belief.last_alarm[r, c]) / belief.max_age, 1.0), float(closer))
    return out


def _maps(belief: Belief, site: SiteMap, t: int) -> np.ndarray:
    """(6, n, n) belief channels on the site grid."""
    a_s, a_v = belief.ages(t)
    return np.stack([a_s / belief.max_age, a_v / belief.max_age, belief.alarm().astype(float),
                     belief.repeated_alarm().astype(float), site.weight / site.weight.max(),
                     site.flyable.astype(float)])


def local_window(maps: np.ndarray, row: int, col: int, k: int) -> np.ndarray:
    """(C, k, k) window centred on (row, col); outside the grid is zero."""
    c, n, _ = maps.shape
    r = k // 2
    padded = np.zeros((c, n + 2 * r, n + 2 * r), dtype=maps.dtype)
    padded[:, r:r + n, r:r + n] = maps
    return padded[:, row:row + k, col:col + k]


def coarse(maps: np.ndarray, blocks: int) -> np.ndarray:
    c, n, _ = maps.shape
    s = n // blocks
    return maps.reshape(c, blocks, s, blocks, s).mean(axis=(2, 4))


def actor_obs(i: int, belief: Belief, site: SiteMap, cfg: CEPSConfig, t: int,
              speed: float, mode: str) -> np.ndarray:
    x, y, h, soc, _ = belief.team[i]
    maps = _maps(belief, site, t)
    row, col = site.cell_of(x, y)
    window = local_window(maps, row, col, cfg.obs_window_cells)
    summary = coarse(maps[:3], cfg.obs_coarse_blocks)
    mates = []
    for j in range(cfg.n_uavs):
        if j == i:
            continue
        xj, yj, hj, socj, tj = belief.team[j]
        stale = min((t - tj) / belief.max_age, 1.0)
        if tj == NEVER:                                   # never heard: nothing to report
            mates += [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            continue
        mates += [(xj - x) / cfg.site_size_m, (yj - y) / cfg.site_size_m, hj / cfg.screen_altitude_m,
                  socj, stale, float(tj == t)]
    out = np.concatenate([own_features(x, y, h, speed, soc, mode, cfg, site), window.ravel(),
                          summary.ravel(), np.asarray(mates),
                          slot_features(i, belief, site, cfg, t).ravel()]).astype(np.float32)
    assert out.size == obs_dim(cfg)
    return out


def state_dim(cfg: CEPSConfig) -> int:
    return 5 * cfg.grid_n ** 2 + OWN_DIM * cfg.n_uavs


def global_state(screened_age, verified_age, alarm, events, site: SiteMap, cfg: CEPSConfig,
                 own: list[np.ndarray]) -> np.ndarray:
    """Critic input: ground-truth maps (5 channels) + all UAVs' own features."""
    a_max = cfg.max_age_steps
    maps = np.stack([screened_age / a_max, verified_age / a_max, alarm.astype(float),
                     site.weight / site.weight.max(), events.astype(float)])
    out = np.concatenate([maps.ravel(), *own]).astype(np.float32)
    assert out.size == state_dim(cfg)
    return out

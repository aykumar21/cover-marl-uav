"""Macro-actions with masking (semi-MDP: a UAV picks a new action only when its
current one ends).

    0       STAY       hold position at screening altitude (60 m) for macro_min_s
    1..8    MOVE_d     fly to the neighbouring 50 m block in direction d
                       (N, NE, E, SE, S, SW, W, NW) at 60 m
    9..11   VERIFY_k   fly to the k-th nearest alarm in the UAV's *own* belief,
                       descend to 20 m, hover verify_hover_s, climb back to 60 m
    12      INSPECT    close look right here: descend to 20 m, hover, climb back.
                       Refreshes verified age without an alarm (routine
                       inspection of critical assets; SSP's refresh rule)
    13      RETURN_HOME fly home, land, swap the battery, take off (voluntary;
                       the reserve rule forces the same trip if the policy waits
                       too long, and that intervention is the battery cost g_bat)

The 50 m step matches the coarse observation blocks. All transit is at 60 m, so
moving always screens; only VERIFY and INSPECT go low.

Masks (True = allowed):
  MOVE_d    target inside the site, straight path clear of no-fly cells
  VERIFY_k  at least k+1 known alarms, straight path clear of no-fly cells
  INSPECT   always allowed in mission (the UAV is over a flyable cell)
  RETURN    energy margin before a forced return <= return_band (no premature trips;
            offering it at <= 50 % charge made a near-random policy learn
            "returning is bad" and never try it again: trial 2)
  STAY      always allowed; when returning/swapping it is the *only* allowed
            action and is ignored (the reserve rule is in control)
A UAV that cannot move anywhere can always STAY, so every mask has a True.

Durations differ (MOVE ~5-8 s, STAY 5 s, VERIFY ~40 s plus transit). MAPPO
handles this by discounting each decision with gamma ** duration (Task 7b).
A VERIFY whose target alarm disappears from the UAV's belief (a teammate
verified it) before the descent starts is aborted, so the UAV decides again.
"""

from __future__ import annotations

import numpy as np

from .comms import Belief
from .config import CEPSConfig
from .energy import energy_margin
from .site import SiteMap
from .uav import UAV

DIRECTIONS = {"N": (0, -1), "NE": (1, -1), "E": (1, 0), "SE": (1, 1),
              "S": (0, 1), "SW": (-1, 1), "W": (-1, 0), "NW": (-1, -1)}   # y grows southwards
STAY = 0
MOVE = {name: 1 + i for i, name in enumerate(DIRECTIONS)}


def n_actions(cfg: CEPSConfig) -> int:
    return 1 + len(DIRECTIONS) + cfg.n_alarm_slots + 2


def verify_actions(cfg: CEPSConfig) -> range:
    return range(1 + len(DIRECTIONS), 1 + len(DIRECTIONS) + cfg.n_alarm_slots)


def inspect_action(cfg: CEPSConfig) -> int:
    return n_actions(cfg) - 2


def return_action(cfg: CEPSConfig) -> int:
    return n_actions(cfg) - 1


def action_names(cfg: CEPSConfig) -> list[str]:
    return (["STAY"] + [f"MOVE_{d}" for d in DIRECTIONS] + [f"VERIFY_{k}" for k in range(cfg.n_alarm_slots)]
            + ["INSPECT", "RETURN_HOME"])


def home_xy(site: SiteMap) -> tuple[float, float]:
    r, c = site.home_cell
    return (c + 0.5) * site.cell_size_m, (r + 0.5) * site.cell_size_m


def block_m(cfg: CEPSConfig) -> float:
    return cfg.site_size_m / cfg.obs_coarse_blocks


def path_clear(site: SiteMap, x0: float, y0: float, x1: float, y1: float, step_m: float = 2.0) -> bool:
    """True if the straight segment stays inside the site and off no-fly cells."""
    n = max(2, int(np.ceil(np.hypot(x1 - x0, y1 - y0) / step_m)) + 1)
    xs, ys = np.linspace(x0, x1, n), np.linspace(y0, y1, n)
    size = site.n * site.cell_size_m
    if xs.min() < 0 or ys.min() < 0 or xs.max() >= size or ys.max() >= size:
        return False
    cols = (xs // site.cell_size_m).astype(int)
    rows = (ys // site.cell_size_m).astype(int)
    return bool(site.flyable[rows, cols].all())


def nearest_alarms(belief: Belief, x: float, y: float, site: SiteMap, k: int) -> list[tuple[int, int]]:
    rows, cols = np.nonzero(belief.alarm())
    if rows.size == 0:
        return []
    d = np.hypot((cols + 0.5) * site.cell_size_m - x, (rows + 0.5) * site.cell_size_m - y)
    order = np.argsort(d, kind="stable")[:k]
    return [(int(rows[i]), int(cols[i])) for i in order]


def _cell_centre(cell: tuple[int, int], site: SiteMap) -> tuple[float, float]:
    r, c = cell
    return (c + 0.5) * site.cell_size_m, (r + 0.5) * site.cell_size_m


def action_mask(uav: UAV, belief: Belief, site: SiteMap, cfg: CEPSConfig) -> np.ndarray:
    mask = np.zeros(n_actions(cfg), dtype=bool)
    mask[STAY] = True
    if uav.mode != "mission":
        return mask
    b = block_m(cfg)
    for name, (dx, dy) in DIRECTIONS.items():
        mask[MOVE[name]] = path_clear(site, uav.x, uav.y, uav.x + dx * b, uav.y + dy * b)
    for k, cell in enumerate(nearest_alarms(belief, uav.x, uav.y, site, cfg.n_alarm_slots)):
        tx, ty = _cell_centre(cell, site)
        mask[1 + len(DIRECTIONS) + k] = path_clear(site, uav.x, uav.y, tx, ty)
    mask[inspect_action(cfg)] = True
    if uav.battery is not None:
        hx, hy = home_xy(site)
        margin = energy_margin(uav.battery.energy_j, float(np.hypot(uav.x - hx, uav.y - hy)), uav.h, cfg)
        mask[return_action(cfg)] = margin <= cfg.return_band
    return mask


def apply_action(uav: UAV, action: int, belief: Belief, site: SiteMap, cfg: CEPSConfig) -> None:
    """Turn an (allowed) action into a waypoint plan on the UAV."""
    if not action_mask(uav, belief, site, cfg)[action]:
        raise ValueError(f"action {action_names(cfg)[action]} is masked for {uav.name}")
    if uav.mode != "mission":
        return                                                  # reserve rule is flying
    h, b = cfg.screen_altitude_m, block_m(cfg)
    uav.macro, uav.macro_target = action, None
    if action == return_action(cfg):
        uav.go_home(*home_xy(site))
        uav.macro = action
    elif action == inspect_action(cfg):
        uav.set_plan([(uav.x, uav.y, cfg.verify_altitude_m, cfg.verify_hover_s), (uav.x, uav.y, h, 0.0)])
    elif action == STAY:
        uav.set_plan([(uav.x, uav.y, h, cfg.macro_min_s)])
    elif action <= len(DIRECTIONS):
        dx, dy = list(DIRECTIONS.values())[action - 1]
        uav.set_plan([(uav.x + dx * b, uav.y + dy * b, h, 0.0)])
    else:
        cell = nearest_alarms(belief, uav.x, uav.y, site, cfg.n_alarm_slots)[action - 1 - len(DIRECTIONS)]
        tx, ty = _cell_centre(cell, site)
        uav.macro_target = cell
        uav.set_plan([(tx, ty, h, 0.0), (tx, ty, cfg.verify_altitude_m, cfg.verify_hover_s), (tx, ty, h, 0.0)])


def macro_done(uav: UAV, belief: Belief) -> bool:
    """True when the UAV needs a new decision: plan finished, or its VERIFY
    target is no longer alarmed in its own belief before the descent began."""
    if uav.mode != "mission":
        return False
    if uav.idle:
        return True
    if uav.macro_target is not None and uav.wp == 0 and not belief.alarm()[uav.macro_target]:
        uav.set_plan([])
        return True
    return False

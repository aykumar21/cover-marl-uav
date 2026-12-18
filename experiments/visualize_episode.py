"""Top-down 2D viewer for CEPS, driven by a *scripted* demo (no learning yet).

Three panels per frame:
  1. facility zones, drones (dot), camera footprints (box; amber = valid L1 look),
     events (red = unseen, orange = screened/alarm, green = confirmed),
     false alarms (orange outline on an empty cell)
  2. screened age A_s per cell  (green = fresh, red = stale, grey = no-fly)
  3. verified age A_v per cell

The demo: UAV-1 and UAV-2 sweep lawnmower lanes at 60 m (L0 screening);
UAV-3 is a simple responder built on the macro-actions: VERIFY_0 (nearest
known alarm) when allowed, otherwise STAY. It only knows alarms that reached it by
radio (150 m, relayed drone to drone). Every drone has a battery; when the
reserve rule fires it flies home, lands, swaps the battery and resumes. It exists to check the environment
pieces visually, not as a baseline.

Usage (repo root):  python -m experiments.visualize_episode [out.gif] [steps] [seed]
"""

from __future__ import annotations

import sys
import numpy as np
from PIL import Image, ImageDraw

from envs.ceps.actions import (DIRECTIONS, MOVE, STAY, action_mask, apply_action, block_m, macro_done,
                               nearest_alarms)
from envs.ceps.aoi import footprint_half_width_m, l1_valid
from envs.ceps.config import CEPSConfig
from envs.ceps.site import ZONE_COLOURS
from envs.ceps.sim import CEPSSim
from envs.ceps.uav import UAV

PANEL = 300          # pixels per panel side


def lawnmower(lanes_y, h=60.0):
    pts = []
    for i, y in enumerate(lanes_y):
        xs = (20.0, 380.0) if i % 2 == 0 else (380.0, 20.0)
        pts += [(xs[0], y, h, 0.0), (xs[1], y, h, 0.0)]
    return pts


Drone = UAV          # older name, kept for the tests


def make_demo_team(cfg: CEPSConfig | None = None) -> list[UAV]:
    cfg = cfg or CEPSConfig()
    d1 = UAV.from_config("UAV-1", cfg, waypoints=lawnmower([42.0, 126.0]), x=40.0, y=35.0)
    d2 = UAV.from_config("UAV-2", cfg, waypoints=lawnmower([210.0, 294.0, 378.0]), x=40.0, y=35.0)
    d3 = UAV.from_config("UAV-3", cfg, x=200.0, y=200.0, loop=False)   # responder, starts mid-site
    return [d1, d2, d3]


def responder_choice(uav: UAV, belief, site, cfg: CEPSConfig) -> int:
    """Scripted rule: first allowed VERIFY slot (nearest first); if all are
    blocked by no-fly zones, the allowed MOVE that gets closest to the nearest
    alarm; otherwise STAY."""
    m = action_mask(uav, belief, site, cfg)
    slots = np.flatnonzero(m[9:]) + 9
    if slots.size:
        return int(slots[0])
    alarms = nearest_alarms(belief, uav.x, uav.y, site, 1)
    if not alarms:
        return STAY
    tx, ty = (alarms[0][1] + 0.5) * cfg.cell_size_m, (alarms[0][0] + 0.5) * cfg.cell_size_m
    b = block_m(cfg)
    best, best_d = STAY, np.hypot(tx - uav.x, ty - uav.y)
    for name, (dx, dy) in DIRECTIONS.items():
        d = np.hypot(tx - uav.x - dx * b, ty - uav.y - dy * b)
        if m[MOVE[name]] and d < best_d:
            best, best_d = MOVE[name], d
    return best


def age_colours(age: np.ndarray, max_age: int, flyable: np.ndarray) -> np.ndarray:
    t = (age / max_age)[..., None]
    fresh, stale = np.array([60, 170, 90]), np.array([215, 60, 50])
    rgb = (fresh * (1 - t) + stale * t).astype(np.uint8)
    rgb[~flyable] = (120, 120, 120)
    return rgb


def grid_panel(rgb_grid: np.ndarray) -> Image.Image:
    return Image.fromarray(rgb_grid).resize((PANEL, PANEL), Image.NEAREST)


def render(site, aoi, drones, cfg, t, events, false_alarms, adj=None) -> Image.Image:
    s = PANEL / cfg.site_size_m
    zones = grid_panel(ZONE_COLOURS[site.zone])
    draw = ImageDraw.Draw(zones)
    if adj is not None:                                  # radio links in range this step
        for i, j in zip(*np.nonzero(np.triu(adj))):
            a, b = drones[i], drones[j]
            draw.line([a.x * s, a.y * s, b.x * s, b.y * s], fill=(90, 110, 200), width=1)
    c = cfg.cell_size_m * s
    for r, col in zip(*np.nonzero(false_alarms & aoi.alarm)):
        draw.rectangle([col * c, r * c, (col + 1) * c, (r + 1) * c], outline=(242, 165, 65), width=2)
    for e in events.events:
        if not (e.t_start <= t < e.t_end or (e.t_confirmed is not None and t - e.t_confirmed < 30)):
            continue
        if e.t_confirmed is not None:
            fill = (40, 160, 70)
        elif e.t_screened is not None:
            fill = (242, 140, 40)
        else:
            fill = (200, 30, 30)
        cx, cy, rr = (e.col + 0.5) * c, (e.row + 0.5) * c, 5
        draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=fill, outline=(255, 255, 255))
    for d in drones:
        if not d.sensing:
            r = 4
            draw.ellipse([d.x * s - r, d.y * s - r, d.x * s + r, d.y * s + r], fill=(150, 150, 150))
            continue
        w = footprint_half_width_m(d.h, cfg.camera_half_fov_deg)
        valid = l1_valid(d.h, d.speed, d.dwell, cfg)
        box = [(d.x - w) * s, (d.y - w) * s, (d.x + w) * s, (d.y + w) * s]
        draw.rectangle(box, outline=(242, 165, 65) if valid else (30, 40, 70), width=3 if valid else 1)
        r = 4
        draw.ellipse([d.x * s - r, d.y * s - r, d.x * s + r, d.y * s + r], fill=(20, 30, 60))
    panels = [zones, grid_panel(age_colours(aoi.screened_age, aoi.max_age, aoi.flyable)),
              grid_panel(age_colours(aoi.verified_age, aoi.max_age, aoi.flyable))]
    frame = Image.new("RGB", (3 * PANEL + 40, PANEL + 52), (255, 255, 255))
    titles = ["Facility, drones, camera view", "Screened age (glanced)", "Verified age (confirmed)"]
    td = ImageDraw.Draw(frame)
    for i, (p, title) in enumerate(zip(panels, titles)):
        x0 = 10 + i * (PANEL + 10)
        frame.paste(p, (x0, 30))
        td.text((x0, 10), title, fill=(20, 30, 60))
    label = lambda d: "swap" if d.mode == "swapping" else f"{d.h:2.0f} m"
    status = "  ".join(f"{d.name}: {label(d)} {100 * d.battery.soc:3.0f}%" for d in drones)
    sm = events.summary(t + 1)
    tally = f"events {sm['events']}: confirmed {sm['confirmed']}, alarms open {int(aoi.alarm.sum())}"
    td.text((10, PANEL + 36), f"t = {t:3d} s   {status}   {tally}", fill=(20, 30, 60))
    return frame


def run_episode(steps: int, seed: int = 0, render_every: int = 0, cfg: CEPSConfig | None = None):
    """Scripted episode on CEPSSim. Returns (summary, frames)."""
    cfg = cfg or CEPSConfig()
    sim = CEPSSim(cfg, seed, uavs=make_demo_team(cfg))
    responder, rb = sim.uavs[2], sim.beliefs[2]
    alarm_known, frames = [], []
    for t in range(steps):
        if macro_done(responder, rb):                     # scripted policy on the macro-actions
            apply_action(responder, responder_choice(responder, rb, sim.site, cfg), rb, sim.site, cfg)
        sim.tick()
        if sim.aoi.alarm.any():
            alarm_known.append((rb.alarm() & sim.aoi.alarm).sum() / sim.aoi.alarm.sum())
        if render_every and t % render_every == 0:
            frames.append(render(sim.site, sim.aoi, sim.uavs, cfg, t, sim.events, sim.false_seen, sim.adj))
    summary = sim.summary()
    summary["responder_knows_alarms"] = round(float(np.mean(alarm_known)), 2) if alarm_known else None
    summary["obs_dim"], summary["state_dim"] = sim.obs(0).size, sim.state().size
    return summary, frames


def main(out: str = "docs/ceps_demo.gif", steps: str = "600", seed: str = "1") -> None:
    summary, frames = run_episode(int(steps), int(seed), render_every=4)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=80, loop=0)
    print(f"saved {out} ({len(frames)} frames)")
    print(summary)


if __name__ == "__main__":
    main(*sys.argv[1:])

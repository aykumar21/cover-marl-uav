"""Top-down 2D viewer for CEPS, driven by a *scripted* demo (no learning yet).

Three panels per frame:
  1. facility zones, drones (dot), camera footprints (box; amber = valid L1 look),
     events (red = unseen, orange = screened/alarm, green = confirmed),
     false alarms (orange outline on an empty cell)
  2. screened age A_s per cell  (green = fresh, red = stale, grey = no-fly)
  3. verified age A_v per cell

The demo: UAV-1 and UAV-2 sweep lawnmower lanes at 60 m (L0 screening);
UAV-3 is a simple responder that flies to the nearest alarm, descends to 20 m,
hovers to verify (L1) and climbs back. It exists to check the environment
pieces visually, not as a baseline.

Usage (repo root):  python -m experiments.visualize_episode [out.gif] [steps] [seed]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

from envs.ceps.aoi import AoIState, footprint_half_width_m, footprint_mask, l1_valid
from envs.ceps.config import CEPSConfig
from envs.ceps.detection import screen, verify
from envs.ceps.events import EventProcess
from envs.ceps.site import NO_FLY, ZONE_COLOURS, build_primary_site

PANEL = 300          # pixels per panel side
CRUISE = 10.0        # m/s
CLIMB = 3.0          # m/s


@dataclass
class Drone:
    name: str
    waypoints: list            # (x, y, h, hover_s)
    x: float = 0.0
    y: float = 0.0
    h: float = 60.0
    speed: float = 0.0
    dwell: float = 0.0
    wp: int = 0
    hovered: float = 0.0
    loop: bool = True          # patrol drones repeat their route; the responder does not

    @property
    def idle(self) -> bool:
        return not self.loop and self.wp >= len(self.waypoints)

    def step(self, dt: float) -> None:
        if self.idle:
            self.speed = 0.0
            self.dwell = 0.0 if self.h > 25.0 else self.dwell + dt
            return
        tx, ty, th, hover = self.waypoints[self.wp % len(self.waypoints)]
        dx, dy, dh = tx - self.x, ty - self.y, th - self.h
        dist = float(np.hypot(dx, dy))
        if abs(dh) > 1e-6:                                   # change altitude first, then move
            self.h += float(np.clip(dh, -CLIMB * dt, CLIMB * dt))
            self.speed = 0.0
        elif dist > 1e-6:
            move = min(dist, CRUISE * dt)
            self.x += dx / dist * move
            self.y += dy / dist * move
            self.speed = move / dt
        else:
            self.speed = 0.0
            self.hovered += dt
            if self.hovered >= hover:
                self.wp += 1
                self.hovered = 0.0
        self.dwell = self.dwell + dt if self.speed == 0.0 and abs(dh) <= 1e-6 else 0.0


def lawnmower(lanes_y, h=60.0):
    pts = []
    for i, y in enumerate(lanes_y):
        xs = (20.0, 380.0) if i % 2 == 0 else (380.0, 20.0)
        pts += [(xs[0], y, h, 0.0), (xs[1], y, h, 0.0)]
    return pts


def make_demo_team() -> list[Drone]:
    d1 = Drone("UAV-1", lawnmower([42.0, 126.0]), x=40.0, y=35.0)
    d2 = Drone("UAV-2", lawnmower([210.0, 294.0, 378.0]), x=40.0, y=35.0)
    d3 = Drone("UAV-3", [], x=200.0, y=200.0, loop=False)          # responder, starts mid-site
    return [d1, d2, d3]


def verify_hop(x: float, y: float) -> list:
    """Fly over (x, y) at 60 m, drop to 20 m, hover 8 s, climb back."""
    return [(x, y, 60.0, 0.0), (x, y, 20.0, 8.0), (x, y, 60.0, 0.0)]


def assign_responder(d: Drone, alarm: np.ndarray, cell: float) -> None:
    """If idle, send the responder to the nearest alarmed cell (greedy, scripted)."""
    if not d.idle:
        return
    rows, cols = np.nonzero(alarm)
    if rows.size == 0:
        return
    cx, cy = (cols + 0.5) * cell, (rows + 0.5) * cell
    i = int(np.argmin(np.hypot(cx - d.x, cy - d.y)))
    d.waypoints, d.wp = verify_hop(float(cx[i]), float(cy[i])), 0


def age_colours(age: np.ndarray, max_age: int, flyable: np.ndarray) -> np.ndarray:
    t = (age / max_age)[..., None]
    fresh, stale = np.array([60, 170, 90]), np.array([215, 60, 50])
    rgb = (fresh * (1 - t) + stale * t).astype(np.uint8)
    rgb[~flyable] = (120, 120, 120)
    return rgb


def grid_panel(rgb_grid: np.ndarray) -> Image.Image:
    return Image.fromarray(rgb_grid).resize((PANEL, PANEL), Image.NEAREST)


def render(site, aoi, drones, cfg, t, events, false_alarms) -> Image.Image:
    s = PANEL / cfg.site_size_m
    zones = grid_panel(ZONE_COLOURS[site.zone])
    draw = ImageDraw.Draw(zones)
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
    status = "   ".join(f"{d.name}: {d.h:3.0f} m" for d in drones)
    sm = events.summary(t + 1)
    tally = f"events {sm['events']}: confirmed {sm['confirmed']}, alarms open {int(aoi.alarm.sum())}"
    td.text((10, PANEL + 36), f"t = {t:3d} s   {status}   {tally}", fill=(20, 30, 60))
    return frame


def run_episode(steps: int, seed: int = 0, render_every: int = 0):
    """Scripted episode. Returns (event summary, frames)."""
    cfg = CEPSConfig()
    rng = np.random.default_rng(seed)
    site = build_primary_site(cfg)
    aoi = AoIState.initial(site, cfg, rng)
    events = EventProcess(site, cfg, rng)
    drones = make_demo_team()
    false_seen = np.zeros_like(aoi.alarm)
    n_false = 0
    frames = []
    for t in range(steps):
        events.step(t)
        assign_responder(drones[2], aoi.alarm, cfg.cell_size_m)
        active = events.active_mask(t)
        screened = np.zeros_like(aoi.alarm)
        verified = np.zeros_like(aoi.alarm)
        new_alarms = np.zeros_like(aoi.alarm)
        confirmed = np.zeros_like(aoi.alarm)
        for d in drones:
            d.step(cfg.sim_dt_s)
            fp = footprint_mask(site, d.x, d.y, d.h, cfg.camera_half_fov_deg)
            if l1_valid(d.h, d.speed, d.dwell, cfg):
                verified |= fp
                confirmed |= verify(fp, active, d.h, d.speed, cfg, rng)
            else:
                screened |= fp
                hits, false = screen(fp, active, d.h, d.speed, cfg, rng)
                new_alarms |= hits | false
                false_seen |= false
                n_false += int((false & ~aoi.alarm).sum())
        for e in events.events:
            if e.active(t):
                if new_alarms[e.row, e.col] and e.t_screened is None:
                    e.t_screened = t
                if confirmed[e.row, e.col]:
                    e.t_confirmed = t
                    e.t_screened = t if e.t_screened is None else e.t_screened
        aoi.step(screened, verified)          # valid looks clear alarms ...
        aoi.raise_alarms(new_alarms & ~verified)   # ... then this step's L0 hits raise new ones
        false_seen &= aoi.alarm
        if render_every and t % render_every == 0:
            frames.append(render(site, aoi, drones, cfg, t, events, false_seen))
    summary = events.summary(steps)
    summary["false_alarms"] = n_false
    return summary, frames


def main(out: str = "docs/ceps_demo.gif", steps: str = "600", seed: str = "1") -> None:
    summary, frames = run_episode(int(steps), int(seed), render_every=4)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=80, loop=0)
    print(f"saved {out} ({len(frames)} frames)")
    print(summary)


if __name__ == "__main__":
    main(*sys.argv[1:])

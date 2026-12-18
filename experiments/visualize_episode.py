"""Top-down 2D viewer for CEPS, driven by a *scripted* demo (no learning yet).

Three panels per frame:
  1. facility zones, drones (dot) and camera footprints (box; amber = valid L1 look)
  2. screened age A_s per cell  (green = fresh, red = stale, grey = no-fly)
  3. verified age A_v per cell

The demo: UAV-1 and UAV-2 sweep lawnmower lanes at 60 m; UAV-3 visits the gate and
substation, descends to 20 m, hovers to verify, and climbs back. It exists to check
the environment pieces visually, not as a baseline.

Usage (repo root):  python -m experiments.visualize_episode [out.gif] [steps]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

from envs.ceps.aoi import AoIState, footprint_half_width_m, footprint_mask, l1_valid
from envs.ceps.config import CEPSConfig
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

    def step(self, dt: float) -> None:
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
    verify_route = [
        (16.0, 205.0, 60.0, 0.0), (16.0, 205.0, 20.0, 8.0), (16.0, 205.0, 60.0, 0.0),     # gate
        (140.0, 200.0, 60.0, 0.0), (140.0, 200.0, 20.0, 8.0), (140.0, 200.0, 60.0, 0.0),  # substation
        (300.0, 243.0, 60.0, 0.0), (300.0, 243.0, 20.0, 8.0), (300.0, 243.0, 60.0, 0.0),  # corridor
    ]
    d3 = Drone("UAV-3", verify_route, x=40.0, y=35.0)
    return [d1, d2, d3]


def age_colours(age: np.ndarray, max_age: int, flyable: np.ndarray) -> np.ndarray:
    t = (age / max_age)[..., None]
    fresh, stale = np.array([60, 170, 90]), np.array([215, 60, 50])
    rgb = (fresh * (1 - t) + stale * t).astype(np.uint8)
    rgb[~flyable] = (120, 120, 120)
    return rgb


def grid_panel(rgb_grid: np.ndarray) -> Image.Image:
    return Image.fromarray(rgb_grid).resize((PANEL, PANEL), Image.NEAREST)


def render(site, aoi, drones, cfg, t) -> Image.Image:
    s = PANEL / cfg.site_size_m
    zones = grid_panel(ZONE_COLOURS[site.zone])
    draw = ImageDraw.Draw(zones)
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
    status = "   ".join(f"{d.name}: {d.h:4.0f} m" for d in drones)
    td.text((10, PANEL + 36), f"t = {t:3d} s   {status}   (amber box = valid L1 look)", fill=(20, 30, 60))
    return frame


def main(out: str = "docs/ceps_demo.gif", steps: str = "360") -> None:
    cfg = CEPSConfig()
    site = build_primary_site(cfg)
    aoi = AoIState.initial(site, cfg, np.random.default_rng(0))
    drones = make_demo_team()
    frames = []
    for t in range(int(steps)):
        screened = np.zeros_like(aoi.alarm)
        verified = np.zeros_like(aoi.alarm)
        for d in drones:
            d.step(cfg.sim_dt_s)
            fp = footprint_mask(site, d.x, d.y, d.h, cfg.camera_half_fov_deg)
            screened |= fp
            if l1_valid(d.h, d.speed, d.dwell, cfg):
                verified |= fp
        aoi.step(screened, verified)
        if t % 3 == 0:
            frames.append(render(site, aoi, drones, cfg, t))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=80, loop=0)
    print(f"saved {out} ({len(frames)} frames)")


if __name__ == "__main__":
    main(*sys.argv[1:])

"""Top-down 2D viewer for CEPS, driven by a *scripted* demo (no learning yet).

Three panels per frame:
  1. facility zones, drones (dot), camera footprints (box; amber = valid L1 look),
     events (red = unseen, orange = screened/alarm, green = confirmed),
     false alarms (orange outline on an empty cell)
  2. screened age A_s per cell  (green = fresh, red = stale, grey = no-fly)
  3. verified age A_v per cell

The demo: UAV-1 and UAV-2 sweep lawnmower lanes at 60 m (L0 screening);
UAV-3 is a simple responder that flies to the nearest alarm, descends to 20 m,
hovers to verify (L1) and climbs back. It only knows alarms that reached it by
radio (150 m, relayed drone to drone). Every drone has a battery; when the
reserve rule fires it flies home, lands, swaps the battery and resumes. It exists to check the environment
pieces visually, not as a baseline.

Usage (repo root):  python -m experiments.visualize_episode [out.gif] [steps] [seed]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

from envs.ceps.aoi import AoIState, footprint_half_width_m, footprint_mask, l1_valid
from envs.ceps.comms import Belief, gossip, links
from envs.ceps.config import CEPSConfig
from envs.ceps.detection import screen, verify
from envs.ceps.energy import Battery, compute_power_w, propulsion_power_w
from envs.ceps.events import EventProcess
from envs.ceps.observation import actor_obs, global_state, own_features
from envs.ceps.site import NO_FLY, ZONE_COLOURS, build_primary_site

PANEL = 300          # pixels per panel side
CRUISE = CEPSConfig().cruise_speed_mps
CLIMB = CEPSConfig().climb_speed_mps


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
    vz: float = 0.0
    battery: Battery | None = None
    mode: str = "mission"      # mission | returning | swapping
    swap_left: float = 0.0
    saved: tuple = ()          # mission (waypoints, wp, loop) kept while away

    @property
    def idle(self) -> bool:
        return not self.loop and self.wp >= len(self.waypoints)

    @property
    def sensing(self) -> bool:
        return self.mode != "swapping" and self.h > 1.0

    def go_home(self, hx: float, hy: float) -> None:
        self.saved = (self.waypoints, self.wp, self.loop)
        self.waypoints, self.wp, self.loop = [(hx, hy, 60.0, 0.0), (hx, hy, 0.0, 0.0)], 0, False
        self.mode = "returning"

    def update_mode(self, cfg: CEPSConfig) -> None:
        if self.mode == "returning" and self.idle:
            self.mode, self.swap_left = "swapping", cfg.swap_s
        elif self.mode == "swapping":
            self.swap_left -= cfg.sim_dt_s
            if self.swap_left <= 0:
                self.battery.swap()
                waypoints, wp, loop = self.saved
                if not loop:                                    # responder: just take off again
                    waypoints, wp = [(self.x, self.y, 60.0, 0.0)], 0
                self.waypoints, self.wp, self.loop, self.mode = waypoints, wp, loop, "mission"

    def step(self, dt: float) -> None:
        h0 = self.h
        self._move(dt)
        self.vz = (self.h - h0) / dt

    def _move(self, dt: float) -> None:
        if self.mode == "swapping":
            self.speed, self.dwell = 0.0, 0.0
            return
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
    if not d.idle or d.mode != "mission":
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
    """Scripted episode. Returns (event summary, frames)."""
    cfg = cfg or CEPSConfig()
    rng = np.random.default_rng(seed)
    site = build_primary_site(cfg)
    aoi = AoIState.initial(site, cfg, rng)
    events = EventProcess(site, cfg, rng)
    drones = make_demo_team()
    for d in drones:
        d.battery = Battery.initial(cfg, rng)
    r0, c0 = site.home_cell
    hx, hy = (c0 + 0.5) * cfg.cell_size_m, (r0 + 0.5) * cfg.cell_size_m
    energy = {"l0_kj": 0.0, "l1_kj": 0.0, "transit_kj": 0.0}
    returns, reserve_steps = 0, 0
    beliefs = [Belief.from_truth(aoi, len(drones)) for _ in drones]
    false_seen = np.zeros_like(aoi.alarm)
    n_false = 0
    belief_err, alarm_known, adj = [], [], None
    frames = []
    for t in range(steps):
        events.step(t)
        assign_responder(drones[2], beliefs[2].alarm(), cfg.cell_size_m)   # acts on its own belief
        active = events.active_mask(t)
        screened = np.zeros_like(aoi.alarm)
        verified = np.zeros_like(aoi.alarm)
        new_alarms = np.zeros_like(aoi.alarm)
        confirmed = np.zeros_like(aoi.alarm)
        for i, d in enumerate(drones):
            d.update_mode(cfg)
            if d.mode == "mission" and d.battery.must_return(float(np.hypot(d.x - hx, d.y - hy)), d.h, cfg):
                d.go_home(hx, hy)
                returns += 1
            d.step(cfg.sim_dt_s)
            valid = d.sensing and l1_valid(d.h, d.speed, d.dwell, cfg)
            if d.mode != "swapping":
                p = propulsion_power_w(d.speed, d.vz) + compute_power_w("l1" if valid else "l0", cfg)
                used = d.battery.drain(p, cfg.sim_dt_s) / 1000.0
                key = "l1_kj" if valid else ("transit_kj" if d.mode == "returning" else "l0_kj")
                energy[key] += used
                reserve_steps += d.battery.below_reserve(cfg) and d.h > 1.0
            beliefs[i].report_self(i, t, d.x, d.y, d.h, d.battery.soc)
            if not d.sensing:
                continue
            fp = footprint_mask(site, d.x, d.y, d.h, cfg.camera_half_fov_deg)
            none = np.zeros_like(fp)
            if valid:
                verified |= fp
                confirmed |= verify(fp, active, d.h, d.speed, cfg, rng)
                beliefs[i].observe(t, none, fp, none)
            else:
                screened |= fp
                hits, false = screen(fp, active, d.h, d.speed, cfg, rng)
                new_alarms |= hits | false
                false_seen |= false
                n_false += int((false & ~aoi.alarm).sum())
                beliefs[i].observe(t, fp, none, hits | false)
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
        positions = np.array([(d.x, d.y, d.h) for d in drones])
        adj = links(positions, cfg.comm_range_m, cfg.comm_drop_prob, rng)
        gossip(beliefs, adj)
        fly = site.flyable
        belief_err.append(np.mean([np.abs(b.ages(t)[0] - aoi.screened_age)[fly].mean() for b in beliefs]))
        if aoi.alarm.any():
            alarm_known.append((beliefs[2].alarm() & aoi.alarm).sum() / aoi.alarm.sum())
        if render_every and t % render_every == 0:
            frames.append(render(site, aoi, drones, cfg, t, events, false_seen, adj))
    summary = events.summary(steps)
    summary["false_alarms"] = n_false
    summary["energy_kj"] = {k: round(v, 1) for k, v in energy.items()}
    summary["returns_home"] = returns
    summary["steps_below_reserve"] = int(reserve_steps)
    summary["belief_error_s"] = round(float(np.mean(belief_err)) * cfg.sim_dt_s, 1)
    summary["responder_knows_alarms"] = round(float(np.mean(alarm_known)), 2) if alarm_known else None
    obs = [actor_obs(i, beliefs[i], site, cfg, steps - 1, d.speed, d.mode) for i, d in enumerate(drones)]
    own = [own_features(d.x, d.y, d.h, d.speed, d.battery.soc, d.mode, cfg) for d in drones]
    state = global_state(aoi.screened_age, aoi.verified_age, aoi.alarm, events.active_mask(steps - 1),
                         site, cfg, own)
    summary["obs_dim"], summary["state_dim"] = obs[0].size, state.size
    return summary, frames


def main(out: str = "docs/ceps_demo.gif", steps: str = "600", seed: str = "1") -> None:
    summary, frames = run_episode(int(steps), int(seed), render_every=4)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=80, loop=0)
    print(f"saved {out} ({len(frames)} frames)")
    print(summary)


if __name__ == "__main__":
    main(*sys.argv[1:])

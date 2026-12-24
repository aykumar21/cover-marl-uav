"""UAV point-mass kinematics shared by the environment, viewer and baselines.

A UAV follows a plan of waypoints (x, y, h, hover_s): it changes altitude
first (vertical speed `climb`), then flies straight at `cruise`, then hovers
for hover_s. With cfg.flight_model = "px4" it also accelerates, brakes before
a waypoint and lands slowly, like PX4 (flight_model.md). Speed and dwell time feed the L1 validity rule (N2); speed and
vertical speed feed the energy model.

Modes: mission (follows its plan), returning (reserve rule fired: fly home
and land), swapping (on the ground for swap_s, then back to the mission).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import CEPSConfig
from .energy import Battery, descent_rate

SUBSTEP_S = 0.1            # integration step of the px4 flight model


@dataclass
class UAV:
    name: str
    waypoints: list            # plan: (x, y, h, hover_s) waypoints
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
    cruise: float = 10.0       # m/s, from CEPSConfig.cruise_speed_mps
    climb: float = 3.0         # m/s, from CEPSConfig.climb_speed_mps
    look_alt: float = 25.0     # dwell only counts at or below this altitude (h_v)
    flight: CEPSConfig | None = None    # set: px4 flight model; None: instant start and stop
    vel: tuple = (0.0, 0.0)    # current velocity (px4 model), kept from one plan to the next
    macro: int = -1            # current macro-action id (-1: none / scripted)
    macro_target: tuple | None = None   # (row, col) of a VERIFY target
    trips_home: int = 0        # every go_home(), forced or chosen
    last_l1_t: float = 0.0     # last tick L1 ran (h <= h_v), set by the sim

    @classmethod
    def from_config(cls, name: str, cfg: CEPSConfig, **kw) -> "UAV":
        waypoints = kw.pop("waypoints", [])
        kw.setdefault("loop", bool(waypoints))          # an empty plan must not loop
        return cls(name, waypoints, cruise=cfg.cruise_speed_mps, climb=cfg.climb_speed_mps,
                   look_alt=cfg.h_v_m, flight=cfg if cfg.flight_model == "px4" else None, **kw)

    def set_plan(self, waypoints: list) -> None:
        """Replace the current plan (one-shot; used by macro-actions)."""
        self.waypoints, self.wp, self.loop, self.hovered = list(waypoints), 0, False, 0.0

    @property
    def idle(self) -> bool:
        return not self.loop and self.wp >= len(self.waypoints)

    @property
    def sensing(self) -> bool:
        return self.mode != "swapping" and self.h > 1.0

    def go_home(self, hx: float, hy: float) -> None:
        self.trips_home += 1
        self.macro_target = None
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
                if not loop:                                    # one-shot plans: take off, then decide again
                    waypoints, wp = [(self.x, self.y, 60.0, 0.0)], 0
                    self.macro, self.macro_target = -1, None
                self.waypoints, self.wp, self.loop, self.mode = waypoints, wp, loop, "mission"

    def step(self, dt: float) -> None:
        h0 = self.h
        self._move(dt) if self.flight is None else self._move_px4(dt)
        self.vz = (self.h - h0) / dt

    def _arrived(self, dist_left: float, hover: float) -> None:
        """Reaching a waypoint with nothing left to do moves on in the same step."""
        if dist_left <= 1e-6 and hover <= 0.0:
            self.wp += 1
            self.hovered = 0.0

    def _move(self, dt: float) -> None:
        if self.mode == "swapping":
            self.speed, self.dwell = 0.0, 0.0
            return
        if self.idle:
            self.speed = 0.0
            self.dwell = 0.0 if self.h > self.look_alt else self.dwell + dt
            return
        tx, ty, th, hover = self.waypoints[self.wp % len(self.waypoints)]
        dx, dy, dh = tx - self.x, ty - self.y, th - self.h
        dist = float(np.hypot(dx, dy))
        if abs(dh) > 1e-6:                                   # change altitude first, then move
            self.h += float(np.clip(dh, -self.climb * dt, self.climb * dt))
            self.speed = 0.0
            if abs(th - self.h) <= 1e-6:
                self.h = th
                self._arrived(dist, hover)
        elif dist > 1e-6:
            move = min(dist, self.cruise * dt)
            self.x += dx / dist * move
            self.y += dy / dist * move
            self.speed = move / dt
            if move >= dist - 1e-9:
                self.x, self.y = tx, ty
                self._arrived(0.0, hover)
        elif not self.loop and len(self.waypoints) == 0:
            self.speed = 0.0
        else:
            self.speed = 0.0
            self.hovered += dt
            if self.hovered >= hover:
                self.wp += 1
                self.hovered = 0.0
        self.dwell = self.dwell + dt if self.speed == 0.0 and abs(dh) <= 1e-6 else 0.0

    def _move_px4(self, dt: float) -> None:
        cfg, path = self.flight, 0.0
        for _ in range(int(round(dt / SUBSTEP_S))):
            if self.mode == "swapping":
                self.vel, self.dwell = (0.0, 0.0), 0.0
                break
            if self.idle:                                    # waits for the next decision, velocity kept
                self.dwell = 0.0 if self.h > self.look_alt or self.vel != (0.0, 0.0) else self.dwell + SUBSTEP_S
                continue
            tx, ty, th, hover = self.waypoints[self.wp % len(self.waypoints)]
            dx, dy, dh = tx - self.x, ty - self.y, th - self.h
            dist = math.hypot(dx, dy)
            if abs(dh) > 1e-6:                               # change altitude first, then move
                rate = self.climb if dh > 0 else descent_rate(self.h, th <= 0.0, cfg)
                self.h = th if abs(dh) <= rate * SUBSTEP_S else self.h + math.copysign(rate * SUBSTEP_S, dh)
                self.vel, self.dwell = (0.0, 0.0), 0.0
                if self.h == th:
                    self._arrived(dist, hover)
            elif dist > 1e-6:
                ux, uy = dx / dist, dy / dist
                v = min(self.cruise, max(0.0, self.vel[0] * ux + self.vel[1] * uy) + cfg.accel_mps2 * SUBSTEP_S,
                        cfg.pos_gain * dist)
                step = v * SUBSTEP_S
                self.x, self.y, self.vel, self.dwell = self.x + ux * step, self.y + uy * step, (v * ux, v * uy), 0.0
                path += step
                if dist - step <= max(cfg.arrive_m, 1e-3):
                    self.x, self.y = tx, ty
                    self._arrived(0.0, hover)
            else:
                self.vel = (0.0, 0.0)
                self.hovered += SUBSTEP_S
                self.dwell += SUBSTEP_S
                if self.hovered >= hover - 1e-9:
                    self.wp += 1
                    self.hovered = 0.0
        self.speed = path / dt

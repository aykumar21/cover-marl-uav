import numpy as np
import pytest

from envs.ceps.actions import MOVE, apply_action, inspect_action
from envs.ceps.config import CEPSConfig
from envs.ceps.env import CEPSEnv
from px4_bridge.flight_check import Sample, fly, layer_a, report, route


class FakeDrone:
    """Flies straight at the target at fixed speeds, and starts and stops instantly."""

    def __init__(self, climb=3.0, cruise=10.0, stuck=False, dt=0.05):
        self.p, self.t, self.dt = np.zeros(3), 0.0, dt
        self.climb, self.cruise, self.stuck = climb, cruise, stuck
        self.target, self.landing = np.zeros(3), False

    def goto(self, x, y, h):
        self.target, self.landing = np.array([x, y, h], float), False

    def land(self):
        self.target, self.landing = np.array([*self.p[:2], 0.0]), True

    def poll(self):
        d = np.zeros(3) if self.stuck else self.target - self.p
        flat = np.hypot(*d[:2])
        step = np.array([*(d[:2] * min(1.0, self.cruise * self.dt / max(flat, 1e-9))),
                         np.clip(d[2], -self.climb * self.dt, self.climb * self.dt)])
        self.p, self.t = self.p + step, self.t + self.dt
        v = step / self.dt
        return Sample(self.t, *self.p, float(np.hypot(*v[:2])), v[2], self.landing and self.p[2] < 0.01)


def test_route_is_what_the_policy_actions_plan():
    env = CEPSEnv()
    env.reset(0)
    cfg, sim, parts = env.cfg, env.sim, route(env.cfg)
    uav = sim.uavs[0]
    uav.h = cfg.screen_altitude_m
    plans = {}
    uav.battery.swap()
    for name, action in (("MOVE", MOVE["E"]), ("INSPECT", inspect_action(cfg))):
        uav.x, uav.y = 25.0, 25.0
        apply_action(uav, action, sim.beliefs[0], sim.site, cfg)
        plans[name] = [(x - 25.0, y - 25.0, h, hover) for x, y, h, hover in uav.waypoints]
    first = parts[1]
    assert plans["MOVE"] == [(*first.target, first.hover_s)]
    low = [p for p in parts if p.macro == "INSPECT"]
    (_, _, lo, hover), (_, _, hi, _) = plans["INSPECT"]
    assert [p.target[2] for p in low] == [lo, lo, hi] and low[1].hover_s == hover
    assert parts[-1].land and parts[-1].target[:2] == (0.0, 0.0)


def test_a_drone_that_flies_like_layer_a_matches_it():
    cfg = CEPSConfig(flight_model="instant")          # the fake drone starts and stops at once
    parts = route(cfg)
    sim, flown = layer_a(parts, cfg), fly(FakeDrone(), parts, cfg)
    for a, b in zip(sim, flown):
        assert abs(a.time_s - b.time_s) <= cfg.sim_dt_s + 0.2, (a, b)       # Layer A rounds up to 1 s steps
    assert sum(r.energy_kj for r in flown) == pytest.approx(sum(r.energy_kj for r in sim), rel=0.06)
    assert len(report(sim, flown)) == len(parts) + 2


def test_slow_descent_and_a_stuck_drone_are_noticed():
    cfg = CEPSConfig()
    parts = route(cfg)
    slow = fly(FakeDrone(climb=1.5), parts, cfg)
    descend = next(r for r in slow if r.part == "descend")
    assert descend.time_s == pytest.approx(40 / 1.5, abs=1.0)
    with pytest.raises(TimeoutError):
        fly(FakeDrone(stuck=True), parts, cfg)

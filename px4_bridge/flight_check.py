"""Flight check: do our macro-actions take as long, and cost as much, in PX4 as in Layer A?

One simulated drone flies the macro-actions the policy uses (take-off, MOVE, STAY, INSPECT,
VERIFY, RETURN_HOME). Each part is timed on the simulator's own clock and compared with the
training simulator. Energy is our own model (envs/ceps/energy.py) applied to the flown speeds,
because PX4's simulated battery only drains with time. No learned policy is involved.

Usage (repo root, PX4 SITL already running; needs numpy and pymavlink):
    python -m px4_bridge.flight_check                     # flies the route twice, ~3 min each
    python -m px4_bridge.flight_check --speeds matched    # only with our speed limits
Speeds: "px4" = PX4's own limits; "matched" = limits set to Layer A's cruise and climb speed
(put back afterwards). SIMULATION ONLY: it refuses to fly without PX4's simulated battery.

Coordinates as in Layer A: x east, y south, h up, in metres from the take-off point.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from envs.ceps.actions import DIRECTIONS, block_m
from envs.ceps.config import CEPSConfig
from envs.ceps.energy import compute_power_w, propulsion_power_w
from envs.ceps.uav import UAV

NEAR_M, SETTLED_M, SETTLED_MPS = 2.0, 1.0, 0.5   # "near" = still moving; "settled" = part finished
TIMEOUT_S = 180.0                                # simulated seconds allowed per part
VERIFY_TRANSIT_M = 100.0                         # example distance to an alarm


@dataclass
class Sample:
    t: float        # s, vehicle clock
    x: float
    y: float
    h: float
    v: float        # horizontal speed
    vz: float       # up positive
    landed: bool = False


@dataclass
class Part:
    macro: str
    name: str
    target: tuple[float, float, float]
    hover_s: float = 0.0
    land: bool = False


@dataclass
class Result:
    macro: str
    part: str
    near_s: float   # first time within NEAR_M of the target
    time_s: float   # settled at the target (and hovered / landed)
    energy_kj: float


def route(cfg: CEPSConfig) -> list[Part]:
    """The macro-actions as apply_action() plans them, flown one after another."""
    hi, lo, b = cfg.screen_altitude_m, cfg.verify_altitude_m, block_m(cfg)
    parts, x, y = [Part("TAKEOFF", "climb to 60 m", (0.0, 0.0, hi))], 0.0, 0.0
    for d, label in (("E", "straight"), ("NE", "diagonal")):
        dx, dy = DIRECTIONS[d]
        x, y = x + dx * b, y + dy * b
        parts.append(Part(f"MOVE_{d}", f"{label} block", (x, y, hi)))
    parts.append(Part("STAY", "hold", (x, y, hi), cfg.macro_min_s))
    parts += _look("INSPECT", x, y, lo, hi, cfg.verify_hover_s)
    x -= VERIFY_TRANSIT_M
    parts.append(Part("VERIFY", "fly to alarm", (x, y, hi)))
    parts += _look("VERIFY", x, y, lo, hi, cfg.verify_hover_s)
    parts.append(Part("RETURN_HOME", "fly home", (0.0, 0.0, hi)))
    parts.append(Part("RETURN_HOME", "descend and land", (0.0, 0.0, 0.0), land=True))
    return parts


def _look(macro: str, x: float, y: float, lo: float, hi: float, hover: float) -> list[Part]:
    return [Part(macro, "descend", (x, y, lo)), Part(macro, "hover low", (x, y, lo), hover),
            Part(macro, "climb", (x, y, hi))]


def power_w(v: float, vz: float, h: float, cfg: CEPSConfig) -> float:
    return propulsion_power_w(v, vz) + compute_power_w("l1" if h <= cfg.h_v_m else "l0", cfg)


def layer_a(parts: list[Part], cfg: CEPSConfig) -> list[Result]:
    """The same parts in the training simulator (UAV kinematics, 1 s steps)."""
    uav, out = UAV.from_config("check", cfg), []
    uav.h = 0.0
    for p in parts:
        uav.set_plan([(*p.target, p.hover_s)])
        ticks, joules = 0, 0.0
        while not uav.idle:
            uav.step(cfg.sim_dt_s)
            ticks += 1
            joules += power_w(uav.speed, uav.vz, uav.h, cfg) * cfg.sim_dt_s
        t = ticks * cfg.sim_dt_s
        out.append(Result(p.macro, p.name, t, t, joules / 1000.0))
    return out


def fly(vehicle, parts: list[Part], cfg: CEPSConfig) -> list[Result]:
    """Fly the parts. vehicle: goto(x, y, h), land(), poll() -> Sample (blocks for the next one)."""
    out, s = [], vehicle.poll()
    for p in parts:
        t0, near, settled, joules = s.t, None, None, 0.0
        vehicle.land() if p.land else vehicle.goto(*p.target)
        while True:
            prev, s = s, vehicle.poll()
            joules += power_w(s.v, s.vz, s.h, cfg) * (s.t - prev.t)
            dist = float(np.linalg.norm(np.subtract((s.x, s.y, s.h), p.target)))
            if near is None and dist <= NEAR_M:
                near = s.t - t0
            if p.land:
                if s.landed:
                    break
            elif settled is None and dist <= SETTLED_M and np.hypot(s.v, s.vz) <= SETTLED_MPS:
                settled = s.t
            if settled is not None and s.t - settled >= p.hover_s:
                break
            if s.t - t0 > TIMEOUT_S:
                raise TimeoutError(f"{p.macro} '{p.name}' not finished after {TIMEOUT_S:.0f} s, {dist:.1f} m from target")
        t = s.t - t0
        out.append(Result(p.macro, p.name, t if near is None else near, t, joules / 1000.0))
        print(f"  {p.macro:12s} {p.name:18s} {t:6.1f} s", flush=True)
    return out


class PX4:
    """One PX4 SITL vehicle over MAVLink, flown with offboard position setpoints."""

    LIMITS = ("MPC_XY_VEL_MAX", "MPC_Z_VEL_MAX_UP", "MPC_Z_VEL_MAX_DN", "MPC_Z_V_AUTO_DN")   # last: landing
    OFFBOARD = 6                                 # PX4 custom main mode

    def __init__(self, url: str = "udpin:0.0.0.0:14540"):
        try:
            from pymavlink import mavutil
        except ImportError:
            raise SystemExit("pymavlink is missing: pip install pymavlink")
        self.ml = mavutil.mavlink
        self.origin, self.target, self.landed = None, None, True
        self.sent = self.beat = 0.0
        self.link = mavutil.mavlink_connection(url, source_system=245)
        print(f"waiting for PX4 on {url} ...", flush=True)
        if self.link.wait_heartbeat(timeout=30) is None:
            raise SystemExit("no PX4 heartbeat after 30 s: is PX4 SITL running?")
        if self.param("SIM_BAT_DRAIN") is None:
            raise SystemExit("this vehicle has no SIM_BAT_DRAIN parameter, so it may be a real drone: refusing to fly")
        for msg, hz in ((self.ml.MAVLINK_MSG_ID_LOCAL_POSITION_NED, 20), (self.ml.MAVLINK_MSG_ID_EXTENDED_SYS_STATE, 5)):
            self.command(self.ml.MAV_CMD_SET_MESSAGE_INTERVAL, msg, 1e6 / hz)

    # --- MAVLink helpers -------------------------------------------------------------
    def command(self, cmd: int, *params: float) -> int | None:
        """Send a command and return PX4's result (0 = accepted), or None without an answer."""
        params = (list(params) + [0.0] * 7)[:7]
        for _ in range(3):
            self.link.mav.command_long_send(self.link.target_system, 1, cmd, 0, *params)
            end = time.monotonic() + 1.0
            while (left := end - time.monotonic()) > 0:
                self._stream()
                ack = self.link.recv_match(type="COMMAND_ACK", blocking=True, timeout=min(left, 0.05))
                if ack is not None and ack.command == cmd:
                    return ack.result
        return None

    def param(self, name: str, value: float | None = None) -> float | None:
        """Read, or set and read back, a float parameter. None if PX4 does not have it."""
        for _ in range(3):
            if value is None:
                self.link.mav.param_request_read_send(self.link.target_system, 1, name.encode(), -1)
            else:
                self.link.mav.param_set_send(self.link.target_system, 1, name.encode(), value,
                                             self.ml.MAV_PARAM_TYPE_REAL32)
            end = time.monotonic() + 1.0
            while (left := end - time.monotonic()) > 0:
                m = self.link.recv_match(type="PARAM_VALUE", blocking=True, timeout=left)
                if m is not None and m.param_id == name:
                    if value is not None and abs(m.param_value - value) > 1e-3:
                        raise SystemExit(f"PX4 did not accept {name} = {value} (kept {m.param_value})")
                    return m.param_value
        return None

    def _stream(self) -> None:
        """Offboard mode needs a steady setpoint stream; the heartbeat marks us as a ground station."""
        now = time.monotonic()
        if now - self.beat >= 1.0:
            self.link.mav.heartbeat_send(self.ml.MAV_TYPE_GCS, self.ml.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            self.beat = now
        if self.target is not None and now - self.sent >= 0.05:
            x, y, h = self.target
            ox, oy, oz = self.origin
            self.link.mav.set_position_target_local_ned_send(     # position + yaw only
                0, self.link.target_system, 1, self.ml.MAV_FRAME_LOCAL_NED, 0b100111111000,
                ox - y, oy + x, oz - h, 0, 0, 0, 0, 0, 0, 0, 0)
            self.sent = now

    # --- interface used by fly() -----------------------------------------------------
    def poll(self) -> Sample:
        end = time.monotonic() + 10.0
        while time.monotonic() < end:
            self._stream()
            m = self.link.recv_match(type=["LOCAL_POSITION_NED", "EXTENDED_SYS_STATE"], blocking=True, timeout=0.05)
            if m is None:
                continue
            if m.get_type() == "EXTENDED_SYS_STATE":
                self.landed = m.landed_state == self.ml.MAV_LANDED_STATE_ON_GROUND
                continue
            if self.origin is None:
                self.origin = (m.x, m.y, m.z)
            ox, oy, oz = self.origin
            return Sample(m.time_boot_ms / 1000.0, m.y - oy, -(m.x - ox), -(m.z - oz),
                          float(np.hypot(m.vx, m.vy)), -m.vz, self.landed)
        raise TimeoutError("no position from PX4 for 10 s")

    def goto(self, x: float, y: float, h: float) -> None:
        self.target = (x, y, h)

    def land(self) -> None:
        self.target = None
        if self.command(self.ml.MAV_CMD_NAV_LAND) != 0:
            raise RuntimeError("PX4 refused to land")

    def start(self, wait_s: float = 60.0) -> None:
        """Arm in offboard mode on the ground; retried while PX4 is still finding its position."""
        self.origin = None
        self.poll()
        self.goto(0.0, 0.0, 0.0)
        end = time.monotonic() + wait_s
        while time.monotonic() < end:
            pause = time.monotonic() + 1.0
            while time.monotonic() < pause:
                self.poll()
            mode = self.command(self.ml.MAV_CMD_DO_SET_MODE, self.ml.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, self.OFFBOARD)
            armed = self.command(self.ml.MAV_CMD_COMPONENT_ARM_DISARM, 1)
            if mode == 0 and armed == 0:
                return
        raise SystemExit(f"PX4 would not start (offboard: {mode}, arm: {armed}); see the messages in the PX4 window")


def report(sim: list[Result], px4: list[Result]) -> list[str]:
    lines = [f"{'macro-action':13s} {'part':18s} {'Layer A s':>9s} {'PX4 s':>7s} {'(near)':>7s} {'ratio':>6s}"
             f" {'Layer A kJ':>11s} {'PX4 kJ':>7s} {'ratio':>6s}"]
    for a, b in zip(sim, px4, strict=True):
        lines.append(f"{a.macro:13s} {a.part:18s} {a.time_s:9.1f} {b.time_s:7.1f} {b.near_s:7.1f} {b.time_s / a.time_s:6.2f}"
                     f" {a.energy_kj:11.2f} {b.energy_kj:7.2f} {b.energy_kj / a.energy_kj:6.2f}")
    ta, tb = sum(r.time_s for r in sim), sum(r.time_s for r in px4)
    ea, eb = sum(r.energy_kj for r in sim), sum(r.energy_kj for r in px4)
    lines.append(f"{'whole route':32s} {ta:9.1f} {tb:7.1f} {'':7s} {tb / ta:6.2f} {ea:11.2f} {eb:7.2f} {eb / ea:6.2f}")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speeds", choices=("both", "px4", "matched"), default="both")
    ap.add_argument("--url", default="udpin:0.0.0.0:14540")
    ap.add_argument("--out", type=Path, default=Path("results/flight_check.json"))
    a = ap.parse_args()
    cfg = CEPSConfig()
    down = cfg.climb_speed_mps if cfg.flight_model == "instant" else cfg.descend_speed_mps
    parts, limits = route(cfg), (cfg.cruise_speed_mps, cfg.climb_speed_mps, down, down)
    sim, drone = layer_a(parts, cfg), PX4(a.url)
    before = {n: drone.param(n) for n in PX4.LIMITS}
    if None in before.values():
        raise SystemExit(f"could not read PX4's speed limits: {before}")
    result = {"layer_a": [asdict(r) for r in sim], "px4_limits": before}
    try:
        for speeds in ("px4", "matched") if a.speeds == "both" else (a.speeds,):
            want = before if speeds == "px4" else dict(zip(PX4.LIMITS, limits))
            for n, v in want.items():
                drone.param(n, v)
            print(f"\n{speeds} speeds: " + ", ".join(f"{n} {v:g}" for n, v in want.items()), flush=True)
            drone.start()
            try:
                flown = fly(drone, parts, cfg)
            except BaseException:
                drone.land()                     # never leave it hovering without setpoints
                raise
            result[speeds] = [asdict(r) for r in flown]
            print("\n" + "\n".join(report(sim, flown)), flush=True)
    finally:
        for n, v in before.items():
            drone.param(n, v)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    print(f"\nwritten to {a.out}")


if __name__ == "__main__":
    main()

"""Energy: rotary-wing propulsion power (Zeng, Xu & Zhang 2019), compute power, battery.

Propulsion at horizontal speed V (Zeng et al., IEEE TWC 18(4), 2019, Eq. 12):

    P(V) = P0 (1 + 3V^2/U_tip^2)                                   blade profile
         + Pi (sqrt(1 + V^4/(4 v0^4)) - V^2/(2 v0^2))^(1/2)        induced
         + 1/2 d0 rho s A V^3                                       parasite

With the paper's parameters, hovering costs 168.5 W and cruising at 10 m/s only
126 W: hovering is the *most* expensive way to stay in the air at normal speeds.
Every valid L1 look (hover >= dwell at 20 m) therefore costs extra energy.

Vertical flight is not in Zeng's model. We add the work against gravity while
climbing, W*vz/eta, and give no credit for descending (conservative).

Total power = propulsion + Jetson compute (L0 while screening, L1 while verifying).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import CEPSConfig


@dataclass(frozen=True)
class RotorcraftParams:
    """Zeng 2019, Table I."""
    p0_w: float = 79.86          # blade profile power in hover
    pi_w: float = 88.63          # induced power in hover
    u_tip_mps: float = 120.0     # rotor blade tip speed
    v0_mps: float = 4.03         # mean rotor induced velocity in hover
    d0: float = 0.6              # fuselage drag ratio
    rho: float = 1.225           # air density, kg/m^3
    solidity: float = 0.05       # rotor solidity
    disc_area_m2: float = 0.503  # rotor disc area
    weight_n: float = 20.0       # aircraft weight (~2 kg)
    climb_eff: float = 0.7       # assumed efficiency for the added climb term


ZENG2019 = RotorcraftParams()


def propulsion_power_w(v_mps: float, vz_mps: float = 0.0, p: RotorcraftParams = ZENG2019) -> float:
    v2 = v_mps * v_mps
    blade = p.p0_w * (1.0 + 3.0 * v2 / p.u_tip_mps ** 2)
    induced = p.pi_w * np.sqrt(np.sqrt(1.0 + v2 * v2 / (4.0 * p.v0_mps ** 4)) - v2 / (2.0 * p.v0_mps ** 2))
    parasite = 0.5 * p.d0 * p.rho * p.solidity * p.disc_area_m2 * v_mps ** 3
    climb = p.weight_n * max(vz_mps, 0.0) / p.climb_eff
    return float(blade + induced + parasite + climb)


def compute_power_w(mode: str, cfg: CEPSConfig) -> float:
    """mode: 'l0' screening, 'l1' valid close look, 'off' landed."""
    return {"l0": cfg.compute_l0_w, "l1": cfg.compute_l1_w, "off": 0.0}[mode]


def capacity_j(cfg: CEPSConfig, p: RotorcraftParams = ZENG2019) -> float:
    """Battery sized so that hovering with L0 running lasts battery_endurance_hover_s."""
    return (propulsion_power_w(0.0, 0.0, p) + cfg.compute_l0_w) * cfg.battery_endurance_hover_s


def descent_rate(h_m: float, landing: bool, cfg: CEPSConfig) -> float:
    """px4 flight model: vertical speed downwards; landing slows down near the ground."""
    hi, lo = cfg.land_slow_m
    if not landing or h_m >= hi:
        return cfg.descend_speed_mps
    f = max(0.0, (h_m - lo) / (hi - lo))
    return min(cfg.descend_speed_mps, cfg.land_speed_mps + f * (cfg.descend_speed_mps - cfg.land_speed_mps))


def landing_s(h_m: float, cfg: CEPSConfig) -> float:
    """Time to descend from h_m and land."""
    if cfg.flight_model == "instant":
        return h_m / cfg.climb_speed_mps
    hi, lo = cfg.land_slow_m
    v, vl = cfg.descend_speed_mps, min(cfg.land_speed_mps, cfg.descend_speed_mps)
    slow = min(max(h_m, 0.0), hi) - lo                        # part flown in the slowing band
    band = 0.0
    if slow > 0:
        k = (v - vl) / (hi - lo)
        band = np.log((vl + k * slow) / vl) / k if k > 1e-9 else slow / vl
    return float(max(h_m - hi, 0.0) / v + band + min(h_m, lo) / vl)


def start_stop_s(cfg: CEPSConfig) -> float:
    """px4 flight model: extra time of one leg for speeding up and braking (0 if instant)."""
    if cfg.flight_model == "instant":
        return 0.0
    v, brake = cfg.cruise_speed_mps, cfg.cruise_speed_mps / cfg.pos_gain
    stop = max(cfg.arrive_m, 1e-3)
    return float(v / (2 * cfg.accel_mps2) + max(0.0, np.log(brake / stop) / cfg.pos_gain - brake / v))


def return_energy_j(dist_m: float, h_m: float, cfg: CEPSConfig, p: RotorcraftParams = ZENG2019) -> float:
    """Estimated energy to get home like the return plan does: climb to the
    transit altitude if below it, cruise home, then descend and land (hover power)."""
    transit = max(h_m, cfg.screen_altitude_m)
    climb_s = (transit - h_m) / cfg.climb_speed_mps
    climb = climb_s * (propulsion_power_w(0.0, cfg.climb_speed_mps, p) + cfg.compute_l0_w)
    cruise = dist_m / cfg.cruise_speed_mps * (propulsion_power_w(cfg.cruise_speed_mps, 0.0, p) + cfg.compute_l0_w)
    descend = (landing_s(transit, cfg) + start_stop_s(cfg)) * (propulsion_power_w(0.0, 0.0, p) + cfg.compute_l0_w)
    return climb + cruise + descend


def energy_margin(energy_j: float, dist_home_m: float, h_m: float, cfg: CEPSConfig) -> float:
    """(E - E_force) / capacity, E_force = reserve + return_margin * E_return.
    The reserve rule fires at margin <= 0. Shared by the RETURN mask and the observation."""
    cap = capacity_j(cfg)
    e_force = cfg.reserve_frac * cap + cfg.return_margin * return_energy_j(dist_home_m, h_m, cfg)
    return (energy_j - e_force) / cap


@dataclass
class Battery:
    capacity_j: float
    energy_j: float

    @classmethod
    def initial(cls, cfg: CEPSConfig, rng: np.random.Generator) -> "Battery":
        cap = capacity_j(cfg)
        return cls(cap, cap * rng.uniform(cfg.init_soc_min, cfg.init_soc_max))

    @property
    def soc(self) -> float:
        return self.energy_j / self.capacity_j

    def drain(self, power_w: float, dt_s: float) -> float:
        """Remove power*dt; returns the energy used (J). Energy never goes below 0."""
        used = min(power_w * dt_s, self.energy_j)
        self.energy_j -= used
        return used

    def reserve_j(self, cfg: CEPSConfig) -> float:
        return cfg.reserve_frac * self.capacity_j

    def must_return(self, dist_home_m: float, h_m: float, cfg: CEPSConfig) -> bool:
        """Reserve rule: head home once remaining energy only just covers
        margin * (estimated return energy) on top of the fixed reserve."""
        need = cfg.return_margin * return_energy_j(dist_home_m, h_m, cfg) + self.reserve_j(cfg)
        return self.energy_j <= need

    def below_reserve(self, cfg: CEPSConfig) -> bool:
        """Constraint signal for MAPPO-Lagrangian: airborne below the reserve."""
        return self.energy_j < self.reserve_j(cfg)

    def swap(self) -> None:
        self.energy_j = self.capacity_j

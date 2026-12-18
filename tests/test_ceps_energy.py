import numpy as np

from envs.ceps.config import CEPSConfig
from envs.ceps.energy import (Battery, capacity_j, compute_power_w, propulsion_power_w,
                              return_energy_j)

CFG = CEPSConfig()


def test_zeng_2019_reference_values():
    assert abs(propulsion_power_w(0.0) - 168.49) < 0.1       # P0 + Pi
    assert abs(propulsion_power_w(10.0) - 126.0) < 0.5


def test_hover_costs_more_than_cruise():
    speeds = np.linspace(0, 25, 251)
    p = [propulsion_power_w(v) for v in speeds]
    v_min = speeds[int(np.argmin(p))]
    assert 9.0 < v_min < 12.0                                 # cruise speed sits near the minimum
    assert propulsion_power_w(0.0) > propulsion_power_w(CFG.cruise_speed_mps)


def test_climb_costs_extra_descent_gets_no_credit():
    assert propulsion_power_w(0.0, 3.0) > propulsion_power_w(0.0)
    assert propulsion_power_w(0.0, -3.0) == propulsion_power_w(0.0)


def test_capacity_and_endurance():
    cap = capacity_j(CFG)
    hover = propulsion_power_w(0.0) + compute_power_w("l0", CFG)
    cruise = propulsion_power_w(CFG.cruise_speed_mps) + compute_power_w("l0", CFG)
    assert abs(cap / hover - 1500.0) < 1e-6                   # 25 min hovering
    assert 30 * 60 < cap / cruise < 35 * 60                   # ~33 min cruising


def test_reserve_rule():
    b = Battery(capacity_j(CFG), capacity_j(CFG))
    assert not b.must_return(300.0, 60.0, CFG)
    b.energy_j = b.reserve_j(CFG) + CFG.return_margin * return_energy_j(300.0, 60.0, CFG) - 1.0
    assert b.must_return(300.0, 60.0, CFG)
    assert not b.must_return(10.0, 60.0, CFG)                 # closer to home -> can stay longer
    assert not b.below_reserve(CFG)


def test_drain_and_swap():
    b = Battery(1000.0, 50.0)
    assert b.drain(100.0, 1.0) == 50.0 and b.energy_j == 0.0
    b.swap()
    assert b.soc == 1.0


def test_initial_soc_range():
    rng = np.random.default_rng(0)
    socs = [Battery.initial(CFG, rng).soc for _ in range(200)]
    assert CFG.init_soc_min <= min(socs) and max(socs) <= CFG.init_soc_max


def test_return_estimate_includes_climb_from_low_altitude():
    assert return_energy_j(100.0, 20.0, CFG) > return_energy_j(100.0, 60.0, CFG)

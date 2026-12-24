"""The px4 flight model against flights of PX4 v1.16.2 (built-in SIH simulator, 10 m/s, 3 m/s up)."""
import pytest

from envs.ceps.config import CEPSConfig
from envs.ceps.energy import capacity_j, compute_power_w, landing_s, propulsion_power_w, return_energy_j
from envs.ceps.env import CEPSEnv
from envs.ceps.uav import UAV

PX4 = CEPSConfig(flight_model="px4")


def fly(uav, *waypoints, dt=0.1):
    uav.set_plan(list(waypoints))
    t = 0.0
    while not uav.idle:
        uav.step(dt)
        t += dt
    return t


def at(h=60.0, cfg=PX4):
    uav = UAV.from_config("t", cfg)
    uav.h = h
    return uav


@pytest.mark.parametrize("dist, measured", [(50, 7.5), (100, 13.0), (200, 23.0)])
def test_legs_from_rest(dist, measured):
    assert fly(at(), (dist, 0, 60, 0)) == pytest.approx(measured, rel=0.08)


def test_chained_blocks_and_turns():
    uav = at()
    fly(uav, (50, 0, 60, 0))
    assert fly(uav, (100, 0, 60, 0)) == pytest.approx(6.4, rel=0.08)       # keeps its speed
    assert fly(uav, (100, 50, 60, 0)) == pytest.approx(7.6, rel=0.08)      # 90 degree turn


@pytest.mark.parametrize("down, measured", [(1.5, 27.5), (3.0, 14.1)])
def test_descent_to_look(down, measured):
    assert fly(at(cfg=CEPSConfig(flight_model="px4", descend_speed_mps=down)), (0, 0, 20, 0)) == pytest.approx(measured, rel=0.08)


@pytest.mark.parametrize("down, measured", [(1.5, 45.2), (3.0, 27.6)])
def test_landing_down_to_2_m(down, measured):
    cfg = CEPSConfig(flight_model="px4", descend_speed_mps=down)
    t = fly(at(cfg=cfg), (0, 0, 0, 0))
    assert landing_s(60.0, cfg) == pytest.approx(t, abs=0.5)
    in_air = t - 2.0 / cfg.land_speed_mps        # the last 2 m plus touchdown detection took PX4 8-10 s: see note
    assert in_air == pytest.approx(measured, abs=4.0)


@pytest.mark.parametrize("dist", [50.0, 150.0, 400.0])
def test_return_estimate_covers_the_flight_home(dist):
    uav, used = at(), 0.0
    uav.x = dist
    uav.go_home(0.0, 0.0)
    while not uav.idle:
        uav.step(1.0)
        used += propulsion_power_w(uav.speed, uav.vz) + compute_power_w("l0", PX4)
    est = return_energy_j(dist, 60.0, PX4)
    assert used <= est * 1.03 and est <= used * 1.15        # return_margin (1.3) comes on top


def test_a_look_still_gives_valid_frames_and_nobody_runs_empty():
    env = CEPSEnv(PX4)
    uav, dwell = at(), 0.0
    uav.set_plan([(0, 0, 20.0, PX4.verify_hover_s), (0, 0, 60.0, 0.0)])
    while not uav.idle:
        uav.step(1.0)
        if uav.h <= PX4.h_v_m:
            dwell = max(dwell, uav.dwell)
    assert dwell >= PX4.dwell_s
    from experiments.evaluate import make_policy, run_episode
    out = run_episode(env, make_policy("auction_ssp"), 50_000)
    assert out["forced_returns"] >= 0 and min(u.battery.energy_j for u in env.sim.uavs) > 0
    assert capacity_j(PX4) == capacity_j(CEPSConfig())


def test_px4_is_the_default_and_the_old_model_still_works():
    assert CEPSConfig().flight_model == "px4" and CEPSConfig().descend_speed_mps == 1.5
    uav = at(cfg=CEPSConfig(flight_model="instant"))
    assert uav.flight is None and fly(uav, (50, 0, 60, 0), dt=1.0) == 5.0

import numpy as np

from envs.ceps.aoi import l1_valid
from envs.ceps.config import CEPSConfig
from envs.ceps.actions import apply_action
from envs.ceps.aoi import AoIState
from envs.ceps.comms import Belief
from envs.ceps.site import build_primary_site
from experiments.visualize_episode import main, make_demo_team, responder_choice, run_episode


def test_responder_flies_to_alarm_and_makes_valid_look():
    cfg = CEPSConfig()
    site = build_primary_site(cfg)
    uav3 = make_demo_team()[2]
    belief = Belief.from_truth(AoIState.initial(site, cfg, np.random.default_rng(0)), 3)
    belief.last_alarm[5, 20] = 1                     # x 205 m, y 55 m (flyable)
    apply_action(uav3, responder_choice(uav3, belief, site, cfg), belief, site, cfg)
    valid = 0
    for _ in range(200):
        uav3.step(cfg.sim_dt_s)
        if l1_valid(uav3.h, uav3.speed, uav3.dwell, cfg):
            valid += 1
            assert abs(uav3.x - 205) < 1 and abs(uav3.y - 55) < 1
    assert valid > 0 and uav3.idle


def test_episode_summary_is_consistent():
    s, frames = run_episode(300, seed=1)
    assert frames == []
    assert s["events"] == s["confirmed"] + s["screened_only"] + s["missed"] + s["ongoing"]


def test_viewer_writes_gif(tmp_path):
    out = tmp_path / "demo.gif"
    main(str(out), "30")
    assert out.stat().st_size > 0


def test_low_battery_drone_returns_swaps_and_resumes():
    from envs.ceps.energy import Battery, capacity_j
    cfg = CEPSConfig()
    d = make_demo_team()[0]
    cap = capacity_j(cfg)
    d.battery = Battery(cap, 0.105 * cap)
    hx, hy = 45.0, 35.0
    assert d.battery.must_return(float(np.hypot(d.x - hx, d.y - hy)), d.h, cfg)
    d.go_home(hx, hy)
    modes = []
    for _ in range(400):
        d.update_mode(cfg)
        d.step(cfg.sim_dt_s)
        modes.append(d.mode)
    assert "swapping" in modes and modes[-1] == "mission"
    assert d.battery.soc == 1.0 and d.loop


def test_unlimited_radio_means_beliefs_equal_truth():
    s, _ = run_episode(200, seed=0, cfg=CEPSConfig(comm_range_m=1e6))
    assert s["belief_error_s"] == 0.0 and s["responder_knows_alarms"] in (None, 1.0)

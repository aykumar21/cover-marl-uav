import numpy as np

from envs.ceps.aoi import l1_valid
from envs.ceps.config import CEPSConfig
from experiments.visualize_episode import assign_responder, main, make_demo_team, run_episode


def test_responder_flies_to_alarm_and_makes_valid_look():
    cfg = CEPSConfig()
    uav3 = make_demo_team()[2]
    alarm = np.zeros((40, 40), bool); alarm[5, 30] = True
    assign_responder(uav3, alarm, cfg.cell_size_m)
    valid = 0
    for _ in range(200):
        uav3.step(cfg.sim_dt_s)
        if l1_valid(uav3.h, uav3.speed, uav3.dwell, cfg):
            valid += 1
            assert abs(uav3.x - 305) < 1 and abs(uav3.y - 55) < 1
    assert valid > 0 and uav3.idle


def test_episode_summary_is_consistent():
    s, frames = run_episode(300, seed=1)
    assert frames == []
    assert s["events"] == s["confirmed"] + s["screened_only"] + s["missed"] + s["ongoing"]


def test_viewer_writes_gif(tmp_path):
    out = tmp_path / "demo.gif"
    main(str(out), "30")
    assert out.stat().st_size > 0

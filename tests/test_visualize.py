import numpy as np

from envs.ceps.aoi import l1_valid
from envs.ceps.config import CEPSConfig
from experiments.visualize_episode import make_demo_team, main


def test_scripted_verifier_makes_valid_l1_looks():
    cfg = CEPSConfig()
    uav3 = make_demo_team()[2]
    valid_steps = 0
    for _ in range(120):
        uav3.step(cfg.sim_dt_s)
        valid_steps += l1_valid(uav3.h, uav3.speed, uav3.dwell, cfg)
    assert valid_steps > 0                      # descends, slows and dwells long enough


def test_viewer_writes_gif(tmp_path):
    out = tmp_path / "demo.gif"
    main(str(out), "30")
    assert out.stat().st_size > 0

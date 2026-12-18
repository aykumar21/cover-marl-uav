import pytest

from envs.ceps.config import CEPSConfig


def test_defaults_match_proposal():
    cfg = CEPSConfig()
    assert cfg.site_size_m == 400.0
    assert cfg.n_uavs == 3
    assert cfg.screen_altitude_m == 60.0 and cfg.verify_altitude_m == 20.0
    assert {z.name: z.weight for z in cfg.zones} == {
        "gate_substation": 3.0, "perimeter": 2.0, "corridor": 1.5, "buffer": 1.0,
    }


def test_derived_sizes():
    cfg = CEPSConfig()
    assert cfg.grid_n == 40          # 400 m / 10 m
    assert cfg.n_steps == 600        # 600 s / 1 s
    # macro-actions every 5-10 s -> 60-120 decisions in a 10-min episode
    assert cfg.n_steps / cfg.macro_max_s == 60


@pytest.mark.parametrize("bad", [
    dict(cell_size_m=7.0),                 # 400 is not a multiple of 7
    dict(n_uavs=0),
    dict(h_v_m=70.0),                      # above screening altitude: L1 always valid
    dict(h_v_m=10.0),                      # below verification altitude: L1 never valid
    dict(beta=1.5),
    dict(macro_min_s=12.0),                # min > max
])
def test_invalid_configs_rejected(bad):
    with pytest.raises(ValueError):
        CEPSConfig(**bad)

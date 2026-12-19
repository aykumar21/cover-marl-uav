import numpy as np

from envs.ceps.aoi import AoIState
from envs.ceps.comms import Belief
from envs.ceps.config import CEPSConfig
from envs.ceps.observation import (actor_obs, coarse, global_state, local_window, obs_dim,
                                   own_features, state_dim)
from envs.ceps.site import build_primary_site

CFG = CEPSConfig()
SITE = build_primary_site(CFG)


def test_dimensions():
    assert obs_dim(CFG) == 10 + 11 * 11 * 6 + 8 * 8 * 3 + 6 * 2 + 8 * 3 == 964
    assert state_dim(CFG) == 5 * 1600 + 10 * 3 == 8030
    assert obs_dim(CEPSConfig(n_uavs=6)) == 964 + 6 * 3      # grows only by teammate rows


def test_local_window_centre_and_padding():
    maps = np.arange(2 * 40 * 40, dtype=float).reshape(2, 40, 40) + 1
    w = local_window(maps, 0, 0, 11)
    assert w.shape == (2, 11, 11)
    assert w[0, 5, 5] == maps[0, 0, 0]                       # centre is the UAV's cell
    assert (w[:, :5, :] == 0).all() and (w[:, :, :5] == 0).all()   # outside the site


def test_coarse_is_block_mean():
    maps = np.ones((3, 40, 40)); maps[0, :5, :5] = 0
    c = coarse(maps, 8)
    assert c.shape == (3, 8, 8) and c[0, 0, 0] == 0 and c[0, 1, 1] == 1


def test_actor_obs_ranges_and_teammates():
    aoi = AoIState.initial(SITE, CFG, np.random.default_rng(0))
    b = Belief.from_truth(aoi, 3)
    b.report_self(0, 0, 200, 200, 60, 0.8)
    b.report_self(1, 0, 260, 200, 60, 0.5)                  # heard this step
    o = actor_obs(0, b, SITE, CFG, 0, 10.0, "mission")
    assert o.dtype == np.float32 and o.size == obs_dim(CFG)
    assert np.isfinite(o).all() and o.min() >= -1 and o.max() <= 1
    mates = o[-12 - 24:-24]
    assert np.isclose(mates[0], 60 / 400) and mates[5] == 1.0      # UAV 1: dx, in range
    assert list(mates[6:]) == [0, 0, 0, 0, 1, 0]                   # UAV 2: never heard


def test_global_state_has_hidden_events():
    aoi = AoIState.initial(SITE, CFG, np.random.default_rng(0))
    ev = np.zeros((40, 40), bool); ev[7, 9] = True
    own = [own_features(0, 0, 60, 0, 1, "mission", CFG, SITE) for _ in range(3)]
    s = global_state(aoi.screened_age, aoi.verified_age, aoi.alarm, ev, SITE, CFG, own)
    assert s.size == state_dim(CFG) and s[4 * 1600 + 7 * 40 + 9] == 1.0


def test_energy_margin_is_zero_when_reserve_rule_fires():
    from envs.ceps.energy import Battery, capacity_j, return_energy_j
    cap = capacity_j(CFG)
    x, y, h = 300.0, 300.0, 60.0
    dist = np.hypot(x - 45.0, y - 35.0)
    e_force = CFG.reserve_frac * cap + CFG.return_margin * return_energy_j(dist, h, CFG)
    soc = e_force / cap
    f = own_features(x, y, h, 0.0, soc, "mission", CFG, SITE)
    assert abs(f[-2]) < 1e-6                                     # margin 0 exactly at the trigger
    assert Battery(cap, soc * cap).must_return(dist, h, CFG)
    assert own_features(x, y, h, 0.0, soc + 0.05, "mission", CFG, SITE)[-2] > 0
    assert 0 < f[-1] < 1                                         # time to home, scaled


def test_slot_features_describe_the_verify_targets():
    from envs.ceps.actions import nearest_alarms
    from envs.ceps.observation import slot_features
    aoi = AoIState.initial(SITE, CFG, np.random.default_rng(0))
    b = Belief.from_truth(aoi, 3)
    b.report_self(0, 50, 100.0, 100.0, 60, 0.8)
    b.report_self(1, 45, 300.0, 300.0, 60, 0.8)                   # heard 5 s ago, near (30, 30)
    for cell, t in (((12, 12), 30), ((30, 30), 41), ((12, 12), 44)):
        m = np.zeros((40, 40), bool); m[cell] = True
        b.observe(t, np.zeros((40, 40), bool), np.zeros((40, 40), bool), m)
    f = slot_features(0, b, SITE, CFG, 50)
    cells = nearest_alarms(b, 100.0, 100.0, SITE, 3)
    assert cells[:2] == [(12, 12), (30, 30)] and f[2, 0] == 0.0           # two alarms, third slot empty
    assert np.isclose(f[0, 1], 25 / 400) and np.isclose(f[0, 2], 25 / 400)
    assert f[0, 4] == 1.0 and f[1, 4] == 0.0                             # (12,12) seen twice, (30,30) once
    assert f[0, 7] == 0.0 and f[1, 7] == 1.0                             # UAV 1 is closer to (30,30)
    assert np.isclose(f[1, 6], (50 - 41) / CFG.max_age_steps)

import numpy as np
import pytest

from envs.ceps.actions import (MOVE, STAY, action_mask, action_names, apply_action, macro_done,
                               inspect_action, n_actions, nearest_alarms, path_clear, return_action)
from envs.ceps.aoi import AoIState, l1_valid
from envs.ceps.comms import Belief
from envs.ceps.config import CEPSConfig
from envs.ceps.energy import Battery, capacity_j
from envs.ceps.site import build_primary_site
from envs.ceps.uav import UAV

CFG = CEPSConfig()
SITE = build_primary_site(CFG)
VERIFY0 = 1 + 8
VERIFY = slice(VERIFY0, VERIFY0 + CFG.n_alarm_slots)


def _belief(alarms=()):
    b = Belief.from_truth(AoIState.initial(SITE, CFG, np.random.default_rng(0)), CFG.n_uavs)
    for r, c in alarms:
        b.last_alarm[r, c] = 1
    return b


def _run(uav, belief, limit=300):
    for t in range(limit):
        if macro_done(uav, belief):
            return t
        uav.step(CFG.sim_dt_s)
    raise AssertionError("macro did not finish")


def test_action_space():
    assert n_actions(CFG) == 14 and action_names(CFG)[0] == "STAY"
    assert action_names(CFG)[MOVE["NE"]] == "MOVE_NE" and action_names(CFG)[11] == "VERIFY_2"
    assert inspect_action(CFG) == 12 and action_names(CFG)[12] == "INSPECT"
    assert return_action(CFG) == 13 and action_names(CFG)[13] == "RETURN_HOME"


def test_mask_at_corner_and_without_alarms():
    uav = UAV.from_config("u", CFG, x=20.0, y=380.0, h=60.0)     # south-west corner
    m = action_mask(uav, _belief(), SITE, CFG)
    names = [n for n, ok in zip(action_names(CFG), m) if ok]
    assert "STAY" in names and "MOVE_N" in names and "MOVE_E" in names
    assert not any(n in names for n in ("MOVE_S", "MOVE_W", "MOVE_SW", "MOVE_NW", "MOVE_SE"))
    assert not m[VERIFY].any()                                    # no known alarms


def test_mask_blocks_no_fly():
    # NE no-fly box spans x 267-342, y 49-118: from (300, 160) going N 50 m ends inside it
    uav = UAV.from_config("u", CFG, x=300.0, y=160.0)
    assert not action_mask(uav, _belief(), SITE, CFG)[MOVE["N"]]
    assert not path_clear(SITE, 250.0, 80.0, 360.0, 80.0)
    assert path_clear(SITE, 150.0, 200.0, 200.0, 200.0)


def test_verify_slots_follow_distance():
    b = _belief([(20, 20), (5, 5), (30, 10)])
    cells = nearest_alarms(b, 50.0, 50.0, SITE, 3)
    assert cells[0] == (5, 5) and len(cells) == 3
    uav = UAV.from_config("u", CFG, x=50.0, y=50.0)
    assert action_mask(uav, b, SITE, CFG)[VERIFY].all()


def test_move_and_stay_durations():
    uav = UAV.from_config("u", CFG, x=200.0, y=200.0)
    apply_action(uav, MOVE["E"], _belief(), SITE, CFG)
    assert _run(uav, _belief()) == 8 and abs(uav.x - 250.0) < 1e-6      # 7.4 s, in 1 s ticks
    apply_action(uav, MOVE["NE"], _belief(), SITE, CFG)
    assert _run(uav, _belief()) in (9, 10)                      # 70.7 m diagonal
    apply_action(uav, STAY, _belief(), SITE, CFG)
    assert _run(uav, _belief()) == int(CFG.macro_min_s) and uav.h == 60.0


def test_verify_makes_valid_look_and_returns_to_screening_altitude():
    b = _belief([(20, 20)])
    uav = UAV.from_config("u", CFG, x=150.0, y=205.0)
    apply_action(uav, VERIFY0, b, SITE, CFG)
    valid = 0
    for _ in range(200):
        if macro_done(uav, b):
            break
        uav.step(CFG.sim_dt_s)
        valid += l1_valid(uav.h, uav.speed, uav.dwell, CFG)
    assert valid >= 3 and uav.h == 60.0
    assert (uav.x, uav.y) == (205.0, 205.0)


def test_verify_aborts_when_teammate_cleared_alarm():
    b = _belief([(20, 20)])
    uav = UAV.from_config("u", CFG, x=50.0, y=205.0)
    apply_action(uav, VERIFY0, b, SITE, CFG)
    uav.step(CFG.sim_dt_s)
    b.last_verified[20, 20] = 5                                  # news: someone verified it
    assert macro_done(uav, b) and uav.idle


def test_masked_action_is_rejected_and_returning_uav_only_stays():
    uav = UAV.from_config("u", CFG, x=200.0, y=200.0)
    with pytest.raises(ValueError):
        apply_action(uav, VERIFY0, _belief(), SITE, CFG)
    uav.go_home(45.0, 35.0)
    m = action_mask(uav, _belief([(20, 20)]), SITE, CFG)
    assert m[STAY] and m.sum() == 1


def test_random_masked_policy_never_leaves_site_or_enters_no_fly():
    rng = np.random.default_rng(0)
    b = _belief([(10, 10), (25, 30), (35, 5), (15, 37)])
    team = [UAV.from_config(f"u{i}", CFG, x=45.0, y=35.0) for i in range(3)]
    for _ in range(1500):
        for u in team:
            if macro_done(u, b):
                m = action_mask(u, b, SITE, CFG)
                apply_action(u, int(rng.choice(np.flatnonzero(m))), b, SITE, CFG)
            u.step(CFG.sim_dt_s)
            r, c = SITE.cell_of(u.x, u.y)
            assert 0 <= u.x < 400 and 0 <= u.y < 400 and SITE.flyable[r, c]


def test_return_home_offered_only_in_the_energy_band_and_lands_for_swap():
    from envs.ceps.energy import energy_margin
    cap = capacity_j(CFG)
    uav = UAV.from_config("u", CFG, x=200.0, y=200.0, battery=Battery(cap, 0.4 * cap))
    ret = return_action(CFG)
    assert not action_mask(uav, _belief(), SITE, CFG)[ret]                 # 40 %: margin far above band
    assert not action_mask(UAV.from_config("n", CFG, x=200.0, y=200.0), _belief(), SITE, CFG)[ret]
    dist = np.hypot(200.0 - 45.0, 200.0 - 35.0)
    e_force = cap * (0.0 - energy_margin(0.0, dist, 60.0, CFG))              # energy at margin 0
    uav.battery.energy_j = e_force + (CFG.return_band + 0.02) * cap
    assert not action_mask(uav, _belief(), SITE, CFG)[ret]
    uav.battery.energy_j = e_force + (CFG.return_band - 0.02) * cap
    assert action_mask(uav, _belief(), SITE, CFG)[ret]
    apply_action(uav, ret, _belief(), SITE, CFG)
    assert uav.mode == "returning" and not macro_done(uav, _belief())
    modes = []
    for _ in range(400):
        uav.update_mode(CFG)
        uav.step(CFG.sim_dt_s)
        modes.append(uav.mode)
    assert "swapping" in modes and uav.mode == "mission" and uav.battery.soc == 1.0


def test_inspect_refreshes_verified_age_in_place():
    uav = UAV.from_config("u", CFG, x=145.0, y=205.0)
    b = _belief()
    apply_action(uav, inspect_action(CFG), b, SITE, CFG)
    valid, t = 0, 0
    while not macro_done(uav, b):
        uav.step(CFG.sim_dt_s)
        valid += l1_valid(uav.h, uav.speed, uav.dwell, CFG)
        t += 1
    assert valid >= 3 and (uav.x, uav.y, uav.h) == (145.0, 205.0, 60.0)
    assert 44 <= t <= 49                                          # ~27 s down, 6 s hover, ~13 s up

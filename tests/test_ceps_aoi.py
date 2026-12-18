import numpy as np
import pytest

from envs.ceps.aoi import AoIState, footprint_half_width_m, footprint_mask, l1_valid
from envs.ceps.config import CEPSConfig
from envs.ceps.site import build_primary_site

CFG = CEPSConfig()
SITE = build_primary_site(CFG)


def fresh_state():
    return AoIState.initial(SITE, CFG, np.random.default_rng(0))


def test_footprint_size_follows_half_fov():
    assert footprint_half_width_m(20.0, 45.0) == pytest.approx(20.0)   # tan 45 = 1
    fov = CFG.camera_half_fov_deg                                         # 35 deg
    assert footprint_half_width_m(20.0, fov) == pytest.approx(14.0, abs=0.01)
    assert footprint_half_width_m(60.0, fov) == pytest.approx(42.0, abs=0.02)
    # drone over a cell centre in open field: cells whose centre is strictly inside
    low = footprint_mask(SITE, 205.0, 305.0, 20.0, fov)     # +-14 m -> 3 x 3
    high = footprint_mask(SITE, 205.0, 305.0, 60.0, fov)    # +-42 m -> 9 x 9
    assert low.sum() == 9 and high.sum() == 81
    assert (low <= high).all()                       # higher altitude sees a superset


def test_footprint_clipped_at_site_edge():
    corner = footprint_mask(SITE, 5.0, 5.0, 60.0, CFG.camera_half_fov_deg)
    assert corner.sum() == 5 * 5                     # only the part inside the site


def test_l1_validity_rule():
    assert l1_valid(20.0, 0.5, 5.0, CFG)
    assert not l1_valid(60.0, 0.5, 5.0, CFG)         # too high
    assert not l1_valid(20.0, 5.0, 5.0, CFG)         # too fast (motion blur)
    assert not l1_valid(20.0, 0.5, 1.0, CFG)         # not dwelling long enough


def test_ages_grow_and_cap():
    st = fresh_state()
    none = np.zeros_like(st.alarm)
    before = st.screened_age.copy()
    st.step(none, none)
    fly = SITE.flyable
    assert (st.screened_age[fly] == np.minimum(before[fly] + 1, st.max_age)).all()
    for _ in range(st.max_age + 5):
        st.step(none, none)
    assert (st.screened_age[fly] == st.max_age).all() and (st.verified_age[fly] == st.max_age).all()


def test_screening_resets_only_screened_age():
    st = fresh_state()
    fp = footprint_mask(SITE, 205.0, 305.0, 60.0, CFG.camera_half_fov_deg)
    st.step(fp, np.zeros_like(fp))
    assert (st.screened_age[fp & SITE.flyable] == 0).all()
    assert (st.verified_age[fp & SITE.flyable] > 0).all()


def test_verification_resets_both_and_clears_alarm():
    st = fresh_state()
    fp = footprint_mask(SITE, 205.0, 305.0, 20.0, CFG.camera_half_fov_deg)
    st.raise_alarms(fp)
    assert st.alarm[fp].all()
    st.step(np.zeros_like(fp), fp)
    assert (st.screened_age[fp] == 0).all() and (st.verified_age[fp] == 0).all()
    assert not st.alarm[fp].any()


def test_no_fly_cells_never_age_or_alarm():
    st = fresh_state()
    st.raise_alarms(np.ones_like(st.alarm))
    for _ in range(10):
        st.step(np.zeros_like(st.alarm), np.zeros_like(st.alarm))
    nf = ~SITE.flyable
    assert (st.screened_age[nf] == 0).all() and (st.verified_age[nf] == 0).all()
    assert not st.alarm[nf].any()


def test_initial_state_is_consistent():
    st = fresh_state()
    fly = SITE.flyable
    # verified information can never be fresher than screened information
    assert (st.verified_age[fly] >= st.screened_age[fly]).all()
    a_s, a_v = st.normalised()
    assert a_s.min() >= 0 and a_v.max() <= 1

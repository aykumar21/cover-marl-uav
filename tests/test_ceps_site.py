import numpy as np

from envs.ceps.config import CEPSConfig
from envs.ceps.site import (
    BUFFER, CORRIDOR, GATE, HOME, NO_FLY, PERIMETER, SUBSTATION, build_primary_site,
)


def zone_at(site, x_m, y_m):
    return site.zone[site.cell_of(x_m, y_m)]


def test_grid_shape_and_types():
    site = build_primary_site()
    assert site.zone.shape == site.weight.shape == site.flyable.shape == (40, 40)
    assert site.zone.dtype == np.int8 and site.weight.dtype == np.float32


def test_landmarks_land_in_the_right_zone():
    site = build_primary_site()
    assert zone_at(site, 140, 200) == SUBSTATION      # middle of the substation
    assert zone_at(site, 10, 200) == GATE             # access gate on the west fence
    assert zone_at(site, 200, 40) == PERIMETER        # north side of the ring
    assert zone_at(site, 300, 243) == CORRIDOR        # on the corridor centreline
    assert zone_at(site, 300, 80) == NO_FLY           # north-east tower buffer
    assert zone_at(site, 40, 35) == HOME
    assert zone_at(site, 200, 300) == BUFFER          # open buffer field


def test_weights_follow_config():
    site = build_primary_site()
    w = dict(zip(*np.unique(site.zone, return_index=True)))
    flat_zone, flat_w = site.zone.ravel(), site.weight.ravel()
    expected = {BUFFER: 1.0, CORRIDOR: 1.5, PERIMETER: 2.0, GATE: 3.0, SUBSTATION: 3.0, HOME: 1.0, NO_FLY: 0.0}
    for zid, idx in w.items():
        assert flat_w[idx] == expected[zid]
    assert np.all(flat_w[flat_zone == NO_FLY] == 0.0)


def test_no_fly_and_home():
    site = build_primary_site()
    assert not site.flyable[site.zone == NO_FLY].any()
    assert site.flyable[site.home_cell]
    assert site.zone[site.home_cell] == HOME
    assert 0.85 < site.flyable.mean() < 0.98          # a few small no-fly pockets


def test_ring_is_cut_at_home_corner_and_closed_elsewhere():
    site = build_primary_site()
    assert zone_at(site, 35, 35) != PERIMETER          # chamfered corner near home
    assert zone_at(site, 40, 120) == PERIMETER         # west side below the cut
    assert zone_at(site, 120, 40) == PERIMETER         # north side right of the cut
    assert zone_at(site, 70, 70) == PERIMETER          # the diagonal band itself
    assert zone_at(site, 360, 360) == PERIMETER        # other corners stay square


def test_every_zone_present_and_reasonably_sized():
    site = build_primary_site()
    counts = np.bincount(site.zone.ravel(), minlength=7)
    assert (counts > 0).all()
    assert counts[BUFFER] == counts.max()               # open field is the largest zone


def test_resolution_independence():
    """Halving the cell size must describe the same facility (zone area shares agree)."""
    coarse = build_primary_site(CEPSConfig(cell_size_m=10.0))
    fine = build_primary_site(CEPSConfig(cell_size_m=5.0))
    share = lambda s: np.bincount(s.zone.ravel(), minlength=7) / s.zone.size
    assert fine.zone.shape == (80, 80)
    assert np.allclose(share(coarse), share(fine), atol=0.02)

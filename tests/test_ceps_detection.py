import numpy as np

from envs.ceps.config import CEPSConfig
from envs.ceps.detection import (blur_px, p_detect_l0, p_detect_l1, pixels_on_target,
                                 screen, verify)

CFG = CEPSConfig()


def test_pixels_match_fov_note():
    assert abs(pixels_on_target(20, CFG) - 34.3) < 0.2     # docs/design_notes/camera_fov.md
    assert abs(pixels_on_target(60, CFG) - 11.4) < 0.2


def test_detection_falls_with_altitude_and_speed():
    assert p_detect_l0(40, 0, CFG) > p_detect_l0(60, 0, CFG) > p_detect_l0(100, 0, CFG)
    assert p_detect_l0(60, 0, CFG) > p_detect_l0(60, 10, CFG)
    assert blur_px(20, 10, CFG) > blur_px(60, 10, CFG)


def test_operating_points():
    assert 0.8 < p_detect_l0(60, 0, CFG) < 0.9          # screening hover
    assert 0.6 < p_detect_l0(60, 10, CFG) < 0.75        # screening cruise
    assert p_detect_l1(20, 0, CFG) > 0.9                # valid close look
    assert p_detect_l1(60, 0, CFG) < 0.05               # L1 is useless from screening height


def test_screen_and_verify_masks():
    rng = np.random.default_rng(0)
    fp = np.zeros((40, 40), bool); fp[10:19, 10:19] = True
    ev = np.zeros((40, 40), bool); ev[12, 12] = True; ev[30, 30] = True
    hits = np.zeros_like(fp); false = np.zeros_like(fp)
    for _ in range(2000):
        h, f = screen(fp, ev, 60, 0, CFG, rng)
        hits |= h; false |= f
        assert not (f & ev).any() and not (f & ~fp).any()
    assert hits[12, 12] and not hits[30, 30]             # only events under the camera
    conf = verify(fp, ev, 20, 0, CFG, rng)
    assert not conf[30, 30]

"""Placeholder detection model for L0 (screen) and L1 (verify).

Probability of detection depends on pixels on target and motion blur:

    px      = target_size * W / (2 h tan(theta))        same formula as the FOV note
    blur_px = speed * exposure * W / (2 h tan(theta))
    P_d     = sigmoid((px - p50) / slope) * exp(-blur_px / blur_scale)

With the defaults at 35 deg: L0 at 60 m sees ~11 px on a person (P_d ~0.85
hovering, ~0.67 at 10 m/s cruise); L1 at 20 m sees ~34 px (P_d ~0.93 hovering). The curves are placeholders; Phase 1
replaces p50/slope with values fitted to our ResNet-18 and YOLO11s on real
frames, so the interface (h, speed) -> P_d stays fixed.

Each step, every covered cell holding an active event is one independent
detection try. L0 also raises false alarms on empty covered cells. L1 only
runs on valid looks (N2) and is assumed to have no false confirmations.
"""

from __future__ import annotations

import numpy as np

from .config import CEPSConfig


def _px_per_m(h_m: float, cfg: CEPSConfig) -> float:
    return cfg.image_width_px / (2.0 * h_m * np.tan(np.radians(cfg.camera_half_fov_deg)))


def pixels_on_target(h_m: float, cfg: CEPSConfig) -> float:
    return cfg.target_size_m * _px_per_m(h_m, cfg)


def blur_px(h_m: float, speed_mps: float, cfg: CEPSConfig) -> float:
    return speed_mps * cfg.exposure_s * _px_per_m(h_m, cfg)


def _p_detect(h_m, speed_mps, p50, slope, cfg) -> float:
    px = pixels_on_target(h_m, cfg)
    sharp = 1.0 / (1.0 + np.exp(-(px - p50) / slope))
    return float(sharp * np.exp(-blur_px(h_m, speed_mps, cfg) / cfg.blur_scale_px))


def p_detect_l0(h_m: float, speed_mps: float, cfg: CEPSConfig) -> float:
    return _p_detect(h_m, speed_mps, cfg.l0_p50_px, cfg.l0_slope_px, cfg)


def p_detect_l1(h_m: float, speed_mps: float, cfg: CEPSConfig) -> float:
    return _p_detect(h_m, speed_mps, cfg.l1_p50_px, cfg.l1_slope_px, cfg)


def screen(footprint: np.ndarray, events: np.ndarray, h_m: float, speed_mps: float,
           cfg: CEPSConfig, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """One L0 pass. Returns (true_hits, false_alarms) as (n, n) bool masks."""
    p = p_detect_l0(h_m, speed_mps, cfg)
    roll = rng.random(footprint.shape)
    hits = footprint & events & (roll < p)
    false = footprint & ~events & (rng.random(footprint.shape) < cfg.l0_false_alarm)
    return hits, false


def verify(footprint: np.ndarray, events: np.ndarray, h_m: float, speed_mps: float,
           cfg: CEPSConfig, rng: np.random.Generator) -> np.ndarray:
    """One valid L1 look. Returns confirmed events as an (n, n) bool mask."""
    p = p_detect_l1(h_m, speed_mps, cfg)
    return footprint & events & (rng.random(footprint.shape) < p)

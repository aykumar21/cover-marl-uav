# Design note: camera field of view (half-angle θ = 35°)

**Decision:** `CEPSConfig.camera_half_fov_deg = 35.0` (70° full FOV, nadir camera, square footprint).
**Status:** placeholder until the real camera is chosen and calibrated in Phase 1.
**Date:** 2026-12-18 (replaces the earlier 45° placeholder).

## Model

- Ground footprint width: `2 h tan θ` (altitude `h`, half-angle `θ`).
- Pixels across a person: `p = s W / (2 h tan θ)`, with `s = 0.5 m` (person width from above) and `W = 1920 px` (1080p frame).

## Requirements

**Upper bounds (wider FOV → targets too small):**

| | Requirement | Bound |
|---|---|---|
| R1 | L1 at `h_v = 20 m` puts ≥ 32 px across a person (COCO's small-object limit is 32 × 32 px; VisDrone is dominated by such targets): `tan θ ≤ 960 / (20 · 2 · 32) = 0.75` | θ ≤ 36.9° |
| R2 | L0 at 60 m puts ≥ 10 px across a person: `tan θ ≤ 960 / (120 · 10) = 0.8` | θ ≤ 38.7° |

**Lower bounds (narrower FOV → coverage too slow, target lost):**

| | Requirement | Bound |
|---|---|---|
| R3 | Every flyable cell is screened at least once per shortest event lifetime (2 min). Flyable area ≈ 151,000 m², N = 3, cruise 10 m/s, sweep efficiency 0.5: required swath `≥ 151000 / (3 · 10 · 120 · 0.5) ≈ 84 m` → `2 · 60 · tan θ ≥ 84` | θ ≥ 35.0° |
| R4 | During an L1 hover the alarm cell stays in view: half-footprint at 20 m ≥ half a cell (5 m) + 3σ position error (GNSS hover + L0 alarm geolocation, σ ≈ 2.5–3 m) ≈ 12.5–14 m | θ ≥ 32–35° |

## Result

Feasible window **35° ≤ θ ≤ 36.9°**. 35° is chosen as the low end: it maximises pixels on target (detection and geolocation accuracy) while still meeting R3 and R4.

| θ (full FOV) | 60 m footprint / person px | 20 m footprint / person px | Verdict |
|---|---|---|---|
| 25° (50°) | 56 m / 17 px | 19 m / 52 px | fails R3 (sweep too slow) |
| 30° (60°) | 69 m / 14 px | 23 m / 42 px | fails R3 |
| **35° (70°)** | **84 m / 11 px** | **28 m / 34 px** | **meets R1–R4** |
| 40° (80°) | 101 m / 10 px | 34 m / 29 px | fails R1 |
| 45° (90°) | 120 m / 8 px | 40 m / 24 px | fails R1 and R2 |

In the 10 m grid (cells counted when their centre is strictly inside): 9 × 9 cells at 60 m, 3 × 3 at 20 m.

## Assumptions to revisit

1. **L1 runs on full-resolution 1920 px frames.** If YOLO downscales to its 1280 px training size, R1 becomes θ ≤ 26.6° and conflicts with R3; fix by tiled inference, a lower verification height (~15 m) or a 4K camera.
2. **Shortest event lasts 2 min.** Longer events relax R3 (3 min → θ ≥ 25°).
3. **Cruise 10 m/s, sweep efficiency 0.5.** Check against the baseline policies.
4. **Square footprint.** A real 16:9 camera at 70° horizontal sees ~43° vertically; a rectangular footprint is a later refinement.

"""CEPS environment configuration.

Every number the proposal fixes lives here, in one typed place, so that the
environment, baselines and experiments read the same values. Values marked
TBD(Phase 1) are placeholders until the Jetson measurements and the first
environment tests replace them.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ZoneSpec:
    name: str
    weight: float  # priority weight w_c (proposal, Table: CEPS zone priorities)


DEFAULT_ZONES: tuple[ZoneSpec, ...] = (
    ZoneSpec("gate_substation", 3.0),
    ZoneSpec("perimeter", 2.0),
    ZoneSpec("corridor", 1.5),
    ZoneSpec("buffer", 1.0),
)


@dataclass(frozen=True)
class CEPSConfig:
    # --- facility -----------------------------------------------------------
    site_size_m: float = 400.0          # square facility side (proposal)
    cell_size_m: float = 10.0           # TBD(Phase 1): grid resolution -> 40 x 40 cells
    zones: tuple[ZoneSpec, ...] = DEFAULT_ZONES

    # --- team ---------------------------------------------------------------
    n_uavs: int = 3                     # proposal: 3, scaling to 4 and 6

    # --- altitude bands and verification validity (N2) ----------------------
    screen_altitude_m: float = 60.0     # L0 screening band (proposal)
    verify_altitude_m: float = 20.0     # L1 verification band (proposal)
    h_v_m: float = 25.0                 # TBD(Phase 1): L1 valid only if h <= h_v
    v_v_mps: float = 1.0                # TBD(Phase 1): L1 valid only if v <= v_v
    dwell_s: float = 3.0                # TBD(Phase 1): L1 valid only if dwell >= delta

    # --- camera (nadir, square footprint) -----------------------------------
    camera_half_fov_deg: float = 35.0   # 70 deg full FOV; derivation in docs/design_notes/camera_fov.md; replace with the real camera's calibrated value

    # --- timing -------------------------------------------------------------
    episode_s: float = 600.0            # proposal: 10-15 min episodes
    sim_dt_s: float = 1.0               # primitive step; ages tick once per step
    macro_min_s: float = 5.0            # proposal: decision every 5-10 s
    macro_max_s: float = 10.0

    # --- objective (proposal, Sec. 5) ---------------------------------------
    beta: float = 0.3                   # TBD: screened vs verified trade-off
    kappa: float = 2.0                  # TBD: alarm escalation factor
    age_cap_s: float = 600.0            # A_max for normalised ages

    # --- communication ------------------------------------------------------
    comm_range_m: float = 150.0         # TBD: range-limited messages

    def __post_init__(self) -> None:
        if self.site_size_m <= 0 or self.cell_size_m <= 0:
            raise ValueError("site and cell size must be positive")
        if abs(self.site_size_m / self.cell_size_m - round(self.site_size_m / self.cell_size_m)) > 1e-9:
            raise ValueError("site_size_m must be a whole multiple of cell_size_m")
        if self.n_uavs < 1:
            raise ValueError("n_uavs must be at least 1")
        if not self.verify_altitude_m <= self.h_v_m < self.screen_altitude_m:
            raise ValueError("need verify_altitude <= h_v < screen_altitude, or L1 can never (or always) be valid")
        if not 0.0 <= self.beta <= 1.0:
            raise ValueError("beta must be in [0, 1]")
        if not 0 < self.macro_min_s <= self.macro_max_s:
            raise ValueError("need 0 < macro_min_s <= macro_max_s")
        if not 0.0 < self.camera_half_fov_deg < 89.0:
            raise ValueError("camera_half_fov_deg must be in (0, 89)")
        if not self.zones:
            raise ValueError("at least one zone is required")

    @property
    def grid_n(self) -> int:
        """Cells per side."""
        return int(round(self.site_size_m / self.cell_size_m))

    @property
    def n_steps(self) -> int:
        """Primitive steps per episode."""
        return int(round(self.episode_s / self.sim_dt_s))

    @property
    def max_age_steps(self) -> int:
        return int(round(self.age_cap_s / self.sim_dt_s))

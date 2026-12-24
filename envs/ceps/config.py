"""CEPS environment configuration.

Every number the proposal fixes lives here, in one typed place, so that the
environment, baselines and experiments read the same values. Values marked
TBD(Phase 1) are placeholders until the Jetson measurements and the first
environment tests replace them.
"""

from __future__ import annotations

from dataclasses import dataclass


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
    verify_hover_s: float = 6.0         # TBD: hover at 20 m; >= dwell_s, so ~3 valid L1 frames
    n_alarm_slots: int = 3              # VERIFY actions target the k nearest known alarms
    return_band: float = 0.08           # TBD: RETURN_HOME offered when the energy margin before a
                                        #   forced return is <= this (~0.08 = 21 kJ, ~2.5 min cruising);
                                        #   was "charge <= 50 %", which led to exploration collapse

    # --- objective (proposal, Sec. 5) ---------------------------------------
    conf_reward: float = 20.0          # TBD: r_conf per confirmed true event (x zone weight / max weight);
                                        #   raised from 5 after the first CPU trial (verifying did not pay)
    threat_weight: float = 0.5          # TBD: per-second penalty per active, unconfirmed real event
                                        #   (x zone weight / max weight); ground truth, training only.
                                        #   0.5 from experiments/reward_check.py: smallest round value
                                        #   at which SSP clearly out-ranks the trial-3 policy (+90)
    verified_quiet_weight: float = 0.1  # TBD: weight of verified age on cells that are neither critical
                                        #   (top zone weight) nor alarmed; 1.0 = original uniform term
    cmp_budget: float = 0.05            # TBD(Phase 1): b_cmp, allowed share of time running L1
                                        #   (L1 runs whenever h <= h_v); placeholder until the
                                        #   Jetson's power/thermal limit is measured
    bat_budget: float = 0.01            # TBD: b_bat, allowed forced returns per team episode (~1 % of
                                        #   episodes). At 0 the multiplier could only rise (trial 10)
    gamma: float = 0.995                # TBD: per-second discount (~200 s horizon)
    redundant_window_s: float = 60.0    # a look at a cell verified less than this ago is redundant
    random_start: bool = True
    randomize_detection: bool = False   # training: per-episode perturbation of the P_d curves and
    dr_p50_frac: float = 0.25           #   false-alarm rate (domain randomisation, H4): p50 x U(1 +- 0.25),
    dr_false_alarm_factor: float = 2.0  #   false alarm x logU(1/2, 2)           # UAVs start at random flyable cells at 60 m (mid-operation)
    beta: float = 0.3                   # TBD: screened vs verified trade-off
    kappa: float = 2.0                  # TBD: alarm escalation factor
    age_cap_s: float = 600.0            # A_max for normalised ages

    # --- communication ------------------------------------------------------
    comm_range_m: float = 150.0         # TBD: range-limited messages
    comm_drop_prob: float = 0.0         # TBD: chance a link fails in a given step

    # --- observations (see docs/design_notes/observations.md) ---------------
    obs_window_cells: int = 11          # local egocentric window, 110 m (> 84 m screening footprint)
    obs_coarse_blocks: int = 8          # coarse whole-site summary, 8 x 8 blocks of 50 m

    # --- events (intrusions) -------------------------------------------------
    event_rate_per_s: float = 0.01      # TBD: ~6 new events per 10-min episode, site-wide
    event_min_s: float = 120.0          # TBD: shortest event (matches the FOV sweep assumption)
    event_max_s: float = 480.0          # TBD: longest event (8 min)

    # --- detection (placeholder curves until Phase 1 measurements) ----------
    image_width_px: int = 1920          # full-resolution frame width
    target_size_m: float = 0.5          # person seen from above (shoulder width)
    exposure_s: float = 0.002           # TBD: shutter time, sets motion blur
    l0_p50_px: float = 8.0              # TBD: L0 detection prob. is 0.5 at this many px on target
    l0_slope_px: float = 2.0            # TBD: width of the L0 logistic curve
    l1_p50_px: float = 24.0             # TBD: same for L1 (YOLO needs more pixels)
    l1_slope_px: float = 4.0            # TBD
    blur_scale_px: float = 2.0          # TBD: P_d drops by 1/e per this many px of blur
    l0_false_alarm: float = 2e-4        # TBD: P(false L0 alarm) per covered cell per step

    # --- energy (Zeng 2019 rotary-wing model; see docs/design_notes/energy.md)
    cruise_speed_mps: float = 10.0      # near the minimum-power speed of the model (~10-11 m/s)
    climb_speed_mps: float = 3.0        # TBD(Phase 1, Gazebo): vertical speed
    flight_model: str = "px4"           # "instant" (until trial 11): starts and stops at once, descends at climb speed;
                                        #   "px4": the values below (docs/design_notes/flight_model.md)
    descend_speed_mps: float = 1.5      # chosen 2026-12-24 (downwash); PX4 default MPC_Z_VEL_MAX_DN
    accel_mps2: float = 3.0             # TBD(Gazebo): fits PX4 SIH flights (= PX4's MPC_ACC_HOR)
    pos_gain: float = 0.95              # 1/s, PX4 default MPC_XY_P: speed <= gain x distance left
    arrive_m: float = 2.0               # waypoint reached within this distance, still moving
    land_speed_mps: float = 0.7         # PX4 default MPC_LAND_SPEED, below land_slow_m[1];
    land_slow_m: tuple = (10.0, 5.0)    #   slows down linearly between these heights
    compute_l0_w: float = 10.0          # TBD: Jetson running L0 (proposal: 7-25 W envelope)
    compute_l1_w: float = 20.0          # TBD: Jetson running L1 (YOLO11s at 1280)
    battery_endurance_hover_s: float = 1500.0   # capacity = 25 min of hovering with L0 running
    reserve_frac: float = 0.10          # TBD: never planned below 10% of capacity
    return_margin: float = 1.3          # TBD: safety factor on the estimated return energy
    swap_s: float = 120.0               # TBD: land, swap battery, take off
    init_soc_min: float = 0.35          # TBD: episodes start mid-operation, so some drones
    init_soc_max: float = 1.0           #      must return during the episode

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
        if not 0 < self.event_min_s <= self.event_max_s:
            raise ValueError("need 0 < event_min_s <= event_max_s")
        if self.event_rate_per_s < 0 or not 0.0 <= self.l0_false_alarm < 1.0:
            raise ValueError("event rate must be >= 0 and l0_false_alarm in [0, 1)")
        if not 0.0 <= self.reserve_frac < self.init_soc_min <= self.init_soc_max <= 1.0:
            raise ValueError("need 0 <= reserve_frac < init_soc_min <= init_soc_max <= 1")
        if self.return_margin < 1.0 or self.cruise_speed_mps <= 0 or self.climb_speed_mps <= 0:
            raise ValueError("return_margin must be >= 1 and speeds positive")
        if self.flight_model not in ("instant", "px4"):
            raise ValueError("flight_model must be 'instant' or 'px4'")
        if min(self.descend_speed_mps, self.accel_mps2, self.pos_gain, self.land_speed_mps) <= 0 or self.arrive_m < 0:
            raise ValueError("flight model values must be positive")
        if self.obs_window_cells < 1 or self.obs_window_cells % 2 == 0:
            raise ValueError("obs_window_cells must be odd and positive")
        if self.grid_n % self.obs_coarse_blocks != 0:
            raise ValueError("grid_n must be a multiple of obs_coarse_blocks")
        if not 0.0 <= self.comm_drop_prob < 1.0:
            raise ValueError("comm_drop_prob must be in [0, 1)")
        if self.verify_hover_s < self.dwell_s or self.n_alarm_slots < 1:
            raise ValueError("need verify_hover_s >= dwell_s and n_alarm_slots >= 1")
        if not 0.0 < self.return_band <= 1.0:
            raise ValueError("need 0 < return_band <= 1")
        if not 0.0 < self.gamma <= 1.0 or not 0.0 <= self.cmp_budget <= 1.0:
            raise ValueError("need gamma in (0, 1] and cmp_budget in [0, 1]")
        if self.bat_budget < 0.0:
            raise ValueError("bat_budget must be >= 0")
        if self.threat_weight < 0.0:
            raise ValueError("threat_weight must be >= 0")
        if not 0.0 <= self.verified_quiet_weight <= 1.0:
            raise ValueError("verified_quiet_weight must be in [0, 1]")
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

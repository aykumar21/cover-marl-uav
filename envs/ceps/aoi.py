"""Two-tier Age of Information state (N1), numpy reference implementation.

Every cell c keeps
    A_s[c]  screened age: steps since any UAV's camera last covered c
    A_v[c]  verified age: steps since a *valid* L1 look last covered c
    alarm[c] raised by an L0 positive, cleared only by a valid verification

Update per step (proposal, Sec. 5):
    A(t+1) = (1 - event(t)) * (A(t) + 1), capped at A_max.
A valid verification also counts as a screening (a close look is still a look).
No-fly cells are excluded: their ages stay 0 and they never alarm, because the
team is not allowed to fly over them and must not be penalised for them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import CEPSConfig
from .site import SiteMap


def footprint_half_width_m(h_m: float, half_fov_deg: float) -> float:
    """Half-width of a nadir camera's square ground footprint."""
    return h_m * float(np.tan(np.radians(half_fov_deg)))


def footprint_mask(site: SiteMap, x_m: float, y_m: float, h_m: float, half_fov_deg: float) -> np.ndarray:
    """Cells whose centre lies strictly inside the square footprint under (x_m, y_m).

    Heading is ignored (axis-aligned square): at 10 m cells, rotating the
    square changes only a few edge cells. Cells outside the site are clipped.
    """
    w = footprint_half_width_m(h_m, half_fov_deg)
    centres = (np.arange(site.n) + 0.5) * site.cell_size_m
    cols = np.abs(centres - x_m) < w
    rows = np.abs(centres - y_m) < w
    return rows[:, None] & cols[None, :]


def l1_valid(h_m: float, speed_mps: float, dwell_s: float, cfg: CEPSConfig) -> bool:
    """N2 validity rule: L1 counts only when low, slow and dwelling long enough."""
    return h_m <= cfg.h_v_m and speed_mps <= cfg.v_v_mps and dwell_s >= cfg.dwell_s


@dataclass
class AoIState:
    screened_age: np.ndarray   # (n, n) int32 steps
    verified_age: np.ndarray   # (n, n) int32 steps
    alarm: np.ndarray          # (n, n) bool
    flyable: np.ndarray        # (n, n) bool, copied from the site
    max_age: int

    @classmethod
    def initial(cls, site: SiteMap, cfg: CEPSConfig, rng: np.random.Generator | None = None) -> "AoIState":
        """Start with random ages in [0, A_max].

        Starting every cell at 0 would make the first minutes free (nothing to
        do); starting at A_max would make every episode begin with the same
        catch-up phase. Random ages put the team in a typical mid-operation
        situation, which is what persistent surveillance looks like.
        """
        rng = rng or np.random.default_rng()
        shape = site.zone.shape
        a_s = rng.integers(0, cfg.max_age_steps + 1, size=shape, dtype=np.int32)
        a_v = np.maximum(a_s, rng.integers(0, cfg.max_age_steps + 1, size=shape, dtype=np.int32))
        state = cls(a_s, a_v, np.zeros(shape, dtype=bool), site.flyable.copy(), cfg.max_age_steps)
        state._mask_no_fly()
        return state

    def _mask_no_fly(self) -> None:
        self.screened_age[~self.flyable] = 0
        self.verified_age[~self.flyable] = 0
        self.alarm[~self.flyable] = False

    def step(self, screened: np.ndarray, verified: np.ndarray) -> None:
        """Advance one step. `screened`/`verified` are (n, n) bool masks for this step."""
        screened = screened | verified                       # a valid close look also screens
        np.minimum(self.screened_age + 1, self.max_age, out=self.screened_age)
        np.minimum(self.verified_age + 1, self.max_age, out=self.verified_age)
        self.screened_age[screened] = 0
        self.verified_age[verified] = 0
        self.alarm[verified] = False
        self._mask_no_fly()

    def raise_alarms(self, mask: np.ndarray) -> None:
        """L0 positives: set alarms (detection itself is modelled in Task 4)."""
        self.alarm |= mask & self.flyable

    def normalised(self) -> tuple[np.ndarray, np.ndarray]:
        """Ages scaled to [0, 1] by A_max, as used in the reward."""
        return self.screened_age / self.max_age, self.verified_age / self.max_age

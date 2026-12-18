"""Per-UAV beliefs and range-limited communication.

Each UAV keeps its *own* copy of the maps. It is updated by its own camera and
by teammates in radio range; it is never read from the ground truth after t=0.
The ground-truth AoIState is still used for the reward and the critic (CTDE).

Instead of ages, a belief stores *timestamps* per cell:
    last_screened, last_verified, last_alarm
Ages are derived as t - last (capped at A_max), and a cell is alarmed when its
last alarm is newer than its last verification. With timestamps, merging two
beliefs is an element-wise max: order-independent, and merging twice changes
nothing, so gossip over any link pattern is safe.

The belief also holds the last-known state of every teammate (x, y, h, soc and
the time it was heard), relayed the same way: newest report wins. Information
therefore travels multi-hop, one hop per step, through whoever is in range.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .aoi import AoIState

NEVER = -(10 ** 9)
TEAM_FIELDS = ("x", "y", "h", "soc", "t_seen")


@dataclass
class Belief:
    last_screened: np.ndarray   # (n, n) int64 step index
    last_verified: np.ndarray
    last_alarm: np.ndarray
    team: np.ndarray            # (N, 5) float64 rows: x, y, h, soc, t_seen
    flyable: np.ndarray
    max_age: int

    @classmethod
    def from_truth(cls, aoi: AoIState, n_uavs: int) -> "Belief":
        """Mission start: the whole team shares the current map (age a0 before step 0)."""
        last_s = -(aoi.screened_age.astype(np.int64) + 1)
        last_v = -(aoi.verified_age.astype(np.int64) + 1)
        last_a = np.where(aoi.alarm, last_v + 1, NEVER).astype(np.int64)
        team = np.zeros((n_uavs, 5))
        team[:, 4] = NEVER
        return cls(last_s, last_v, last_a, team, aoi.flyable.copy(), aoi.max_age)

    def copy(self) -> "Belief":
        return Belief(self.last_screened.copy(), self.last_verified.copy(), self.last_alarm.copy(),
                      self.team.copy(), self.flyable, self.max_age)

    # --- own sensing -----------------------------------------------------------
    def observe(self, t: int, screened: np.ndarray, verified: np.ndarray, alarms: np.ndarray) -> None:
        """Record this UAV's own look at step t (same rules as AoIState.step)."""
        self.last_screened[screened | verified] = t
        self.last_verified[verified] = t
        self.last_alarm[alarms & ~verified] = t

    def report_self(self, i: int, t: int, x: float, y: float, h: float, soc: float) -> None:
        self.team[i] = (x, y, h, soc, t)

    # --- communication ---------------------------------------------------------
    def merge(self, other: "Belief") -> None:
        np.maximum(self.last_screened, other.last_screened, out=self.last_screened)
        np.maximum(self.last_verified, other.last_verified, out=self.last_verified)
        np.maximum(self.last_alarm, other.last_alarm, out=self.last_alarm)
        newer = other.team[:, 4] > self.team[:, 4]
        self.team[newer] = other.team[newer]

    # --- derived views ---------------------------------------------------------
    def ages(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        a_s = np.clip(t - self.last_screened, 0, self.max_age)
        a_v = np.clip(t - self.last_verified, 0, self.max_age)
        a_s[~self.flyable] = 0
        a_v[~self.flyable] = 0
        return a_s, a_v

    def alarm(self) -> np.ndarray:
        return (self.last_alarm > self.last_verified) & self.flyable


def links(positions: np.ndarray, comm_range_m: float, drop_prob: float = 0.0,
          rng: np.random.Generator | None = None) -> np.ndarray:
    """(N, N) symmetric bool adjacency: 3D distance within range, optional random link loss."""
    d = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=-1)
    adj = d <= comm_range_m
    if drop_prob > 0.0:
        rng = rng or np.random.default_rng()
        keep = np.triu(rng.random(adj.shape) >= drop_prob, 1)
        adj &= keep | keep.T
    np.fill_diagonal(adj, False)
    return adj


def gossip(beliefs: list[Belief], adj: np.ndarray) -> None:
    """One exchange round: every UAV merges what its neighbours knew *before* this round."""
    snapshot = [b.copy() for b in beliefs]
    for i, b in enumerate(beliefs):
        for j in np.flatnonzero(adj[i]):
            b.merge(snapshot[j])

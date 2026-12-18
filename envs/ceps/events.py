"""Intrusion events: where and when something happens on the site.

Arrivals are a Poisson process over the whole site (rate `event_rate_per_s`).
Each new event picks a cell with probability proportional to its zone weight,
so the gate and substation see more events than the outer buffer, which is the
same belief the reward encodes. No-fly cells have weight 0 and never host an
event, and a cell holds at most one active event.

Durations are uniform in [event_min_s, event_max_s]. An event that ends before
it is confirmed counts as missed (or screened-only, if L0 saw it); an event
still running when the episode ends counts as ongoing.

Per event we log three times, which give the evaluation metrics:
    t_start     the event appears
    t_screened  first L0 hit (the team knows *something* is there)
    t_confirmed first successful L1 confirmation
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import CEPSConfig
from .site import SiteMap


@dataclass
class Event:
    row: int
    col: int
    t_start: int
    t_end: int
    t_screened: int | None = None
    t_confirmed: int | None = None

    def active(self, t: int) -> bool:
        return self.t_start <= t < self.t_end and self.t_confirmed is None

    @property
    def outcome(self) -> str:
        if self.t_confirmed is not None:
            return "confirmed"
        return "screened_only" if self.t_screened is not None else "missed"


class EventProcess:
    def __init__(self, site: SiteMap, cfg: CEPSConfig, rng: np.random.Generator):
        self.cfg, self.rng = cfg, rng
        w = site.weight.astype(np.float64).ravel()
        self._p = w / w.sum()
        self._n = site.n
        self.events: list[Event] = []

    def step(self, t: int) -> list[Event]:
        """Spawn this step's new events (dt = sim_dt_s) and return them."""
        cfg = self.cfg
        n_new = self.rng.poisson(cfg.event_rate_per_s * cfg.sim_dt_s)
        busy = {(e.row, e.col) for e in self.events if e.active(t)}
        new = []
        for _ in range(n_new):
            idx = int(self.rng.choice(self._p.size, p=self._p))
            r, c = divmod(idx, self._n)
            if (r, c) in busy:
                continue                                   # one active event per cell
            dur = self.rng.uniform(cfg.event_min_s, cfg.event_max_s) / cfg.sim_dt_s
            ev = Event(r, c, t, t + int(round(dur)))
            busy.add((r, c))
            new.append(ev)
        self.events += new
        return new

    def active_mask(self, t: int) -> np.ndarray:
        mask = np.zeros((self._n, self._n), dtype=bool)
        for e in self.events:
            if e.active(t):
                mask[e.row, e.col] = True
        return mask

    def summary(self, t_end: int) -> dict:
        """Counts and mean latencies over events that started before t_end."""
        evs = [e for e in self.events if e.t_start < t_end]
        conf = [e.t_confirmed - e.t_start for e in evs if e.t_confirmed is not None]
        scr = [e.t_screened - e.t_start for e in evs if e.t_screened is not None]
        out = {"events": len(evs)}
        ongoing = [e for e in evs if e.t_confirmed is None and e.t_end > t_end]
        for k in ("confirmed", "screened_only", "missed"):
            out[k] = sum(e.outcome == k for e in evs if e not in ongoing)
        out["ongoing"] = len(ongoing)
        out["mean_time_to_screen_s"] = float(np.mean(scr)) * self.cfg.sim_dt_s if scr else None
        out["mean_time_to_confirm_s"] = float(np.mean(conf)) * self.cfg.sim_dt_s if conf else None
        return out

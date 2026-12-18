import numpy as np

from envs.ceps.config import CEPSConfig
from envs.ceps.events import Event, EventProcess
from envs.ceps.site import GATE, SUBSTATION, BUFFER, build_primary_site


def _spawn_many(rate=0.5, steps=4000, seed=0):
    cfg = CEPSConfig(event_rate_per_s=rate, event_min_s=1.0, event_max_s=1.0)
    site = build_primary_site(cfg)
    proc = EventProcess(site, cfg, np.random.default_rng(seed))
    for t in range(steps):
        proc.step(t)
    return cfg, site, proc


def test_arrival_rate_matches_config():
    cfg, _, proc = _spawn_many(rate=0.5, steps=4000)
    assert abs(len(proc.events) / 4000 - 0.5) < 0.05


def test_events_follow_zone_weights_and_avoid_no_fly():
    _, site, proc = _spawn_many()
    zones = np.array([site.zone[e.row, e.col] for e in proc.events])
    assert all(site.flyable[e.row, e.col] for e in proc.events)
    per_cell = lambda z: (zones == z).sum() / (site.zone == z).sum()
    # gate/substation weight 3.0 vs buffer 1.0 -> about 3x more events per cell
    ratio = (per_cell(GATE) + per_cell(SUBSTATION)) / 2 / per_cell(BUFFER)
    assert 2.4 < ratio < 3.6


def test_durations_within_bounds_and_one_event_per_cell():
    cfg = CEPSConfig(event_rate_per_s=2.0)
    site = build_primary_site(cfg)
    proc = EventProcess(site, cfg, np.random.default_rng(1))
    for t in range(300):
        proc.step(t)
        active = [(e.row, e.col) for e in proc.events if e.active(t)]
        assert len(active) == len(set(active))
    for e in proc.events:
        assert cfg.event_min_s - 1 <= e.t_end - e.t_start <= cfg.event_max_s + 1


def test_summary_outcomes():
    cfg = CEPSConfig()
    proc = EventProcess(build_primary_site(cfg), cfg, np.random.default_rng(0))
    proc.events = [Event(0, 0, 0, 100, t_screened=5, t_confirmed=20),
                   Event(1, 1, 0, 100, t_screened=10),
                   Event(2, 2, 0, 100),
                   Event(3, 3, 50, 900)]
    s = proc.summary(200)
    assert (s["confirmed"], s["screened_only"], s["missed"], s["ongoing"]) == (1, 1, 1, 1)
    assert s["mean_time_to_confirm_s"] == 20 and s["mean_time_to_screen_s"] == 7.5

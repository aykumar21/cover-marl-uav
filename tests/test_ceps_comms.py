import numpy as np

from envs.ceps.aoi import AoIState
from envs.ceps.comms import NEVER, Belief, gossip, links
from envs.ceps.config import CEPSConfig
from envs.ceps.site import build_primary_site

CFG = CEPSConfig()
SITE = build_primary_site(CFG)


def _truth(seed=0):
    return AoIState.initial(SITE, CFG, np.random.default_rng(seed))


def _mask(*cells):
    m = np.zeros((40, 40), bool)
    for r, c in cells:
        m[r, c] = True
    return m


def test_initial_belief_matches_truth():
    aoi = _truth()
    b = Belief.from_truth(aoi, 3)
    aoi.step(np.zeros_like(aoi.alarm), np.zeros_like(aoi.alarm))
    a_s, a_v = b.ages(0)
    assert (a_s == aoi.screened_age).all() and (a_v == aoi.verified_age).all()


def test_merge_is_order_independent_and_idempotent():
    aoi = _truth()
    a, b, c = (Belief.from_truth(aoi, 3) for _ in range(3))
    a.observe(5, _mask((10, 10)), _mask(), _mask((10, 10)))
    b.observe(7, _mask(), _mask((10, 10)), _mask())
    c.observe(6, _mask((20, 20)), _mask(), _mask((20, 20)))
    ab, ba = a.copy(), b.copy()
    ab.merge(b); ab.merge(c)
    ba.merge(c); ba.merge(a)
    for f in ("last_screened", "last_verified", "last_alarm"):
        assert (getattr(ab, f) == getattr(ba, f)).all()
    before = ab.copy(); ab.merge(ab.copy())
    assert (ab.last_alarm == before.last_alarm).all()
    alarm = ab.alarm()
    assert not alarm[10, 10] and alarm[20, 20]        # later verification beats earlier alarm


def test_links_respect_range_and_drops():
    pos = np.array([[0, 0, 60], [140, 0, 60], [290, 0, 60]], float)
    adj = links(pos, 150.0)
    assert adj[0, 1] and adj[1, 2] and not adj[0, 2]
    assert (adj == adj.T).all() and not adj.diagonal().any()
    assert not links(pos, 150.0, 0.999999, np.random.default_rng(0)).any()


def test_gossip_relays_one_hop_per_step():
    aoi = _truth()
    beliefs = [Belief.from_truth(aoi, 3) for _ in range(3)]
    beliefs[0].observe(3, _mask(), _mask(), _mask((5, 5)))
    chain = links(np.array([[0, 0, 60], [140, 0, 60], [280, 0, 60]], float), 150.0)
    gossip(beliefs, chain)
    assert beliefs[1].alarm()[5, 5] and not beliefs[2].alarm()[5, 5]
    gossip(beliefs, chain)
    assert beliefs[2].alarm()[5, 5]


def test_teammate_reports_newest_wins():
    aoi = _truth()
    a, b = Belief.from_truth(aoi, 2), Belief.from_truth(aoi, 2)
    a.report_self(0, 10, 1, 2, 60, 0.9)
    b.team[0] = (9, 9, 20, 0.5, 4)                    # older report about UAV 0
    b.merge(a)
    assert tuple(b.team[0]) == (1, 2, 60, 0.9, 10)
    assert a.team[1, 4] == NEVER


def test_repeated_alarm_evidence_and_merge():
    aoi = _truth()
    a, b = Belief.from_truth(aoi, 2), Belief.from_truth(aoi, 2)
    a.observe(5, _mask(), _mask(), _mask((10, 10)))
    assert a.alarm()[10, 10] and not a.repeated_alarm()[10, 10]      # one hit
    b.observe(9, _mask(), _mask(), _mask((10, 10)))
    a.merge(b)
    assert a.repeated_alarm()[10, 10] and a.first_alarm[10, 10] == 5  # two hits, two UAVs
    a.observe(12, _mask(), _mask((10, 10)), _mask())                  # verified
    assert not a.alarm()[10, 10] and not a.repeated_alarm()[10, 10]
    b.merge(a)                                                        # old evidence must not return
    assert not b.alarm()[10, 10]
    b.observe(20, _mask(), _mask(), _mask((10, 10)))
    assert b.alarm()[10, 10] and not b.repeated_alarm()[10, 10]       # fresh, single hit

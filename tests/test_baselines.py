import numpy as np
import pytest

from baselines.rules import BASELINES, AuctionSSP, LawnmowerAlwaysL1
from envs.ceps.config import CEPSConfig
from envs.ceps.env import CEPSEnv
from experiments.evaluate import METHODS, bootstrap_ci, iqm, run_episode


@pytest.mark.parametrize("name", list(BASELINES))
def test_baseline_runs_with_allowed_actions_and_no_forced_returns(name):
    env, policy = CEPSEnv(), BASELINES[name]()
    picked_masked = []
    orig = policy.decide

    def checked(i, uav, belief, mask, env_):
        a = orig(i, uav, belief, mask, env_)
        if not mask[a]:
            picked_masked.append(a)
        return a

    policy.decide = checked
    for seed in range(3):
        s = run_episode(env, policy, seed)
        assert s["forced_returns"] == 0 and s["steps_below_reserve"] == 0
    assert picked_masked == []


def test_ssp_respects_compute_budget_and_always_l1_does_not():
    env = CEPSEnv()
    ssp = [run_episode(env, AuctionSSP(), s)["l1_duty"] for s in range(5)]
    mow = [run_episode(env, LawnmowerAlwaysL1(), s)["l1_duty"] for s in range(5)]
    assert np.mean(ssp) <= env.cfg.cmp_budget < min(mow)     # the constraint is on the average, not each episode


def test_lawnmower_routes_cover_every_flyable_block_once():
    env = CEPSEnv()
    env.reset(0)
    p = LawnmowerAlwaysL1()
    p.reset(env)
    pts = [pt for route in p.route for pt in route]
    assert len(pts) == len(set(pts))
    assert all(env.sim.site.flyable[env.sim.site.cell_of(x, y)] for x, y in pts)


def test_iqm_and_bootstrap():
    x = np.array([0, 1, 2, 3, 4, 5, 6, 100.0])
    assert iqm(x) == pytest.approx(3.5)                 # outlier ignored
    lo, hi = bootstrap_ci(np.full(20, 7.0))
    assert lo == hi == 7.0
    assert set(METHODS) >= {"random", "lawnmower_always_l1", "auction_always_l1", "auction_ssp"}


def test_ssp_refresh_period_follows_budget():
    env = CEPSEnv(CEPSConfig(cmp_budget=0.1))
    env.reset(0)
    p = AuctionSSP()
    p.reset(env)
    assert p.t_ref == pytest.approx(11.0 / 0.05)             # 3.3 s down + 6 s hover + 1.7 s up below 25 m

import numpy as np
import pytest

from envs.ceps.actions import MOVE, STAY
from envs.ceps.config import CEPSConfig
from envs.ceps.env import CEPSEnv
from envs.ceps.sim import CEPSSim, age_penalty


def _random_episode(env, seed=0, policy_seed=0, on_step=None):
    rng = np.random.default_rng(policy_seed)
    obs, info = env.reset(seed)
    done = False
    while not done:
        acts = np.full(env.n_agents, -1)
        for i in np.flatnonzero(info["ready"]):
            acts[i] = rng.choice(np.flatnonzero(info["mask"][i]))
        prev_ready = info["ready"]
        out = env.step(acts)
        obs, r, c, tau, done, info = out
        if on_step:
            on_step(prev_ready, out)
    return env.summary()


def test_reset_shapes_and_all_ready():
    env = CEPSEnv()
    obs, info = env.reset(0)
    assert obs.shape == (3, env.obs_dim) and obs.dtype == np.float32
    assert info["state"].shape == (env.state_dim,)
    assert info["mask"].shape == (3, env.n_actions) and info["mask"].any(axis=1).all()
    assert info["ready"].all() and info["t"] == 0


def test_semi_mdp_accounting_with_gamma_one():
    env = CEPSEnv(CEPSConfig(gamma=1.0))
    totals, durations = np.zeros(3), np.zeros(3, dtype=int)

    def on_step(_, out):
        _, r, c, tau, done, info = out
        totals[info["ready"]] += r[info["ready"]]
        durations[info["ready"]] += tau[info["ready"]]

    _random_episode(env, on_step=on_step)
    episode_reward = sum(env.sim.metrics.rewards)
    assert (durations == env.cfg.n_steps).all()                  # windows tile the episode
    assert np.allclose(totals, episode_reward)                    # nothing lost or double counted


def test_discounting_inside_a_window():
    env = CEPSEnv()
    env.reset(0)
    obs, r, c, tau, done, info = env.step(np.zeros(3, dtype=int))     # everyone STAYs 5 s
    rewards = env.sim.metrics.rewards
    expected = sum(env.cfg.gamma ** k * rewards[k] for k in range(tau[0]))
    assert tau.tolist() == [5, 5, 5] and np.isclose(r[0], expected)


def test_only_ready_agents_act_and_masked_actions_fail():
    env = CEPSEnv()
    obs, info = env.reset(0)
    with pytest.raises(ValueError):
        env.step(np.full(3, 11))                                  # VERIFY_2 with no alarms known
    env.reset(0)
    acts = np.zeros(3, dtype=int)
    acts[0] = MOVE["E"] if info["mask"][0, MOVE["E"]] else STAY
    obs, r, c, tau, done, info = env.step(acts)
    not_ready = np.flatnonzero(~info["ready"])
    if not_ready.size:                                            # garbage for busy agents is ignored
        bad = np.zeros(3, dtype=int); bad[not_ready] = 999
        bad[info["ready"]] = STAY
        env.step(bad)


def test_episode_ends_at_time_limit_and_is_deterministic():
    env = CEPSEnv()
    s1 = _random_episode(env, seed=3, policy_seed=1)
    assert env.sim.t == env.cfg.n_steps
    with pytest.raises(RuntimeError):
        env.step(np.zeros(3, dtype=int))
    s2 = _random_episode(env, seed=3, policy_seed=1)
    assert s1 == s2


def test_reward_bounds_and_confirmation_bonus():
    cfg = CEPSConfig()
    sim = CEPSSim(cfg, 0)
    worst = cfg.beta + (1 - cfg.beta) * (1 + cfg.kappa)
    assert 0.0 <= age_penalty(sim.aoi, sim.site, cfg) <= worst
    sim.aoi.screened_age[:] = sim.aoi.max_age; sim.aoi.verified_age[:] = sim.aoi.max_age
    sim.aoi.alarm[sim.site.flyable] = True
    assert np.isclose(age_penalty(sim.aoi, sim.site, cfg), worst)


def test_random_policy_respects_reserve():
    env = CEPSEnv()
    for seed in range(5):
        assert _random_episode(env, seed=seed, policy_seed=seed)["steps_below_reserve"] == 0

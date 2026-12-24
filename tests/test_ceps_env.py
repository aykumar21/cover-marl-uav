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


def test_battery_cost_counts_forced_returns_only():
    env = CEPSEnv(CEPSConfig(gamma=1.0))
    totals = np.zeros(2)

    def on_step(_, out):
        _, r, c, tau, done, info = out
        totals[:] += c[info["ready"]].sum(axis=0)

    s = _random_episode(env, seed=11, policy_seed=0, on_step=on_step)
    assert totals[0] == s["forced_returns"]                       # one unit per intervention
    assert totals[1] == env.sim.metrics.l1_steps                  # one unit per second of L1


def test_returning_early_avoids_the_battery_cost():
    """Feasibility of g_bat <= 0: a UAV that goes home when RETURN is first offered
    is never forced, even from the lowest starting charge."""
    from envs.ceps.actions import return_action
    cfg = CEPSConfig(init_soc_min=0.35, init_soc_max=0.36)
    env = CEPSEnv(cfg)
    ret = return_action(cfg)
    for seed in range(5):
        rng = np.random.default_rng(seed)
        obs, info = env.reset(seed)
        done = False
        while not done:
            acts = np.zeros(3, dtype=int)
            for i in np.flatnonzero(info["ready"]):
                m = info["mask"][i]
                acts[i] = ret if m[ret] else rng.choice(np.flatnonzero(m))
            obs, r, c, tau, done, info = env.step(acts)
        s = env.summary()
        assert s["forced_returns"] == 0 and s["returns_home"] >= 3


def test_close_looks_counted_once_per_hover():
    from envs.ceps.actions import inspect_action
    env = CEPSEnv()
    obs, info = env.reset(0)
    acts = np.zeros(3, dtype=int)
    acts[0] = inspect_action(env.cfg)
    obs, r, c, tau, done, info = env.step(acts)
    while not info["ready"][0]:
        a = np.zeros(3, dtype=int)
        obs, r, c, tau, done, info = env.step(a)
    s = env.summary()
    assert s["close_looks"] == 1                     # one INSPECT = one look, not one per frame


def test_quiet_weight_one_recovers_original_reward():
    cfg = CEPSConfig(verified_quiet_weight=1.0)
    sim = CEPSSim(cfg, 0)
    sim.aoi.alarm[5, 5] = True
    a_s, a_v = sim.aoi.normalised()
    w = sim.site.weight
    original = (w * (cfg.beta * a_s + (1 - cfg.beta) * (1 + cfg.kappa * sim.aoi.alarm) * a_v)).sum() / w.sum()
    assert np.isclose(age_penalty(sim.aoi, sim.site, cfg), original)


def test_detection_randomisation_changes_curves_not_episode():
    from dataclasses import replace
    base = CEPSConfig()
    a, b = CEPSSim(replace(base, randomize_detection=True), 4), CEPSSim(base, 4)
    assert a.cfg.l0_p50_px != base.l0_p50_px and a.cfg.l0_false_alarm != base.l0_false_alarm
    assert 0.75 * base.l0_p50_px <= a.cfg.l0_p50_px <= 1.25 * base.l0_p50_px
    assert (a.aoi.verified_age == b.aoi.verified_age).all()               # same episode otherwise
    assert [u.battery.soc for u in a.uavs] == [u.battery.soc for u in b.uavs]


def test_threat_exposure_penalises_unconfirmed_events():
    from dataclasses import replace
    from envs.ceps.events import Event
    cfg = CEPSConfig()
    a, b = CEPSSim(cfg, 0), CEPSSim(replace(cfg, threat_weight=0.0), 0)
    for sim in (a, b):
        sim.events.events = [Event(20, 5, 0, 500)]           # one real event, nobody near it
    ra, rb = a.tick().reward, b.tick().reward
    w = a.site.weight[20, 5] / a.site.weight.max()
    assert np.isclose(rb - ra, cfg.threat_weight * w, atol=1e-6)


def test_pid_lagrangian_responds_without_windup():
    from cover.mappo_lagrangian import MAPPOLagrangian, TrainConfig
    algo = MAPPOLagrangian(tc=TrainConfig(cost_ema=0.0))
    over = [{"forced_returns": 0, "l1_duty": 0.15}]
    algo.dual_update(over)
    assert algo.lam[1] > 0.5                     # P term reacts at once (Kp * 0.10 + Ki * 0.10)
    under = [{"forced_returns": 0, "l1_duty": 0.0}]
    algo.dual_update(under)
    assert algo.lam[1] < 0.2                     # and backs off at once when under budget


def test_battery_multiplier_can_fall_and_does_not_wind_up():
    from cover.mappo_lagrangian import MAPPOLagrangian, TrainConfig
    algo = MAPPOLagrangian(tc=TrainConfig(cost_ema=0.0, eta_bat=5.0, kp_bat=25.0, lambda_max=30.0))
    bad, good = [{"forced_returns": 3, "l1_duty": 0.0}], [{"forced_returns": 0, "l1_duty": 0.0}]
    for _ in range(50):
        algo.dual_update(bad)
    assert algo.lam[0] == 30.0 and algo._integral[0] == 30.0      # not 250 behind a cap of 30
    seen = []
    for _ in range(100):
        algo.dual_update(good)
        seen.append(algo.lam[0])
    assert all(b < a for a, b in zip(seen, seen[1:]))             # with a budget of 0 it would stay
    assert abs((seen[0] - seen[-1]) - 99 * 5.0 * 0.01 / 3) < 1e-6


def test_battery_multiplier_is_steady_exactly_at_the_budget():
    from cover.mappo_lagrangian import MAPPOLagrangian, TrainConfig
    algo = MAPPOLagrangian(tc=TrainConfig(cost_ema=0.0))
    algo._integral[0] = 7.0
    algo.dual_update([{"forced_returns": algo.cfg.bat_budget, "l1_duty": 0.0}])
    assert abs(algo.lam[0] - 7.0) < 1e-9

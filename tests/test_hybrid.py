import numpy as np

from cover.advice import SSPAdvisor, augment
from cover.mappo_lagrangian import MAPPOLagrangian, TrainConfig
from envs.ceps.env import CEPSEnv


def test_advice_is_allowed_and_has_no_side_effects():
    env = CEPSEnv()
    obs, info = env.reset(3)
    adv = SSPAdvisor()
    adv.reset(env)
    a1 = adv.actions(env, info)
    a2 = adv.actions(env, info)                          # asking twice changes nothing
    assert (a1 == a2).all()
    assert all(info["mask"][i][a1[i]] for i in range(env.n_agents))
    oh = adv.onehot(env, a1)
    assert augment(obs, oh).shape == (env.n_agents, env.obs_dim + env.n_actions)
    assert (oh.sum(axis=1) == 1).all()


def test_kickstart_weight_fades_to_zero():
    algo = MAPPOLagrangian(tc=TrainConfig(iterations=10, episodes_per_iter=1, kickstart_coef=1.0,
                                          kickstart_frac=0.5, advice=True))
    assert algo.actor.net[0].in_features == algo.env.obs_dim + algo.env.n_actions
    betas = [algo.train_iteration(it)["beta_kick"] for it in (0, 2, 5)]
    assert betas[0] == 1.0 and 0 < betas[1] < 1 and betas[2] == 0.0

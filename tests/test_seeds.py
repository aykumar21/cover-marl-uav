from cover.mappo_lagrangian import MAPPOLagrangian, TrainConfig
from experiments.evaluate import EVAL_SEED_START


def test_training_never_uses_evaluation_seeds(monkeypatch):
    """Up to 100k evaluation episodes stay clear of the training seeds."""
    algo = MAPPOLagrangian(tc=TrainConfig(iterations=2, episodes_per_iter=2))
    used, run = [], algo.collect_episode
    monkeypatch.setattr(algo, "collect_episode", lambda seed, buf: used.append(seed) or run(seed, buf))
    for it in range(2):
        algo.train_iteration(it)
    assert used == [1_000_000, 1_000_001, 1_000_002, 1_000_003]
    assert min(used) >= EVAL_SEED_START + 100_000

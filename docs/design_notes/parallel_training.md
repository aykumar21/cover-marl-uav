# Parallel training (Task 9a)

**Choice:** parallel at two levels. Several runs at once (one process per seed or config), each with its own pool of worker processes that collect whole episodes; the PPO update runs on the GPU. Code: `cover/parallel.py`, options `workers` and `device` in `TrainConfig`.

The method is unchanged: same episodes per iteration, same loss, same dual update. GAE is computed in the workers with the same critic weights the serial code uses.

## Why whole episodes, not a lock-step vector environment
UAVs decide asynchronously, so environments reach their next decision at different times. Lock-step batching would wait at every decision and send every observation between processes. An episode is a natural unit: weights go out once, finished transitions come back.
Cost: an iteration waits for its slowest episode. A batched GPU simulator would be faster still, but means rewriting and revalidating Layer A.

## Reproducibility
Actions are sampled from a stream seeded by (training seed, episode seed), not from the global torch stream. The buffer is therefore bit-identical for any worker count (`tests/test_parallel.py`). Two limits:
- Runs from before this change (trials 1–6) cannot be reproduced action for action.
- The update rounds differently for different thread counts and on the GPU (parameters within 1e-4 after one iteration), so compare runs made with the same settings.

## Measured on the server (i9-13900, RTX 4090; hybrid, 8 episodes per iteration, 12-iteration runs)
| jobs × workers | update on | s / iteration | total episodes / s |
|---|---|---|---|
| 1 × 5 | GPU | 1.05 | 7.6 |
| 1 × 8 | GPU | 0.65 | 12.3 |
| 5 × 5 | CPU | 3.27 | 12.3 |
| 3 × 8 | GPU | 1.45 | 16.6 |
| 5 × 4 | GPU | 2.22 | 18.1 |
| **5 × 5** | **GPU** | **2.17** | **18.5** |
| 5 × 8 | GPU | 2.41 | 16.6 |

- Independent collectors without any training reach 2.9 episodes/s with 1 process, 21 with 8, 29 with 16, 32 with 24 and 29 with 32. The 8 P-cores do most of the work, so more than about 25 processes does not help.
- The networks are small, but the critic input is ~9000 values, so the update is worth moving to the GPU: 0.9 s to 0.14 s with 5 jobs, and it frees the cores.
- At 18.5 episodes/s, 5 seeds × 100k episodes take about 7.5 h per method (extrapolated from short runs).

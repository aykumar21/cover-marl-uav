# Running experiments (Task 9b)

```bash
python -m experiments.launch runs/<name> --methods hybrid --seeds 0-4 --iterations 240   # same command again resumes
python -m experiments.compare runs/<name> 100                                            # against SSP
```
For long runs: `nohup python -m experiments.launch ... > launch.log 2>&1 &`, then follow `runs/<name>/<method>_s<seed>/train.log`.

**Launcher:** a plain process runner, one training process per seed, 5 at a time. Slurm or Ray would add setup without a benefit on one machine. Finished runs are skipped, interrupted ones continue.

**Resuming is exact.** `checkpoint.pt` (every 25 iterations) holds networks, optimisers, multipliers with their PID state, episode counter and shuffle RNG. A resumed run gives the same log and weights as an uninterrupted one (tested on the CPU in `tests/test_runs.py`, checked by hand on the GPU). `--resume` refuses to continue with other settings, because that would be a different experiment.

**Existing runs are protected.** `train` no longer overwrites a folder that already holds a run.

**Each run records its settings** in `config.json`: training and environment parameters, git commit, whether there were uncommitted changes.

**Stopping:** only the trainer is signalled and it closes its own workers. Signalling the workers too could hang the trainer.

**Comparison:** all policies fly the same held-out episodes, with seeded action sampling. The interval resamples training seeds and episodes, and the difference to SSP is paired by episode. `evaluate.py` resamples episodes only, so it cannot show how much training runs differ.

**Sweeps:** `launch --variant name:field=value,...` (repeatable) trains the method with other settings. Choose between settings with `compare <folder> 100 validation` (episode seeds from 50,000) and report the chosen one on the test seeds (from 1000). Choosing on the test seeds would make them part of the tuning.

**Constraints** (forced returns, L1 duty) are also printed as means and as the share of episodes above 0, because IQM drops the worst quarter of episodes.

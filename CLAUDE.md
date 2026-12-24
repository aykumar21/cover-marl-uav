# CLAUDE.md: CoVeR (cover-marl-uav)

Research code for **CoVeR**: cooperative coverage–verification scheduling for energy-constrained edge-AI UAV teams (Ayush Kumar, NCCU ESL Lab). Teams screen a critical-infrastructure site at 60 m (L0, ResNet-18) and decide **when to look closer** at 20 m (L1, YOLO11s-VisDrone), under battery and compute constraints. Method: constrained Dec-POMDP, asynchronous macro-actions, MAPPO-Lagrangian (CTDE), hybrid with the SSP cascade rule from the earlier SAR Drone work.

## How we work (the owner's conventions)
- Small tasks. Before implementing, explain the design choice and the alternatives (why / why not); wait for agreement on anything that changes the method, the reward, the metrics or the proposal.
- Every small change: run the tests, commit with a clear message ("Task N: …" style), push.
- `git fetch` before pushing; if `main` moved, rebase on it. Another Claude session (claude.ai chat) may also push docs; only one session edits code at a time.
- Keep the README short. Design decisions and their justification go in `docs/design_notes/<topic>.md`, not in the README.
- Every assumed number lives in `envs/ceps/config.py` with a `# TBD` comment until measured (Phase 1 calibration). Don't hard-code constants elsewhere.
- Report results honestly: IQM with 95 % bootstrap CIs over held-out seeds (1000+), note what is placeholder, what is one seed, what got worse.

## Layout
- `envs/ceps/`: Layer A simulator. `config.py` (all parameters), `site.py` (400×400 m site, 10 m cells, zones and weights), `aoi.py` (screened/verified age), `events.py` (intrusions), `detection.py` (placeholder P_d curves), `energy.py` (Zeng 2019 power, battery, reserve rule, `energy_margin`), `comms.py` (per-UAV timestamp beliefs, 150 m radio, gossip), `observation.py` (actor obs 964, critic state 8030), `actions.py` (14 macro-actions + masks), `uav.py` (kinematics), `sim.py` (world tick, reward, costs, metrics), `env.py` (asynchronous semi-MDP `reset`/`step`).
- `baselines/`: rule baselines (lawnmower, auction, auction+SSP) on the same actions and observations.
- `cover/`: `mappo_lagrangian.py` (shared masked actor, centralised critic with reward + 2 cost heads, semi-MDP GAE, PPO, PID Lagrangian, kickstarting), `advice.py` (SSP as teacher), `parallel.py` (worker processes for episode collection).
- `experiments/`: `train.py`, `launch.py` (several seeds/methods), `compare.py` (methods vs SSP), `evaluate.py`, `reward_check.py`, `plot_training.py`, `visualize_episode.py`, `random_rollout.py`.
- `px4_bridge/flight_check.py`: one-drone timing and energy check of the macro-actions in PX4 (`layer_b_flight_check.md`).
- `perception/`, the rest of `px4_bridge/`, `models/`: imported from earlier projects (see `PROVENANCE.md`); used in Layer B (Gazebo/PX4/Jetson), not in training.
- `docs/design_notes/`: one note per decision; `trial_training.md` has the trial history (trials 1–12).

## Commands
```bash
source .venv/bin/activate
pytest -q                                                   # ~90 tests, ~20 s
python -m experiments.train 240 8 runs/<name> 0 bat,cmp both   # hybrid CoVeR (SSP advice + kickstarting)
python -m experiments.train 240 8 runs/<name> 0 bat,cmp none   # pure MAPPO-Lagrangian
python -m experiments.train 240 8 runs/<name> 0 bat,cmp both 5 cuda   # 5 workers, GPU update; one run; for several use launch
python -m experiments.launch runs/<name> --methods hybrid,mappo --seeds 0-4 --iterations 240   # same command again resumes
python -m experiments.compare runs/<name> 100               # methods vs SSP over training seeds, held-out episodes
python -m experiments.evaluate auction_ssp,runs/<name>/actor.pt:sample 30
python -m experiments.reward_check 20                       # reward must rank SSP above screen-only
python -m px4_bridge.flight_check                            # macro-action times in PX4 vs Layer A (PX4 SITL must be running)
python -m experiments.plot_training runs/<name>/log.jsonl docs/<name>.png threat0.5
```
`runs/` and `results/` are git-ignored.

## Current state (2026-12-24)
- Environment, baselines, trainer and evaluation done; CPU trials 1–6 found and fixed five design bugs (see `trial_training.md`).
- **Proposed main method = hybrid CoVeR** (trial 6; pending Ayush's confirmation, see Open decisions): beats SSP on confirmations (0.51 vs 0.42), missed events (0.16 vs 0.36) and screened AoI (140 vs 202 s); worse latency (71 vs 56 s) and +7 % energy. One seed, ~2 % of a full run, placeholder detection curves: evidence, not a thesis result.
- **Trial 8 (hybrid, old battery penalty, 5 training seeds, 100 held-out episodes):** beats SSP in all 5 runs on confirmations (0.56 vs 0.44), missed events (0.17 vs 0.32) and screened AoI (156 vs 202 s); worse latency (80 vs 59 s) and energy (+6 %). **Battery constraint not met:** forced returns in 35 % of episodes (SSP 0 %). Trial 9 sweep: `eta_bat=5,kp_bat=25,lambda_max=30` brings this to 0.3 % on validation episodes, at some cost in confirmations; defaults not changed.
- **Trial 10 (that setting, 5 seeds, test episodes; the current evidence):** battery constraint met (forced returns in 0.4 % of episodes), but the detection gain over SSP is no longer clear: confirmations 0.51 vs 0.44 (+0.06 [−0.01, +0.14]), missed 0.23 vs 0.32 (−0.09 [−0.17, +0.02]). Only screened AoI is clearly better (162 vs 202 s); latency and energy are worse. Trial 8's gain probably depended partly on violating the constraint.
- **Trial 11 (1 % battery allowance, 5 seeds, 300 validation episodes):** forced returns in 3.6 % of episodes, so it fails its 1 % rule; detection clearly better than SSP. λ_bat has not settled.
- **Flight check (PX4 v1.16.2, built-in simulator, not Gazebo yet):** Layer A is too optimistic: a 50 m MOVE takes 7–13 s instead of 5, landing 55–60 s instead of 20, and PX4 descends at 1.5 m/s by default instead of 3. Confirm in Gazebo.
- **Flight model (since 2026-12-24):** Layer A flies like PX4 (`flight_model.md`, within 8 % on moves and descents, 1.5 m/s descent, chosen by Ayush). **Trials 1–11 used the old instant motion** and must not be compared with later ones.
- **Trial 12 (first training with the PX4-like flight model, 5 seeds, 300 validation episodes; the current evidence): fails.** Forced returns in 11.6 % of episodes with λ_bat at its cap; confirmed 0.41 vs SSP 0.40 and missed 0.31 vs 0.38 (neither clear); only screened AoI is clearly better (170 vs 219 s). The policy refuses RETURN_HOME although it is offered. Longer training stays on hold.
- Read constraint metrics (forced returns, L1 duty) as means: IQM hides rare violations.
- **Seeds:** training env seeds start at 1,000,000 and evaluation at 1000. Trials with 240 × 8 episodes (incl. 5–7) trained on seeds 0–1919, which include the evaluation seeds, so their evaluations are not held out.
- Decided: suspect class is people only (`threat_model.md`); training in the fast 2-D simulator (Layer A), Gazebo only for testing a trained policy (Layer B).

## Open decisions: ask Ayush, don't assume
1. **Main method:** hybrid CoVeR (SSP advice + kickstarting) as the thesis method, with pure MAPPO-L and SSP as comparisons and hybrid-without-kickstarting as an ablation. Proposed after trial 6, not yet confirmed.
2. **Headline metrics:** confirmation latency + missed-event rate + critical-zone verified AoI, with site-wide verified AoI secondary (it saturates near the 600 s cap; `baselines.md`). Proposed, not yet confirmed.
3. **Proposal text out of date** (the PDF/LaTeX live outside this repo and are updated in the claude.ai chat): battery constraint is now "reserve-rule interventions (forced returns), at most 0.01 per team episode" (`battery_budget.md`) with a RETURN_HOME action; reward has a focused verified term and a threat-exposure term; actions now include INSPECT and RETURN_HOME (14); hybrid method if decision 1 is confirmed.
4. **Placeholder values** (`# TBD` in `config.py`): detection curves, false-alarm rate, Jetson power and the compute budget wait for Phase 1 measurements (L0 ResNet-18 still needs a dataset and training; L1 YOLO11s exists). No thesis results from placeholder-trained policies.
5. **Last-chance mask** (only RETURN_HOME allowed just before a forced return), proposed after trial 12. Changes the method, not agreed yet.

## Next (Task 9: server training)
- Done: parallel collection (9a, `parallel_training.md`); launcher, exact resume, saved settings, comparison over training seeds (9b, `running_experiments.md`).
- Done: battery penalty sweep and its confirmation (9d, trials 9–10). Choose settings on validation episodes (`compare ... validation`), report on test episodes.
- Gazebo flight check on Ayush's PC (`docs/setup/gazebo_flight_check.md`), then check the px4 flight model against it.
- Latency metric that also charges missed events (fairer than the mean over confirmed events).
- Compare under equal budget: SSP, pure MAPPO-L, hybrid, hybrid without kickstarting.

## Server notes (esl, Ubuntu 22.04)
- Work under `/mnt/8tb_hdd/ayush` (home, 8 TB drive). The root disk `/` is full: don't write to `/tmp` or `/usr` (no `apt install`).
- `~/.bashrc` sets `CLAUDE_CODE_TMPDIR` and `TMPDIR` to folders under `~/.cache/`. Use `PIP_CACHE_DIR=$HOME/.cache/pip` if pip runs out of space.
- Git pushes use a repo-only deploy key (`Host github-cover` in `~/.ssh/config`).

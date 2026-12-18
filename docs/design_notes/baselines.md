# Rule-based baselines and evaluation (Task 8)

Code: `baselines/common.py`, `baselines/rules.py`, `experiments/evaluate.py`.
All baselines use the same 14 macro-actions and masks as the learned policies, and each UAV decides from its own state and belief only.

## Action menu additions made for this task
- **INSPECT** (id 12): close look in place (descend to 20 m, hover 6 s, climb). Without it, verified age could only be refreshed at alarms, so the (1−β)·Ãᵛ reward term was frozen for quiet cells and SSP's refresh rule could not be expressed. Menu: 14 actions.
- **Repeated-alarm evidence** in each belief (`first_alarm`, `Belief.repeated_alarm()`): an alarm seen at two different times since its last verification. Merges like the other timestamps. Added to the actor's local window (6th channel; obs 938), so learners see the same evidence SSP uses.

## Baselines (proposal Sec. 6.1, items 1–3)
| | Movement | When to look closer |
|---|---|---|
| B1 Lawnmower + always-L1 | each UAV sweeps its own strip of 50 m blocks (boustrophedon, 60 m) | every known alarm, nearest first, no coordination |
| B2 Auction + always-L1 | greedy priority-AoI auction: block with highest weighted staleness per travel time that no recently heard teammate (≤ 30 s) is closer to | every alarm it wins (distance bids, resolved from shared state) |
| B3 Auction + SSP | as B2 | SSP gate (below) |

All three return home voluntarily when energy ≤ reserve + 1.6 × return energy + 10 kJ, so none is ever forced.

## SSP (SAR Drone) translated to CEPS
SAR Drone, Eq. (1): RUN = [classifier positive] ∨ [last ratio ≥ Th] ∨ [t mod K = 0], with Th calibrated on dry-scene statistics and K from a duty bound (1/K ≤ 15 %).

| SSP rule | CEPS version | Calibration |
|---|---|---|
| R1 classifier + calibrated threshold | verify only *repeated* alarms (two L0 hits at different times) | false alarm per look 2·10⁻⁴, so a false repeat is ~10⁻⁴ as likely as a single one; a real intruder under the camera is hit with P ≈ 0.67–0.85 per look |
| R2 hysteresis (keep the heavy model on after a real measurement) | none | events are static in CEPS, so there is nothing to keep tracking |
| R3 periodic refresh (safety net) | INSPECT a top-priority cell when the UAV has not used L1 for T_ref | duty bound: refresh looks ≤ half the L1 budget → T_ref = 10 s / (0.5 · b_cmp) = 400 s at b_cmp = 0.05 |

## Results (30 held-out seeds, IQM [95 % bootstrap CI])
| Metric | random | B1 lawnmower | B2 auction | B3 auction + SSP |
|---|---|---|---|---|
| verified AoI, weighted (s) | 528 [525, 529] | 531 [529, 533] | **522** [520, 524] | 544 [543, 545] |
| verified AoI, critical zones (s) | 515 [505, 524] | 526 [516, 534] | **479** [473, 485] | 531 [528, 534] |
| screened AoI, weighted (s) | 224 [216, 237] | **165** [149, 181] | 179 [168, 192] | 202 [187, 220] |
| confirmation latency (s) | 130 [112, 152] | 105 [87, 123] | 78 [62, 98] | **56** [42, 79] |
| missed-event rate | 0.52 | **0.14** | 0.36 | 0.36 |
| redundant looks | 0.16 | 0.39 | 0.04 | **0.00** |
| team energy (kJ) | 292 | 310 | 290 | **254** |
| L1 duty (budget 0.05) | 0.14 | 0.16 | 0.11 | **0.03** |
| forced returns | 0 | 0 | 0 | 0 |
| episode return | −432 | **−411** | −413 | −443 |

Readings:
- **Only B3 meets the compute budget.** B1/B2 use 2–3× the allowed L1 time. This is the constrained comparison of H1.
- B3 is the fastest to confirm and the cheapest in energy, but it confirms fewer events and lets verified AoI drift up: its gate trades coverage of real events for duty. B1 misses the fewest events because it looks at everything, at 3× B3's L1 duty and with 39 % redundant looks.
- No baseline wins every column, which leaves room for a learned policy, and makes H1 a real test.

## Finding: site-wide verified AoI is nearly saturated
A close look covers 3×3 cells (≈ 28 m square at 20 m) out of 1600. Refreshing the 195 critical-zone cells once per 10 min takes ~22 looks (L1 duty ≈ 0.12, > 2× the budget). So verified AoI stays within 80–120 s of the 600 s cap for every method, and the proposal's primary metric has little dynamic range. Options (to decide before training):
1. Headline metrics = confirmation latency + critical-zone verified AoI + missed-event rate; site-wide verified AoI as secondary.
2. Re-weight the reward's verified term toward alarmed and critical cells (lower weight on quiet low-priority cells).
3. Longer episodes / larger A_max so steady state is visible (costs training time).

## Speed
30 episodes per method in 9–15 s on one CPU core.

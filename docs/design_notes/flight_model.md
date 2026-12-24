# Flight model: PX4-like motion in Layer A

Code: `envs/ceps/uav.py` (`_move_px4`), `envs/ceps/energy.py` (landing and return estimate), `flight_model` in `config.py`. **Default since 2026-12-24, with 1.5 m/s descent (approved by Ayush).** `flight_model="instant"` gives the old motion.

**Problem:** Layer A's UAV starts, stops and lands at full speed (`layer_b_flight_check.md`).

## Model
- Horizontal speed: v ≤ min(10 m/s, previous speed along the new direction + 3 m/s² · t, 0.95 /s × distance left). The two constants are PX4's defaults `MPC_ACC_HOR` and `MPC_XY_P`, not fitted numbers.
- A waypoint counts as reached 2 m before it (cells are 10 m); the speed is kept for the next decision.
- Descent speed is separate from climb speed. Landing slows from 10 m to 5 m height down to 0.7 m/s, as in PX4.
- Integrated in 0.1 s steps inside the 1 s tick. The return-energy estimate, and with it the reserve rule, uses the same times.

## Against PX4 (v1.16.2, SIH, 4× speed; `tests/test_flight_model.py`)
| | instant | PX4 | px4 model |
|---|---|---|---|
| 50 / 100 / 200 m from rest (s) | 5 / 10 / 20 | 7.5 / 13.0 / 23.0 | within 8 % |
| next block, same direction | 5 | 6.4 | within 8 % |
| next block, 90° turn | 5 | 7.6 | within 8 % |
| 60→20 m at 1.5 / 3 m/s | – / 13.3 | 27.5 / 14.1 | within 8 % |
| landing to 2 m height at 1.5 / 3 m/s | – / 19 | 45.2 / 27.6 | 42 / 24 |

Not modelled: touchdown detection (8–10 s after 2 m height) and motor start-up (~4 s). Both belong to `swap_s` (120 s, TBD). No wind.

## Effect (60 new validation episodes, 50,300+; IQM, forced returns and L1 duty as means)
| | instant (now) | px4, descend 3.0 | px4, descend 1.5 |
|---|---|---|---|
| SSP: confirmed / missed | 0.48 / 0.27 | 0.44 / 0.33 | 0.45 / 0.31 |
| SSP: latency (s) / energy (kJ) | 63 / 255 | 56 / 275 | 73 / 277 |
| SSP: L1 duty (budget 0.05) | 0.030 | 0.032 | 0.040 |
| fast30, trained in the old simulator: confirmed / missed | 0.52 / 0.20 | 0.47 / 0.29 | 0.45 / 0.29 |
| fast30: screened AoI vs SSP (s) | −51 [−69, −32] | −41 [−61, −21] | −36 [−54, −19] |
| fast30: L1 duty / forced returns | 0.049 / 0.3 % | 0.044 / 0.3 % | 0.050 / 1.0 % |

SSP still beats screen-only clearly in return under all three. The old policies keep their screening gain over SSP but no clear detection gain, and must be retrained. Differences of a few hundredths are within noise.

## Descent speed: 1.5 m/s
- **1.5 m/s (chosen):** PX4's default. Fast vertical descent can put a multirotor into its own downwash (vortex ring state); 3 m/s is about 0.7× the hover induced velocity of our power model (4.03 m/s), close to that region, 1.5 m/s is about 0.4×.
- **3.0 m/s (not taken):** looks are 13 s shorter, but it needs a changed PX4 limit and a flight test on the real drone.

## Alternatives not taken
- A fixed extra time per leg: misses turns, chained blocks and the speed used by the energy model.
- Lower cruise speed: wrong for long legs.
- Training in Gazebo: far too slow.

## Consequences
- **All results before this (trials 1–11) used the old motion** and are not comparable with new ones.
- A close look now needs 11 s of L1 instead of 9.3 (the rule used a fixed 10). SSP's refresh period is computed from this (220 s instead of 200 s), so the SSP numbers differ slightly from the table above, which used 200 s.
- SSP over 200 validation episodes (50,400+): L1 duty 0.0365 on average (budget 0.05), above 0.05 in 13.5 % of single episodes. The constraint is on the average.
- `reward_check` (20 episodes, SSP with the 200 s refresh): SSP still ranks above screen-only (+256 at threat weight 0.5).

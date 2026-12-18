# Energy model (Task 5)

Code: `envs/ceps/energy.py`. Values in `CEPSConfig`; TBD values get replaced by Gazebo / flight measurements.

## Propulsion: Zeng, Xu & Zhang, IEEE TWC 18(4), 2019 (Eq. 12, Table I)
P(V) = P0(1 + 3V²/U_tip²) + Pi(√(1 + V⁴/4v0⁴) − V²/2v0²)^½ + ½·d0·ρ·s·A·V³,
with P0 = 79.86 W, Pi = 88.63 W, U_tip = 120 m/s, v0 = 4.03 m/s, d0 = 0.6, ρ = 1.225, s = 0.05, A = 0.503 m².

| Speed | 0 (hover) | 5 | 10 (our cruise) | 15 | 20 m/s |
|---|---|---|---|---|---|
| Power | 168.5 | 143.6 | 126.0 | 138.5 | 178.3 W |

- **Hovering costs more than cruising**: induced power is highest at hover. Cruise at 10 m/s sits near the minimum-power speed.
- Vertical flight is not in Zeng's model. We add W·v_z/η for climbing (W = 20 N, η = 0.7, assumed) and give no credit for descending (conservative).
- The airframe parameters are the paper's, not our drone's. They give the right *shape*; absolute watts get recalibrated in Phase 1.

## Compute
Jetson power: 10 W while screening (L0), 20 W during a valid close look (L1). Both are within the proposal's 7–25 W envelope; to be measured with `tegrastats`.

## Battery and reserve rule
- Capacity = 25 min of hovering with L0 running = 268 kJ (74 Wh). Cruising and screening then lasts ~33 min.
- Reserve rule: return home when E ≤ 1.3 × E_return + 10 % capacity, where E_return = cruise to home + descend at hover power. From the far corner this fires at ~15 % charge.
- Landing, swapping and taking off: 120 s. Episodes start with charge uniform in [35 %, 100 %], so some drones must return mid-episode (the team starts mid-operation, as for the ages).
- Constraint signal for MAPPO-Lagrangian: time airborne below the 10 % reserve (`Battery.below_reserve`).

## Cost of one close look
Descend 60→20 m (13 s), hover with L1 (11 s), climb back (13 s): ~38 s and **8.0 kJ ≈ 3 % of a battery**. Cruising and screening for the same 38 s costs 5.1 kJ, so a look costs ~56 % more energy and covers a 3×3-cell patch instead of 9×9 per frame. Most of the extra is the climb. This is the price the policy weighs against an alarm's value.

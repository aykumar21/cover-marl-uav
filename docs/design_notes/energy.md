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
Jetson power: 10 W while screening (L0), 20 W while L1 runs, i.e. whenever the UAV is at or below h_v = 25 m (YOLO is on during the low part of the descent and climb, not only on valid frames). Both are within the proposal's 7–25 W envelope; to be measured with `tegrastats`.

## Battery and reserve rule
- Capacity = 25 min of hovering with L0 running = 268 kJ (74 Wh). Cruising and screening then lasts ~33 min.
- Reserve rule: return home when E ≤ 1.3 × E_return + 10 % capacity, where E_return = cruise to home + descend at hover power. From the far corner this fires at ~15 % charge.
- Landing, swapping and taking off: 120 s. Episodes start with charge uniform in [35 %, 100 %], so some drones must return mid-episode (the team starts mid-operation, as for the ages).
- Constraint signal for MAPPO-Lagrangian: one unit each time the reserve rule has to take over (forced return); the policy can avoid it with RETURN_HOME (see reward_and_env.md). Time below the 10 % reserve is logged and stays 0.
- The return estimate includes the climb back to transit altitude (a UAV turning back from 20 m first climbs 40 m, ~1.3 % battery), as PX4 RTL does.

## Cost of one close look
VERIFY macro (Task 7a): descend 60→20 m (13.3 s), hover 6 s, climb back (13.3 s), with L1 on below 25 m: ~33 s and **7.1 kJ ≈ 2.6 % of a battery**. Cruising and screening for the same 33 s costs 4.4 kJ, so a look costs ~59 % more energy and covers a 3×3-cell patch instead of 9×9 per frame. It also spends ~10 s of the L1 compute budget. Most of the extra is the climb. This is the price the policy weighs against an alarm's value.

## Layer B (Gazebo / PX4 SITL): replace PX4's simulated battery
PX4's SITL battery drains linearly with time (`SIM_BAT_DRAIN`) and by default stops at 50 % (`SIM_BAT_MIN_PCT`); it does not know hover from cruise. Plan:
1. `SIM_BAT_DRAIN = 0` (PX4 docs: disables the simulated battery for an external one).
2. `px4_bridge/shadow_battery_node`: imports `envs/ceps/energy.py`, integrates P = Zeng(V) + climb term + compute from `/fmu/out/vehicle_local_position` (V from vx, vy; climb = −vz in NED) at ~10 Hz, publishes SoC to the policy and the reserve rule.
3. Reserve rule node: same `must_return()`; on firing, PX4 return-to-launch.
4. Second safety layer: feed the shadow SoC into PX4's battery status (add the topic to the uXRCE-DDS topic list, rebuild) so PX4's own low-battery failsafe and QGroundControl see the same number.
5. Transfer check: per macro-action energy and duration, Layer A vs Gazebo (e.g. one VERIFY ≈ 7 kJ, ~33 s at the target).
6. Real flights: power module voltage/current replace the model as measurement; fit P0, Pi and drag to our airframe from logs (least squares on the Zeng form).

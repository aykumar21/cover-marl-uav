# Layer B step 1: flight check of the macro-actions

Code: `px4_bridge/flight_check.py`. Run steps for Gazebo: `docs/setup/gazebo_flight_check.md`.

**Question:** do take-off, MOVE, STAY, INSPECT, VERIFY and RETURN_HOME take as long, and cost as much energy, in PX4 as in Layer A? It does not test the learned policy; that needs hundreds of episodes (Layer A).

## Choices
- **One drone, no policy.** Timing errors would affect every policy, so they come first.
- **MAVLink (pymavlink) instead of ROS 2 / uXRCE-DDS.** The motion comes from PX4's controller either way, and this needs only two Python packages. The later three-drone bridge can still use ROS 2.
- **Position setpoints in offboard mode**, flown with PX4's own speed limits and with Layer A's.
- **Energy = our model on the flown speeds.** PX4's simulated battery only drains with time.
- **"Settled"** = within 1 m and at most 0.5 m/s. **"Near"** = first within 2 m, still moving.
- It refuses to fly a vehicle without PX4's simulated battery parameter, lands on Ctrl+C or error, and restores the speed limits (both tested).

## First result: PX4 v1.16.2 with its built-in simulator (SIH), not Gazebo
Real PX4 flight controller, generic quadcopter physics, no wind, one flight per setting, 4× speed.

| Part | Layer A (s) | PX4 limits: settled (near) | Layer A limits: settled (near) |
|---|---|---|---|
| take-off to 60 m | 20 | 25.5 (23.8) | 24.6 (23.2) |
| MOVE, 50 m | **5** | **12.6 (6.9)** | **13.2 (7.4)** |
| MOVE, diagonal 71 m | 8 | 15.2 (8.9) | 16.5 (9.6) |
| descend 60→20 m | 14 | **28** | 14–15 |
| climb 20→60 m | 14 | 15 | 15 |
| VERIFY transit, 100 m | 10 | 18.4 (12.0) | 21.4 (13.5) |
| **descend and land** | **20** | **60** | **55** |
| whole route, time | 141 | 246 (×1.75) | 219 (×1.55) |
| whole route, energy (kJ) | 28.4 | 47.5 (×1.67) | 42.5 (×1.50) |

## Reading
- **Moving is too cheap in Layer A.** It starts and stops instantly at 10 m/s. A 50 m block takes 1.4–1.5× as long just to get near, and about 2.5× to settle. Flying through a block without stopping will be closer to "near".
- **Descent:** PX4 allows 1.5 m/s by default, we assume 3.0. It can be raised to 3.0, and then descents match. This is a decision about the real drone.
- **Landing takes about 3× as long.** PX4 slows down near the ground. (The "Layer A limits" flights above did not raise the separate landing limit `MPC_Z_V_AUTO_DN`; with it at 3 m/s landing takes 38 s. The check now sets it.) `swap_s` (120 s, TBD) may hide part of this, but the energy model and the reserve rule's return estimate use the 20 s. The 1.3 safety margin may therefore be too small.
- STAY, hovering and climbing match within about 10 %.
- **Repeat at normal speed** (Layer A limits): route 220 s (×1.56) and 42.7 kJ (×1.50), MOVE 11.8 s (near 7.5), landing 59 s. The 4× speed did not distort the result; single parts vary by up to about 4 s between flights.

The correction for Layer A is in `flight_model.md`. These numbers must be confirmed in Gazebo, and later for the real airframe, before they replace the `# TBD` values.

# Gazebo flight check (one drone, your Windows PC)

Needs steps 1–5 of [the setup guide](wsl2_px4_ros2_gazebo_classic.md): `commander takeoff` must work. ROS 2 is not needed for this check. Why and what it measures: [layer_b_flight_check.md](../design_notes/layer_b_flight_check.md).

**Once**, in Ubuntu:
```bash
cd ~ && git clone -b claude/yoo-44c093 https://github.com/aykumar21/cover-marl-uav.git
```
```bash
pip3 install --user numpy pymavlink
```

**Terminal 1**: start PX4 with Gazebo and wait for `Ready for takeoff!`
```bash
cd ~/PX4-Autopilot && HEADLESS=1 make px4_sitl gazebo-classic
```

**Terminal 2**: fly the check (two flights, about 3–4 minutes each if Gazebo keeps up with real time)
```bash
cd ~/cover-marl-uav && git pull && python3 -m px4_bridge.flight_check
```

It prints one table per flight and writes `results/flight_check.json`. Send back both tables or that file.

- Don't fly the drone from QGroundControl during the check.
- A slow PC only makes it take longer: times come from the simulator's clock.
- Ctrl+C lands the drone and restores PX4's speed limits.

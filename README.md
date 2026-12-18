# CoVeR — Cooperative Coverage–Verification Scheduling for Edge-AI UAV Teams

Master's thesis code, National Chung Cheng University (advisor: Dr. Pao-Ann Hsiung).

A team of energy-constrained UAVs learns **who should look closer, where, and when**. Each UAV can either screen an area cheaply (L0: high, fast, lightweight model) or verify it reliably (L1: low, slow, hovering, heavy detector on Jetson Orin). CoVeR is a constrained MAPPO policy that schedules coverage and verification under battery and compute budgets, using perception costs measured on real hardware.

![CoVeR operating loop](docs/cover_overview.jpg)

*CoVeR operating loop: L0 screening raises alarms, one UAV verifies with L1, and confirmed events become verified alerts.*

## Already done (imported from prior work)

| Component | Source | Location |
|---|---|---|
| TensorRT runtime, tegrastats power sampling, latency profiling | SAR Drone ([Drone_LLM](https://github.com/aykumar21/Drone_LLM)) | `perception/edge_runtime/` |
| Calibrated cascade gate (SSP) — the rule baseline for CoVeR | SAR Drone | `perception/edge_runtime/segment_policy.py` |
| Dual-tier human detector (YOLOv8n / YOLO11s-VisDrone), candidate L1 | SAR Drone | `perception/edge_runtime/human_*`, `models/human_detector/` |
| ResNet-18 training script, template for L0 | SAR Drone | `models/l0_classifier/` |
| Target geolocation: bounding box → GPS with error-radius model | UavTargetLocator ([drone_competition](https://github.com/aykumar21/drone_competition/tree/main/UavTargetLocator-main/UavTargetLocator-main)) | `perception/geolocate/` |
| GeoTask dispatcher: MQTT → PX4 waypoint injection via MAVROS (<1 s end-to-end) | TEEP ([EdgeAI_Project](https://github.com/aykumar21/EdgeAI_Project)) | `px4_bridge/geotask/` |
| ROS 2 safety nodes: heartbeat watchdog, fault-tolerant control (LAND/RTL/hover), fault injector, camera latency | TEEP | `px4_bridge/ros2_pkgs/` |

File-level origins and source commits: [`PROVENANCE.md`](PROVENANCE.md).

## Target (to be built)

| # | Goal | Location |
|---|---|---|
| 1 | Measure L0/L1 detection probability vs altitude and speed, latency and power on Jetson Orin | `perception/`, `experiments/` |
| 2 | CEPS: batched multi-UAV surveillance environment with two-tier (screened/verified) AoI and motion-coupled L1 | `envs/ceps/` |
| 3 | CoVeR: MAPPO-Lagrangian policy with battery and compute constraints | `cover/` |
| 4 | Baselines: lawnmower, auction allocation, auction + SSP, IPPO, single-tier MAPPO | `baselines/` |
| 5 | PX4 multi-vehicle SITL (Gazebo Harmonic, ROS 2 Humble) with live Jetson HIL perception | `sim/`, `px4_bridge/` |
| 6 | Geolocation error of confirmed events, L0 vs L1, against Gazebo ground truth | `perception/geolocate/`, `experiments/` |
| 7 | Ablations, robustness (±20% Pd), scaling to 4–6 UAVs | `experiments/` |

**Novelty:** two-tier AoI with alarm escalation (N1), motion-coupled verification (N2), hardware-measured perception costs closed through HIL (N3), and a learned team policy benchmarked against a calibrated rule cascade (N4).

## Development setup

```bash
# laptop / WSL (environment code, tests, baselines): CPU is enough
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest

# GPU server (Layer A training)
pip install -e ".[train,dev]"
```

All facility, team, altitude, timing and objective parameters live in `envs/ceps/config.py` (`CEPSConfig`). Values marked `TBD(Phase 1)` are placeholders until measured.

## Stack

Python · PyTorch · BenchMARL/TorchRL · ROS 2 Humble · PX4 · Gazebo Harmonic · TensorRT · JetPack 6 (Ubuntu 22.04)

Run code from the repo root so `perception.edge_runtime.*` imports resolve. TensorRT engines are git-ignored: rebuild them on each Jetson with `tools/export_robust_human.py`.

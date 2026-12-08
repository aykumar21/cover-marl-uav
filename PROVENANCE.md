# Provenance

Files imported from earlier projects, copied unchanged except where noted.

| Source repo | Commit |
|---|---|
| [aykumar21/Drone_LLM](https://github.com/aykumar21/Drone_LLM) (SAR Drone) | `0b3bea5` |
| [aykumar21/EdgeAI_Project](https://github.com/aykumar21/EdgeAI_Project) (TEEP) | `f1a0320` |
| [aykumar21/drone_competition](https://github.com/aykumar21/drone_competition/tree/main/UavTargetLocator-main/UavTargetLocator-main) (UavTargetLocator) | `a3db444` |

## From Drone_LLM

| Here | Original |
|---|---|
| `perception/edge_runtime/*.py` | `core/<same name>.py` — imports changed from `core.` to `perception.edge_runtime.` |
| `models/human_detector/yolo11s_visdrone_human_1280.pt` | same path |
| `models/l0_classifier/train_resnet18.py` | `models/flood_classifier/train_resnet18.py` |
| `tools/export_robust_human.py` | same path |

Modules imported: `perf_config`, `cuda_runtime`, `gpu_runtime`, `trt_runner`, `power_monitor`, `runtime_profiler`, `inference_gate`, `metrics_csv`, `metrics_logger`, `benchmark_metrics`, `segment_policy`, `human_model_selector`, `human_detector_tier`, `context_evaluator`, `camera_stream`.

Not imported: the LLM gateway, FastAPI dashboard, flood segmentation models and video benchmark tooling. These are out of scope for the thesis.

## From EdgeAI_Project

| Here | Original |
|---|---|
| `px4_bridge/geotask/mqtt_to_px4.py`, `mqtt_to_mavlink.py`, `upload_mission.py`, `mqtt_latency.py` | `source_code/mqtt_interface/` |
| `px4_bridge/geotask/gps_mapper.py`, `publish_waypoints.py` | `source_code/Gazebo/` |
| `px4_bridge/ros2_pkgs/{watchdog_node,ftc_node,fault_injector_node,camera_latency}` | `source_code/Gazebo/<same name>` (log CSVs removed) |

Not imported: flood U-Net/DeepLabv3+ training, Gazebo Classic flood world, and Jetson Nano logs.

## From UavTargetLocator

| Here | Original |
|---|---|
| `perception/geolocate/{__init__,locator,models}.py` | `src/uav_target_locator/geolocate/` (unchanged) |

Bounding-box foot point → undistorted ray → gimbal/heading rotation → flat-ground intersection → WGS84, plus a quadrature error-radius model (proposal §5.5).

## Known adaptations still needed

- `mqtt_to_px4.py` hard-codes the MQTT broker IP (`172.20.10.2`) and a single vehicle. It needs per-UAV namespaces for multi-vehicle SITL.
- The GeoTask path uses MAVROS mission upload. Layer B targets PX4 Offboard over uXRCE-DDS.
- The TEEP ROS 2 nodes were written for Gazebo Classic. Topic names must be checked against Gazebo Harmonic.
- `LocatorConfig` defaults (`min_operating_altitude_m=60`, `max_operating_altitude_m=120`) are set for the competition. CEPS L1 looks at ~20 m will be flagged `altitude_out_of_range` until a CEPS config lowers them.
- `BoundingBox.class_name` defaults to `car`; set `person`/`vehicle` for CEPS targets.

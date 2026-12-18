# Threat model: what counts as a suspect (decided 2026-12-19)

**Suspect class: people only.**
- Matches the existing L1 detector (`models/human_detector/yolo11s_visdrone_human_1280.pt`, VisDrone classes *pedestrian* and *people*).
- Hardest target at altitude (≈ 0.5 m from above: ~11 px at 60 m, ~34 px at 20 m with the 35° FOV), so results are conservative.
- Vehicles are out of scope for now (possible extension: second event type ≈ 1.8 m wide with its own P_d curve and a multi-class YOLO).

**"Suspect" is a rule, not intent recognition:** a person detected *inside a restricted zone* (gate, substation, perimeter) *outside authorised hours / not on the authorised-staff list*. Detectors only decide "person present"; behaviour or intent is not inferred from 20–60 m imagery.

**Simulator (Layer A):** every event is a person intrusion (`target_size_m = 0.5`). Possible later realism: authorised workers who produce true detections but are cleared by the rule after a close look.

**Perception (Track B, runs in parallel with RL):**
- L0: ResNet-18 tile classifier "person present / empty", trained on VisDrone imagery rescaled to the 60 m ground sampling distance plus empty background tiles; weights not yet trained.
- L1: YOLO11s-VisDrone-human, ready; to be measured at the 20 m scale.
- Both must be measured (P_d vs pixels on target, false-alarm rate, Jetson latency/power) before the thesis runs. Policies trained on placeholder curves are for pipeline development only; training uses randomised P_d curves so the switch to measured values is small.

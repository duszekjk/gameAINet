# GameAINet — Development Roadmap

## Vision

Extend GameAINet into a universal cross-platform imitation-learning and robotics platform. Preserve the existing game recording, training and autonomous play workflows while supporting simulated and physical environments through interchangeable observation and action adapters. Desktop systems remain the primary simulation and training environments; iPhone and iPad provide real-world data acquisition, remote control and edge inference. The same application should support recording, training, execution, shadow evaluation and offline evaluation.

This is a living roadmap, not a release commitment. Mark tasks [x] only after implementation and verification. Phases indicate proposed dependencies, not fixed release dates.

## Phase 1 — Universal architecture and datasets

Separate observation acquisition, human action acquisition, model inference and action execution. Screen capture, keyboard and mouse become adapters rather than assumptions embedded in the ML pipeline.

- [ ] Define versioned observation and action schemas supporting images, scalar sensors, vectors, binary, categorical and continuous actions.
- [ ] Support configurable units, ranges, normalization, sampling rates and action semantics.
- [ ] Record monotonic timestamps, source identifiers, validity masks and confidence; never treat missing telemetry as zero.
- [ ] Support multiple cameras, asynchronous sensor streams and timestamp alignment.
- [ ] Preserve compatibility with existing recordings, projects and checkpoints; implement migration and regression tests.
- [ ] Adapt Vision Advanced, Vision Simple and YOLO Boxes/MLP to configurable action spaces and appropriate classification/regression losses.
- [ ] Define model metadata and compatibility checks for observation and action schemas.
- [ ] Introduce device profiles and reusable observation/action adapter interfaces.
- [ ] Keep existing desktop gameplay features and platform UI parity.

## Phase 2 — Shadow mode and evaluation

Run models without executing predictions, comparing predicted actions with human actions in live or recorded sessions. Support future-action horizons and distinguish open-loop agreement from closed-loop performance.

- [ ] Add live Shadow mode to desktop platforms.
- [ ] Add offline evaluation of recorded sessions.
- [ ] Plot actual versus predicted controls, with synchronized video replay.
- [ ] Implement MAE, RMSE, correlation, directional agreement, temporal lag, smoothness and event precision/recall as appropriate.
- [ ] Report per-action and per-horizon metrics; handle missing labels and imbalanced actions.
- [ ] Compare models on identical held-out sessions and export results.
- [ ] Prevent target leakage: separate control-estimation images from policy inputs; predict future actions where appropriate.

## Phase 3 — Remote devices and network control

A remote simulator and a physical robot should expose the same logical interface. The controller may run on macOS, Windows, Linux, iPhone or iPad. Real network transmission is part of the experiment.

- [ ] Define a versioned protocol for discovery, capabilities, observations, actions, acknowledgements and errors.
- [ ] Implement WebSocket control and telemetry as an initial transport; HTTP for configuration.
- [ ] Add UDP transport for suitable latest-value real-time commands, BLE for supported devices, and evaluate TCP/MQTT where useful.
- [ ] Support separate camera streams (evaluate MJPEG, RTSP and WebRTC).
- [ ] Build configurable device profiles, connection testing, reconnect and status UI.
- [ ] Add authentication, secure transport where applicable, sequence numbers, stale-command rejection and bounded queues.
- [ ] Synchronize clocks or estimate offsets; distinguish measured one-way latency from round-trip estimates.
- [ ] Measure capture, encoding, transmission, decoding, inference, command delivery and actuator response where observable.
- [ ] Report min/max/mean/median/P95/P99 latency, jitter, packet loss, dropped frames, observation age and effective FPS/control rate.
- [ ] Add reproducible network impairment profiles: delay, jitter, loss, bandwidth/frame-rate limits and disconnects.
- [ ] Log real and artificial network effects separately.
- [ ] Evaluate latency-aware training, delayed observations and action histories.

## Phase 4 — NVIDIA Isaac Sim and other simulators

Isaac Sim and Isaac Lab are high-priority integrations. Run Isaac Sim on a compatible NVIDIA-equipped Windows or Linux workstation, remotely controlled by GameAINet on Mac or mobile. Do not depend on native macOS Isaac Sim support.

- [ ] Verify supported Isaac Sim/Isaac Lab versions, host hardware and operating system.
- [ ] Implement a Python bridge exposing the universal device protocol.
- [ ] Stream RGB, depth, segmentation and LiDAR observations where available.
- [ ] Expose joint states, motor commands, robot poses and simulator ground truth.
- [ ] Support manual teleoperation, synchronized recording and model-controlled execution.
- [ ] Implement real-time asynchronous simulation with actual network transmission.
- [ ] Implement accelerated/offline simulation for dataset generation with simulation timestamps.
- [ ] Support reset, seeds, scenario configuration and domain randomization.
- [ ] Evaluate Isaac Lab integration for imitation and reinforcement learning workflows.
- [ ] Implement ROS 2 bridge with documented message mappings and QoS.
- [ ] Integrate Webots and MuJoCo as macOS-compatible simulation options.
- [ ] Evaluate Gazebo integration on Linux.
- [ ] Create digital twins of supported physical robots where geometry and actuator specifications are available.

## Phase 5 — Linux desktop

Preserve the complete desktop workflow and reuse the Python training engine.

- [ ] Select Linux UI technology and implement Record, Train, Play/Evaluate and Knowledge Base parity.
- [ ] Implement X11 screen/window capture, input recording and permitted synthetic input.
- [ ] Implement Wayland capture and input through supported PipeWire/portal mechanisms; document compositor-specific restrictions.
- [ ] Support gamepads, joysticks and continuous axes.
- [ ] Validate CPU and supported GPU training/inference backends.
- [ ] Package installation, dependencies and updates.
- [ ] Test on Ubuntu and document supported distributions and permissions.

## Phase 6 — Native iPhone and iPad

Use the same GameAINet identity and project format, but focus on real-world recording and robotic control rather than cross-app gameplay automation.

- [ ] Create native iOS/iPadOS targets and extract reusable SwiftUI components.
- [ ] Implement AVFoundation camera capture, preview and synchronized recording.
- [ ] Support mounted-phone, external robot camera and third-person observer configurations.
- [ ] Record CoreMotion, CoreLocation and supported depth sensors with calibration and timestamps.
- [ ] Implement BLE and Wi-Fi device connections and manual teleoperation UI.
- [ ] Implement local Core ML inference and benchmark model conversion/parity for all supported architectures.
- [ ] Support remote desktop training, progress monitoring, model transfer and project synchronization.
- [ ] Implement live Shadow mode, offline evaluation and robotic execution.
- [ ] Handle interruptions, thermal limits, battery use, storage and permissions.
- [ ] Evaluate feasible on-device training separately; do not require desktop Python subprocesses on iOS.

## Phase 7 — Physical robotics

The iPhone/iPad can act as the robot's inference engine and controller, while inexpensive microcontrollers handle sensors and actuators.

### ESP32-CAM Wi-Fi Smart Car Robot Chassis Kit

- [ ] Verify exact hardware, firmware and camera/motor interfaces.
- [ ] Implement or adapt reference firmware for camera streaming, motor commands and sensor telemetry.
- [ ] Support manual driving, recording, autonomous navigation and object following.
- [ ] Create a matching simulated differential-drive robot and validate action mappings.

### ACEBOTT Spider (quadruped)

- [ ] Verify exact controller, firmware, servo interfaces and available sensors.
- [ ] Implement gait/direction commands and individual joint control where supported.
- [ ] Record human teleoperation and joint telemetry.
- [ ] Create a matching simulated quadruped and evaluate locomotion transfer.

### Additional devices and safety

- [ ] Define profiles for robotic arms and other programmable devices.
- [ ] Provide documentation and reference firmware for third-party integrations.
- [ ] Require independent emergency stop, actuator limits, command expiry, watchdog and safe disconnect behaviour for physical execution.
- [ ] Validate physical robots in controlled environments before enabling autonomous operation.

## Phase 8 — Real-world driving data

Real cars are observation and evaluation targets, not autonomous actuation targets in this roadmap. Record silently and review predictions after driving.

- [ ] Integrate compatible BLE OBD-II adapters and discover supported PIDs.
- [ ] Record speed, RPM, throttle and accelerator position where supported.
- [ ] Investigate vehicle-specific steering angle, brake, gear and other telemetry; document unavailable signals.
- [ ] Record road-facing video and optionally separate dashboard/steering-wheel imagery.
- [ ] Train a lightweight steering-angle estimation model using simulator imagery and calibrated real recordings.
- [ ] Evaluate temporal tracking for multi-turn steering ambiguity, occlusion and camera perspective.
- [ ] Validate estimated steering against independent ground truth; record confidence and provenance.
- [ ] Separate policy road inputs from current steering-wheel labels to avoid target leakage.
- [ ] Evaluate human driving against model predictions in shadow/offline mode; do not equate agreement with driving safety.
- [ ] Do not send vehicle actuation commands; avoid distracting live recommendations.

## Phase 9 — Sim-to-real research and benchmarking

Compare synthetic-only, real-only and mixed-data training. Use matched observation/action schemas and independent held-out evaluation.

- [ ] Compare local simulation, remote simulation, impaired remote simulation and physical robots.
- [ ] Evaluate domain randomization, synthetic dataset size/diversity and real-data fine-tuning.
- [ ] Evaluate communication-aware training under latency, jitter and observation delays.
- [ ] Measure task success, control error, collisions or safety interventions in appropriate controlled robot environments.
- [ ] Track experiment seeds, simulator settings, hardware, firmware, model versions and network conditions.
- [ ] Export reproducible experiment configurations, plots and metrics.
- [ ] Expand Knowledge Base with robotics, continuous controls, sensor fusion, sim-to-real and network latency lessons.

## Definition of done

A task is complete when implemented, tested on its target platform/device, documented and verified against relevant existing workflows. Hardware-dependent capabilities must be confirmed on the actual device. Keep unresolved design choices and limitations explicit.

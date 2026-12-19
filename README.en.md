# BeamNG-autopilot

<div align="center">

[中文](README.md) | **English**

[![Star](https://img.shields.io/github/stars/Qiongkura/BeamNG-autopilot.svg)](https://github.com/Qiongkura/BeamNG-autopilot/stargazers)
[![Issues](https://img.shields.io/github/issues/Qiongkura/BeamNG-autopilot.svg)](https://github.com/Qiongkura/BeamNG-autopilot/issues)

</div>

BeamNG-autopilot is a simulation research project built on BeamNG.tech and BeamNGpy. Its modules cover lane marking detection, obstacle perception, planning and control.

> [!IMPORTANT]
> Development focuses on **BeamNG.tech**. Updates for the Steam edition are on hold. Some features require Tech.

## Project status · 2026-12-19

**[Lane Marking Detection and Evaluation Using Semantic Segmentation](docs/paper/lane_marking/README.md)** asks whether a paved shoulder can trigger false lane markings and hide nearby paint.

| Area | Evidence and status |
| --- | --- |
| Controlled simulation | Across 117 matched views at 20 sites, adding a light shoulder increased false-positive density in an unpainted edge band by **15.28 percentage points** and reduced recall on painted pixels by **6.33 points** for the three original U-Net models. Both effects had the same direction at eight sites on a second setup. |
| Network comparison | Across three seeds with matched training inputs and update budgets, SegFormer-B0 scored **52.78%** marking IoU on the simulation development set and the directional U-Net scored **44.10%**. [Scripts](scripts/t16_lane_study/) · [Training protocol](scripts/t16_lane_study/TRAIN.md) |
| Real images | **The ranking reversed on both main real-image samples.** U-Net and B0 scored **12.67% and 8.56%** on 700 RLMD images, and **30.56% and 20.86%** on 528 A2D2 frames. We evaluated 2,655 real images across four groups. We used none of them for training or model selection. [Sampling protocol](scripts/t16_lane_study/SAMPLE.md) |
| Curb sampling | At a 36-pixel radius in the original A2D2 images, **49.12%** of distinct near-curb pixels in the two-axis union were found only by vertical scans. Coverage and prediction errors are reported separately. [Direction audit](scripts/t16_lane_study/DIRECTION.md) |
| Driving | On December 18 the Tech low-speed trial triggered the reverse-motion criterion at frame six. The vehicle stopped and the `strict-v2` verdict was **FAIL**. Further dynamic trials are paused. The driving model remains unchanged. [Control safety and acceptance](docs/CONTROL_SAFETY_20261218.md) |

[Documentation index](docs/INDEX.md) · [Chinese project overview](README.md)

## Features

| Feature | Description |
| --- | --- |
| M1 Closed-loop Tracking | Pure Pursuit + PID control for automatic vehicle following of pre-recorded trajectories |
| M2 Visual Perception | Camera calibration, tire mark strip detection, path projection for steering features |
| M3 End-to-end Imitation Learning | DAVE-2 style CNN model predicting steering angles directly from single frames |
| M4 Decision Layer | DQN discrete actions (cruise/decelerate/lane change/overtake) using Stable-Baselines3 |
| M5 In-game Autopilot Assistant | Hotkey activation for automatic driving along game navigation routes with real-time HUD |
| M5 Visual Obstacle Avoidance | YOLOv8n front-view detection + ground back-projection, fused with scene/ray obstacles for avoidance |
| Learned Pavement Segmentation | Lightweight UNet model distinguishing background/pavement/markings, replacing traditional CV thresholds |
| Real-time Telemetry & Visualization | Telemetry HUD, dashboard, decision visualization, bird's eye view, etc. |

## Architecture Design

The project adopts a layered modular design:

- **Perception Layer** (`beamng_autopilot/perception.py`, `vision/`)：Fuses scene, ray, and visual obstacle data for environmental perception。
- **Decision Layer** (`beamng_autopilot/planner.py`)：Local path planning and obstacle avoidance decisions。
- **Control Layer** (`beamng_autopilot/control/`)：Pure Pursuit path tracking, PID speed control, gearbox management, human-machine handover。
- **Runtime** (`beamng_autopilot/runtime.py`)：Steam/Tech dual runtime adaptation with lazy import of Tech-exclusive features。
- **Visualization** (`beamng_autopilot/hud.py`, `telemetry.py`, `visionview.py`)：Real-time telemetry and perception overlay。

## FSD-style Stack (aligned with Tesla Full Self-Driving architecture)

Data collection is not the priority yet - the goal is to align the
**structure and data flow** with Tesla FSD (AI Day 2021/2022): a
surround camera ring, a shared backbone with HydraNet multi-task heads,
a BEV / vector-space occupancy representation, a layered planner with
speed profiles, a safety monitor + arbitration layer, and a shadow-recording
loop plus an end-to-end skeleton.  The proven rule autopilot (M5) stays
as the execution layer during the transition.

- **Camera ring** - `beamng_autopilot/vision/ring.py` (8 mounts: front
  main/narrow/fisheye, B-pillar, rear wing mirrors, rear) +
  `TechCameraRingProvider` (8 beamngpy `Camera` sensors on BeamNG.tech).
- **HydraNet heads** - `vision/hydra.py` + `vision/heads/` (semantic
  UNet, YOLO object, traffic-signal colour, lane-topology graph).
- **BEV occupancy / vector space** - `occupancy.py` (`OccupancyGrid`),
  `bev_fusion.py` (`BEVFeatureMap` multi-camera log-odds fusion),
  `temporal.py` (EMA occupancy filter + world-object tracker).
- **Layered planner** - `planning/` : `scene` / `trajectory`
  (arc + lane-shift fan) / `constraints` (+ corridor-connectivity gate) /
  `speed_profile` / `selector` / `intent` (routing label) / `arbiter`
  (FSD path vs rule fallback).
- **Safety + control guard** - `safety_monitor.py` (Safe/Degraded/
  MinimalRisk with target speed), `control/reverse_guard.py` (the FSD
  drive never drives backwards).
- **One ego footprint** - `vehicle_body.py` projects
  `config.EGO_HALF_*_M` (2.2 x 0.9 m) so candidate feasibility,
  `SafetyMonitor` and the live loop all test the same body rectangle,
  swept between waypoints (<= 0.73 m) instead of stamped on the
  waypoints only.  The module also owns the detection corridor
  (`HALF_WIDTH_M + CORRIDOR_MARGIN_M` = 1.6 m) that the safety
  monitor's obstacle-ease corridor, the stack's forward / path
  clearance and the speed profile derive from (the profile keeps its
  wider 2.0 m as shared corridor + 0.4 m brake band), so no layer can
  invent a second car size.
- **Perception-only lateral metrics** - `fsd_drive._perception_off_road_m`
  measures the worst body-corner overshoot past the lane boundaries the
  sensors published this tick; a missing boundary is "unknown" (0.0),
  never a map fallback (the old nav-centreline + DecalRoad `road_off`
  guard is gone).  The end-zone straightening creep follows the
  perceived lane direction (`painted` / `sensor_lane`) only - the
  nav-tangent `route` fallback no longer steers, the car holds the
  brake without perception (`end_dir_src` in telemetry) - and the
  end-zone stop reference re-runs the same body / occupancy safety
  contract before it is steered (`end_rejected` in telemetry).
- **Live FSD driving** - `fsd_stack.py` + `scripts/m5_fsd_drive.py`
  (plan -> safety arbitration -> PurePursuit/SpeedController, with rule
  fallback and reverse guard).
- **Shadow recording + trained E2E** - `recording.py`
  (`ShadowRecorder`/`EpisodeDataset`) and `neural/` (`E2ENetTorch`:
  temporal multimodal CNN, RGB + seg label + BEV + speed -> trajectory +
  action; trained on real shadow data, val 0.0599; batch replay report
  and worst-frame images under `logs/m5_e2e/`).

## Offline Eval & Data Tools

- `m5_e2e_probe.py --data <dir> --weights <ckpt>`: batch replay eval -
  action error / takeover rate / trajectory error written to
  `logs/m5_e2e/report.json`, plus top-N worst frames in
  `logs/m5_e2e/worst/`.
- `m5_train_e2e.py --drop-takeover-ge 0.5 --dedup`: auto-exclude
  high-takeover bad episodes and skip near-duplicate frames.
- `m5_collect_seg.py --town`: collect segmentation ground truth from the
  marking-dense town area (`--area-center/--area-radius` to customise).
- `m5_pipeline.py --cycles N --dedup --drop-takeover-ge 0.5`:
  collect -> train -> replay-eval loop with an auto-persisted report.

The Chinese `README.md` documents each layer in more detail, including
run commands for the FSD probes and the live drive.

## 📦 Environment Dependencies

```bash
BeamNG.drive 0.39+ (Steam version; BeamNG.tech optional enhancement)
Python 3.10 + venv (--system-site-packages)
GPU with 6GB VRAM or higher (required for YOLO detection + HUD visualization)
```

## Install & Usage

1. **Install BeamNG.drive**：Install version 0.39+ via Steam。
2. **Create Virtual Environment**：
   ```pwsh
   python -m venv --system-site-packages .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. **Environment Self-check** (recommended before first use)：
   ```pwsh
   .venv\Scripts\python.exe scripts\m5_env_check.py
   ```
4. **Start Game** (or via console)：
   ```pwsh
   .venv\Scripts\python.exe scripts\launch_game.py --runtime steam
   ```
5. **Run Autopilot Assistant**：
   ```pwsh
   # Attach to running game
   .venv\Scripts\python.exe scripts\m5_autopilot.py --attach
   # Or auto-start game and load map
   .venv\Scripts\python.exe scripts\m5_autopilot.py
   ```
6. **Use GUI Console**：Double-click `启动自动驾驶.vbs` (Start Autopilot.vbs) in project root or manually run：
   ```pwsh
   .venv\Scripts\python.exe scripts\m5_launcher.py
   ```

## Usage Example

```pwsh
# Smoke test: connect to game and drive straight for 3 seconds
.venv\Scripts\python.exe scripts\m1_smoke_test.py

# Record trajectory: AI drives along closed loop, saves reference trajectory
.venv\Scripts\python.exe scripts\m1_record_track.py

# Track following: Pure Pursuit drives along trajectory automatically for 2 laps
.venv\Scripts\python.exe scripts\m1_follow_track.py --track data\track_smallgrid.npz

# M3 high-frequency collection (BC training data)
.venv\Scripts\python.exe scripts\m3_collect_bc.py --track data\track_smallgrid.npz --speed 8.0 --laps 3

# M3 training
.venv\Scripts\python.exe scripts\m3_train_bc.py --runs logs\m3_bc\20260811_* --epochs 60 --out logs\m3_bc\bc_steer

# M3 real-world inference (BC driving)
.venv\Scripts\python.exe scripts\m3_drive_bc.py --model logs\m3_bc\bc_steer.pt --track data\track_smallgrid.npz --speed 8.0 --duration 180

# M5 visual probe (verify detection effect)
.venv\Scripts\python.exe scripts\m5_vision_probe.py --attach --show
```

## Configuration

| Key | Description | Default |
| --- | --- | --- |
| `BEAMNG_HOME` | BeamNG.drive installation directory (Steam version) | Auto-detected |
| `BEAMNG_USER` | BeamNG.drive user data directory | `%LOCALAPPDATA%\BeamNG.drive\<version>` |
| `BEAMNG_RUNTIME` | Runtime selection: `auto`/`steam`/`tech` | `auto` |
| `BEAMNG_TECH_HOME` | BeamNG.tech installation directory | None (manual setup required) |
| `BEAMNG_TECH_USER` | BeamNG.tech user data directory | `...\BeamNG.drive\0.38` |
| `BEAMNG_PORT` | Connection port | `64256` |
| `--speed` | Cruise speed (m/s) | `10` |
| `--vision-conf` | YOLO confidence threshold | `0.35` |
| `--vision-rate` | Visual scanning frequency (Hz) | `3` |
| `--seg-model` | Semantic segmentation model path | Auto-loads best model |

## Testing

The project provides various testing and validation scripts:

- **Environment Self-check**：`.venv\Scripts\python.exe scripts\m5_env_check.py`
- **Offline Regression Validation**：`.venv\Scripts\python.exe scripts\m5_offline_validate.py`
- **End-to-end Testing** (requires running game)：`.venv\Scripts\python.exe scripts\m5_e2e_test.py --attach`
- **Real-world Driving Testing** (requires running game)：`.venv\Scripts\python.exe scripts\m5_drive_test.py --speed 6 --run 10`
- **GUI Smoke Test**：`.venv\Scripts\python.exe scripts\m5_gui_smoke.py`
- **Various Diagnostic Probes**：`diag_*.py`, `m5_*_probe.py` scripts for specific function verification

## Contributing

1. Fork the repo
2. Create your feature branch (`git checkout -b feature/xxx`)
3. Commit your changes (`git commit -m 'feat: add xxx'`)
4. Push to the branch (`git push origin feature/xxx`)
5. Open a Pull Request

## License

This project is licensed under the [MIT](LICENSE) license.

## Contact

- GitHub: https://github.com/Qiongkura
- WeChat: Qiongkura

## Known Limitations

- Low frame rate (<10fps) limits end-to-end imitation learning model training effectiveness, requiring high-frequency data collection；
- Traditional CV color thresholds are almost ineffective on BeamNG.tech rendered frames, requiring learned segmentation；
- Pure vision path tracking without priors is unreliable in complex curves, often locking onto shadows or dark features；
- End-to-end imitation learning (M3) is still in progress, current PoC model degenerates to constant prediction；
- Decision layer (M4) DQN training not yet completed, offline validation based on rule-based baseline；
- Visual detection relies on real-time game window visuals, degrades to no-visual mode when window is minimized or obscured。

## Related Projects

- [BeamNG.drive](https://beamng.com/)：Physics simulation driving game platform
- [BeamNGpy](https://github.com/BeamNG/BeamNGpy)：Python API for BeamNG.drive
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)：Real-time object detection framework
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)：Reinforcement learning algorithm library
- [DAVE-2](https://arxiv.org/abs/1604.07316)：End-to-end autonomous driving neural network architecture

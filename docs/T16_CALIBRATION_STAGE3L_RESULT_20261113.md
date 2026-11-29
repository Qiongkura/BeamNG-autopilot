# T16 独立物理标定 Stage 3l 结果：目标尺寸主约束（2026-11-13）

> 状态：**目标门通过；target-primary 九参数拟合
> `NOT_IDENTIFIED/target_holdout`。** 目标宽/高残差在 8/8 折
> 均过 0.05/0.10，±5% `fx` 剖面 2.24–5.97×，多起点与参数
> 稳定性也通过；失败点是目标**水平中心**残差：8/8 折中位
> 超 0.05 m、6/8 折最大超 0.10 m，最大 0.4066 m。中心通道
> 是观测/模型不一致，不是 `fx` 不可识别。
>
> 数据边界：只使用全新 attempt `attempt_plvrqvwt`（96 帧）做
> 判定；`attempt_9379yknb` 是环境缺 `beamngpy` 的 0 帧失败，
> 只作证据保留；Stage 3k 的 `attempt_qvlrff69` 不进入本阶段
> 判定或调参。

## 1. 输入与采集证据

- 完整采集 attempt：`logs/m5_seg/calibration_live/attempt_plvrqvwt`
  - 状态 **`EVIDENCE_READY`**，96 帧，帧清单有效
    （`actual=declared=96`）；
  - `engine_gone=true`、`ownership_verified=true`；
  - `target_materials`: `required=true`、`applied=true`、
    `response=ok`、材质 `m5_calibration_blue`；
  - `local_mod`: `staged=true`、`reused=true`、
    SHA-256 `f957f1b7…d41ef5`（与预注册一致）；
- 首次尝试 `attempt_9379yknb`：以系统 Python 启动，
  `ModuleNotFoundError: No module named 'beamngpy'`，0 帧，
  `status=INCOMPLETE`；改用项目 `.venv`（`beamngpy 1.35.1`）
  后重新采集。该 attempt 不进入拟合；
- 4 视角：`front_main`、`front_narrow`、`cal_high`、`cal_low`；
- 8 姿态：站点 8/10/14/18/22/26 m × 横向 0 × yaw 0，
  加 18 m × 横向 ±2 m × yaw 0；每姿态每视角 3 帧；
- 目标：`local_blue_panel_v1`、`station_m=35`、`lateral_m=0`、
  `yaw_deg=0`；环境 `tod_after=12:00:00`、`tod_matches=true`。

## 2. 目标门（通过）

预注册：`T16_CALIBRATION_STAGE3L_PREREG_20261113.md`。
观测与 Stage 3k 相同：最大蓝色连通区 + 对引擎角点投影框的
IoU；门限不变：IoU ≥0.55、每姿态/视角 2/3 帧、每视角
≥6/8 姿态、每站 ≥24 目标帧。

| 视角 | 姿态尝试 | 接受姿态 | 目标帧 | IoU 中位 | IoU 范围 |
| --- | ---: | ---: | ---: | ---: | ---: |
| front_main | 8 | 8 | 24 | 0.6539 | 0.6428–0.6802 |
| front_narrow | 8 | 8 | 24 | 0.6557 | 0.6361–0.6777 |
| cal_high | 8 | 8 | 24 | 0.6604 | 0.6272–0.6824 |
| cal_low | 8 | 8 | 24 | 0.6629 | 0.6313–0.6872 |

- 96/96 帧有 ≥300 px 的蓝色连通区，且全部过 0.55；
- 每视角 8/8 姿态、每站 96 目标帧（要求 24）；
- 目标门 **PASS**，进入 target-primary 拟合。

## 3. 主拟合与多起点

模型：每视角 `fx/cx` + 共享 `gz_off`，共 9 参数；
残差为目标宽/高/中心 u（权重 0.5）+ `front_main`、
`front_narrow`、`cal_high` 的中心直线位；`cal_low` 与 ±2 m
线位只作验证。求解器与 Stage 3k 相同，无参数贴边。

| 参数 | 值 |
| --- | ---: |
| `fx_front_main` | 307.6901 |
| `cx_front_main` | 276.0787 |
| `fx_front_narrow` | 626.1691 |
| `cx_front_narrow` | 282.7039 |
| `fx_cal_high` | 311.7308 |
| `cx_cal_high` | 275.7486 |
| `fx_cal_low` | 308.4823 |
| `cx_cal_low` | 273.3829 |
| `gz_off` | 0.31684 |

多起点（声明 `fx`、0.95×、1.05×）：

| 初值 | cost | 状态 | nfev |
| --- | ---: | ---: | ---: |
| 1.00× | 0.18916973643 | 2 | 10 |
| 0.95× | 0.18916973643 | 2 | 10 |
| 1.05× | 0.18916973643 | 2 | 10 |

- 三次收敛到同一解；`fx` 相对极差
  `1.9e-10–1.1e-8`，远小于 5%；
- 选中的是 1.05×（cost 低约 1e-16，纯数值差异）；
- 三次均 `bound_hit=[]`。

## 4. 留一姿态 8 折（未通过）

每折留出一个姿态，用其余 7 个姿态重拟合；表中残差为
**未加权米制**目标宽/高/中心 u。

| 折 | 站点/横向 | 中位 (m) | 最大 (m) | 中位≤0.05 | 最大≤0.10 |
| ---: | --- | ---: | ---: | :---: | :---: |
| 0 | 8 m / 0 | 0.0629 | 0.4066 | 否 | 否 |
| 1 | 10 m / 0 | 0.0587 | 0.3312 | 否 | 否 |
| 2 | 14 m / 0 | 0.0384 | 0.2010 | 是 | 否 |
| 3 | 18 m / 0 | 0.0302 | 0.0863 | 是 | 是 |
| 4 | 22 m / 0 | 0.0221 | 0.1632 | 是 | 否 |
| 5 | 26 m / 0 | 0.0484 | 0.2313 | 是 | 否 |
| 6 | 18 m / −2 | 0.0300 | 0.1279 | 是 | 否 |
| 7 | 18 m / +2 | 0.0204 | 0.0825 | 是 | 是 |

- 中位通过 6/8 折；最大通过 2/8 折；两项同时通过 **2/8**；
- 判据要求 8/8，因此失败。

### 4.1 分量分解

| 分量 | 逐折中位≤0.05 | 逐折最大≤0.10 | 全体最大 (m) |
| --- | ---: | ---: | ---: |
| 宽度 | 8/8 | 8/8 | 0.0877 |
| 高度 | 8/8 | 8/8 | 0.0752 |
| 中心 u | **0/8** | **2/8** | **0.4066** |

- 目标**尺寸**（宽/高）单独看全部通过 0.05/0.10；
- 目标**中心 u** 是唯一失败分量：中位 0.0507–0.3285 m
  （逐折），最大 0.4066 m；
- 这不是 `fx` 问题：宽/高与 `fx` 剖面都过，`fx` 极差也小；
  把中心 u 从判据中事后去掉会改变预注册模型，本文不做。

## 5. `fx` 剖面、参数稳定性和验证线位

修正版剖面：每个 factor（含 1.0）都固定该视角 `fx`、重拟合
`cx/gz`，统计 `|线残差| + |目标残差|` 的组合中位；±5% 任一侧
≥2× 为通过。

| 视角 | −5% | +5% | 判定 |
| --- | ---: | ---: | --- |
| front_main | 2.489× | 2.630× | 通过 |
| front_narrow | 5.967× | 4.963× | 通过 |
| cal_high | 2.244× | 2.640× | 通过 |
| cal_low | 5.919× | 5.017× | 通过 |

参数稳定性（8 折）：

- `fx` 相对极差：`front_main` 0.47%、`front_narrow` 0.20%、
  `cal_high` 0.20%、`cal_low` 0.30%（≤5%）；
- `cx` 极差：0.70–1.42 px（≤2 px）；
- `gz_off` 极差：0.00979 m（≤0.05 m）；
- 无参数贴边。

验证线位（**不参与 verdict**）：

| 组 | n | 中位 (m) | 最大 (m) |
| --- | ---: | ---: | ---: |
| fit_center（参与 gz） | 36 | 0.0317 | 0.1739 |
| cal_low_center | 12 | 0.2034 | 0.2809 |
| lat_pos（+2 m） | 8 | 0.0343 | 3.3748 |
| lat_neg（−2 m） | 8 | 0.0339 | 0.1395 |

- `cal_low` 中心线与 `lat_pos` 仍有 0.20/3.37 m 级残差，
  与 Stage 2b/2c/3k 的近场右线双峰同源；本阶段按预注册只把
  它们作为 R-5 诊断，不用于救 `fx/cx/gz`。

## 6. verdict 与解释

- `verdict=NOT_IDENTIFIED`、`reason=target_holdout`；
- 按预注册判定顺序：目标门通过、无贴边；留一姿态判据先失败，
  所以不是 `fx_ridge`、`param_stability` 或
  `multistart_unstable`；
- 目标**尺寸**已经能独立约束 `fx`：8/8 折宽/高通过，
  ±5% 剖面 2.24–5.97×，与 Stage 3k 诊断一致；
- 剩余失败是目标**中心 u** 的观测/模型不一致：逐姿态
  `obs_u − pred_u` 在远站为负（8 m：−1.4 至 −7.2 px）、
  近站为正（26 m：+5.4 至 +12.7 px），换算到米后在
  −0.38～+0.23 m 间随深度变号。这不是随机噪声，也不能靠调权重
  消除；
- 因此本阶段不能记为单站可行，更不能产生
  `CALIBRATED_STAGE3`；R-5 仍 `UNKNOWN`，
  `training_qualified=false`，P4 未进入，不扩四站；
- 0.55、2/3、6/8、24、0.05/0.10、2×、5%、2 px、0.05 m
  均未放宽。

下一步若继续，必须先另行预注册处理中心 u 的观测/模型不一致
（例如对称边缘或显式非对称模型），或预注册只用目标尺寸识别
`fx` 并另找独立 `cx` 观测；不能在本文之后删掉中心 u 分量、
改权重或复用本批帧补判。Stage 3l 的失败帧、拟合 JSON 和
`attempt_9379yknb` 全部保留，不删除、不覆盖、不重导出。

## 7. 产物与代码

- 完整采集：`logs/m5_seg/calibration_live/attempt_plvrqvwt/`
  （`EVIDENCE_READY`，96 帧）
- 失败尝试：`logs/m5_seg/calibration_live/attempt_9379yknb/`
  （0 帧，缺 `beamngpy`；保留）
- 拟合/目标门 JSON：
  `logs/m5_seg/proving_diagnostics/calibration_stage3l_attempt_plvrqvwt.json`
- 预注册：`T16_CALIBRATION_STAGE3L_PREREG_20261113.md`
- 代码：`5eae092`（`mesh_size` 观测、target-primary、修正剖面、
  多起点与测试）

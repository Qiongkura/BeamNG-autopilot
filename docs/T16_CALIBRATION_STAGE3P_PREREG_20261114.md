# T16 独立物理标定 Stage 3p 预注册：λ 修正蓝色度 50% 边观测（2026-11-14）

> 状态：**预注册，先于 Stage 3p live。** 观测定义与全部常数
> 在本文冻结；Stage 3n/3o 的帧用于观测模型的只读验证（机理
> 诊断 + 两个 batch 的完整重拟合），**其判定对修正常数 b 是
> in-sample 的，只证明观测模型可用，不构成标定证据**；
> Stage 3p 的正式判定只能来自本文的全新四站 batch。
> Stage 3n/3o 的 verdict（`NOT_IDENTIFIED/site_holdout`）不变。

## 1. 背景与依据

- Stage 3n/3o 复现确认：整数 bbox 观测在四站 LOSO 中反复失败
  于同一格（S3 `cal_low` p2 宽度 0.1162/0.1194 m）；Stage 3p
  只读验证（`T16_CALIBRATION_STAGE3P_VALIDATION_20261114.md`）
  否决了三个候选：掩膜边界跨站闪烁 ~1.7 px（真实，非舍入），
  而 50% 蓝色度物理边跨站稳定（≤0.5 px）但与网格预测随距离
  脱钩（pose-5 −0.12 m）；
- 机理诊断（`stage3p_mechanism_3n/3o.log`）：50% 边的宽度残差
  可用坡道宽度 λ（每侧 20%–80% 穿越宽度，两側均值）线性解释，
  斜率跨 batch 一致：

  | 角色 | b (m/px) 3n | b (m/px) 3o | 冻结 b（均值） |
  | --- | ---: | ---: | ---: |
  | front_main | −0.0413 | −0.0433 | **−0.0423** |
  | front_narrow | −0.0760 | −0.0653 | **−0.0707** |
  | cal_high | −0.0543 | −0.0579 | **−0.0561** |
  | cal_low | −0.0644 | −0.0626 | **−0.0635** |

  高度轴 λ 无深度依赖（R² ≤ 0.28）、残差 ≤0.04 m → 不修正；
- 两个旧 batch 用冻结 b 的修正观测重跑完整判据（in-sample）：
  均判 `CALIBRATED_STAGE3/four_site_confirmation`（3n LOSO
  0.0749/0.0750/0.0809，3o 0.0701/0.0765/0.0827；剖面最低
  3.468×；无贴边）——这证明观测模型可用，不证明标定成立。

## 2. 观测定义（冻结，实现必须逐条一致）

1. **掩膜与连通域不变**：HSV 掩膜（hue 95–135、sat ≥120、
   val ≥30）最大 8 连通域；整数 bbox 仍用于 IoU 门；
2. **轮廓**：u 轴取 bbox 行内缩 2 px 的**列均值**蓝色度
   （`(B − max(R,G))/255`），扫描窗为 bbox 外扩 10 px；
   v 轴取 bbox 列内缩 2 px 的**行均值**；内插平台 =
   bbox 内缩 3 px 的中位；
3. **背景**：每侧取 bbox 外 4–9 px 的 6 px 窗口像素的蓝色度
   均值；对比度守卫 `plateau − bg ≥ 0.05`，不满足则该帧
   该轴无效；
4. **穿越**：归一化轮廓 (prof − bg)/(plateau − bg) 在
   0.2/0.5/0.8 水平的线性插值穿越；`e50` 每侧一个；
   `λ_side = |e80 − e20|`；`λ_axis = (λ_LO + λ_HI)/2`；
5. **姿态级观测**：每姿态/视角 3 帧的 e50（四边）、λ 取
   **中位**；`cu = median(e_L50 + e_R50)/2 − 0.5`、
   `cv` 同理（中心约定 −0.5）；`w50 = median(e_R50 − e_L50) − 1`、
   `h50` 同理；
6. **宽度 λ 修正**（仅 u 轴）：
   `w_corr = w50 − b_role · λ_w · fx_decl / d`，
   其中 `fx_decl` 为该视角声明焦距（协议常数，非拟合值），
   `d` 为该姿态目标深度，`b_role` 为上表冻结常数
   （b < 0 → 修正加宽观测）；高度不修正；
7. **残差**：目标宽/高/中心 u 用 `(w_corr, h50, cu, cv)`
   构造的连续 bbox，公式与 Stage 3m/3n 相同（未加权米制，
   拟合权重 0.5）；中心 u 用未修正的 50% 中心；
8. **IoU 门不变**：仍按整数 blob bbox 对引擎角点投影框计算
   （≥0.55、2/3 帧、6/8 姿态、≥24 目标帧）。

## 3. 数据（全新）

- 站点 S1、S2、S3、P 各一个**全新** attempt，`noon_clear`、
  TOD 12:00；姿态与 Stage 3m/3n/3o 完全相同（6 中心位 +
  18 m ±2 m）；4 视角 × 8 姿态 × 3 帧 = 96 帧/站，共 384 帧；
- 目标 `local_blue_panel_v1`（station 35、lateral 0、yaw 0），
  mod/DAE SHA 与之前一致；材质显式注册 `response=ok`；
- 采集门禁沿用（单实例、帧清单 SHA-256、`EVIDENCE_READY`、
  `engine_gone`、`ownership_verified`、TOD 匹配）；串行采集；
- **不复用** Stage 3a–3o 任何帧；操作性失败可重试一次，
  目标门失败不重试（整阶段 `UNKNOWN`）。

## 4. 模型与判据（不放宽）

- 10 参数：每视角 `fx/cx` + 共享 `gz_off` + 共享 `cam_dx_off`；
  残差 = 修正后目标宽/高/中心 u（权重 0.5，判定用未加权
  米制）+ `front_main`/`front_narrow`/`cal_high` 中心线；
  `cal_low`/±2 m 只验证；
- 多起点（声明 fx、0.95×、1.05×；`cam_dx_off` 从 0）、
  4 折留一站点（每折独立多起点）、每站独立拟合、
  站间/折间稳定性（`fx` ≤5%、`cx` ≤2 px、`gz`/`cam_dx`
  ≤0.05 m）、联合 `fx` 剖面（±5% 两侧 ≥2×；判定因子
  0.95/1.00/1.05 无贴边）——与 Stage 3n/3o 逐字相同；
- 判定顺序与 Stage 3n 预注册 §5 相同；全部通过 →
  **`CALIBRATED_STAGE3/four_site_confirmation`**；
- `b_role`、`fx_decl`、λ 定义为**测量协议常数**，在 fresh
  batch 上不得重估/调整；失败不得引发重新调 b。

## 5. 失败解释

- fresh batch LOSO 失败 → `NOT_IDENTIFIED/site_holdout`：
  λ 修正模型未能泛化，回到观测层重新预注册（不得在 fresh
  batch 上调 b）；
- 目标门失败 → `UNKNOWN/target_not_usable`；
- 贴边 → `NOT_IDENTIFIED/bound`；
- 站间稳定性失败 → `NOT_IDENTIFIED/site_stability`；
- 若通过：`CALIBRATED_STAGE3` 仅表示四站相机几何标定确认，
  不等于 R-5 解决、`training_qualified=true`、P4 进入或
  运行时参数可用。

## 6. 实现边界（另提交）

- `scripts/m5_vertical_target.py`：新增 `subpixel_edge_frame()`
  （上述 §2.2–2.4 的轮廓/穿越/λ 估计，逐帧）；
- `scripts/m5_calibration_multiview_fit.py`：
  - 新增 `TARGET_MEASUREMENT_SIZE_LAMBDA = "mesh_size_lambda"`；
  - `load_attempt` 对该测量在 `_target_sample` 的 IoU 门之后
    逐帧估计 e50/λ，姿态级中位聚合并按 §2.6 修正；
  - `run` 接受该测量并映射到本预注册；`--four-site` 路径
    接受它；
  - 输出 JSON 记录每帧 e50/λ 的聚合与 b 常数；
- `tests/test_calibration_live.py`：合成坡道帧恢复 e50/λ；
  λ 修正方向与量级；修正观测的 target-primary 端到端恢复；
- 采集侧零改动。

## 7. 采集命令（授权后执行）

每站一次，串行；示例 S1（S2/S3/P 只改 `--site`）：

```
.venv/Scripts/python.exe scripts/m5_calibration_capture.py --run \
  --site S1 \
  --roles front_main front_narrow cal_high cal_low \
  --stations 8 10 14 18 22 26 --laterals 0 -2 2 --yaws 0 \
  --frames-per-pose 3 --settle-s 0.6 \
  --target --target-kind panel --target-asset local_blue_panel_v1 \
  --target-station 35 --target-lateral 0 --target-yaw 0
```

判定：

```
.venv/Scripts/python.exe scripts/m5_calibration_multiview_fit.py \
  --attempts <S1> <S2> <S3> <P> \
  --target --target-measurement mesh_size_lambda --target-primary \
  --target-shared-dx --four-site \
  --out logs/m5_seg/proving_diagnostics/calibration_stage3p_fit_20261114.json
```

## 8. 边界

- 所有既有 verdict、帧、日志保留，不回写、不重导出；
- 本预注册不改变任何门限；观测重设计是测量协议变更，
  判据与 Stage 3n/3o 逐字相同；
- 用户已于 Stage 3o 前给出"全部授权，按方案优化"的 live
  授权；本阶段按该授权执行全新四站采集。

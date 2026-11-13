# T16 独立物理标定 Stage 3b S1 可行性结果（2026-11-13）

> 状态：**S1 可行性门通过；九参数拟合判 `NOT_IDENTIFIED/bound`。**
> 蓝色静态靶面的完整 3D bbox 与蓝色掩码 IoU 为 0.632–0.638，
> 8/8 姿态、96/96 目标帧通过预注册门；但目标边残差把
> `front_main`/`front_narrow` 的 `fx` 推到上界，单站拟合不可识别。
> **未扩四站、未产生 `CALIBRATED_STAGE3`；判据未放宽。**

## 1. 输入与采集证据

- attempt：`logs/m5_seg/calibration_live/attempt_72m_i6m1`
- 站点 S1；8 姿态 × 4 视角 × 3 帧 = **96 帧**；全新 attempt；
- 目标：`modular_01_blue` 静态蓝色容器，
  `station_m=35`、`lateral_m=0`、`kind=panel`；
- 采集：`EVIDENCE_READY`，`reasons=[]`，`saved=96`，
  `frame_count=96`，`engine_gone=true`，`ownership_verified=true`；
- 帧清单：96/96 帧 `target_present=true`；每帧保存同一组
  8 个世界角点（静态靶面）与深度；
- 环境：TOD `12:00:00`、`tod_matches=true`；`weather_after=None`
  （未独立读回 clear，仅 TOD 读回；与 Stage 3a 相同的环境边界）。

另有一次 12 帧工程 smoke pilot（`attempt_c7wkix9l`），因低于
20 帧最低采集门判 `INCOMPLETE`；只用于验证靶面资产可见/蓝色，
**不作为 Stage 3b 验收数据**，也未用于调门限。

## 2. 预注册目标门（通过）

预注册：`T16_CALIBRATION_STAGE3B_PREREG_20261113.md`。
完整 3D bbox 来自 `modular_01_blue.dae` 的局部 AABB
（约 3.340 × 2.564 × 2.722 m），观测为最大蓝色连通块，
预测为 8 角点投影包围框；门限仍为 IoU ≥0.55。

| 视角 | 姿态尝试 | 接受姿态 | 可用目标帧 | IoU 中位 |
| --- | ---: | ---: | ---: | ---: |
| front_main | 8 | 8 | 24 | 0.634 |
| front_narrow | 8 | 8 | 24 | 0.637 |
| cal_high | 8 | 8 | 24 | 0.632 |
| cal_low | 8 | 8 | 24 | 0.638 |

- 总目标帧 **96/96**；拒绝原因计数为空；
- 每视角 ≥6/8、每站 ≥24 帧、每姿态 2/3 帧均满足；
- 目标可行性门判 **PASS**。

## 3. 九参数拟合诊断

目标边残差（4 边 × 0.5 权重）按预注册进入拟合；单站无站点留出。
结果 JSON：
`logs/m5_seg/proving_diagnostics/calibration_stage3b_s1_feasibility_20261113.json`

- 全拟合：`status=2`，`cost=7.84706`，`condition=32.56`；
- **贴边**：`fx_front_main`、`fx_front_narrow` 均到参数上界
  （上界为声明 `fx` 的 1.25×）；
- 视角留出：`cal_high` 中位 0.0963/最大 0.2777，
  `cal_low` 0.1653/3.3223，`front_main` 0.1320/0.4690，
  `front_narrow` 0.0829/0.3235；均不通过 0.05/0.10 m；
- `fx` ±5% 剖面：`cal_high` 0.62×、`cal_low` 0.97×、
  `front_main` 1.08×、`front_narrow` 1.39×；均 <2×；
- 目标边残差（已乘 0.5 权重）中位 **0.1540 m**、最大 0.3054 m；
  说明虽然整框 IoU 过门，完整 AABB 的四边位置与蓝色可见表面
  仍有系统性差异，目标残差主导并推动 `fx` 贴边。

判定：**`NOT_IDENTIFIED/bound`**。这不是目标门失败；目标门已通过。
失败点是“完整 AABB 边残差 + 地面线”仍不能识别 9 参数，且
目标 AABB 对可见蓝色表面的边偏差把 `fx` 推到边界。单站本身
也不能产生 `CALIBRATED_STAGE3`。

## 4. 影响与下一步

- Stage 3a 的 `UNKNOWN/target_not_usable` 保留；Stage 2c 的
  `NOT_IDENTIFIED/site_holdout` 不变；R-5 仍 `UNKNOWN`；
- 未启动四站确认；`training_qualified=false`；P4 未进入；
- 不降 0.55、不降 0.05/0.10/2×/5%/2 px/0.05 m；
- 若继续，下一份预注册应把目标观测明确为**可见面框**
  （只投影朝向相机的那一面，而非完整 AABB），并重新采集 S1；
  不能拿本批数据改判，也不能用 Stage 3a/3b 旧数据冒充。

## 5. 产物

- 采集：`logs/m5_seg/calibration_live/attempt_72m_i6m1/`
- 可行性/拟合 JSON：
  `logs/m5_seg/proving_diagnostics/calibration_stage3b_s1_feasibility_20261113.json`
- smoke pilot（非验收）：
  `logs/m5_seg/calibration_live/attempt_c7wkix9l/`（`INCOMPLETE`，
  12 帧）与更早的接线失败 `attempt_l699nshj`（保留，不删除）。
- 诊断图（只读，不进池）：`logs/m5_seg/proving_diagnostics/`
  下 `stage3b_*` 文件。

> 证据边界：本结果证明“蓝色静态靶面的完整 bbox 可以在 S1 达到
> IoU≥0.55”，不证明九参数已识别，也不证明相机不可标定。

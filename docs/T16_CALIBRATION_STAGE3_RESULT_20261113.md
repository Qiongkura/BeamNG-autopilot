# T16 独立物理标定 Stage 3 S1 可行性结果（2026-11-13）

> 状态：**S1 可行性已执行，判 `UNKNOWN/target_not_usable`。**
> 目标采集本身成功（96/96 帧带 `get_bbox()`），但预注册的蓝色目标框
> 测量门未通过；因此**未扩四站、未进入九参数拟合、未产生
> `CALIBRATED_STAGE3`**。判据未放宽。
>
> 预注册：`T16_CALIBRATION_STAGE3_PREREG_20261113.md`（含 §0 live 前
> 20 m → 35 m 修订）。

## 1. 输入与采集证据

- attempt：`logs/m5_seg/calibration_live/attempt_0ttarst8`
- 站点 S1；8 姿态 × 4 视角 × 3 帧 = **96 帧**；
- 视角：`front_main`、`front_narrow`、`cal_high`、`cal_low`；
- 目标：蓝色 `pickup`，`station_m=35`、`lateral_m=0`、`id=cal_target`；
- 采集结果：`EVIDENCE_READY`，`reasons=[]`，`saved=96`，
  `frame_count=96`，`engine_gone=true`，`ownership_verified=true`；
- 帧清单：96/96 帧 `target_present=true`，逐帧 SHA-256 清单由采集侧
  核对；`target_bbox` 为 `Vehicle.get_bbox()` 的 8 个世界角点；
- 环境读回：TOD `12:00:00`，`tod_matches=true`；`weather_after=None`
  （本次未独立读回 clear，只有 TOD 读回；这是采集环境记录的边界，
  不改变目标测量门的结果）。
- 代码：目标核心 `12bd88f`、场景 `c6d60c0`、采集 `0309680`、
  编排 `3027743`、拟合 `bb7987f`/`bcbd2ec`、测试 `46c0ea0`/
  `0115204`。

## 2. 预注册目标可行性门

预注册 §3.1/§4.2：每视角 ≥6/8 姿态、目标框 IoU 中位 ≥0.55、
每站 ≥24 个目标帧；每姿态/视角至少 2/3 帧通过。

### 2.1 每视角结果

| 视角 | 姿态尝试 | 接受姿态 | 可用目标帧 | 检出帧数 | IoU 中位 | IoU 范围 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| front_main | 8 | 0 | 0 | 18 | 0.319 | 0.309–0.356 |
| front_narrow | 8 | 0 | 0 | 24 | 0.321 | 0.296–0.347 |
| cal_high | 8 | 0 | 0 | 20 | 0.376 | 0.345–0.396 |
| cal_low | 8 | 0 | 0 | 18 | 0.306 | 0.292–0.347 |

- 检出帧合计 80/96；另外 16 帧蓝色掩码无目标（`no_target`，
  掩码不满足单块 ≥300 px 或没有蓝块），全部已记录；
- 没有任何姿态/视角达到 ≥2/3 帧通过，故所有 32 个目标样本
  都因 `insufficient_target_frames` 被拒绝；
- 通过 IoU 门的帧数为 **0**（80 个检出帧的 IoU 全部 <0.55）。

### 2.2 门计数

| 计数项 | 数值 |
| --- | ---: |
| 目标姿态/视角行 | 32 |
| 接受行 | 0 |
| 目标帧级 `target_iou` 拒绝 | 80 |
| 目标帧级 `no_target` 拒绝 | 16 |
| 姿态行 `insufficient_target_frames` 拒绝 | 32 |
| 每站可用目标帧 | 0（门要求 ≥24） |

预注册门判 **FAIL**：

- `S1:target_frames=0`
- `S1/front_main:poses=0`、`S1/front_narrow:poses=0`
- `S1/cal_high:poses=0`、`S1/cal_low:poses=0`
- 上述视角 `median_iou` 均低于 0.55（且没有接受行）。

## 3. 判定与原因

- 拟合入口按预注册“可行性门不通过 → 不进入拟合”执行：
  `full_fit.status=not_run_target_gate`、`target_fit=null`、
  `verdict={"verdict":"UNKNOWN","reason":"target_not_usable"}`；
- 这不是采集失败：96/96 帧都有引擎读回的 8 角点，目标车清晰可见；
- 失败点是**测量定义**：`predicted_bbox` 是完整 3D 包围盒的投影
  轮廓（含车轮/底盘及车身前后深度），`observed_bbox` 是最大饱和
  蓝色连通块（车身涂装）。两者整框 IoU 实测约 0.29–0.40，
  系统性低于预注册 0.55；
- 16 个 `no_target` 帧是蓝块面积/分割条件不满足，不是
  `get_bbox()` 缺失；这些帧同样未通过门；
- 因此本批数据**不能**用于目标边残差拟合，也不能用“IoU 看起来
  接近”事后放宽门限；不得用 Stage 2c 数据冒充 Stage 3。

## 4. 影响与下一步

- Stage 2c 的 `NOT_IDENTIFIED/site_holdout` 不变；R-5 仍 `UNKNOWN`；
  `training_qualified=false`；P4 未进入；
- 不启动 S1 之外的四站确认采集，不晋级模型，不写池/训练集；
- 若继续竖直目标路线，必须**另立预注册**，预先定义能与完整 3D
  包围盒达到 IoU≥0.55 的观测（例如大面积均匀蓝色靶面/可见面框），
  并重新做 S1 可行性；不能用本次 S1 帧补判为通过；
- 若新协议仍失败，结论是“该目标/测量协议不可用”，不是
  “相机不可标定”。

## 5. 产物

- 采集 attempt 与 96 帧：`logs/m5_seg/calibration_live/attempt_0ttarst8/`
- 可行性/拟合 JSON：
  `logs/m5_seg/proving_diagnostics/calibration_stage3_s1_feasibility_20261113.json`
- 诊断叠加图（只读诊断，不进池）：
  `logs/m5_seg/proving_diagnostics/stage3_s1_frame_*.png` 与
  `stage3_s1_raw_frame_*.png`

> 证据边界：本次结果只说明“当前蓝色车身/完整 3D bbox 的 IoU 门在
> S1 不可行”；不证明相机不可标定，也不改变任何历史 verdict。

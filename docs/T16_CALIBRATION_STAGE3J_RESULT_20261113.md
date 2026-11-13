# T16 独立物理标定 Stage 3j 实例色球体 smoke 结果（2026-11-13）

> 状态：**球体可见但未变蓝；`UNKNOWN/target_not_usable`。**
> 加载后 Lua 成功（`applied=true`、`response=ok`），4/4 帧中
> 2.6 m 球体正常渲染、位置/尺寸与预测一致，但呈白色/浅灰，
> 蓝色像素仍为 **0**。按预注册不跑 96 帧、不拟合。
>
> 数据边界：只使用全新 smoke attempt `attempt_cyid7j1p`；
> Stage 3a–3i 的帧没有进入本判断。smoke 帧只用于可见性/着色
> 归因，不进入目标门、拟合、profile 或留出。

## 1. 输入与采集证据

- attempt：`logs/m5_seg/calibration_live/attempt_cyid7j1p`
- 1 姿态：站点 18 m × 横向 0 × yaw 0；4 视角 × 1 帧 = **4 帧**；
- 目标：`uniform_blue_sphere_v1`，`kind=panel`、
  `station_m=35`、`lateral_m=0`、`yaw_deg=0`；
- 资产：`art/shapes/common/s_test_sphere_oct.dae`，
  DAE 单位厘米（半径 50 cm），`scale=(2.6,2.6,2.6)`，
  直径 2.6 m，材质 `m_arrow_floating`（含
  `"instanceDiffuse": true`）；
- 加载后 Lua：
  `obj.useInstanceRenderData = true;`
  `obj:setField('instanceColor', 0, '0 0 1 1')`；
- `probe.json` 的 `calibration_target_post_load`：
  `{"applied": true, "response": "ok"}`；
- 帧清单：`saved=4`、4 个帧文件均有 SHA-256、
  `frame_verification.valid=true`；
- 环境：`tod_after=12:00:00`、`tod_matches=true`；天气读回
  `null`；
- 清理：`engine_gone=true`、`ownership_verified=true`；
- `attempt_result.json` 的 `status=INCOMPLETE`，原因
  `insufficient_or_unknown_frames`（smoke 4 帧 < 采集门 20 帧），
  不是帧丢失或哈希失败。

## 2. smoke 判据（失败）

预注册通过条件：至少 **3/4** 帧的最大蓝色连通区 ≥300 px。

| 视角 | 蓝色像素 | 最大连通区 | 预测框 u 范围 | 预测框 v 范围 |
| --- | ---: | ---: | ---: | ---: |
| front_main | 0 | 不存在 | 239.5–297.6 | 168.0–225.9 |
| front_narrow | 0 | 不存在 | 210.4–327.7 | 133.9–250.9 |
| cal_high | 0 | 不存在 | 239.2–297.8 | 152.4–210.2 |
| cal_low | 0 | 不存在 | 236.6–300.5 | 128.6–192.4 |

- 通过帧数 **0/4**；最大蓝色连通区 **0**；
- 判定：**`UNKNOWN/target_not_usable`**。

## 3. 诊断：球体可见，实例色仍不生效

- 抽检帧预测框内是一个**白色/浅灰色多面球体**，轮廓、大小与
  预测球体一致；对象已生成、DAE 厘米单位与场景缩放正确：
  - `logs/m5_seg/proving_diagnostics/stage3j_smoke_front_main_pred_crop4x.png`
  - 其余 3 视角同批裁剪（`stage3j_smoke_*_pred_crop4x.png`）；
- `probe.json` 证明后置 Lua 已执行且找到对象（`applied=true`、
  `response=ok`），因此不是对象名/加载时序/缩放问题；
- 材质 `m_arrow_floating` 的 JSON 确有 `"instanceDiffuse": true`，
  但同时有 `"emissive": true`、`emissiveFactor=[1,1,1]`、
  `glowFactor=[1,1,1]`、`translucent=true`；渲染结果是自发光
  白色，实例色没有把它变成蓝色。该材质的 emissive 项压过了
  instanceDiffuse，或该 TSStatic 路径只对部分材质阶段生效；
- 结合 Stage 3i：`m_plaster_worn_01` 无 `instanceDiffuse` →
  灰色；`m_arrow_floating` 有 `instanceDiffuse` 但 emissive →
  白色。两者都说明“自带资产 + 加载后 instanceColor”在当前
  场景路径下**不能稳定产生蓝色观测**。

## 4. 影响与停止条件

- 本次不产生拟合结论；未跑 96 帧、未进入目标门/拟合、未扩
  四站、未产生 `CALIBRATED_STAGE3`；
- Stage 3a–3i 的 verdict 全部保留；R-5 仍 `UNKNOWN`；
  `training_qualified=false`；P4 未进入；
- 不降 0.55，不降 0.05/0.10/2×/5%/2 px/0.05 m，不挑帧，不用
  旧帧补判，不复用 `attempt_cyid7j1p` 调参；
- **停止条件已触发**：按 Stage 3i/3j 预注册，带
  `instanceDiffuse` 的材质仍不能产生稳定蓝色观测；“自带资产 +
  实例色”路径在当前场景接线下不可行。继续换自带资产只会重复
  同一材质限制，不再消耗采集；
- 后续必须由用户/新预注册决定以下方向之一：
  1. **授权新增本地 DAE/材质**（当前未授权）：固定 SHA、尺寸、
     颜色与场景接线，再执行 smoke；
  2. **改用不依赖颜色的观测**：例如用一个已知几何的灰色靶面，
     以目标/无目标差分或轮廓提取得到掩码；这需要新的观测
     预注册，且 0.55 仍不放宽；
  3. **改用车辆蓝色涂装网格**：以车身漆面材质预测蓝色区域，
     而不是完整 bbox；需要车辆 DAE/材质解析与新的预注册；
- 任一方向都必须先 smoke、再 96 帧，不得直接扩四站。

## 5. 产物与代码

- smoke attempt：`logs/m5_seg/calibration_live/attempt_cyid7j1p/`
  （保留；`status=INCOMPLETE`，4/4 帧哈希核对通过）
- 诊断帧与裁剪：见 §3；
- 代码：
  - `6023fab`：Stage 3j 自带实例色球体与 DAE 单位换算
  - `292eae9`：加载后设置实例色接线
- 预注册：`T16_CALIBRATION_STAGE3J_PREREG_20261113.md`

> 证据边界：本结果证明“`m_arrow_floating` 的 emissive 球体在
> 后置实例色下仍是白色”，不证明实例色机制整体不可用，也不
> 证明相机不可标定。失败 attempt、帧清单和诊断帧均保留，不
> 删除、不覆盖。

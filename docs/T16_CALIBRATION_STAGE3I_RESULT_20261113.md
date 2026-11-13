# T16 独立物理标定 Stage 3i 后置实例色 smoke 结果（2026-11-13）

> 状态：**对象可见，但实例色未生效；`UNKNOWN/target_not_usable`。**
> 加载后 Lua 成功找到对象并返回 `ok`，4/4 帧中立方体**渲染出来
> 了**、尺寸和位置与预测框一致，但呈深灰色而不是蓝色；蓝色像素
> 仍为 **0**。按预注册不跑 96 帧、不拟合。
>
> 数据边界：只使用全新 smoke attempt `attempt_nrp0pt9m`；
> Stage 3a–3h 的帧没有进入本判断。smoke 帧只用于可见性/着色
> 归因，不进入目标门、拟合、profile 或留出。

## 1. 输入与采集证据

- attempt：`logs/m5_seg/calibration_live/attempt_nrp0pt9m`
- 1 姿态：站点 18 m × 横向 0 × yaw 0；4 视角 × 1 帧 = **4 帧**；
- 目标：`uniform_blue_panel_v3`，`kind=panel`、
  `station_m=35`、`lateral_m=0`、`yaw_deg=0`；
- 资产：`art/shapes/common/s_BAT_test_cube.dae`，
  `scale=(1.6,0.2,1.3)`，**创建时不传**实例色；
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
| front_main | 0 | 不存在 | 235.3–301.6 | 169.6–223.4 |
| front_narrow | 0 | 不存在 | 201.9–336.0 | 137.1–245.7 |
| cal_high | 0 | 不存在 | 235.0–301.9 | 152.7–206.5 |
| cal_low | 0 | 不存在 | 232.2–304.8 | 131.7–190.5 |

- 通过帧数 **0/4**；最大蓝色连通区 **0**；
- 判定：**`UNKNOWN/target_not_usable`**。

## 3. 诊断：对象可见，材质不消费实例色

- 抽检帧预测框内是一个**深灰色矩形**，宽高与缩放后的
  `s_BAT_test_cube` 顶面/正面投影一致；对象已生成、缩放正确、
  位置正确：
  - `logs/m5_seg/proving_diagnostics/stage3i_smoke_front_main_pred_crop4x.png`
  - 其余 3 视角同批裁剪（`stage3i_smoke_*_pred_crop4x.png`）；
- `probe.json` 证明后置 Lua 已执行且找到对象（`applied=true`、
  `response=ok`），因此不是“对象名错误/对象不存在”；
- 材质检查：`s_BAT_test_cube` 使用
  `art/shapes/objects/m_plaster_worn_01/main.materials.json` 的
  `m_plaster_worn_01`，其定义**没有** `"instanceDiffuse": true`；
  该标志才是材质消费 `instanceColor` 的条件。游戏内
  `assetBrowser.lua`/`trafficSignals.lua` 能着色，是因为它们使用
  的材质带 `instanceDiffuse`（例如 `m_arrow_floating`、
  `instanced_trafficlight`）；
- 因此本批失败点是**材质能力**，不是后置接线、对象可见性或
  缩放。创建选项路径（Stage 3f/3g/3h）与后置设置路径
  （Stage 3i）现在都已分离：前者让对象消失，后者对象可见但
  不染色。

## 4. 影响与下一步

- 本次不产生拟合结论；未跑 96 帧、未进入目标门/拟合、未扩
  四站、未产生 `CALIBRATED_STAGE3`；
- Stage 3a–3h 的 verdict 全部保留；R-5 仍 `UNKNOWN`；
  `training_qualified=false`；P4 未进入；
- 不降 0.55，不降 0.05/0.10/2×/5%/2 px/0.05 m，不挑帧，不用
  旧帧补判，不复用 `attempt_nrp0pt9m` 调参；
- 若继续，下一份预注册应改用**自带且材质带 `instanceDiffuse`**
  的已知几何，例如 `s_test_sphere_oct.dae`（或
  `s_test_cylinder`/`s_test_capsule`，需处理 DAE 厘米单位与
  轴向），继续用加载后 `setField` 设置蓝色；先做 4 帧 smoke，
  ≥3/4 帧蓝色连通区 ≥300 px 才允许讨论 96 帧；
- 若带 `instanceDiffuse` 的材质仍不能产生稳定蓝色观测，则应
  停止“自带资产 + 实例色”路径，重新决定是否新增本地 DAE/
  材质（当前未授权），或改用不依赖实例色的已知高度几何激励；
- 无论哪种结果，都不得把“对象可见”当成“目标门通过”。

## 5. 产物与代码

- smoke attempt：`logs/m5_seg/calibration_live/attempt_nrp0pt9m/`
  （保留；`status=INCOMPLETE`，4/4 帧哈希核对通过）
- 诊断帧与裁剪：见 §3；
- 代码：
  - `292eae9`：Stage 3i 加载后设置实例色接线
  - `d398bde`：Stage 3h 预注册（前置归因）
  - `f58abff`：Stage 3h 资产
- 预注册：`T16_CALIBRATION_STAGE3I_PREREG_20261113.md`

> 证据边界：本结果证明“后置 `setField` 能让对象渲染，但
> `m_plaster_worn_01` 不消费实例色”，不证明实例色机制整体
> 不可用，也不证明相机不可标定。失败 attempt、帧清单和诊断帧
> 均保留，不删除、不覆盖。

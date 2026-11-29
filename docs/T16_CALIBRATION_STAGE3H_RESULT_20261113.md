# T16 独立物理标定 Stage 3h 实例色归因 smoke 结果（2026-11-13）

> 状态：**smoke 失败；`INSTANCE_COLOR_NOT_VISIBLE`。**
> 在已知可见的 `modular_01_blue` 上只增加
> `instanceColor="0 0 1 1"` + `useInstanceRenderData=true`，
> 单位缩放、同一姿态/光照/视角下，4/4 帧蓝色像素为 **0**，
> 预测框内也看不到容器。按预注册判
> **`UNKNOWN/target_not_usable`**，不跑 96 帧、不拟合。
>
> 数据边界：只使用全新 smoke attempt `attempt_ueoxx7g_`；
> Stage 3a–3g 的帧没有进入本判断。smoke 帧只用于可见性归因，
> 不进入目标门、拟合、profile 或留出。

## 1. 输入与采集证据

- attempt：`logs/m5_seg/calibration_live/attempt_ueoxx7g_`
- 1 姿态：站点 18 m × 横向 0 × yaw 0；4 视角 × 1 帧 = **4 帧**；
- 目标：`modular_01_blue_instance`，`kind=panel`、
  `station_m=35`、`lateral_m=0`、`yaw_deg=0`；
- 资产：`art/shapes/objects/modular_container/modular_01_blue.dae`
  （与 Stage 3d/3e 同一 DAE，同一 SHA-256、同一几何、同一 AABB），
  **不设置缩放**（默认 `(1,1,1)`），仅增加
  `instanceColor="0 0 1 1"`、`useInstanceRenderData=true`；
- 帧清单：`saved=4`，4 个帧文件均有 SHA-256，
  `frame_verification.valid=true`；
- 环境：`tod_after=12:00:00`、`tod_matches=true`；天气读回
  `null`；
- 清理：`engine_gone=true`、`ownership_verified=true`；
- `attempt_result.json` 的 `status=INCOMPLETE`，原因
  `insufficient_or_unknown_frames`——smoke 只有 4 帧，低于采集
  侧 `EVIDENCE_READY` 的 20 帧最低值；这是 smoke 设计与采集门
  的最低帧数不一致，不是帧丢失或哈希失败。

## 2. smoke 判据（失败）

预注册通过条件：至少 **3/4** 帧的最大蓝色连通区 ≥300 px。

| 视角 | 蓝色像素 | 最大连通区 | 预测框 u 范围 | 预测框 v 范围 |
| --- | ---: | ---: | ---: | ---: |
| front_main | 0 | 不存在 | 231.3–305.8 | 165.3–225.9 |
| front_narrow | 0 | 不存在 | 193.8–344.4 | 128.5–250.8 |
| cal_high | 0 | 不存在 | 230.9–306.2 | 149.7–210.2 |
| cal_low | 0 | 不存在 | 227.5–309.6 | 125.6–192.4 |

- 通过帧数 **0/4**（要求 ≥3/4）；最大蓝色连通区 **0**；
- 预测框由未缩放 AABB 的 8 角点按声明视角投影得到，宽约
  74–151 px、高约 61–122 px，足以形成可见目标；
- 判定：**`INSTANCE_COLOR_NOT_VISIBLE`**，并按预注册判
  **`UNKNOWN/target_not_usable`**。

## 3. 诊断：实例色选项使已知可见对象消失

- 抽检帧中只有道路、车道线和天空；预测框内看不到容器：
  - `logs/m5_seg/proving_diagnostics/stage3h_smoke_front_main_pred_crop4x.png`
  - `logs/m5_seg/proving_diagnostics/stage3h_smoke_front_narrow_pred_crop4x.png`
  - `logs/m5_seg/proving_diagnostics/stage3h_smoke_cal_high_pred_crop4x.png`
  - `logs/m5_seg/proving_diagnostics/stage3h_smoke_cal_low_pred_crop4x.png`
- 同一资产、同一 DAE、同一单位缩放、同一朝向/位置/光照在
  Stage 3d/3e 中是**可见的**（96/96 帧有蓝色连通区）；本批唯一
  差异是 `instanceColor` + `useInstanceRenderData` 作为
  `ScenarioObject` 的创建选项；
- 因而可以排除“立方体资产本身不可渲染”和“非单位缩放导致
  不可见”两个解释：这两个因素在本批都没有出现，对象仍消失；
- 结论：**`instanceColor`/`useInstanceRenderData` 作为 TSStatic
  场景创建选项，会使该对象不渲染/不出现**。游戏内既有代码
  （`assetBrowser.lua`、`trafficSignals.lua`）是在对象创建后
  设置 `obj.useInstanceRenderData = true`，再用
  `obj:setField('instanceColor', 0, ...)` 赋值，而不是把
  `instanceColor` 放进创建选项。

本批只证明“创建选项接线不可用”，不证明实例色机制本身不可用；
后置 `setField` 路径尚未验证。

## 4. 影响与下一步

- 本次不产生拟合结论；未跑 96 帧、未进入目标门/拟合、未扩
  四站、未产生 `CALIBRATED_STAGE3`；
- Stage 3a `UNKNOWN/target_not_usable`、Stage 3b
  `NOT_IDENTIFIED/bound`、Stage 2c `NOT_IDENTIFIED/site_holdout`、
  Stage 3c/3d/3e/3f `UNKNOWN/target_not_usable`、Stage 3g
  `UNKNOWN/target_not_usable` 均保留；
- R-5 仍 `UNKNOWN`；`training_qualified=false`；P4 未进入；
- 不降 0.55，不降 0.05/0.10/2×/5%/2 px/0.05 m，不挑帧，不用
  旧帧补判，不复用 `attempt_ueoxx7g_` 调参；
- 若继续，下一份预注册应验证**后置设置**路径：
  1. 用 `s_BAT_test_cube`（或 `modular_01_blue`）作为对象，
     创建时**不传** `instanceColor`/`useInstanceRenderData`；
  2. 场景加载后执行游戏内同款 Lua：
     `obj.useInstanceRenderData = true;`
     `obj:setField('instanceColor', 0, '0 0 1 1')`；
  3. 先做 4 帧 smoke，≥3/4 帧蓝色连通区 ≥300 px 才允许讨论
     96 帧；smoke 失败则判 `UNKNOWN/target_not_usable`；
- 该路径仍只用 BeamNG 自带资产/机制，不新增外部 DAE/材质；
  若后置设置仍不可见，才需要重新决定是否新增本地资产或改用
  其它已知高度几何激励（当前未授权）。

## 5. 产物与代码

- smoke attempt：`logs/m5_seg/calibration_live/attempt_ueoxx7g_/`
  （保留；`status=INCOMPLETE`，4/4 帧哈希核对通过）
- 诊断帧与裁剪：见 §3；
- 代码：
  - `f58abff`：Stage 3h 已知可见容器 + 实例色归因资产
  - `d398bde`：Stage 3h 预注册
- 预注册：`T16_CALIBRATION_STAGE3H_PREREG_20261113.md`

> 证据边界：本结果证明“把实例色作为场景创建选项会让已知
> 可见的容器消失”，不证明实例色机制本身不可用，也不证明相机
> 不可标定。失败 attempt、帧清单和诊断帧均保留，不删除、
> 不覆盖。

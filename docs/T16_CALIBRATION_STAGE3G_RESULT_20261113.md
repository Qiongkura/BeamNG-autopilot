# T16 独立物理标定 Stage 3g 资产 smoke 结果（2026-11-13）

> 状态：**smoke 失败；`UNKNOWN/target_not_usable`。** 全新 4 帧
> smoke attempt `attempt_r74j5mj1` 中，4/4 帧蓝色像素为 **0**，
> 最大蓝色连通区不存在；在声明 bbox 的预测位置也看不到立方体。
> 按预注册不跑满 96 帧、不进入拟合、不扩四站，0.55 与
> 0.05/0.10/2×/5%/2 px/0.05 m 均未放宽。
>
> 数据边界：本结果只使用 **Stage 3g smoke attempt**
> `attempt_r74j5mj1`；Stage 3a–3f 的帧没有进入本判断。smoke 帧
> 按预注册只用于资产可见性，不进入目标门、拟合、profile 或留出。

## 1. 输入与采集证据

- attempt：`logs/m5_seg/calibration_live/attempt_r74j5mj1`
- 1 姿态：站点 18 m × 横向 0 × yaw 0；4 视角 × 1 帧 = **4 帧**；
- 目标：`uniform_blue_panel_v2`，`kind=panel`、`station_m=35`、
  `lateral_m=0`、`yaw_deg=0`；
- 资产：`art/shapes/common/s_BAT_test_cube.dae`，
  `scale=(1.6,0.2,1.3)`，`instanceColor="0 0 1 1"`，
  `useInstanceRenderData=true`；
- 帧清单：`probe.json` 记录 `saved=4`、4 个帧文件各有 SHA-256；
  `attempt_result.json` 的 `frame_verification.valid=true`（4/4
  声明与磁盘一致）；
- 环境：`tod_after=12:00:00`、`tod_matches=true`；天气读回仍为
  `null`，记为“未独立读回 clear”；
- 清理：`engine_gone=true`、`engine_cleanup_ok=true`、
  `engine_sweep_ok=true`、`ownership_verified=true`；
- `attempt_result.json` 的 `status=INCOMPLETE`，原因
  `insufficient_or_unknown_frames`：采集侧 `EVIDENCE_READY`
  的最低帧数是 20，而本 smoke 按预注册只有 4 帧；这是 smoke
  设计与采集门的最低帧数不一致，不是帧丢失或哈希失败（4/4 帧
  均通过清单核对）。

## 2. smoke 判据（失败）

预注册通过条件（固定、不看 IoU）：至少 **3/4** 帧的最大蓝色
连通区 ≥300 px。

| 视角 | 蓝色像素 | 最大连通区 | 预测框 u 范围 | 预测框 v 范围 |
| --- | ---: | ---: | ---: | ---: |
| front_main | 0 | 不存在 | 235.3–301.7 | 169.6–223.4 |
| front_narrow | 0 | 不存在 | 202.0–336.0 | 137.1–245.7 |
| cal_high | 0 | 不存在 | 235.0–302.0 | 152.8–206.5 |
| cal_low | 0 | 不存在 | 232.3–304.8 | 131.7–190.5 |

- 通过帧数 **0/4**（要求 ≥3/4）；最大蓝色连通区 **0**（要求
  ≥300 px）；
- 预测框由缩放后 AABB 的 8 角点按声明视角（名义 `fx`、`cx`、
  `cy`）投影得到，宽约 66–134 px、高约 54–109 px，足以在
  403×536 帧中形成可见目标；
- 判定：**`UNKNOWN/target_not_usable`**；按预注册不跑满 96 帧。

## 3. 诊断：目标没有以可见方式出现

- 保存的抽检帧中只有道路、车道线和天空；在预测框内也**看不到
  立方体**，不只是“颜色不是蓝色”：
  - `logs/m5_seg/proving_diagnostics/stage3g_smoke_frame_000_front_main_00.png`
  - `logs/m5_seg/proving_diagnostics/stage3g_smoke_front_main_pred_crop4x.png`
  - `logs/m5_seg/proving_diagnostics/stage3g_smoke_front_narrow_pred_crop4x.png`
  - `logs/m5_seg/proving_diagnostics/stage3g_smoke_cal_high_pred_crop4x.png`
  - `logs/m5_seg/proving_diagnostics/stage3g_smoke_cal_low_pred_crop4x.png`
- 资产侧检查正常：DAE SHA-256 与预注册一致
  （`6f4118f1…d0a6`），`visual_scene` 下存在
  `instance_geometry`，几何 `geom-s_BAT_test_cube` 12 个三角面，
  材质 `m_plaster_worn_01`，`primary_visibility=1`；
- 因此失败点不在“DAE 缺失/损坏”或“相机投影”，而在
  **场景对象/资产渲染**：对象要么没有生成，要么生成了但不可见/
  不在预测位置。

与 Stage 3d/3e 的可见靶面（`modular_01_blue`）相比，Stage 3f/
3g 新引入了两个因素：

1. **非单位 `scale`**：Stage 3d/3e 使用默认 `(1,1,1)`，本次使用
   `(1.6,0.2,1.3)`；场景中既有的 TSStatic 结构也都是单位缩放；
2. **`instanceColor` + `useInstanceRenderData`**：游戏内既有代码
   通常在对象创建后用 `setField('instanceColor', 0, ...)` 设置，
   而不是把 `instanceColor` 当作创建选项；该组合是否被本场景
   的 TSStatic 创建路径接受，尚未验证。

本批不能区分“非单位缩放导致对象未创建”“实例色选项导致创建
失败”和“资产朝向/背面剔除导致不可见”三者；Stage 3f 的
`cube_1m.dae` 与 Stage 3g 的 `s_BAT_test_cube.dae` 是不同资产，
但都同时带有缩放与实例色，故只能确认“该组合在当前场景不可用”。

## 4. 影响与下一步

- 本次不产生新的拟合结论；未跑 96 帧、未进入目标门/拟合、
  未扩四站、未产生 `CALIBRATED_STAGE3`；
- Stage 3a `UNKNOWN/target_not_usable`、Stage 3b
  `NOT_IDENTIFIED/bound`、Stage 2c `NOT_IDENTIFIED/site_holdout`、
  Stage 3c/3d/3e `UNKNOWN/target_not_usable`、Stage 3f
  `UNKNOWN/target_not_usable` 均保留；
- R-5 仍 `UNKNOWN`；`training_qualified=false`；P4 未进入；
- 不降 0.55，不降 0.05/0.10/2×/5%/2 px/0.05 m，不挑帧，不用
  旧帧补判，不复用 `attempt_r74j5mj1` 调参；
- “自带 cube + 实例蓝色”路径按当前场景接线**不可行**。若继续，
  必须先另立预注册，并在**smoke 层**逐项隔离：
  1. 单位缩放、无实例色：确认 `s_BAT_test_cube` 本身是否可见；
  2. 单位缩放、有实例色：确认实例色选项是否单独破坏对象；
  3. 非单位缩放、无实例色：确认缩放是否是破坏因素；
  只有某个变体能稳定产生蓝色连通区后，才允许讨论 96 帧与门限；
  这些变体仍只用于可见性诊断，不进入目标门/拟合；
- 或者，若用户授权新增**本地 DAE/材质**（当前未授权），应在新
  预注册中固定资产 SHA、尺寸、颜色和场景接线，再执行 smoke；
- 若上述路径都不可行，应重新考虑“独立已知高度几何激励”的
  观测定义（仍不得降低目标门与拟合门）。

## 5. 产物与代码

- smoke attempt：`logs/m5_seg/calibration_live/attempt_r74j5mj1/`
  （保留；`status=INCOMPLETE`，4/4 帧哈希核对通过）
- 诊断帧与裁剪：见 §3；
- 代码：
  - `a8f7c38`：Stage 3g `s_BAT_test_cube` 资产与缩放网格
  - `f203905`：均匀蓝色立方靶面资产与缩放网格
  - `11d7038`：靶面场景传递缩放与实例蓝色
  - `d623c2f`：目标门元数据跟随所加载靶面网格
- 预注册：`T16_CALIBRATION_STAGE3G_PREREG_20261113.md`

> 证据边界：本结果证明“`s_BAT_test_cube.dae` 在当前
> `scale=(1.6,0.2,1.3)` + `instanceColor` 场景接线中没有产生
> 可见目标，smoke 0/4 通过”，不证明均匀蓝色靶面不可行，也不
> 证明相机不可标定。失败 attempt、帧清单和诊断帧均保留，不
> 删除、不覆盖。

# T16 独立物理标定 Stage 3d S1 可行性结果（2026-11-13）

> 状态：**采集 `EVIDENCE_READY`；目标门 `UNKNOWN/target_not_usable`。**
> 96 帧全部 `target_present`，但网格蓝色材质掩码与观测蓝色连通区
> 的 IoU 只有 **0.044–0.108**（中位 0.076）；每视角接受姿态
> **0/8**、总可用目标帧 **0/24**。**未进入拟合、未扩四站、
> 未产生 `CALIBRATED_STAGE3`；0.55 未放宽。**
>
> 数据边界：本结果使用**全新 attempt** `attempt_mz5n_pcx`；
> Stage 3a（`attempt_0ttarst8`）、Stage 3b（`attempt_72m_i6m1`）、
> Stage 3c（`attempt_54jon60x`）的帧均未进入本次目标门、拟合、
> profile 或留出判定。

## 1. 输入与采集证据

- attempt：`logs/m5_seg/calibration_live/attempt_mz5n_pcx`
- 站点 S1；8 姿态 × 4 视角 × 3 帧 = **96 帧**；全新 attempt；
- 姿态：站点 8/10/14/18/22/26 m × 横向 0 × yaw 0，
  加 18 m × 横向 ±2 m × yaw 0（去重 8 个）；
- 目标：`modular_01_blue` 静态容器，
  `station_m=35`、`lateral_m=0`、`kind=panel`、`yaw_deg=-90`；
  manifest 与场景读回一致；
- 采集结果：`status=EVIDENCE_READY`、`reasons=[]`、`frame_count=96`、
  `saved=96`、`engine_gone=true`、`ownership_verified=true`；
- 96/96 帧 `target_present=true`；角色 `front_main`、
  `front_narrow`、`cal_high`、`cal_low`；
- 环境：TOD 读回 `12:00:00`、`tod_matches=true`；
  `weather_after=null`（天气未独立读回，沿用既有边界）；
- 采集前后均无 BeamNG 进程残留。

## 2. 网格与目标门（失败）

预注册：`T16_CALIBRATION_STAGE3D_PREREG_20261113.md`。

网格：`content/art_shapes.zip` 内
`art/shapes/objects/modular_container/modular_01_blue.dae`；
SHA-256 校验通过（`62cb911e…e562ff`）。只解析
`Mesh_3424-mesh`、`Mesh_3981-mesh`，共 **664** 个三角面；材质
`si_metal_roof-material` 共 **20** 个面。网格局部 AABB 与预注册
AABB 一致（各轴差 ≤5e-6 m）。每帧按目标 8 角点定位、按声明相机
中心背面剔除，并以逐像素最近深度决定蓝色片元；代表帧可见三角面
300/322 个，其中蓝色片元 4/8 个。

| 视角 | 姿态尝试 | 接受姿态 | 可用目标帧 | IoU 中位 |
| --- | ---: | ---: | ---: | ---: |
| front_main | 8 | 0 | 0 | — |
| front_narrow | 8 | 0 | 0 | — |
| cal_high | 8 | 0 | 0 | — |
| cal_low | 8 | 0 | 0 | — |

- 总可用目标帧 **0**（要求每站 ≥24）；
- 每视角接受姿态 **0/8**（要求每视角 ≥6/8）；
- 拒绝计数：`no_target=47`、`target_iou=49`、
  `insufficient_target_frames=32`；
- 进入 IoU 计算的 49 帧全部低于 0.55：
  - `front_main` 6 帧：0.0499–0.0776，中位 0.0714；
  - `front_narrow` 24 帧：0.0465–0.1079，中位 0.0756；
  - `cal_high` 6 帧：0.0437–0.0680，中位 0.0557；
  - `cal_low` 13 帧：0.0679–0.0883，中位 0.0807；
- 预测蓝色面积 **3300–63065 px**，同批观测蓝色面积
  **312–3016 px**；`no_target` 的 47 帧蓝色最大连通区均
  `<300 px`；
- 判定：**`UNKNOWN/target_not_usable`**，不进入拟合。

## 3. 诊断：几何正确，颜色观测不成立

代表帧 `frame_005_front_narrow_00`（26 m 站点，距靶面约 9 m）：

- 红色预测轮廓（网格蓝色材质 + 深度遮挡）与画面中容器端面
  外轮廓对齐，预测框 `u=148–390`、`v=69–330`；实际容器端面
  在画面中约 `u=140–400`，说明**目标定位、旋转、网格缩放与投影
  方向没有反过来或整体错位**；
- 绿色观测轮廓（最大蓝色连通区）只覆盖端面右下角一小块
  （`u=339–382`、`v=190–298`，2932 px），即被阳光照亮的高光
  区域；端面大部分是深色波纹钢板，预注册 HSV 蓝色门限
  （`H=95–135`）无法把这些暗部识别为蓝色；
- `yaw=-90` 把容器较窄的波纹端面转向相机，且该面处于背光侧；
  Stage 3c 的 `yaw=0` 朝向的是较宽、受光的侧面，因此旧批
  观测蓝色面积可达 2895 px，本批同距离只有几百像素。

> 这不是“网格材质模型又比 AABB 差”的结论。网格轮廓与渲染目标
> 一致；失败点是**该朝向下蓝色涂装的可见颜色响应不足**，使
> 观测掩码退化为高光小块或完全 `<300 px`。AABB/网格两种预测都
> 无法与这个退化的观测达到 0.55。

诊断图（只读，不进池）：
`logs/m5_seg/proving_diagnostics/stage3d_overlay_frame_005_front_narrow_00.png`
（红=网格蓝色材质预测轮廓，绿=观测蓝色轮廓）；
`.../stage3d_overlay_frame_006_front_narrow_00.png`；原始帧
`.../stage3d_diag_frame_003_front_main_00.png` 等。

## 4. 影响与下一步

- Stage 3a `UNKNOWN/target_not_usable`、Stage 3b
  `NOT_IDENTIFIED/bound`、Stage 2c `NOT_IDENTIFIED/site_holdout`、
  Stage 3c `UNKNOWN/target_not_usable` 均保留；
- 本次不产生新的拟合结论；`full_fit.status=not_run_target_gate`、
  `target_fit=null`；
- 未扩四站、未产生 `CALIBRATED_STAGE3`；
- R-5 仍 `UNKNOWN`；`training_qualified=false`；P4 未进入；
- 不降 0.55，不降 0.05/0.10/2×/5%/2 px/0.05 m，不挑帧，
  不用 Stage 3a/3b/3c 帧补判，不复用 `attempt_mz5n_pcx` 调参；
- 若继续，下一份预注册应把**目标朝向**改回受光侧面（Stage 3c
  的 `yaw=0` 朝向），保持网格蓝色材质观测与全部门限不变，并
  重新采集 S1；这需要新的预注册和新 attempt，不能把本批
  `yaw=-90` 的失败解释为“网格观测不可行”；
- 另一条独立路线是重新设计靶面（蓝色覆盖完整可见面），同样
  需要新预注册；两条路线都不改变相机不可标定这一结论边界。

## 5. 产物与代码

- 采集：`logs/m5_seg/calibration_live/attempt_mz5n_pcx/`（保留）
- 目标门/拟合 JSON：
  `logs/m5_seg/proving_diagnostics/calibration_stage3d_s1_feasibility_20261113.json`
  （`target_fit=null`、`full_fit.status=not_run_target_gate`）
- 诊断图：
  `logs/m5_seg/proving_diagnostics/stage3d_overlay_frame_005_front_narrow_00.png`、
  `stage3d_overlay_frame_006_front_narrow_00.png`、
  `stage3d_diag_frame_*.png`
- 代码：
  - `83b551d`：网格蓝色材质可见面与深度遮挡
  - `4db0edb`：采集/探针目标 yaw 接线
  - `6b59eb7`：网格材质目标门与拟合接线
- 合成测试：材质分类、背面剔除、z-buffer 遮挡、蓝色侧壁/顶面
  区分、DAE SHA 校验、mesh 目标门 2/3/6/8/24、目标 yaw 透传；
  定向 46 项与 T16 regression PASS。

> 证据边界：本结果证明“在 `yaw=-90` 朝向下，预注册蓝色颜色观测
> 无法与网格蓝色材质掩码达到 0.55”，不证明相机不可标定，也不
> 证明网格材质观测在受光朝向下不可用。失败 attempt、帧清单和
> 诊断图均保留，不删除、不覆盖。

# T16 独立物理标定 Stage 3b 预注册：蓝色静态靶面（2026-11-13）

> 状态：**预注册，先于 Stage 3b live。** 本文只定义新的**目标观测**，
> 不改变 0.05/0.10/2×/5%/2 px/0.05 m 判据，也不复用 Stage 3a 的
> S1 数据做通过判定。Stage 3a 的 `UNKNOWN/target_not_usable` 保留。
>
> **执行记录（2026-11-13）**：S1 96 帧
> `attempt_72m_i6m1` 为 `EVIDENCE_READY`，目标门 **PASS**
> （8/8 姿态/视角，IoU 中位 0.632–0.638，96/96 目标帧）；
> 九参数单站拟合判 **`NOT_IDENTIFIED/bound`**（`front_main`/
> `front_narrow` 的 `fx` 触上界，目标边残差中位 0.1540 m），
> 未扩四站。见 `T16_CALIBRATION_STAGE3B_RESULT_20261113.md`。

## 1. 为什么另立 Stage 3b

Stage 3a 用蓝色 `pickup` 的**完整车辆 bbox** 与**蓝色车身掩码**比较：
车辆 bbox 包含后视镜、车轮、底盘和前后深度，蓝色掩码只覆盖车身，
整框 IoU 实测 0.292–0.396，0 个姿态通过预注册 0.55 门。失败点是
“完整 3D bbox 的可见表面对不上蓝色涂装”，不是目标不可见或采集失败。

Stage 3b 改为使用**本身就是蓝色、且完整 bbox 近似其可见表面**的
静态内置靶面：BeamNG 自带 `modular_01_blue.dae` 模块化容器。
它没有车轮/后视镜/驾驶舱，完整 3D bbox 与蓝色表面一致；仍然用
**完整 8 角点投影 vs 最大蓝色连通块**，IoU 门仍为 **0.55**。

## 2. 靶面定义

### 2.1 资产与几何

- 资产：`art/shapes/objects/modular_container/modular_01_blue.dae`
  （BeamNG.tech 自带，不引入域外资产）；
- 从该 DAE 的位置源读取的局部 AABB：
  - min = `(-1.670008, -1.281938, -0.07112306)` m
  - max = `( 1.670004,  1.282496,  2.650644)` m
  - 尺寸约 **3.340 × 2.564 × 2.722 m**；
- 靶面为静止 `TSStatic`，不参与物理、不移动、无车轮；
- 局部 x 轴沿道路方向，局部 z=min 落在站点地面；
- 世界 8 角点由 `m5_vertical_target.panel_pose/panel_corners` 生成，
  顺序与 `TARGET_BBOX_ORDER` 一致（front/rear × left/right × bottom/top）。

### 2.2 已知与未知

- **已知**：靶面资产 AABB、世界位姿、8 角点；同一 attempt 内静止；
- **未知/待拟合**：每视角 `fx_v/cx_v`、共享 `gz_off`（仍是 9 参数）；
- 不使用人工标注或车型尺寸表；AABB 来自资产网格，不是拟合残差。

## 3. 采集设计（S1 可行性）

- 站点 S1；靶面在站点前 **35 m**、横向 0、yaw 0；
- 4 视角：`front_main`、`front_narrow`、`cal_high`、`cal_low`；
- 8 姿态：站点 8/10/14/18/22/26 m × 横向 0 × yaw 0，
  加 18 m × 横向 ±2 m × yaw 0（去重后 8 个）；
- 每姿态每视角 3 帧：4 × 8 × 3 = **96 帧**；
- 全新 attempt；单实例、TOD 12:00、帧清单 SHA-256、engine 清理、
  `EVIDENCE_READY` 等门禁沿用 Stage 2b/2c/3a；
- 命令只增加 `--target-kind panel`（默认 `vehicle` 保留 Stage 3a 路径）。

## 4. 测量与门

### 4.1 每帧观测

- `blue_mask` 取最大 8 连通蓝色块，面积 ≥300 px；
- `observed_bbox = (u_min,u_max,v_min,v_max)`；
- 由靶面 8 个世界角点按声明内参投影，取投影点包围框
  `predicted_bbox`（**完整 3D bbox**，不是单面框）；
- `IoU(observed, predicted) >= 0.55`；
- 目标深度取相机到 8 角点中心的欧氏距离；
- 四条边误差按 `(observed-predicted)*depth/fx` 转米。

### 4.2 可行性门（不变）

- 每视角至少 **6/8** 姿态检测到目标；
- 检出帧 IoU **中位 ≥0.55**；
- 每站至少 **24** 个目标帧；
- 每姿态/视角至少 **2/3** 帧通过；否则该目标样本拒绝并计数；
- 不满足 → `UNKNOWN/target_not_usable`，不进入拟合、不扩四站。

### 4.3 拟合与主判据

- 目标边残差（4 条边 × 0.5 权重）进入 9 参数最小二乘；
- 线位/目标留出结构不变；目标只进训练，不改变留出；
- 主判据仍为 0.05/0.10/2×/5%/2 px/0.05 m；
- S1 单站只作可行性：即使拟合诊断通过，也判
  `UNKNOWN/single_site_target_feasibility`，不产生 `CALIBRATED_STAGE3`；
- 四站确认仍按 Stage 3 预注册 §3.2/§5.2 执行，另行启动。

## 5. 预期与失败解释

- 若 IoU 中位仍 <0.55：说明该静态靶面的蓝色连通块仍不能代表完整
  AABB（例如 asset 有暗色框架/开口），按 `UNKNOWN/target_not_usable`
  记录；不放宽 0.55，不挑帧，不用 Stage 3a 数据补判。
- 若 IoU ≥0.55 但 `fx` 剖面/留出不过：结论是“该靶面不足以识别
  内参”，不是“相机不可标定”；按既有判据判 `NOT_IDENTIFIED`。
- 若采集未 `EVIDENCE_READY`：`UNKNOWN`，不产生目标样本。

## 6. 代码状态

已实现（离线，合成测试通过）：

- `m5_vertical_target.panel_pose/panel_corners/PANEL_ASSETS`：
  静态靶面位姿与 8 角点；
- `m5_controlled_scenes`：`cal_target.kind="panel"` 生成
  `TSStatic`，记录位姿/AABB；
- `m5_pairing_probe`/`m5_calibration_capture`：
  `--target-kind panel --target-asset modular_01_blue`，逐帧写入
  同一组 8 角点与深度；
- `m5_calibration_multiview_fit --target`：完整 bbox IoU 门与
  目标边残差（与 Stage 3a 相同门限/权重）。

**执行状态**：预注册时本节记“未执行”；2026-11-13 已执行 Stage 3b
S1 96 帧 live（`attempt_72m_i6m1`，见顶部执行记录与结果文档）。
四站确认仍未执行。Stage 3a 的结论不被本文覆盖。

## 7. 边界

- 靶面是静态内置资产，不是计量级标定板；通过只说明“该资产/该批
  站点的相机-渲染一致”；
- 完整 bbox 来自资产 AABB，若渲染对象实际缩放/旋转与声明不符，
  IoU 门会失败，不能用“看起来对齐”替代；
- 仍是 `noon_clear` 单时段；鱼眼、`cal_roll`、R-5、标签、池、
  训练集、门禁均不改变。

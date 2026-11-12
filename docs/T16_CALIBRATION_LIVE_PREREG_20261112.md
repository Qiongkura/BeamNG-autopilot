# T16 独立物理标定 live 实验预注册（2026-11-12）

> 状态：**预注册，先于 live 执行**。目标是用**新数据**打破离线标定
> （`T16_CAMERA_RENDER_CALIBRATION_RESULT_20261112.md`）发现的
> `fx/gz` 平坦脊，给 P4 真值链一个可裁决的相机-渲染对齐结论。
> 不写池、不重导出、不改门禁/阈值/模型、不训练/评测/晋级；任何
> 结果都不自动改变 R-5 或池资格。

## 1. 问题

离线 4 站 `noon_clear` 线位标定得到 `CALIBRATED`（留出 0.003–0.011 m），
但事后检查表明：

- 固定 `fx=300–450`、只拟合 `cx/gz`，残差都 ≤0.023 m；LOSO 留出也
  ≤0.017 m——`fx` 完全不可识别；
- 加消失点约束后残差回到 0.175–0.207 m 中位——线位与 VP 不相容。

单相机、单焦距、地面线、只有 ±0.25 m 横向 / ±2° yaw 的旧采集，无法
区分“焦距错”“主点错”“地面高度错”“外参错”。本实验用**同一场景、
同一批已知节点**，增加三类独立约束：

1. **多焦距**：同一姿态同时取 `front_main`（65°）、`front_narrow`
   （35°）、`front_fisheye`（120°）；不同 FOV 对同一地面点的像面
   位移比例不同，可分离 `fx` 与 `gz`。
2. **多姿态**：横向 ±2 m、yaw ±6°、站点 10/18/26 m，覆盖近/中/远
   与画面边缘。
3. **Stage 2 多高度/roll**：在 Stage 1 仍退化时，追加 `z=2.2 m`、
   pitch −8°、roll +12° 的辅助相机；roll 用完整旋转基，不靠
   `CameraModel` 的无 roll 假设。

竖直标靶（已知高度的杆/盒）是更强的独立约束，但 `gridmap_v2` 上
没有已验证的资产路径；本轮**不假装有**。若 Stage 1/2 仍不能识别，
再单独预注册竖直标靶场景，不把地面线结果冒充物理标定。

## 2. 场景与目标

- 地图/场景：`gridmap_v2` + `proving_lane`，站点 **S1**
  （`mid=[300,700,100]`、`dir=[0,1,0]`、`half_width=3.5 m`），
  `noon_clear`。
- 真值目标：`probe.built.json` 的左右线节点（世界坐标已知），
  与正式采集同一 `right_lane` 约定、同一材质/线宽。
- 每帧测量：橙色漆像素反投影到节点中位高程，取节点 ±横向法线的
  中位偏移；每线取节点中位，每姿态取帧中位。与离线标定同口径，
  但**按视角分别测量**。

## 3. 视角与姿态

### Stage 1（第一 live 批）

同时抓取 3 个视角（同一 `grab_ring` 快照）：

| 视角 | vfov | offset (r,fwd,up) | pitch | 用途 |
| --- | ---: | --- | ---: | --- |
| `front_main` | 65° | (0, 1.5, 1.4) | −2° | 生产相机 |
| `front_narrow` | 35° | (0, 1.5, 1.4) | −2° | 第二焦距 |
| `front_fisheye` | 120° | (0, 1.5, 1.35) | −2° | 宽 FOV（仅中心区） |

姿态 12 个：

- 站点 10/14/18/26 m × 横向 0 m × yaw 0°（4 个，深度覆盖）；
- 站点 18 m × 横向 {−2, 0, +2} m × yaw {−6, 0, +6}°（9 个，
  横向/朝向覆盖；与 18/0/0 重复的只算一次）。

每个姿态：`safe_teleport` → 等落稳（同 `kinematic_capture` 的
<1 mm/次判据）→ 每个视角抓 2 帧。预计 12 姿态 × 3 视角 × 2 帧 =
**72 帧**，单实例约 10–15 分钟。

### Stage 2（仅当 Stage 1 仍退化）

追加 2 个辅助视角（同一场景/姿态）：

| 视角 | vfov | offset | 方向 |
| --- | ---: | --- | --- |
| `cal_high` | 65° | (0, 1.5, 2.2) | pitch −8° |
| `cal_roll` | 65° | (0, 1.5, 1.4) | pitch −2°, roll +12° |

roll 视角用完整局部旋转基 `R_local = [right, fwd, up]`，投影/反投影
都显式用该基，不经过 `CameraModel.camera_pose` 的无 roll 重导。

## 4. 拟合模型

### Stage 1 主模型（7 参数）

每个视角独立 `fx_v`、`cx_v`（6 个），共享 `gz_off`（1 个）；
`fy=fx`、`cy=201.5`、offset/pitch 用视角声明值。残差为 12 姿态 ×
3 视角 × 2 线位的测量偏移（目标 0）。

### Stage 1 判定模型（10 参数，敏感性）

再加每视角 `pitch_off_v`（3 个），检查“pitch 是否能吸收 fx/gz 脊”。

### Stage 2 模型

在 Stage 1 基础上加 `cal_high`/`cal_roll` 的 `fx/cx`，共享同一个
`gz_off`；roll 视角按完整基计算。参数数量与观测数量比不超过 1:15。

## 5. 验证与判据

1. **留一视角**：用 `front_main+front_fisheye` 拟合，预测
   `front_narrow`；再用 `front_main+front_narrow` 预测
   `front_fisheye`。
2. **留一姿态组**：留出横向 +2 m 或 yaw +6° 的姿态，拟合其余，
   预测留出组。
3. **留一站点（Stage 2 可选）**：S1 拟合，S2/S3/P 预测；需另采
   三站，不在 Stage 1 预算内。
4. **剖面**：对每个视角把 `fx` 固定在拟合值 ±5%、±10%，重拟合
   `cx/gz`；若残差变化 <2×，判 `fx` 仍不可识别。
5. **成功判据**（不改门禁，只给标定结论）：
   - `CALIBRATED_MULTIVIEW`：留出视角/姿态组偏移中位 ≤0.05 m、
     最大 ≤0.10 m；所有参数不贴边；`fx` 剖面在 ±5% 处残差至少
     翻倍；`gz` 跨折极差 ≤0.05 m。
   - `NOT_IDENTIFIED`：任一留出中位 >0.10 m，或 `fx` 剖面仍平坦，
     或参数贴边。
   - `UNKNOWN`：缺帧/缺视角/环境读回失败；UNKNOWN 不记通过。
6. 结果只写 `logs/m5_seg/calibration_live/` 与
   `proving_diagnostics/`，不写 `proving_capture` / `proving_pool`。

## 6. 采集门禁（复用现有 attempt 流程）

- 启动前 `wait_engine_gone()` 必须明确读到空集合；未知/占用 → 拒绝。
- 每次运行独立 `attempt_*` 目录；独占写 `attempt_manifest.json` /
  `attempt_result.json`，不覆盖历史。
- 帧文件逐帧 SHA-256 清单；磁盘核对声明/多余/缺失。
- 环境读回：`tod=12:00`、天气 clear；`tod_matches`/`weather_matches`
  必须为 true。
- 结束后按**记录的 engine PID** `taskkill /PID <pid> /T /F`，再差分
  清扫；`engine_gone` 必须为 true。
- 单实例串行；不并发启动第二个 BeamNG。

## 7. 产物

- 预注册：本文。
- 采集编排：`scripts/m5_calibration_capture.py`（待实现）。
- 探针扩展：`scripts/m5_pairing_probe.py` 新增
  `--calibration-capture` 分支（不改现有 `--kinematic-capture`）。
- 离线拟合：`scripts/m5_calibration_multiview_fit.py`（待实现）。
- 测试：`tests/test_calibration_multiview.py`（合成几何/姿态/路径保护）。
- live 产物：`logs/m5_seg/calibration_live/<attempt>/`
  （gitignored），含每视角帧、位姿、相机声明、帧清单、环境读回。
- 结果：`T16_CALIBRATION_LIVE_RESULT_20261112.md`。

## 8. 边界

- 只用 S1 一个站点、地面线目标；不能证明镜头畸变、长期稳定性或
  跨地图泛化。Stage 1 的 `front_fisheye` 只取中心区，不能当鱼眼
  标定。
- 多焦距/多姿态能削弱 `fx/gz` 脊，但不保证完全识别；若仍退化，
  如实记 `NOT_IDENTIFIED`，不把“残差小”当“标定成功”。
- 不改变 P1/P2/P3 结论、默认门禁、272/780 池、`training_qualified=false`
  或 R-5 状态；任何模型晋级仍需用户确认。

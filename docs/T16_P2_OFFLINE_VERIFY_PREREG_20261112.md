# T16 P2 离线独立核实预注册（2026-11-12）

> 状态：**预注册，先于实现与运行**。范围仅限不依赖 live 的离线核实：
> 相机模型、右线真值定义、场景/构建几何。不启动 BeamNG，不读写训练池，
> 不训练/评测/晋级模型，不改变默认门禁或残差协议，不重新裁决右线渲染
> 偏移。所有判据在运行前冻结；运行后不改阈值。

## 1. 问题

当前 40 格 pilot 池的导出依赖三个前提：

1. 每帧 npz 里保存的 `cam` 是采集时实际使用的 front-main 相机模型，
   且其内参/外参/投影数学自洽；
2. `probe.built.json` 的右线与生成侧 `right_lane_lats` 定义一致，
   不是另一条线或另一个对象；
3. 构建节点/真值点与站点 JSON、生成函数一致，采集帧位姿落在声明的
   运动学站点与抖动范围内。

本预注册独立复核这三项。**不**用单帧/单站反投影重新归因右线渲染
偏移；该项保持 `T16_PROVING_RIGHTLINE_ATTRIB_20261106.md` 的 UNKNOWN，
需要 live 的对象分离对照（左线-only、移动右线节点）才能推进。

## 2. 数据（冻结）

- 采集格：预注册 40 格矩阵（S1/S2/S3 各 12 格 + P 4 格），当前
  `capture.json.attempt` 指向的 `EVIDENCE_READY` attempt。
- 每格输入：`probe.built.json`、`probe.json`、`attempt_manifest.json`、
  `capture.json`、`attempt_result.json`、`probe.frames/frame_*.npz`。
- 站点输入：`logs/m5_seg/proving_sites/<site>.json`。
- 生成侧参照：`scripts/m5_controlled_scenes.py` 的
  `right_lane_lats`、`_line_nodes`、`_line_truth`；相机参照：
  `beamng_autopilot.vision.ring.camera_ring_models(536,403)["front_main"]`。
- 不使用 `proving_pool` 作为输入；池 manifest 只用于运行后核对
  计数（另行只读比对，不参与判据）。

## 3. 检查与冻结判据

判定值只有 `PASS` / `FAIL` / `UNKNOWN`。一条检查缺数据记 `UNKNOWN`，
`UNKNOWN` 不得当 `PASS`。整体 `PASS` 要求全部必检项 `PASS`。

### 3.1 相机模型（CAM）

对每格全部帧执行：

| ID | 检查 | 判据 |
| --- | --- | --- |
| CAM-1 | 图像尺寸 | `rgb.shape[:2] == (cam.height, cam.width) == (403,536)` |
| CAM-2 | 模型身份 | `offset/fwd_local/up_local/fov_deg/width/height` 与预期 `front_main` 逐项 `atol=1e-9` |
| CAM-3 | 内参 | `fx=(height/2)/tan(fov/2)`、`fy=fx`、`cx=width/2`、`cy=height/2`，相对误差 `≤1e-9` |
| CAM-4 | 基正交 | `camera_pose` 返回的 `r/f/u` 两两点积 `≤1e-9`、范数与 1 的差 `≤1e-9` |
| CAM-5 | 像素往返 | 4×4 像素网格 × 深度 {5,10,25} m，`pixel→ray→project` 误差 `≤1e-6 px` |
| CAM-6 | 世界点投影一致 | 对全部**可投影** built 真值点（`depth>0.1 m`），`camera_pose` 手算针孔与 `cam.project` 的 `u/v` 差 `≤1e-6 px` |
| CAM-7 | 地面往返 | 对全部**可投影** built 真值点：投影到像素，再从该像素反投影到 `z=truth.z` 地面，世界点误差 `≤1e-6 m` |

`cam` 必须由 npz 反序列化得到；不接受用默认模型替换后比较。

CAM-6/7 的“可投影”限定在正式运行前固定：真值点从 `s=4 m` 开始，
而相机前移偏置 1.5 m，首帧相机后轴约在 `s=5.5 m`，因此最前 1–2 个
点/线在相机背后；针孔投影对背后点无定义。工具必须报告每格
`projectable_points` 与 `behind_points`，且可投影点不得为零；不得把
背后点计为 PASS 或 FAIL。该限定只定义投影检查的适用域，不改变任何
阈值。

### 3.2 右线真值定义（RIGHT）

| ID | 检查 | 判据 |
| --- | --- | --- |
| R-1 | 角色 | built 恰好一条 `left`、一条 `right`，role 与 id 一致 |
| R-2 | 横向位置 | `right_lane_lats(half_width_m, edge_margin_m)` 与 built `lateral_m`/节点实际横向位置 `≤1e-3 m`；左右间距 `3.6 m ±1e-3` |
| R-3 | 节点/真值 | 左右节点数相同（47）、节点 z 数组相同（`≤1e-9`）、跨度 46 m、步长 1 m；`truth_points` 与 `_line_truth(nodes, role)` 逐点 `≤1e-9 m` |
| R-4 | 渲染属性 | 两线 `width_m=0.225 ±1e-9`、同材质；`render_priority`/`drivability` **只报告**，不参与 PASS/FAIL（当前两线均为 30/1） |
| R-5 | 图像空间偏移 | **不裁决**；输出 `not_adjudicated_offline`。单相机离线反投影不能区分线宽/材质/遮挡与真实横向偏移，沿用 UNKNOWN |

R-1～R-3 是右线真值定义的必检项；R-4 的优先级/可驾驶性只作为渲染
输入不对称的记录；R-5 不是失败项，是明确的非目标。

### 3.3 场景与构建几何（SCENE）

| ID | 检查 | 判据 |
| --- | --- | --- |
| S-1 | 站点规格 | 站点 JSON 为 `proving_lane`、`gridmap_v2`；`mid/dir/half_width_m/length_m` 与 `SITES`/`PROVING_LANE_LENGTH_M` 一致（`≤1e-9`）；`capture.edge_margin_m` 与 `SITES` 及 `attempt_manifest.edge_margin_m` 一致 |
| S-2 | 构建节点 | built 每条线节点与 `_line_nodes(site_scene, expected_lat)` 逐点 `≤1e-9 m`；节点数 47、首里程 4 m、末里程 50 m、步长 1 m |
| S-3 | 真值点 | `truth_points` 与 `_line_truth(expected_nodes, role)` 逐点 `≤1e-9 m`；数量 46、`class=2`、role 正确 |
| S-4 | 帧清单 | `probe.json.kinematic.saved == stations == 27`，`step_m=1.0`、`span_m=30.0`、`lateral_jitter_m=0.25`、`yaw_jitter_deg=2.0`；文件清单与实际帧名一致；逐帧 SHA-256 与 `probe.json` 清单一致 |
| S-5 | 帧位姿 | 27 帧按名称排序后，沿站点方向里程 `s=4..30 m`，每帧 `|s-期望|≤0.05 m`；横向抖动 `|lat|≤0.26 m`；航向偏差 `|dyaw|≤2.05°`；`s` 单调递增 |
| S-6 | 来源身份 | `capture.site/cell/tod/weather_preset/split` 与 `attempt_manifest` 一致；`attempt_result.status=EVIDENCE_READY`；`capture.env.valid` 且 tod/weather 读回匹配 |

S-3 的平地检查：当前四站均按平地选点，built z 跨度必须 `≤0.05 m`；
若未来站点有合法地形，须在新预注册中改判据，不能沿用本条。

## 4. 运行与产物

- 实现：`scripts/m5_p2_offline_verify.py`（只读）。
- 命令：

  ```
  .venv/Scripts/python.exe scripts/m5_p2_offline_verify.py --all
  ```

- 产物：`logs/m5_seg/proving_diagnostics/p2_offline_verify_<timestamp>.json`
  （gitignored），含逐格逐项结果、失败原因、聚合计数。
- 工具拒绝把 `--out` 写进 `proving_pool` 或 `proving_capture`。
- 运行后另行只读比对 40 份池 manifest 的 `kept` 与当前 attempt 的
  帧数/身份，仅作一致性核对，不改变判据。

## 5. 失败/未知处理

- 任一必检项 `FAIL` → 该格 `FAIL`，整体 `FAIL`；不得通过改阈值、
  抽样或跳过该格来“修复”。
- 缺文件/反序列化失败/字段缺失 → 该格 `UNKNOWN`，整体不得 `PASS`。
- 右线渲染偏移仍为 `UNKNOWN`；本预注册不授权任何偏置修正、不改变
  导出几何、不改变池状态。
- 失败/隔离证据保留，不删除、不覆盖。

## 6. 边界

- 只验证“保存的相机模型与生成侧真值在离线数据内自洽”，**不**验证
  真实相机标定、引擎侧渲染读回、对象身份或遮挡；这些需要 live。
- built 节点是生成侧声明，不是引擎读回；本预注册不能证明引擎实际
  渲染了同一对象。
- 不重新计算像素/米制残差门；不改变 P1 的协议待决状态。
- 不训练、不评测、不消费最终集、不晋级模型。

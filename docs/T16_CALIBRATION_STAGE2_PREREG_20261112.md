# T16 独立物理标定 Stage 2 预注册（2026-11-12）

> 状态：**已按本预注册执行（采集 2026-11-12，用户授权 live；联合
> 拟合 2026-11-13）**。模型、判据与样本预算均未改动；预注册判定为
> **`NOT_IDENTIFIED`，`reason=site_holdout`**，详见
> `T16_CALIBRATION_STAGE2_RESULT_20261112.md`。Stage 1
> （`T16_CALIBRATION_LIVE_RESULT_20261112.md`）按预注册判据为
> `NOT_IDENTIFIED`。本文定义 Stage 2 的采集、模型、判据与边界。
> 本轮只写 `logs/m5_seg/calibration_live/` 与 `proving_diagnostics/`，
> 不写池、不重导出、不改门禁/阈值/模型、不训练/评测/晋级。§6 的
> 采集命令形式在采集后做过一次 CLI 勘误（见该节），判据未因此改动。

## 1. 为什么需要 Stage 2

Stage 1 已经把问题缩小，但没有收口：

- 预注册三视角模型含 120° 鱼眼，鱼眼不是针孔，残差到 3.13 m、
  `fx` 贴边，判定 `NOT_IDENTIFIED`；
- 事后针孔子集（`front_main+front_narrow`）联合拟合中位 0.021 m、
  姿态留出 0.021–0.034 m，`fx` 落在声明值 1% 内，`gz=+0.314 m`；
- 但 `cx` 仍比中心 +9/+15 px，`gz` 与 `fx/cx` 相关；没有跨站点
  留出，也没有独立高度目标；
- 预注册的“留一视角”判据本身不适用于独立内参：用 A 视角不能
  预测 B 视角的 `fx/cx`（Stage 1 实测 `cx→243` 贴边、`fx→512.7`）。
  Stage 2 必须修正这个判据，而不是继续用 Stage 1 的失败方式。

Stage 2 要回答的唯一问题：**同一组相机内参和共享地面高度修正，能否
在 4 个站点上同时成立，并在留出站点上预测线位？** 不是“再拟合一次
更小的残差”。

## 2. 视角与几何

### 2.1 针孔视角（参与判定）

| 视角 | vfov | offset (right, fwd, up) | pitch | roll | 角色 |
| --- | ---: | --- | ---: | ---: | --- |
| `front_main` | 65° | (0, 1.5, 1.4) | −2° | 0° | 生产相机 |
| `front_narrow` | 35° | (0, 1.5, 1.4) | −2° | 0° | 第二焦距 |
| `cal_high` | 65° | (0, 1.5, 2.2) | −8° | 0° | 标定专用高位 |
| `cal_roll` | 65° | (0, 1.5, 1.4) | −2° | +12° | 标定专用 roll |

- `cal_high`/`cal_roll` 只存在于 `CALIBRATION_RING`，**不进入**
  `CAMERA_RING`/生产八相机环；默认运行时行为不变。
- 局部基按 `(right, fwd, up)` 保存；`cal_roll` 的 `up_local` 已绕
  视轴滚转 +12°，分析端直接用保存的基，不假设水平。
- 120° 鱼眼**不参与** Stage 2 针孔模型。鱼眼畸变标定需要单独的
  预注册，不能与针孔视角共用 `gz` 后冒充标定证据。

### 2.2 站点与姿态

- 站点：S1、S2、S3、P，均为 `gridmap_v2` + `proving_lane`；
- 条件：`noon_clear`，TOD `12:00`，每站独立 attempt；
- 姿态：与 Stage 1 相同的 12 个（站点 10/14/18/26 m × 横向 0 ×
  yaw 0，加 18 m × 横向 {−2,0,+2} m × yaw {−6,0,+6}°，去重后 12 个）；
- 每姿态每视角 2 帧，落稳 0.6 s；
- 预算：4 站 × 12 姿态 × 4 视角 × 2 帧 = **384 帧**；单实例串行，
  每站一个 attempt，站间必须确认引擎已退出。

若某视角在某姿态无法测到足够漆像素（例如 roll 后线出画），该
姿态/线位样本丢弃并在结果中计数；每站每视角至少保留 **8 个姿态**
（16 个线位样本），否则该站/视角记 `UNKNOWN`，不进入判定。

## 3. 模型

### 3.1 主模型（9 参数）

- 每个视角独立 `fx_v`、`cx_v`（4×2 = 8）；
- 共享 `gz_off`（1）；
- 固定 `fy=fx`、`cy=201.5`、offset/pitch/roll 用保存的声明基。

观测数：每站 12 姿态 × 4 视角 × 2 线位 = 96，四站 384；
参数/观测 ≈ 1:43，高于预注册要求的 1:15。

### 3.2 敏感性模型（只报告，不参与判定）

- 主模型 + 每视角 `pitch_off_v`（4 个），检查 pitch 是否能吸收
  `gz`/`fx` 脊；
- 不加入 `roll_off`：`cal_roll` 的 roll 已由安装基给出，再加
  `roll_off` 会与基定义退化；
- 敏感性模型若贴边/条件数过高，只说明“多给自由度也能拟合”，
  不作为标定成功证据。

## 4. 验证与判据

### 4.1 留一站点（主判据）

每次用 3 站拟合 9 参数，预测留出站的 2 条线位；4 折全部报告。
这是 Stage 2 的**主要识别检验**：相机内参和共享 `gz` 必须跨站点
成立，而不是只拟合一个站点。

### 4.2 留一姿态组（次判据）

与 Stage 1 相同：留出横向 +2 m、横向 −2 m、yaw +6°、yaw −6°、
中心（0 m/0°）五组，拟合其余姿态，预测留出组。跨站点合并后
每组仍有足够样本。

### 4.3 视角留出（仅共享 `gz`，诊断项）

- 联合拟合 9 参数；
- 固定所有视角的 `fx/cx`，只用其余视角重新估计 `gz`，预测被留出
  视角；
- 该检验只说明“共享 `gz` 是否跨视角一致”，**不**要求预测被留出
  视角的独立 `fx/cx`，也不作为内参识别判据。

Stage 1 的“留一视角预测独立内参”判据作废；这是设计修正，不是
降低门槛。

### 4.4 `fx` 剖面

对每个视角把 `fx` 固定在联合拟合值 ±5%、±10%、±20%，重拟合
`cx/gz`；±5% 处残差至少 **2×** 才算该视角的 `fx` 被识别。
±15%/±20% 只用于检查脊外是否还有第二个低残差盆地，不参与判定。

### 4.5 参数稳定性

跨 4 个留一站折：

- `fx` 极差 ≤ 均值的 **5%**；
- `cx` 极差 ≤ **2 px**；
- `gz` 极差 ≤ **0.05 m**；
- 任何参数不得贴边（相对边界 1e-6）。

拟合 JSON 的 `site_holdout` 记录每折残差，`site_stability` 记录
参数极差/`gz_range`/`stable`，`site_coverage` 记录每站/视角的有效
姿态数；判定只读这些冻结字段，不做事后挑选。

### 4.6 判定

- `CALIBRATED_STAGE2`：留一站 4 折全部中位 ≤0.05 m、最大 ≤0.10 m；
  留一姿态组全部中位 ≤0.05 m、最大 ≤0.10 m；四个视角 ±5% 剖面
  均 ≥2×；参数稳定性全部通过；无贴边。
- `NOT_IDENTIFIED`：任一留出中位/最大超限、任一剖面 <2×、参数
  不稳定或贴边。
- `UNKNOWN`：缺帧、缺视角、站点 attempt 非 `EVIDENCE_READY`、
  环境读回失败、帧清单不完整，或任一站点/视角的有效姿态数
  <8（拟合 JSON 的 `site_coverage` 会记录该计数）；UNKNOWN 不记
  通过。判据只看 `site_holdout` / `site_stability` / `fx_profile`，
  `site_coverage` 不足时先判 UNKNOWN。

判据在看到 Stage 2 结果前冻结；不得因结果不理想而放宽 0.05/
0.10/2×/5%/2 px/0.05 m。

## 5. 采集门禁

复用 `m5_calibration_capture.py` 的 attempt 流程：

- 每站启动前 `_engine_ready()` / `_game_pids()` 必须明确读到空集合；
  未知/占用 → 拒绝；
- 每站独立 `attempt_*` 目录，独占 `attempt_manifest.json` /
  `attempt_result.json`；
- 逐帧 SHA-256 清单，磁盘核对声明/实际/缺失；
- 环境读回：TOD `12:00` 匹配；天气 clear（无雨/雾预设）；
- 结束后按记录的 engine PID `taskkill /PID <pid> /T /F`，再差分
  清扫；`engine_gone=true`、`ownership_verified=true`；
- 单实例串行；站间不并发启动第二个 BeamNG。

## 6. 采集与拟合命令（执行时使用）

每站一次（示例 S1；S2/S3/P 重复，`--site` 改为对应站点）：

```
.venv/Scripts/python.exe scripts/m5_calibration_capture.py --run \
  --site S1 \
  --roles front_main front_narrow cal_high cal_roll \
  --stations 10 14 18 26 --laterals -2 0 2 --yaws -6 0 6 \
  --frames-per-pose 2 --settle-s 0.6 --timeout-s 1800
```

> **执行勘误（仅 CLI 形式）**：编排器 `m5_calibration_capture.py` 的
> `--laterals/--yaws` 是空格分隔的 `nargs="+"`，写成
> `--laterals=-2,0,2` 会被当成单个字符串并报
> `invalid float value: '-2,0,2'`（Stage 1 的首个失败 attempt
> `attempt_trnsgg7y` 即此因）。Stage 2 执行时使用上面的空格形式。
> 探针内部的 `--calibration-laterals=-2,0,2` 仍由编排器生成，等号
> 形式在那里是必需的。本文的模型、判据和样本预算未改动。

四站完成后联合拟合。拟合前逐站读取 `attempt_result.json`：状态非
`EVIDENCE_READY`、`engine_gone`/`ownership_verified` 非 true、帧清单
无效或 `frame_count` 与 `calibration.saved` 不一致，直接拒绝，不把
未完成/未清理的站点当样本：

```
.venv/Scripts/python.exe scripts/m5_calibration_multiview_fit.py \
  --attempts <S1_attempt> <S2_attempt> <S3_attempt> <P_attempt> \
  --roles front_main front_narrow cal_high cal_roll \
  --out logs/m5_seg/proving_diagnostics/calibration_stage2_fit_20261112.json
```

拟合工具只用 `--attempts` 的 `attempt_manifest.json` 站点标签分组；
站点标签重复/缺失或视角集合不一致会拒绝运行。单站 `--attempt`
路径保持 Stage 1 行为不变。

## 7. 产物

- 预注册：本文；
- 采集：`logs/m5_seg/calibration_live/<attempt>/`（4 站，gitignored）；
- 拟合：
  `logs/m5_seg/proving_diagnostics/calibration_stage2_fit_20261112.json`
  （预注册四视角）；事后三视角诊断另写
  `calibration_stage2_fit_noroll_20261112.json`，不参与判定；
- 结果：`T16_CALIBRATION_STAGE2_RESULT_20261112.md`；
- 代码：
  - `beamng_autopilot/vision/ring.py`：`CALIBRATION_RING`、
    `_rolled_mount`（标定专用，不改生产 `CAMERA_RING`）；
  - `beamng_autopilot_tech/providers.py`：`mounts` 参数与按实际
    mounts 构建 `CameraModel`；
  - `scripts/m5_pairing_probe.py`：`--calibration-capture` 接受
    `cal_high`/`cal_roll`；
  - `scripts/m5_calibration_capture.py`：`--site`；
  - `scripts/m5_calibration_multiview_fit.py`：`--attempts` 与
    留一站验证；
  - 测试：`tests/test_calibration_live.py`、`tests/test_camera_ring.py`。

## 8. 边界

- 仍是地面漆线目标，没有已验证的竖直标靶/已知高度目标；`cal_high`
  与 `cal_roll` 增加的是几何约束，不是三维标定板。不能把 Stage 2
  当作镜头畸变、长期稳定性或跨地图泛化的证明。
- 只采 `noon_clear` 一个时段；天气 clear 按项目口径 = 无雨/雾预设，
  不是云量/光照的独立测量。
- 鱼眼只被排除，没有被标定；鱼眼畸变需单独预注册。
- 即使判定 `CALIBRATED_STAGE2`，也只说明“这批地面上相机-渲染线位
  一致”，不自动修 R-5、标签、门禁或池；任何门禁/标签变更需另立
  预注册并由用户确认。
- 结果只写 `calibration_live/` 与 `proving_diagnostics/`，不写
  `proving_capture` / `proving_pool` / `trainset_t16v2`。
- 判据在采集前冻结；执行后的唯一改动是 §6 的 CLI 形式勘误，不改
  模型、阈值、样本预算或判定规则。

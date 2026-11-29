# T16 独立物理标定 Stage 2b 预注册（2026-11-13）

> 状态：**已执行（2026-11-13）。** 首采 `cal_low` 被车体遮挡，
> fail-closed 判 `UNKNOWN/missing_roles:cal_low`；按 §3.3 勘误
> 重采后按预注册判 **`NOT_IDENTIFIED/site_holdout`**。结果见
> `T16_CALIBRATION_STAGE2B_RESULT_20261113.md`；判据未改。
> Stage 2 的预注册判定（`T16_CALIBRATION_STAGE2_RESULT_20261112.md`）
> 仍为 `NOT_IDENTIFIED/site_holdout`；本文**不改写**该判定，也不把
> Stage 2 的事后三视角诊断当作通过。
>
> 本轮不写池、不重导出、不改门禁/阈值/模型、不训练/评测/晋级。

## 1. 为什么需要 Stage 2b

Stage 2 已经把问题定位到一个具体视角，而不是“数据不够”：

- 四视角预注册判 **`NOT_IDENTIFIED/site_holdout`**：留一站中位
  0.0704–0.0720 m、最大 2.56–2.58 m；全数据中位 0.0715 m、
  最大 2.5778 m。
- 主因是 `cal_roll` 的 +2 m 右线样本：p09–p11（18 m、横向 +2 m、
  yaw −6/0/+6°）的测量值随深度从约 +0.7 m 漂到 +2.1 m，四站
  几乎相同；联合最小二乘把 `fx_cal_roll` 顶到 +25% 上界
  （395.36），仍留 2.5 m 残差。
- 事后三视角（排除 `cal_roll`）把留一站四折压到中位
  0.0151–0.0223 m、最大 0.0437–0.0950 m，四折全部通过；但留姿态
  最大仍有 0.1039/0.1127 m，`front_main`/`front_narrow` 的 ±5%
  `fx` 剖面仅 1.16–1.52×（判据 ≥2×）。

Stage 2b 要回答：**在不再使用不可信 `cal_roll` 测量、并增加一个
独立高度视角后，同一组 `fx/cx` 与共享 `gz` 能否在 4 个站点上同时
成立，并在留出站点上预测线位？** 不是“再拟合一次更小的残差”。

## 2. 设计选择：替换，不修补

- **`cal_roll` 不进入 Stage 2b 主模型，也不在 Stage 2b 采集**。
  这不是“看到失败后删样本”：Stage 2 的失败发生在旧数据上，
  Stage 2b 是另一次采集；排除理由在采集前冻结，且 `cal_roll` 的
  渲染/关联问题仍未被解释。修复 `cal_roll` 需单独预注册。
- **新增 `cal_low`**：把相机降到 0.8 m、pitch −6°，放到前保险杠外
  （fwd 2.6 m），与 `front_main`（1.4 m/−2°）、`cal_high`
  （2.2 m/−8°）形成三个高度/俯仰基线，给共享 `gz` 一个独立于单一
  高度的约束。
- 不把 `cal_low` 说成三维标靶：它仍是地面漆线视角，只是高度
  多样性；`gz/pitch` 仍只能被削弱，不能被完全分离。

## 3. 视角与几何

### 3.1 参与判定的针孔视角

| 视角 | vfov | offset (right, fwd, up) | pitch | roll | 角色 |
| --- | ---: | --- | ---: | ---: | --- |
| `front_main` | 65° | (0, 1.5, 1.4) | −2° | 0° | 生产相机 |
| `front_narrow` | 35° | (0, 1.5, 1.4) | −2° | 0° | 第二焦距 |
| `cal_high` | 65° | (0, 1.5, 2.2) | −8° | 0° | 高位 |
| `cal_low` | 65° | (0, 2.6, 0.8) | −6° | 0° | 低位/高度基线 |

- `cal_low` 只存在于 `CALIBRATION_RING`，**不进入** `CAMERA_RING`/
  生产八相机环；默认运行时行为不变。
- 局部基按 `(right, fwd, up)` 保存；`cal_low` 的 `up_local` 为
  水平 `[0,0,1]`，pitch 由 `fwd_local` 承担。
- 120° 鱼眼不参与；`cal_roll` 不参与（见 §2）。

### 3.2 站点与姿态

- 站点：S1、S2、S3、P，均为 `gridmap_v2` + `proving_lane`；
- 条件：`noon_clear`，TOD `12:00`，每站独立 attempt；
- 姿态：与 Stage 2 相同的 12 个（站点 10/14/18/26 m × 横向 0 ×
  yaw 0，加 18 m × 横向 {−2,0,+2} m × yaw {−6,0,+6}°，去重后 12 个）；
- 每姿态每视角 **3 帧**，落稳 0.6 s；
- 预算：4 站 × 12 姿态 × 4 视角 × 3 帧 = **576 帧**；单实例串行，
  每站一个 attempt，站间必须确认引擎已退出。

若某视角在某姿态无法测到足够漆像素，该姿态/线位样本丢弃并计数；
每站每视角至少保留 **8 个姿态**（**16 个线位样本**），且每个
姿态/线位至少 **2 帧**有效，否则该站/视角记 `UNKNOWN`，不进入判定。

### 3.3 首采几何勘误（2026-11-13，首采后、重采前）

第一次 Stage 2b live 使用 `cal_low=(0,1.5,0.8)`。采集本身四站各
144 帧、`EVIDENCE_READY`，但离线检查发现 `cal_low` 帧的漆像素为
**0**：相机位于引擎盖/车体内部，画面只有车体（
`frame_000_cal_low_00.npz` 可复核）。拟合工具按 fail-closed 规则
把“声明了但零样本”的视角判为
`UNKNOWN/missing_roles:cal_low`，不是 `NOT_IDENTIFIED`。

- 这是**安装位置实现错误**，不是判据失败：该视角没有测到任何
  地面线，不能当作“低机位标定失败”的证据。
- 在重采前把 `cal_low` 改到前保险杠外：
  `offset=(0, 2.6, 0.8)`、pitch −6°、vfov 65°；高度/俯仰设计
  意图不变，判据不变。
- 首采四站 attempt（`attempt_7fha3fzm`、`attempt_gqo5p911`、
  `attempt_lxjsvrmp`、`attempt_rcq0tv17`）和
  `calibration_stage2b_fit_20261113_occluded.json` 保留为
  失败几何证据，不删除、不重写；重采使用新的 attempt 目录。
- 重采前的冻结内容：视角表、12 姿态、3 帧、576 帧预算、
  9 参数模型、0.05/0.10/2×/5%/2 px/0.05 m 判据，均不变。

## 4. 模型

### 4.1 主模型（9 参数）

- 每个视角独立 `fx_v`、`cx_v`（4×2 = 8）；
- 共享 `gz_off`（1）；
- 固定 `fy=fx`、`cy=201.5`、offset/pitch/roll 用保存的声明基。

观测数：每站 12 姿态 × 4 视角 × 2 线位 = 96，四站 384；
参数/观测 ≈ 1:43，高于预注册要求的 1:15。每格 3 帧取中位，
帧数只影响测量噪声，不增加独立观测数。

### 4.2 敏感性/诊断模型（只报告，不参与判定）

- 主模型 + 每视角 `pitch_off_v`（4 个），检查 pitch 是否能吸收
  `gz`/`fx` 脊；
- 高度分离诊断：分别只用 `front_main+cal_high` 与
  `front_main+cal_low` 拟合 2 视角 3 参数（`fx/cx` 各自 + 共享
  `gz`），报告两者 `gz` 差；差值 >0.05 m 只说明高度多样性仍不足，
  **不单独改 verdict**；
- 敏感性模型若贴边/条件数过高，只说明“多给自由度也能拟合”，
  不作为标定成功证据。

## 5. 验证与判据

### 5.1 留一站点（主判据）

每次用 3 站拟合 9 参数，预测留出站的 2 条线位；4 折全部报告。
这是 Stage 2b 的**主要识别检验**：相机内参和共享 `gz` 必须跨站点
成立，而不是只拟合一个站点。

### 5.2 留一姿态组（次判据）

与 Stage 1/2 相同：留出横向 +2 m、横向 −2 m、yaw +6°、yaw −6°、
中心（0 m/0°）五组，拟合其余姿态，预测留出组。跨站点合并后
每组仍有足够样本。

### 5.3 视角留出（仅共享 `gz`，诊断项）

- 联合拟合 9 参数；
- 固定所有视角的 `fx/cx`，只用其余视角重新估计 `gz`，预测被留出
  视角；
- 该检验只说明“共享 `gz` 是否跨视角一致”，**不**要求预测被留出
  视角的独立 `fx/cx`，也不作为内参识别判据。

### 5.4 `fx` 剖面

对每个视角把 `fx` 固定在联合拟合值 ±5%、±10%、±20%，**只重拟合
该视角 `cx` 与共享 `gz`，只用该视角样本**；其余视角参数保持联合
拟合值。±5% 处残差至少 **2×** 才算该视角的 `fx` 被识别。
±15%/±20% 只用于检查脊外是否还有第二个低残差盆地，不参与判定。

### 5.5 参数稳定性

跨 4 个留一站折：

- `fx` 极差 ≤ 均值的 **5%**；
- `cx` 极差 ≤ **2 px**；
- `gz` 极差 ≤ **0.05 m**；
- 任何参数不得贴边（相对边界 1e-6）。

拟合 JSON 的 `site_holdout` 记录每折残差，`site_stability` 记录
参数极差/`gz_range`/`stable`，`site_coverage` 记录每站/视角的有效
姿态数；判定只读这些冻结字段，不做事后挑选。

### 5.6 判定

- `CALIBRATED_STAGE2B`（拟合 JSON 记为 `CALIBRATED_MULTIVIEW`）：
  留一站 4 折全部中位 ≤0.05 m、最大 ≤0.10 m；留一姿态组全部
  中位 ≤0.05 m、最大 ≤0.10 m；四个视角 ±5% 剖面均 ≥2×；参数
  稳定性全部通过；无贴边。
- `NOT_IDENTIFIED`：任一留出中位/最大超限、任一剖面 <2×、参数
  不稳定或贴边。
- `UNKNOWN`：缺帧、缺视角、站点 attempt 非 `EVIDENCE_READY`、
  环境读回失败、帧清单不完整，或任一站点/视角的有效姿态数 <8
  （或每姿态/线位不足 2 帧）；UNKNOWN 不记通过。

判据在看到 Stage 2b 结果前冻结；不得因结果不理想而放宽
0.05/0.10/2×/5%/2 px/0.05 m。`cal_roll` 不参与判定，不存在
“把它删掉换通过”的事后空间；它在采集前就被排除。

## 6. 采集门禁与命令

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

每站一次（示例 S1；S2/S3/P 重复，`--site` 改为对应站点）：

```
.venv/Scripts/python.exe scripts/m5_calibration_capture.py --run \
  --site S1 \
  --roles front_main front_narrow cal_high cal_low \
  --stations 10 14 18 26 --laterals -2 0 2 --yaws -6 0 6 \
  --frames-per-pose 3 --settle-s 0.6 --timeout-s 1800
```

> 编排器 `--laterals/--yaws` 必须用空格分隔；写成 `--laterals=-2,0,2`
> 会被 argparse 当成单个字符串并拒绝。探针内部的
> `--calibration-laterals=-2,0,2` 仍由编排器生成，等号形式在那里
> 是必需的。

四站完成后联合拟合。拟合前逐站读取 `attempt_result.json`：状态非
`EVIDENCE_READY`、`engine_gone`/`ownership_verified` 非 true、帧清单
无效或 `frame_count` 与 `calibration.saved` 不一致，直接拒绝：

```
.venv/Scripts/python.exe scripts/m5_calibration_multiview_fit.py \
  --attempts <S1_attempt> <S2_attempt> <S3_attempt> <P_attempt> \
  --roles front_main front_narrow cal_high cal_low \
  --out logs/m5_seg/proving_diagnostics/calibration_stage2b_fit_20261113.json
```

拟合工具只用 `--attempts` 的 `attempt_manifest.json` 站点标签分组；
站点标签重复/缺失或视角集合不一致会拒绝运行。求解器设置与 Stage 2
最终运行一致（warm start；主拟合 `tol=1e-9/max_nfev=1200`；剖面
`tol=1e-6/max_nfev=200`，逐视角 `cx+gz`），记录在 JSON 的
`solver` 字段；这些是求解器设置，不是判据。

## 7. 产物

- 预注册：本文；
- 采集：`logs/m5_seg/calibration_live/<attempt>/`（4 站，gitignored）；
- 拟合：
  `logs/m5_seg/proving_diagnostics/calibration_stage2b_fit_20261113.json`
  （重采，预注册 `NOT_IDENTIFIED/site_holdout`）；首采遮挡版保留为
  `calibration_stage2b_fit_20261113_occluded.json`（工具缺陷前，
  不作为判定）和
  `calibration_stage2b_fit_20261113_firstrun_unknown.json`
  （fail-closed `UNKNOWN/missing_roles:cal_low`）；
- 结果：`T16_CALIBRATION_STAGE2B_RESULT_20261113.md`（已写，含首采
  `UNKNOWN` 与重采 `NOT_IDENTIFIED`）；
- 代码：
  - `beamng_autopilot/vision/ring.py`：`CAL_LOW` 与
    `CALIBRATION_RING`（生产 `CAMERA_RING` 不变）；
  - `scripts/m5_calibration_capture.py`：复用 `--site`；
  - `scripts/m5_pairing_probe.py`：`--calibration-capture` 从
    `CAMERA_RING + CALIBRATION_RING` 取 mounts；
  - `scripts/m5_calibration_multiview_fit.py`：`--attempts`、
    留一站验证、逐视角剖面；
  - 测试：`tests/test_calibration_live.py`、`tests/test_camera_ring.py`。

## 8. 边界

- 仍是地面漆线目标，没有已验证的竖直标靶/已知高度目标；
  `cal_low` 增加的是高度/俯仰多样性，不是三维标定板。不能把
  Stage 2b 当作镜头畸变、长期稳定性或跨地图泛化的证明。
- 只采 `noon_clear` 一个时段；天气 clear 按项目口径 = 无雨/雾预设，
  不是云量/光照的独立测量。
- `cal_roll` 未修复：它的渲染/关联问题仍未被解释，Stage 2b 只是
  不再用它；不能把“排除”说成“已修复”或“已通过”。
- 鱼眼仍未标定；若要标定鱼眼，需单独的畸变模型预注册。
- 即使判定 `CALIBRATED_STAGE2B`，也只说明“这批地面上相机-渲染线位
  一致”，不自动修 R-5、标签、门禁或池；任何门禁/标签变更需另立
  预注册并由用户确认。
- 结果只写 `calibration_live/` 与 `proving_diagnostics/`，不写
  `proving_capture` / `proving_pool` / `trainset_t16v2`。

## 9. 执行前检查清单

- [x] `CAL_LOW` 已加入 `CALIBRATION_RING`，投影往返/几何测试通过；
- [x] 生产 `CAMERA_RING` 仍为 8 个 mounts，测试确认无 `cal_low`；
- [x] 当前无 BeamNG 进程；单实例窗口可用；
- [x] 四站 attempt 目录不存在或为空，不覆盖历史 attempt；
- [x] 重采前抽检 `cal_low` 单帧漆像素 >0（首采为 0，已记录）；
- [x] 采集后逐站 `EVIDENCE_READY`、TOD/天气/帧清单/engine 清理通过；
- [x] 拟合 JSON 写出且 `solver` 记录完整；
- [x] 声明视角零样本时 JSON 必须为 `UNKNOWN/missing_roles`，
      不能被静默降级成少视角 `NOT_IDENTIFIED`；
- [x] 结果文档如实写 `CALIBRATED_STAGE2B` / `NOT_IDENTIFIED` /
      `UNKNOWN`，不做事后阈值调整。

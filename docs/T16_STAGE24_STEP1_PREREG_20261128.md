# 阶段 24 步骤 1–2 预注册：速度伪影与走歪的量化（2026-11-28）

本文件是**预注册**。判据在跑数据**之前**冻结。

## 0. 缘起

阶段 23B 把幽灵刹车定案为 **F-H1a'**：走廊外的路侧回波靠**不可信的
速度外推**触发 `predicted_intrusion=True`，再借 `closing`/`ttc` 这条对
走廊外目标语义不适用的路径定 `cap`。

证据（`logs/stage16/xy6_40s_23b_cq.json`，39 条 `RISK_BRAKING` 行）：

| 量 | 值 |
|---|---|
| `\|v\| = hypot(vx,vy)` min / p10 / p50 / p90 / max | 0.66 / 0.99 / **1.66** / 2.41 / 2.80 |
| `\|v\| <= 0.5`（接近静止） | **0 / 39** |
| `v_left` 与 `lateral` 反号的 | **39 / 39** |

路侧植被与路面 raycast 回波不可能真以 1.66 m/s 横向移动，且方向一致。

**但这只是间接证据。** 缺的一环是：这些 track 的**世界位移**是否接近 0。
本轮日志已加 `x` / `y`（提交 `3204fd2`），可以补上。

Antigravity 复核（2026-11-28）要求：先做位移验证，再决定修法；并指出
一次 run 不够，需要 `BEAMNG_ASYNC_RANGE=0` 对照，以及「走歪」要用
`line_lat` 而不是配对宽度衡量。

## 1. 红线（本轮不变）

1. 不放宽任何安全门，不改任何 `RISK_*` / `LANE_*` / `HYSTERESIS_*` 常量。
2. 本轮**只取证**，不改 `obstacle_risk` / `pairing` 的任何决策逻辑。
3. 不碰 `temporal.py`、不动跟踪器、不动模型权重。
4. 一个提交 = 一个模块。

---

## 2. 步骤 1：实车采集

三组，**同一段路、同一配置**，只改一个变量：

| 组 | 变量 | 用途 |
|---|---|---|
| A | `BEAMNG_ASYNC_RANGE=1`（与 23B 一致） | 基准，复用已有数据但**重跑**因为日志格式变了（加了 x/y） |
| B | `BEAMNG_ASYNC_RANGE=1`，第二次同配置 | 检验 run-to-run 稳定性：同一现象是否重现 |
| C | `BEAMNG_ASYNC_RANGE=0` | 对照：判断 `ASYNC_RANGE` 的时延是否是伪影来源 |

配置与 23B 完全一致：

```
scripts/m5_cq_fsd_drive.py --runtime tech --map east_coast_usa
  --teleport -163.23 920.46 168.45 --goal -310.19 950.49
  --seconds 40 --speed 7 --steps 3 --cam-w 536 --cam-h 403
  --lane-mode sensor --strict --no-dqn --ring front --traffic 0
  --cq-model data/road_perception_models/cq_fast_s42/best.pt --cq-long-side 0
```

**不许并发跑**（AGENTS 测量纪律）。每组跑完先枚举并结束残留 BeamNG 进程。

---

## 3. 步骤 2：离线位移判据（**阈值先冻结**）

### 3.1 计算方式

对每一组日志：

1. 取所有含 `risk_debug` 的帧，展开成 `(t, track_id, x, y, vx, vy,
   category, frames_seen)` 的长表。
2. 按 `track_id` 聚合，**只保留世界坐标下 >= 4 帧的轨迹**。
3. 对 `(t, x)` 与 `(t, y)` 分别做**线性回归**（最小二乘），斜率即
   `vx_meas` / `vy_meas`；`|v_meas| = hypot(斜率)`。
4. 与该轨迹**最后一次**出现的报告 `|v_report| = hypot(vx, vy)` 对比。

### 3.2 判据（冻结，不许事后调整）

| 编号 | 判据 | 门槛 |
|---|---|---|
| **V-I** | 有 >= 4 帧世界坐标的轨迹数 | 必须 >= 10 条，否则判「样本不足」、不出结论 |
| **V-II** | 「伪影轨迹」占比 | `\|v_meas\| < 0.3 m/s` **且** `\|v_report\| >= 1.0 m/s` 的轨迹占 **>= 70%** |
| **V-III** | 回归拟合质量 | 伪影轨迹的 `R² >= 0.5`（否则位移本身不可信，不能用来否证报告速度） |
| **V-IV** | 方向一致性 | 伪影轨迹里 `v_left` 与 `lateral` 反号的占 >= 80% |
| **V-V** | 分组 | `category`（lidar / raycast）× 有无 `ASYNC_RANGE` 各自报出占比 |
| **V-VI** | run-to-run | A 组与 B 组的 V-II 占比差 <= 15 个百分点 |

### 3.3 判定

- **V-II 与 V-III 同时满足** → 速度伪影**成立**。步骤 3 修法走「速度可信度门」。
- **V-II 不满足** → 速度伪影**推翻**。回到几何/时间窗修法，**重新预注册**，
  不得沿用本文件。
- **V-I 不满足** → 样本不足，**加跑**，不得用不足样本下任何结论。

---

## 4. 步骤 2b：走歪的量化（同一次采集，不加额外 run）

用户原话「不是走歪就是乱刹车」。「乱刹车」已有数字，「走歪」一直没有。

**用 `line_lat`**（相对感知标线的横向位置，`fsd_drive.py` 已有遥测字段），
**不用** `pair_width_m`——宽度是配对结果，不是自车相对车道的位置。

| 编号 | 判据 | 门槛 |
|---|---|---|
| **W-I** | `line_lat` 的绝对值分布 | 报出 p50 / p90 / max |
| **W-II** | 越界帧占比 | `\|line_lat\| > 0.9 m`（半车道宽 1.75 的一半）的帧占比 |
| **W-III** | 与配对模式的关系 | 按 `lane_pair_debug.mode` 分组报 `\|line_lat\|` p50 |
| **W-IV** | 与宽度的关系 | `mode=pair` 帧里 `\|line_lat\|` 与 `pair_width_m` 的相关系数 |

**W-III 是判定项**：若 `mode=pair` 的 `|line_lat|` p50 显著大于
`centre_line_own_lane`，说明宽配对（4.6–5.6 m）确实把车推离感知标线——
**这时「走歪」与缺陷 G 是同一个问题**，G 的优先级上升。
若两者相当，则「走歪」另有原因，G 只是宽度读数问题。

**W-IV 不做因果推断**，只报相关系数。

---

## 5. 步骤 5（并行，不串行）：G 的 mask + annotation 落盘

Antigravity 要求这一步与 F 并行。做法：

1. 加一个**只读**开关 `--pair-mask-out DIR`，对 `mode=pair` 且
   `width_m >= 4.0` 的帧导出：`road_mask`（PNG）+ `cands` 叠加图 +
   该帧的 `lane_pair_debug`。
2. 用 Tech 的 annotation 像素真值（`lane_line` 类）离线判定：
   **配对所取的两条线是否都是车道边线**，以及它们的**真实间距**。
3. 判据：

| 编号 | 判据 | 门槛 |
|---|---|---|
| **G-A** | 两条线都被 annotation 标为 `lane_line` | 是 → 4.6–5.6 m 是该路段真实宽度，**缺陷 G 撤销** |
| **G-B** | 右侧那条不是 `lane_line` | 是 → 配对选错线，按 G-H3 查色度 |
| **G-C** | 推算帧不受影响 | 26 个推算帧宽度仍恰好 3.5 |

**在 G-A/G-B 出结果之前，不改任何配对逻辑、不启用 `width_near`。**

---

## 6. 不做

1. 不改 `LANE_OFF_CENTER_WIDTH_MAX_M`（5.8）。它是拒绝规则的一部分，
   调低会拿 3.5 m 的**推算值**换 4.63 m 的**测量值**。
2. 不用 `gap(t*)` 那张表（已在 23B §9 作废，重复扣减 `v_ego·t*`）。
3. 不把「走廊外未进入」一律降为 `RISK_UNKNOWN`——那会放行真实横穿者。
4. 不在本轮加任何阈值常量。

## 7. 变更记录

- 2026-11-28 首版。判据 V-I…V-VI、W-I…W-IV、G-A…G-C 在采集前冻结。

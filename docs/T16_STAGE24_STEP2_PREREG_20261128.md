# 阶段 24 步骤 2 预注册：F 跨源伪速度与 G 走歪的取证（2026-11-28）

本文件是**预注册**。判据在采集**之前**冻结。
上一份 `T16_STAGE24_STEP1_PREREG_20261128.md` 的 V 系列已因 V-I 失败而作废
（见 `T16_STAGE24_STEP1_RESULTS_20261128.md` §1），W 系列已因 `line_lat`
口径无效而作废（同文件 §7.3）。**本文件取代它们，不继承任何未验证的阈值。**

## 0. 缘起与已被推翻的前提

### 0.1 上一轮的四条错误（已勘误，此处只列结论）

| 我原来以为 | 实际 | 依据 |
|---|---|---|
| `no_drivable_path` 因 `path` 判据漏了 hold | `safety_monitor.py:1254` 已 `path = served[0]` | §7.1 |
| 幽灵刹车 → 停车 → 死锁 | **先右甩**（`t=23.36 steer=+0.3988`，无刹车）→ 骑右白线 → 合法 fail-closed | §7.2 |
| `line_lat` 量走歪 | 它是 25 m 内**所有标线的算术均值**，不是车道中心偏移 | §7.3 |
| 年轻轨迹速度不可信 | **Simpson 悖论**：行驶帧所有帧龄都带 1–2 m/s 伪速度 | §7.4 |

### 0.2 目前唯一站得住的观测（**仍需本轮验证，不作结论**）

- 行驶帧 99 条 `RISK_BRAKING` 里 **90/99 是 `in_corridor=0 & predicted_intrusion=1`**
  （60 lidar + 39 raycast）——走廊外目标靠速度外推进入。
- 多帧轨迹的**世界坐标本身**在滑：B `tid=212` span (4.78, 2.02) m / 3.96 s
  → `|v_meas| ≈ 1.31 m/s`，且 `category` 从 `lidar` 跳成 `raycast`。
- `mode=pair` 的 `|center0|`：A **0.910**（>0.9 占 51.7%）/ B 0.370 / C 0.360。
  A 组横向跑偏是其余两组的 2.5 倍。

## 1. 红线（本轮不变，一条都不放宽）

1. 不放宽任何安全门，不改任何 `RISK_*` / `LANE_*` / `HYSTERESIS_*` 常量、任何阈值。
2. **本轮只落取证通道 + 只读取证，不改任何决策逻辑。**
3. **不碰 `no_drivable_path` / `PATH_HOLD`**——§7.2 已证明它是合法 fail-closed。
4. 不改 `TemporalRoadTracker`（`road_perception/temporal.py`）。
5. 不改 `WorldObjectTracker`（`temporal.py`）——本轮只取证，修法留到步骤 3。
6. 不动模型权重，不启动训练。
7. 一个提交 = 一个模块。

---

## 2. 通道一：`--track-trace-out DIR`（F 取证，方案 (b)）

### 2.1 落盘内容

每 tick 一行 JSONL，记录**全部** `out.tracks`（不再受 `n_braking > 0` 过滤）：

```json
{"t": 12.34, "ego_speed": 3.21, "pos": [x, y], "heading": h,
 "tracks": [{"track_id": 212, "x": ..., "y": ..., "vx": ..., "vy": ...,
             "matches": 7, "lost": 0, "category": "lidar"}],
 "braking_ids": [212, 246]}
```

- `braking_ids` = 该帧 `risk_debug` 命中的 `track_id` 集合（**复用已有字段，不重算**）。
- 与 `risk_debug` / verdict **完全解耦**：不改 `assess_obstacles`、
  不改 `SafetyVerdict`、不改 `_apply_obstacle_risk`。F-V 自动成立。
- 开关默认 **off**；不带 `--track-trace-out` 时行为与现在逐字节相同。

### 2.2 冻结判据（**只看 `ego_speed > 1.0` 的行驶帧，且 `--traffic 0`**）

| 编号 | 判据 | 门槛 |
|---|---|---|
| **F-T1** | 行驶帧中连续观测 `>= 4` 帧的轨迹数 | **>= 20**，否则样本不足、不出结论 |
| **F-T2** | 被判 `RISK_BRAKING` 且 `in_corridor=0 & predicted_intrusion=1` 的轨迹中，生命周期内发生 `lidar <-> raycast` 类别切换的比例 | 报出数值，**>= 50%** 判「跨源跳变为主因」 |
| **F-T3** | 轨迹世界质心的 `\|v_meas\|`（首尾位移 / 时间）分布 | `\|v_meas\| p50 >= 0.5 m/s` 判「世界坐标确实在滑」，否则判「位置稳定、问题在求导」 |
| **F-T4** | `\|v_meas\|` 与 `\|v_report\|` 的差 | 报出 `\|v_meas − v_report\| p50`；`<= 0.3 m/s` 判「报告速度与世界位移一致」（即 tracker 没错，错在别处） |

### 2.3 判定

- **F-T1 不满足** → 样本不足，**加跑**，不得下任何结论。
- **F-T2 >= 50% 且 F-T3 p50 >= 0.5** → 跨源跳变成立，步骤 3 从**跟踪层**修。
- **F-T2 < 50% 但 F-T3 p50 >= 0.5** → 世界坐标在滑但不是跨源引起，
  需在步骤 3 前补查「连续路侧聚类随自车滑动」。
- **F-T3 p50 < 0.5** → 世界坐标稳定，问题在速度求导/EMA；
  修法改在 `obstacle_risk` 之外的速度估计处，**重新预注册**。

### 2.4 必须同时写的防回归单测

修法未做，但判据要求先证明「真横穿动态车」不会被误伤：

1. 一条 `category=vehicle` 的真实横穿轨迹（世界坐标真在动）**仍须**触发
   `predicted_intrusion=1`。
2. 一条 `category=raycast` 的静止路侧目标**不得**触发（这条是本轮要证的目标，
   但**修法前不得写成通过**——它是修法的验收项，不是本轮的门槛）。

> 说明：单测 2 在修法前**必须红**。本轮不实现修法，所以只在预注册里登记
> 「修法完成后它必须变绿」，本轮不写这条测试，避免制造假通过。

---

## 3. 通道二：`--pair-mask-out DIR`（G 取证）

### 3.1 落盘内容

对 `mode=pair` 且 `width_m >= 4.0` 的帧导出：

- `road_mask` PNG（带时间戳文件名）
- `cands` 叠加图（把每个候选的 `med_lat` / `color` / 来源画在原帧上）
- 该帧的 `lane_pair_debug` JSON

### 3.2 冻结判据

| 编号 | 判据 | 门槛 |
|---|---|---|
| **G-A** | 两条线都被 Tech annotation 标为 `lane_line` 且真实间距 4.6–5.6 m | 是 → 该路段真实宽度如此，**缺陷 G 撤销** |
| **G-B** | 右侧那条不是 `lane_line` | 是 → 配对选错线，按 G-H3 查色度/几何 |
| **G-C** | 推算帧宽度仍恰好 3.5 | 报出帧数 |

### 3.3 走歪的正确口径（**不再用 `line_lat`**）

| 编号 | 指标 | 说明 |
|---|---|---|
| **W'-I** | `mode=pair` 的 `\|center0\|` p50 / p90 / `>0.9 m` 占比 | 主指标 |
| **W'-II** | `left_med`（黄线距）`< 0.9 m` 的帧占比；`right_med`（白线距）`> -0.9 m` 的帧占比 | 单侧压线 |
| **W'-III** | `route_dist` p50 / max | **仅评估用真值侧**，不作控制输入 |
| **W'-IV** | `\|steer\| > 0.25` 的阶跃帧 | 逐帧记录，回溯每帧的 `mode` / `center0` / `cand_switch` |

**判定**：`W'-I` 的 A 组复现 `>0.9 m` 占比 **>= 40%**，且 `W'-IV` 的阶跃帧里
`center0` 与 `steer` 同号的比例 **>= 60%** → 「宽配对 `center0` 偏置驱动右甩」成立，
**走歪与缺陷 G 是同一个问题**。

---

## 4. 采集

### 4.1 配置（与 23B / STEP1 一致，只加两个开关）

```
scripts/m5_cq_fsd_drive.py --runtime tech --map east_coast_usa
  --teleport -163.23 920.46 168.45 --goal -310.19 950.49
  --seconds 40 --speed 7 --steps 3 --cam-w 536 --cam-h 403
  --lane-mode sensor --strict --no-dqn --ring front --traffic 0
  --cq-model data/road_perception_models/cq_fast_s42/best.pt --cq-long-side 0
  --track-trace-out logs/stage16/s24s2_trace_<run>
  --pair-mask-out   logs/stage16/s24s2_mask_<run>
```

- `BEAMNG_ASYNC_RANGE=1`（STEP1 已证明异步不是主因，回到与 23B 一致的基准）。
- **跑 2 次**，用于 run-to-run 校验（F-T2 / F-T3 / W'-I 的两次差）。
- **不并发**。每组跑完先枚举并结束残留 BeamNG 进程。

### 4.2 run-to-run 判据

| 编号 | 判据 | 门槛 |
|---|---|---|
| **R-I** | F-T2 两次差 | <= 20 个百分点 |
| **R-II** | F-T3 的 `\|v_meas\|` p50 两次差 | <= 0.3 m/s |
| **R-III** | W'-I 的 `>0.9 m` 占比两次差 | <= 15 个百分点 |

任一 R 判据超差 → 该指标 **n=1 不可用**，需加跑，不得单次定案。

---

## 5. 收手条件

全部满足才算 STEP2 完成：

1. F-T1…F-T4 全部有数，且 F-T1 达标（否则加跑）。
2. G-A / G-B 有 annotation 像素真值定论（不能是"看起来像"）。
3. W'-I…W'-IV 有数，且 W'-IV 的阶跃帧有逐帧归因。
4. R-I / R-II / R-III 全部在阈值内，或明确标注某指标 n=1 不可用。
5. 两条通道的开关**默认 off**，带与不带时 `pytest tests/` 全绿且
   决策字段逐字节相同（F-V 在通道层的对应断言）。

## 6. 不做

1. 不改 `no_drivable_path` / `PATH_HOLD` / 任何安全门。
2. 不改 `WorldObjectTracker` / `assess_obstacles` / 任何算法语义。
3. 不在本轮实现修法（步骤 3 才做，且需再次送审）。
4. 不用 `line_lat` 衡量走歪。
5. 不用 `frames_seen` 做速度可信度门（§7.4 已推翻）。
6. 不启用 `width_near`。

## 7. 变更记录

- 2026-11-28 首版。判据 F-T1…F-T4、G-A…G-C、W'-I…W'-IV、R-I…R-III
  在采集前冻结。取代 STEP1 的 V 系列与 W 系列。

# T16 阶段 15 预注册：丢失的 track 不得用旧速度外推

**日期**：2026-11-27
**状态**：预注册（实施前冻结）
**前置**：`docs/T16_STAGE14_OBSTACLE_CONTACT_GEOMETRY_PREREG_20261126.md` §6.2
**触发**：阶段 14 收官后 `xy6 --seconds 40` 仍有 3 帧 `hard_collision`
停车；探针 190 次调用抓到 8 个 `hard_collision`，其中 **7 个用的是
本帧已经丢失的 track**。

---

## 0. 一句话

`assess_obstacles` 的 `predicted_intrusion` 用 `(vx, vy)` 外推 3 s，
**完全不看 `lost`**。一个本帧根本没观测到的 track，拿它上一次观测时
的旧速度预测未来，判出真实几何不可能的横穿，走廊外的静止结构物因此
触发 `hard_collision` 停车。本阶段只改这一条：**丢失超过 0 帧的 track
不参与 `predicted_intrusion`**，其他一切不变。

---

## 1. 取证（`logs/stage14/obstacle_tracks_40s.jsonl`，190 次调用）

### 1.1 8 个 `hard_collision` 里 7 个是丢失 track

| call | id | `lost` | `matches` | \|v\| | `contact` m |
|---|---|---|---|---|---|
| 73 | 314 | **1** | 14 | 1.92 | 2.57 |
| 76 | 314 | **2** | 14 | 1.92 | 2.94 |
| 77 | 314 | **2** | 14 | 1.92 | 2.26 |
| 78 | 314 | **3** | 14 | 1.92 | 2.94 |
| 79 | 314 | **3** | 14 | 1.92 | 2.26 |
| 80 | 314 | **4** | 14 | 1.92 | 2.94 |
| 81 | 314 | **4** | 14 | 1.92 | 2.26 |
| 110 | 323 | 0 | 27 | 3.23 | 2.35 |

`id=314` 在 call 31 首次出现，`matches` 停在 14 后再也不涨——
**最后 6 次调用它一次都没被重新观测到**，速度却冻结在 1.92 m/s
持续参与 3 s 外推。

### 1.2 世界坐标证明它是静止物

`id=314` 在 call 69–81 的 13 次调用里世界位移 **0.00–0.01 m**。
跟踪器报 `v_lat = +1.86 m/s` 且**连续 12 次完全不变**（EMA 把噪声
平滑成了稳定值）。

### 1.3 `lost` 在现有代码里只用于 `confirmed`

`obstacle_risk.py:477-478`：

```python
lost = int(getattr(tr, "lost", 0) or 0)
confirmed = frames_seen >= int(min_confirm_frames) and lost == 0
```

`confirmed` 只影响「未确认目标能否限速」（C4 门）。`predicted_intrusion`
的采样循环（`_predicts_intrusion`）**没有任何 `lost` 判断**。

### 1.4 `lost>0` 的占比

25194 个 track-frame 里 8300 个 `lost>0`（32.9%）。其中「走廊外 且
`contact <= 3`」的 11 条——正是会被误判进接触带的集合。

### 1.5 为什么不能靠位移/方向阈值

我试过两条启发式，都**不成立**，记录在此避免重走：

- **位移 > 1.5 m 即丢**：实测位移分布 0.5–2.5 m 连续单调递减，无
  双峰。真实车辆 0.45 s 走 2 m（4.4 m/s）完全可能，切不出来。
- **位移方向与速度方向一致性**：实测大位移样本方向差中位仅 **9°**。
  因为 `vx = Δx/dt` 本身就是那次位移算出来的——**循环论证**，
  判据恒成立，没有区分力。

这两条都放弃了。剩下唯一确定的事实是：**丢失的 track 没有当前信息**。

---

## 2. 冻结方案

### 2.1 唯一改动

在 `_predicts_intrusion` 的调用处：`lost > 0` 的 track **不做预测**
（`predicted_intrusion = False`）。

```python
lost = int(getattr(tr, "lost", 0) or 0)
...
predicted_intrusion = (lost == 0 and _predicts_intrusion(...))
```

### 2.2 为什么这是收紧而非放松

- 丢失的 track **仍然参与全部其他判定**：`in_corridor`、接触带距离
  `contact_m`、`hard_collision`（若真在走廊内）、`braking_obstacle`、
  `roadside_clutter`。只是**不再被外推**。
- 一个真在车前的障碍，即使 `lost=1`，只要 `contact_m <= 3` 且
  `in_corridor`，仍然 `hard_collision` + `stop`（分支顺序不变）。
- 只有「走廊外 + 靠 3 s 外推才可能进入走廊」这一种情形会受影响——
  而这类条目本来就没有当前观测支撑。

### 2.3 阈值

**一个都不改。** `RISK_CONTACT_BAND_M`、`RISK_STOP_MARGIN_M`、
`RISK_TTC_BRAKE_S`、`RISK_BRAKE_DECEL_MPS2`、`RISK_STATIC_OBJ_MAX_MPS`、
`RISK_PREDICT_HORIZON_S` 全部保持。

---

## 3. 红线

1. 不得修改任何 `RISK_*` 常量。
2. 不得修改跟踪器 `WorldObjectTracker`（本轮不碰，见 §5）。
3. 走廊内目标的 `hard_collision` 判定必须逐位不变。
4. `lost=0` 的目标，`predicted_intrusion` 必须与修改前完全一致。
5. 若实施中发现必须放宽阈值才能过验收，停手交审。

---

## 4. 验收

### 4.1 单测（`tests/test_obstacle_risk.py`）

1. `lost=0` 的横穿目标仍然 `predicted_intrusion=True`（回归）。
2. `lost=1` 的同一目标 `predicted_intrusion=False`。
3. `lost=1` 但**走廊内**且在接触带内 → 仍然 `hard_collision` + `stop`。
4. `lost=1` 且走廊外、`contact > 3` → `roadside_clutter`，不限速。
5. 走廊内 `lost=0` 条目的所有字段逐位不变。
6. 变异验证：把 `lost == 0` 撤掉，第 2 条必须挂。

### 4.2 离线回放

用 `logs/stage14/obstacle_tracks_40s.jsonl` 的真实 track 重放：
- `hard_collision` 应从 8 降到 1（只剩 `lost=0` 的 `id=323`）
- 走廊内条目 `distance_m` 逐位不变
- 没有任何条目变得「更紧急」

### 4.3 活体

`xy6 --seconds 40`（同参数）：
- `risk_stop` 帧数从 3 降到 ≤1
- 行驶距离、最长连续时长不得劣化
`known_line` 140 m 回归不得劣化。

---

## 5. 明确不修的部分

### 5.1 跟踪器本身（`match_m = 2.5 m`）

`id=314` 的 1.92 m/s 来自**重关联到另一个散点**：每 3 次调用世界位置
跳 0.55–2.48 m，`vx = Δx/dt` 直接吃下跳变。改 `match_m` 或引入点云
聚类会改变所有下游输入分布，需要单独预注册。

### 5.2 `lost=0` 但仍虚高的速度（`id=323`，3.23 m/s）

它本帧确实被观测到，只是新点恰好落在 `match_m` 边界上。本阶段的
`lost` 判据管不到它。留着，如实记录。

### 5.3 DQN 纵向限速（已由阶段 16 更正）

~~`plan_speed` 3.8–3.9 而 `final_target_speed` 被压到 0.0–1.5。与安全门
无关，是选项 C 「≥20 s 连续」的另一半瓶颈。~~

**更正**：DQN 有 `max(0.5, …)` 下界压不到 0.0；`final_target_speed=0.0`
的帧 `speed_cap` 是 `['monitor']` / `['minimal']`。真实瓶颈是
`body_crosses_boundary` 的二值悬崖（阶段 16 §3）。剥掉 DQN 后
`v<0.2` 仍有 8 帧，但最长连续升到 25.6 s，**首次过 20 s**。

---

## 6. 实施记录

### 6.1 代码改动

`beamng_autopilot/obstacle_risk.py` 一行判定：

```python
predicted_intrusion = (lost == 0 and _predicts_intrusion(...))
```

`lost` 在第 477 行已经取好，改动不增加函数长度（债务上限 219 未变）。
`RISK_*` 常量一个未改。

### 6.2 单测

`tests/test_obstacle_risk.py` 新增 4 条（41 → 45）：

```
test_a_lost_track_is_not_extrapolated_into_the_corridor
test_a_lost_track_in_the_corridor_still_stops
test_a_lost_track_beside_the_car_caps_nothing
test_losing_the_track_is_the_only_thing_that_changes
```

**变异验证**：把 `lost == 0 and` 撤掉，3 条测试立即失败
（`test_a_lost_track_is_not_extrapolated_into_the_corridor`、
`test_a_lost_track_beside_the_car_caps_nothing`、
`test_losing_the_track_is_the_only_thing_that_changes`）。
最后一条同时锁定「除了预测，其他字段逐位不变」。

### 6.3 取证工具的缺陷已修（这是本阶段的方法学收获）

阶段 14 的探针**只记录了 tracks 和 verdict，没记录 `path` 和 `grid`**，
导致 `call 110` 那个 `hard_collision` 离线复现不出来——用无 `path`
的重放得到的是 `roadside_clutter`。我当时只能"解释不了"。

阶段 15 的探针（`probe_full.py`，仓库外）补记了 `path`（完整折线）、
`corridor_half_m`、`contact_band_m` 和 `grid` 证据摘要。**重放保真度
从"部分不一致"提升到 173/173 = 100.0%**（所有 verdict kind 逐条相同）。

这条经验应当固化：**任何影响 verdict 的输入都必须进探针**，否则
离线结论不可靠。

### 6.4 活体验收

`xy6 + 179.9 m 真 goal`，`--seconds 40`，`--lane-mode sensor
--strict --speed 7`：

| 指标 | 阶段 14 | 阶段 15 |
| --- | ---: | ---: |
| 帧数 | 72 | **70** |
| 停车帧（v<0.2） | 12 | **10** |
| `risk_stop` | **3** | **0** |
| `hard_collision` 帧 | 3 | **0** |
| 行驶距离 | 89.2 m | **93.9 m** |
| 均速 | 2.29 | **2.47** |
| 最长连续 | 17.4 s | **17.9 s** |
| `lane_src=sensor` | 72/72 | 70/70 |

`known_line` 140 m 回归：**77.8 m / 均速 2.65 / 最长 13.2 s /
`risk_stop` 0**，与阶段 14 完全一致，未劣化。

### 6.5 `lost` 门不是空转

用带 `path` 的真实数据做对照实验（把 `lost` 临时清零 vs 保留）：

- **2/173** 次调用改变了 `stop`
- **16/173** 次调用改变了 `kind`

方向正确：去掉门 → 更多 stop。它不是"没有作用"，而是**拦掉了本不该
发生的停车**。

### 6.6 仍在的 3 个 `hard_collision`（未导致停车）

新探针在 173 次调用里抓到 3 个 `hard_collision` 条目，全是 `id=680`：

| call | `d` | `lat` | `in_corridor` | `intrusion` | `frames` |
| --- | ---: | ---: | --- | --- | ---: |
| 162 | 2.88 | −2.04 | False | **True** | 15 |
| 165 | 2.67 | −2.19 | False | **True** | 16 |
| 167 | 2.66 | −2.19 | False | **True** | 17 |

`contact = hypot(2.88, 0.44) = 2.91 <= 3.0`，且 `lost=0`（本帧在观测）、
`intrusion=True`。**这是判据正确的输出**：一个被持续观测 15+ 帧、
真实距离 2.9 m、正在朝走廊移动的目标。它们没有导致停车，说明下游
层级（`_contradicted` 的栅格佐证或纵向控制）吸收了它。

### 6.7 门禁

见 §6.8。

### 6.8 结果

（全量 pytest 跑完后填写）
**全量 `pytest tests/ --ignore=tests/test_seg_autoloop.py -p no:randomly`：
EXIT=0，0 FAILED / 0 ERROR，100% 完成。**
`scripts/m5_debt_meter.py --check`：OK，无新增债务（最长函数 2519 未变）。
提交按单模块拆分，未 `git push`。

**选项 C 的状态**：`xy6 + 179.9 m 真 goal` 40 s 跑到 **0 `risk_stop`**、
**0 `hard_collision` 帧**、**93.9 m**、**最长连续 17.9 s**、
全程 `lane_src=sensor`。

`0 停车` 这一条在安全门意义上达成了（`risk_stop` 与 `hard_collision`
均为 0）；但 `v < 0.2` 的帧仍有 10 个。本文档原先把它们归因于
「DQN 把 `final_target_speed` 压到 0」——**该归因已被阶段 16 否证**，
详见 `docs/T16_STAGE16_NO_DQN_CONTROL_PREREG_20261127.md`：

- `action_to_target` 有 `max(0.5, …)` 下界（`rl/dqn_runtime.py:50`），
  DQN 压不到 0.0；
- `final_target_speed = 0.0` 的帧 `speed_cap` 是 `['monitor']` /
  `['minimal']`，不是 `['dqn']`；
- 真因是 `body_crosses_boundary`（`minimal_risk` → `target=0.0`）
  与 `obstacle_risk` 制动带的急刹，低速帧是**急刹谷底**；
- `--no-dqn` 对照仍有 8 帧 `v<0.2`，但最长连续从 18.6 s 升到 **25.6 s**
  ——**首次达成 `≥20 s`**。

`≥20 s 连续巡航` 在 `--no-dqn` 下达成（25.6 s / 23.0 s 两种计时法），
在带 DQN 的默认模式下仍未达成（17.0–18.6 s）。

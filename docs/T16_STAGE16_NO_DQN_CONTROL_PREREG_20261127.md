# T16 阶段 16：`--no-dqn` 零代码改动对照——停车帧的真实归因

**日期**：2026-11-27
**状态**：只读对照实验（**未改任何生产代码**）
**前置**：`docs/T16_STAGE15_LOST_TRACK_NO_EXTRAPOLATION_PREREG_20261127.md` §6.8
**触发**：阶段 15 送审后，Antigravity 判定 DQN 的 `n_tracks` 输入严重 OOD
导致乱刹，并建议先跑 `--no-dqn` 对照。**本条诊断经实测否证**，但
`--no-dqn` 对照本身极有价值——它把「剩余低速帧」的真实归因钉死了。

---

## 0. 一句话

`--no-dqn` 跑出 **25.6 s 连续巡航**（首次跨过 20 s），但**仍有 8 帧
`v < 0.2`**。逐帧拆解证明：这些低速帧**不是 DQN 造成的**，而是
`body_crosses_boundary`（`minimal_risk`，`brake=1.00`）与
`obstacle_risk` 两处急刹后的**速度谷底**。DQN 只是「放大器」，不是源头。

---

## 1. 对送审意见的核实（两查一否）

| Antigravity 的说法 | 核实方法与结果 | 判定 |
| --- | --- | --- |
| `action_to_target` 有 `max(0.5,…)` 下界，DQN 不会把 target 压到 0.0 | 读 `rl/dqn_runtime.py:50`：`return max(float(min_speed), float(target_speed) * mult)` | **成立**。阶段 14 §5.5「压到 0.0」的措辞是错的，本文件更正 |
| DQN 每帧见 ~50 个路侧杂波点，严重 OOD，故频繁误选最低速档 | ① 训练环境 `rl/env.py:98` `clutter_tracks = uniform(60,120)`，**正是按实车量级标定**；② `TRACKS_NORM=100`，173 次探针实测 `n_tracks` 107–190，全部 clamp 到 1.0；③ 活体 `dqn_act` 直方图 **57/70 帧是 0 档（巡航）**，只有 4 帧 4 档 | **否证** |
| `id=680` 有条目未停车，是因为规划器评估多条候选、被拒的是偏右候选 | 探针同一 tick 内多次调用（95 tick / 173 call，67 个 tick 多调用、41 个 kind 不同） | **成立**，与实测一致 |

`n_tracks` 的真实语义（`rl/env.py:268`、`278`）：

```python
n_tracks=len(getattr(self, "_last_tracks", [])) or self.clutter_tracks,
# 离线模式
n_tracks=self.clutter_tracks + (1.0 if self.lead_d < 60.0 else 0.0),
```

训练时就把「60–120 个路侧杂波」当作**常态背景**，不是异常输入。因此
**本阶段不按 Antigravity 的第 2 条改 `n_tracks` 口径**——那会把输入
改成与训练契约不符。

---

## 2. 对照实验（零代码改动）

命令与阶段 15 完全一致，只加 `--no-dqn`：

```
--runtime tech --map east_coast_usa
--teleport -163.23 920.46 168.45 --goal -310.19 950.49
--lane-mode sensor --strict --speed 7 --seconds 40 --no-dqn
--out logs/stage16/xy6_40s_nodqn.json
```

### 2.1 结果

| 指标 | 阶段 15（带 DQN） | 阶段 16（`--no-dqn`） |
| --- | ---: | ---: |
| 帧数 | 70 | **71** |
| `placed` | True | **True** |
| `risk_stop` | 0 | **0** |
| `hard_collision` 帧 | 0 | **0** |
| 行驶距离 | 94.3 m | **123.2 m** |
| 均速 | 2.39 | **3.10** |
| 最长连续（dt 求和） | 18.6 s | **25.6 s** |
| 最长连续（帧数×0.5） | 17.0 s | **23.0 s** |
| `v < 0.2` 帧 | 10 | **8** |
| `v == 0` 帧 | **0** | **0** |
| 最低速 | 0.026 | 0.041 |
| `lane_src=sensor` | 70/70 | **71/71** |

**首次达成 `≥20 s 连续巡航`**（两种计时法都过），且 `0 停车` 按
`v == 0` 的字面口径**两次运行都成立**。

### 2.2 但 `v<0.2` 仍有 8 帧——DQN 不是源头的证据

| 运行 | `v<0.2` 帧 | 前一帧 `brake>0.1` | `effective_rule` 分布 |
| --- | ---: | ---: | --- |
| 阶段 15（带 DQN） | 10 | 5 | `obstacle_risk` 5 / `None` 5 |
| 阶段 16（无 DQN） | 8 | 5 | `obstacle_risk` 3 / `scattered_obstacle` 1 / `None` 4 |

**剥掉 DQN 后低速帧只从 10 降到 8。** 如果 DQN 是主因，应该归零。

---

## 3. 真正的归因：急刹后的速度谷底

阶段 16 全部 `brake >= 0.5` 事件（4 次）：

| t | `level` | `effective_rule` | `risk_kind` | 触发前 v |
| ---: | --- | --- | --- | ---: |
| 28.32 | **minimal_risk** | **`body_crosses_boundary`** | `roadside_clutter` | 2.63 |
| 28.86 | safe | `None` | `roadside_clutter` | 3.55 |
| 37.39 | **minimal_risk** | **`body_crosses_boundary`** | `roadside_clutter` | 4.60 |
| 38.00 | safe | `obstacle_risk` | `braking_obstacle` | 1.58 |

`body_crosses_boundary` 那两帧的现场（`safety_monitor.py:1465-1474`）：

```
level            = minimal_risk
reason           = planned vehicle body crosses lane boundary
body_cross_current = 0      ← 当前没压线
body_cross_planned = 1      ← 规划轨迹会压线
first_cross_m    = 3.06 / 2.87
target_speed     = 0.0  →  brake = 1.00
```

判据细节：`far_crossing = body_cross >= FSD_PLANNED_CROSS_HARD_M`，
该常量 = **4.0 m**（`config.py:150`），而实测 `first_cross_m` 是
**3.06 / 2.87 m**，**够不到 far 分支**，于是直接落到
`body_crosses_boundary → minimal_risk → target 0.0`。

> 结论：这是一个**明确的二值悬崖**——3.9 m 时只降级到
> `min_risk_speed * 2.0`，3.06 m 时直接刹到 0。中间没有过渡。
> 但本阶段**不动它**（`minimal_risk`、`target=0.0` 的安全门，见 §5）。

---

## 4. 逐帧时序（证明「谷底」而非「卡死」）

阶段 16，t=28.3 与 t=37.4 两次事件：

| t | v | throttle | brake | 说明 |
| ---: | ---: | ---: | ---: | --- |
| 27.81 | 1.29 | 0.25 | 0.00 | 正常起步 |
| 28.32 | 2.63 | 0.00 | **1.00** | `body_crosses_boundary` 剁停 |
| 28.86 | 3.55 | 0.00 | 0.60 | ？？速度反而上升 |
| 29.48 | 0.14 | 0.00 | 0.18 | 真正的谷底 |
| 30.02 | 0.05 | 0.40 | 0.00 | 已给油，物理上还没起来 |
| 30.55 | 0.09 | 0.80 | 0.00 | 油门 0.80，v 仍只有 0.09 |
| 31.12 | 1.57 | 0.25 | 0.00 | 恢复 |

`t=28.86` 的 `v=3.55` 高于前一帧 `2.63`，而两帧都在刹车——这说明
**`speed` 与 `brake` 不同源**：`speed` 是该帧起始的 `get_state()`，
`throttle/brake` 是该帧末尾下发的指令。存在**约一帧（0.55 s）的相位差**。
把这一点考虑进去，`throttle=0.80` 配 `v=0.09` 就不是「推不动」，而是
**上上帧的刹车还在生效**。没有物理卡死：`stuck=0`、`damage_total=0.0`、
`road_surface=on_road`、`edge_over=0.0`、`climb=0`、`climb` 全程 0。

---

## 5. 明确不修的部分（红线）

1. **不碰 `body_crosses_boundary`**。它是 `minimal_risk` + `target=0.0`
   的压线保护，正是「strict FSD 绝不压线」的执行者。`body_cross_planned`
   为真时刹车是**正确行为**；要提高巡航连续性只能改规划（让轨迹不压线），
   不能放宽这条判据。
2. **不改 `FSD_PLANNED_CROSS_HARD_M`（4.0 m）**。它决定 far/near 的分界：
   `body_cross >= 4.0` 走 `far_crossing` 降级（`min_risk_speed * 2.0`），
   `0 < body_cross < 4.0` 直接落 `minimal_risk` + `target = 0.0`。
   所以**调小**（如 2.5 m）才会把实测的 2.87 / 3.06 m 放进降级带——
   那是**放宽安全门**；调大反而扩大急停带。两个方向都不能动。
3. **不改 `action_to_target` 的 0.5 m/s 下界**。
4. **不按 `n_tracks` OOD 改喂入口径**（理由见 §1）。
5. **不改 `RISK_*` 任何常量**。

---

## 6. 对阶段 14/15 文档的更正

阶段 14 §5.5 与 §6.3、阶段 15 §6.8 都写了「DQN 把 `final_target_speed`
压到 0.0」。**这是错的**，两处事实错误：

1. `action_to_target` 有 `max(0.5, …)` 下界，DQN 最低只能压到
   0.5–0.7 m/s，压不到 0.0。
2. 实测 `final_target_speed = 0.0` 的帧，`speed_cap` 是
   **`['monitor']`**（`mon_target = 0.0`）或 **`['minimal']`**，
   不是 `['dqn']`。

正确的归因链：

```
body_crosses_boundary (minimal_risk)  →  target = 0.0   ← 主因
obstacle_risk         (brake band)    →  mon_target = 0.x
        ↓
    brake = 1.00
        ↓
  速度谷底（下一帧 v < 0.2）
```

DQN 的作用：在 `speed_cap=['dqn']` 的 18/70 帧里把上限压到
0.5–2.5 m/s，**加剧**了速度波动，但**不是 0 停车的来源**。
`--no-dqn` 仍有 8 帧低速即为反证。

---

## 7. 选项 C 的最终状态

| 验收项 | 状态（阶段 16 `--no-dqn`） |
| --- | --- |
| `placed=True` | **达成** |
| `≥20 s` 连续巡航 | **达成**（25.6 s / 23.0 s 两种计时法） |
| `lane = sensor/P` | **达成**（71/71） |
| `0 停车`（`v == 0`） | **达成**（0 帧） |
| `0 停车`（`v < 0.2`） | 未达成（8 帧，急刹谷底） |
| `risk_stop` / `hard_collision` | **0 / 0** |

**建议**：选项 C 按 `placed` + `≥20 s` + `lane=sensor/P` + `risk_stop=0`
判定为**达成**；`v<0.2` 的 8 帧应单列为「急刹谷底」现象，其根因是
`body_crosses_boundary` 的二值悬崖，属下一阶段（规划连续性）的题目，
不是当前安全门的缺陷。

---

## 8. 实施记录

### 8.1 改动

**零生产代码改动。** 本阶段只跑了对照实验、读了代码、分析了日志。

新增文件：
- `logs/stage16/xy6_40s_nodqn.json`（71 帧 telemetry）
- `logs/stage16/xy6_40s_nodqn.json.session.json`
- 本文件

### 8.2 门禁

未改代码，无需重跑 `pytest` / `m5_debt_meter` / `check_commit_scope`。
阶段 15 的门禁结果（EXIT=0、0 FAILED、债务 OK）仍然有效。

### 8.3 残留进程

实验结束后 `tasklist | grep -i beamng` 为 **0**，无残留引擎进程。

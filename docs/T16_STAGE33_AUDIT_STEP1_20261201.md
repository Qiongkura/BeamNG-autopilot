# 阶段 33 Step 1：离线根因审计（不跑游戏）

> 上游：`T16_STAGE32_RESULT_PAIR_GEOMETRY_20261201.md` §8（转阶段 33 的三条主线）。
> 授权：Antigravity 2026-12-01 阶段 33 Step 1，三项定位。
> 数据：`logs/stage16/s32_live_r1/r2/r3`（各 75/74/74 帧，s32 基线代码）。
> 本文件只记录实测与代码路径，不给修复方案。

## 0. 一句话

三项全部定位。**没有一项是"阈值太严"**：第 1 项是三道互不相通的门各挡一次
（证据在，门各自看不见）；第 2 项是三道曲率减速机制都以 ≥12 m / ≥40° 为触发，
而失效发生在 1 个 tick 的横向采样跳变；第 3 项已确认为出车道后的合法 fail-closed。

## 1. 第 1 项：`mirror_ok=True` 为何被判成 `perception-unavailable`

### 1.1 先纠正一个措辞：`mirror_ok` 不是融合放行牌

`pairing.py:1288` 里 `mirror_ok` 只有一行：

```python
debug["mirror_ok"] = conf >= LANE_MIN_CONF
```

它是**配对层**「镜像推断的置信度过线了」，与融合层的
`_mirror_near_ok` / `_mirror_right_ok` **没有任何关系**。
拿它当"这帧本该被放行"的证据会误导：真正决定去留的是融合与
`select_lane_reference`，两者都不读这个字段。

### 1.2 按 run 分解 PU 的构成（推翻"38 帧同为误杀"）

| run | 帧数 | PU | `mirror_right` | `mirror_left` | 无候选 |
|---|---|---|---|---|---|
| r1 | 75 | 54 | 0 | 0 | **54**（`mode=none`）|
| r2 | 74 | 44 | **38** | 1 | 6 |
| r3 | 74 | 39 | 1 | **34** | 4 |

**r3 的 34 帧 `conf=0.29 < LANE_MIN_CONF=0.30`，`mirror_ok=False`** ——
这是合法拒绝，fail-closed 正确，不属于本项。

**r1 的 54 帧全部 `mode=none`**（配对层一个候选都没产出），见 §1.4。

本项真正要解释的是 **r2 那 38 帧**：i=27–63 的 37 帧里有 **35 帧是 PU**
（只有 i=55 `sensor/pair`、i=59 `sensor/centre_line_own_lane` 两帧短暂恢复），
另有 i=18/19、i=69、i=73 四帧零散。

### 1.3 r2 的 38 帧：三道门各挡一次

逐帧实测（i=27–63 的稳定段）：

| 量 | 值 |
|---|---|
| `lane_pair_debug.mode` | `mirror_right` |
| `conf` | 0.64（`mirror_ok=True`）|
| `span` | 39.9 m |
| `right_kind` | **`thin`** |
| `cands[-1].start_s` | **3.5–3.6 m** |
| `cands[-1].near_n` | 79–150 |
| `cands[-1].near_med` | −2.2 到 −2.5 |
| `lane_side_off_m` | **−3.015** |
| `lane_side_limit_m` | −0.2 |
| `lane_reject` | **空串**（没被拒）|
| `lane_fusion_debug.chosen` | `conf 0.485, span 9.0, sources ['lidar','right']` |

**门 1 —— `_mirror_right_ok`（fusion.py:335，tracking.py:450）**

```python
near = rel[rel[:, 0] <= LANE_RIGHT_MIRROR_NEAR_M]   # 3.0 m
if len(near) < 2:
    return False
```

实测 `start_s` 最小 3.5 m > 3.0 m → **没有顶点落在近场窗内** → False。
融合第 326–337 那条「单边 vision 镜像」分支因此不成立。

**门 2 —— 融合第 343 行分支的 kind 白名单（fusion.py:343-354）**

```python
elif (vision_ok
        and not vision_frame.paired
        and "vision" in tuple(vision_frame.sources)
        and float(vision_frame.confidence) >= 0.35
        and (vision_frame.left_kind in ("solid", "dashed")
             or vision_frame.right_kind in ("solid", "dashed"))
        ...
```

`right_kind == "thin"` → **不在白名单** → 不成立。

**门 3 —— 于是落到 `elif lidar_ok: chosen = lidar_frame`（fusion.py:355）**

选中的是 LiDAR 帧（`sources=['lidar','right']`，conf 0.485，span 9.0）。
而 strict 的单边漆线兜底 `_trusted_single_paint`（reference.py:858）
**明确接受 `thin`**（`min_conf = 0.35 if kinds & {"solid","dashed","thin"}`），
但它第一行就是：

```python
sources = tuple(getattr(lane_frame, "sources", ()) or ())
if "vision" not in sources:
    return False
```

LiDAR 帧没有 `vision` → **返 False**。整条 strict 级联走到
`_strict_perception_reference` 最后的 `else`（reference.py:1367）
把 `lane_ref/lane_left/lane_right/lane_width` 全清 → `lanes_src=perception-unavailable`。

### 1.3.1 一次自我更正：`lane_frame` 连续 33 帧相同不是缓存 bug

我一度把 r2 i=28–60 连续 33 帧 `chosen = {0.485, 9.0, ['lidar','right']}`
逐 bit 相同判成"融合 hold 在回放缓存帧"。验算后推翻：

- `choose_sensor_lane` 第 412–415 行在 `src` 相同时**无条件返回新帧**并更新
  `last`，不存在"同源不动"的分支；
- `range_sched.state` 在这 33 帧里**每帧都是 `scanned`**，
  `range_age_s` 0.50–0.55 s，`lidar_poll_ms` 5.5–17.3 且逐帧变化；
- `n_tracks` 从 133 单调降到 84，说明 LiDAR 在真实观测一个**变化的**环境。

结论：车静止（`speed` 0.000–0.002）+ 静止的墙与护栏 → LiDAR 走廊
在数值上完全确定，所以 conf/span 逐 bit 相同是**物理合理**的。
这条不构成缺陷，记录在此以免后续误判。

### 1.3.2 `lane_frame` 与 `lane_pair_debug` 是两个不同对象

r2 i=55 的 `lane_pair_debug` 是 `mode=pair, conf=0.8, span=19.4`，
而同一帧 `pair_conf=0.485, pair_sources=['lidar','right']`。
两者不矛盾：`lane_pair_debug` 由 `_sensor_lane_from_semantic`
（fsd_stack.py:2645）为**拓扑头**单独写，`pair_*` 来自 `lane_frame`
（融合输出）。223 帧全量比对 `pair_sources` vs `lane_fusion_debug.chosen.sources`
**零不匹配**，两个 debug 各自自洽，不能混读。

### 1.4 r1 的 54 帧不是同一个问题

r1 的 `mode=none` 帧里，**所有候选的 `start_s` 都在 9.7–10.6 m**，
`near_n=0`，`collect_drops` 里有 `solid:side` 记录且 `med_lat` 到 **−5.52 m**。
i=30 的 `solid:side` 统计是 `med_lat=-5.52, span=18.6, conf=0.98`。

这条链是阶段 32 §8 已记录的：i=15 `ref_lat` 甩到 −1.408 触发
`body_crosses_boundary` 硬停，i=16–17 `lane_boundary_recovery` 走 2 帧，
i=18 掉进 `path hold (creep)`。**车此后停在车道外，最近的漆线在 9.7 m 之外**
——配对层 fail-closed 是正确行为，不是误杀。

### 1.5 本项判定

**先给一个量化边界**：逐帧比对 `lane_fusion_debug.vision.usable` 与
`chosen.sources`，统计「存在 usable vision 帧但被丢弃」的 PU 帧数：

| run | PU 帧 | 其中 usable vision 被丢弃 |
|---|---|---|
| r1 | 54 | **0** |
| r2 | 44 | **38** |
| r3 | 39 | **1** |

**修复范围就是这 38 帧，不是全部 137 帧 PU。** r1 一帧都没有
（`vision_frame` 本来就 None），r3 只有 1 帧。

r2 的 38 帧是**三重不必要拒绝**：证据在（conf 0.64、跨 39.9 m 的真实漆线），
只是被三个互不相通的门各挡一次。r1/r3 的 PU 是合法 fail-closed。

**合规红线（Antigravity 阶段 33）必须遵守**：放行单侧实/黄标线时，
严禁引入导航线兜底，严禁放行 `mirror_ok=False`/无标线猜测值；
车已完全出车道且无可靠边界时仍须 fail-closed。

## 2. 第 2 项：进弯前速度冲到 6 m/s 时，曲率限速为何未压制

### 2.1 三道曲率减速机制都存在，且都被调用

| # | 位置 | 触发条件 | 实测是否触发 |
|---|---|---|---|
| a | `fsd_drive.py:4214` `_spf_raw` 全路径 profile | 任意曲率（`sqrt(A/curvature)`，A=2.0）| 未覆盖 `plan_speed` |
| b | `fsd_drive.py:4248` `+gov` 近弯调速 | 12 m 内 `route_rad < 15.0` **且** 转角 ≥ `BEND_GOV_MIN_TURN_DEG=40°` | **否** |
| c | `fsd_drive.py:4285` `perception_curve_speed` | BEV 路面中心近带(2–6 m) vs 远带(7–12 m) 横向偏移 > 1.0 m | **否** |

三跑的 `plan_src` **全部是 `nav_round`**，没有一帧出现 `nav_round+gov`
或 `perception-curve`。即 b、c 两条从未触发。

### 2.2 为什么 b 不触发：转角不够

进弯前 5 帧的 `intent_turn_deg`：

| 帧 | r1 | r2 | r3 |
|---|---|---|---|
| −4 | 9.8 | 9.6 | 6.5 |
| −3 | 11.2 | 6.2 | 5.2 |
| −2 | 7.0 | 4.5 | 5.9 |
| −1 | 7.8 | 1.9 | 7.4 |
| 0（失效帧）| **0.7** | — | **3.5** |

全部远低于 40°。`bc_curv` 在 0.0158–0.0956（R = 10–63 m），
`+gov` 的 15 m 半径门槛也基本没到。

### 2.3 `plan_speed` 是离散档位，不是连续曲率值

| 值 | 出现次数（r1/r2/r3）|
|---|---|
| 7.0 | 14 / 12 / 20 |
| 0.0 | 53 / 41 / 36 |
| 5.61 | 1 / 2 / 2 |
| 5.91 | 2 / 0 / 1 |
| 6.0 | 1 / 0 / 2 |
| 6.41 | 0 / 0 / 1 |

5.61/5.91/6.0/6.41 是 `sqrt(1.3 * R)` 的档位（R=24/27/28/32 m），
不是弯道该有的 4 m/s 级限速。**这条路在这个弯上本来就是缓弯**。

### 2.4 真正的机制：横向采样跟不上，不是速度太高

把 `ref_lat_m` 的逐帧跳变与「速度 × tick 周期 = 弧长」并排：

| run | 帧 | `ref_lat` | Δ | 前帧速度 | `dt` | 本 tick 弧长 | 斜率 |
|---|---|---|---|---|---|---|---|
| r1 | 14→15 | −0.195 → **−1.408** | −1.213 | 6.02 | 0.593 | **3.57 m** | 0.34 m/m（18.8°）|
| r2 | 11→12 | −0.114 → −1.013 | −0.899 | 5.67 | 0.532 | **3.02 m** | 0.30 m/m（16.6°）|
| r2 | 12→13 | −1.013 → **−2.111** | −1.098 | 6.54 | 0.469 | **3.07 m** | 0.36 m/m（19.7°）|
| r3 | 7→8 | −0.378 → +0.808 | +1.186 | 2.44 | 0.469 | 1.15 m | 1.03 m/m（45.9°）|

**关键观察**：r3 i=7→8 的斜率最高（1.03 m/m），但速度只有 2.44 m/s，
**并没有甩出**。r1/r2 的斜率是 0.30–0.36 m/m，速度 5.7–6.5 m/s 时甩出。

两者乘积决定了残余误差累积：

```
每 tick 横向误差 ≈ 速度 × dt × 斜率
r1 i=14:  6.02 × 0.593 × 0.34 = 1.21 m/tick
r3 i=7:   2.44 × 0.469 × 1.03 = 1.18 m/tick
```

r1 和 r3 的**每 tick 误差几乎相同**（1.21 vs 1.18）。差别在于
r3 在 2.44 m/s 时车还能用 0.55 转向上限修正（对应 8.8 m 半径），
r1 在 6.02 m/s 时不能——`R = v²/a_lat = 6.02²/2.0 = 18.1 m`，
远超 8.8 m 的可执行半径。

**所以第 2 项的真因不是「曲率限速没触发」，而是「曲率限速的输入是路线几何，
而误差累积发生在感知横向参考上」**。路线在这个弯上的曲率确实只有
R≈24–32 m，`sqrt(1.3×R)` 给出 5.6–6.4 m/s 是**对该路线几何正确的答案**。
真正该限的是「当前横向跟踪误差 + 速度」的组合，而这条链不存在。

## 3. 第 3 项：5.10–5.69 m 跨车道误配对与 recovery 中断

### 3.1 状态

`s32` 同模式 `Δw>0.5` 的三次真实跳变是 r3 i=6/17/18（4.50→3.97、3.93→5.69、5.69→4.10），
i=17–18 的 5.69 m 是跨车道误配对（阶段 32 §4.1 已记录）。
r1 i=4（5.10 m）与 r2 i=5（5.44 m）也属同类。

### 3.2 `lane boundary recovery` 只走 2 帧的原因

r1 i=15–17 完整时间线：

| 帧 | `lane_src` | `ref_lat` | 速度 | `reason` | `body_cross_l/r` |
|---|---|---|---|---|---|
| 14 | sensor | −0.195 | 6.02 | — | 0 / 0 |
| 15 | sensor | **−1.408** | 3.43 | `current vehicle body crosses lane boundary` | 0 / 0 |
| 16 | sensor | −1.494 | 0.21 | `lane boundary recovery` | **1** / 0 |
| 17 | sensor | −1.494 | 0.045 | `lane boundary recovery` | 1 / 0 |
| 18 | **perception-unavailable** | None | 0.134 | `path hold (creep)` | **0** / 0 |
| 19 | sensor | −1.758 | 0.973 | `no drivable path` | 1 / 0 |

`body_cross_l` 在 i=16–17 是 1（车体压左线），i=18 变回 0 而 `lane_src` 掉到 PU。
**i=18 不是 recovery 失败，是 recovery 期间配对层没有任何候选产出**
（`lane_marks_n=2`，`mode=none`）。车停在原地、漆线在 9.7 m 外，
配对层按设计返回 None，`path hold (creep)` 接管。i=19 `body_cross_l` 又变 1，
`no drivable path` 硬停。

**结论**：recovery 中断的原因是「车停在无漆线可测的位置」，
不是 recovery 状态机本身有缺陷。

## 4. 三项的共性

| 项 | 表面现象 | 实际机制 |
|---|---|---|
| 1 | `mirror_ok=True` 却被判 PU | 三道门各挡一次：近场 3.0 m 窗、kind 白名单缺 `thin`、兜底要求 `vision` |
| 2 | 进弯前 6 m/s | 三道曲率减速都以路线几何为输入；误差累积在感知横向参考上，不在路线上 |
| 3 | 5.1–5.7 m 误配 / recovery 中断 | 跨车道误配是几何事实；recovery 中断是车停在无漆线位置 |

**没有一项需要放宽安全门。** 第 1 项的三道门各自都有正确的理由
（近场窗有 2026-09-11 的实测反例、kind 白名单区分实测与骨架、
兜底要求 vision 是因为 LiDAR 单边推不出车道）；问题是它们**互不知情**，
合起来把一份合格证据拒了三次。

## 5. Antigravity 裁定（2026-12-01）

三项根因判定**全部认可**，第 1 项的修复落点被调整。

### 5.1 第 1 项：改 `fusion.py` 白名单，不在 `select_lane_reference` 开旁路

我原本倾向让 strict 级联看见「被融合降级丢弃的 vision 单边漆线」。
裁定否决了这个方向，理由成立：

> 不建议在 `select_lane_reference` 里开旁路读取"被融合丢弃的
> `vision_frame`"：这会破坏 `choose_sensor_lane → select_lane_reference`
> 的单一数据流，并绕过融合层的 hold/防闪烁状态机。

**落点改为 `fusion.py:343-354`**。那个分支本来就是为
`_trusted_single_paint` 保留的优先级通道，只是白名单漏了
`_trusted_single_paint` 已接受的 `"thin"`。

受限放行条件（**不改 `LANE_RIGHT_MIRROR_NEAR_M=3.0`、不改 `LANE_MIN_CONF=0.30`**）：

- `vision_ok`、未配对
- `lidar_frame` 未配对
- 强连续性：`span_m >= 10.0` 且 `confidence >= 0.45`
- 通过 `_vision_edge_inside_lidar` 走廊一致性校验

r3（`vision_ok=False`，conf 0.29）与 r1（`vision_frame=None`）天然挡在门外；
下游仍受 `_drivable_fraction` 铺装门约束；零导航线兜底。

**风险（Antigravity 明确点名）**：若直接把 `"thin"` 加入白名单而不加
`span_m`/`confidence`/`_vision_edge_inside_lidar` 约束，会重演 2026-09-11
town 帧单边右镜像横向正确率仅 ~11% 的退化。

### 5.2 第 2 项：落 `planning/longitudinal.py`，不落 `safety_monitor.py`

- 纯函数 `lateral_error_speed_cap(lat_err_m, lat_rate_mps=None, ...)`，
  接入 `LongitudinalPlanner.compose()`
- **不进 `safety_monitor.py`**：避免污染硬停状态机或触碰 `RISK_*` 常量
- 接线在 `fsd_drive.py:4409-4433`，与 `heading_dev` 同级直接参与
  `target = min(..., _SpeedCap(..., "lat_err"))`
- **不得经过 `plan_sm` 速率滤波**（fsd_drive.py:4403）：0.5 s 周期下会滞后
  1–2 个 tick 失去保护作用
- 输入只用感知横向误差（`|ref_lat|` / `lane_dev_m` 及 `|Δref_lat|/dt`），
  未知时返回 `None`（unrestricting）

**风险**：死区过窄会在正常入弯（`|ref_lat| ≈ 0.3–0.4 m`）频繁压速点刹。

### 5.3 第 3 项：不修

- `lane boundary recovery` 在 r1 i=18 中断是合法 fail-closed，**不修**
- 5.10–5.69 m 跨车道误配**本轮不混改**，避免实车归因混淆，留作后续独立小项

### 5.4 收手条件（本轮）

同时满足：

1. r2 类连续 `thin` 不再因三级级联误判 PU
2. 进弯前 `lat_err` 限速生效且不再高速甩出压线
3. 零新增碰撞/压线/出铺装，且 r1/r3 合法 fail-closed 无退化

若实车仍有 5.1–5.7 m 跨车道误配干扰，**再单开下一轮**查 `pairing.py`
宽度门，不在本轮混改。

## 6. 明确不做（本轮）

- 不放宽 `LANE_RIGHT_MIRROR_NEAR_M`（2026-09-11 实测：3.0→8.0 让
  availability 81.1%→82.2% 而横向正确率仍在 ~11%）
- 不放宽 `LANE_MIN_CONF`（r3 的 0.29 该拒）
- 不引入导航线兜底来代替感知横向参考
- 不为 `thin` 单独开白名单而不检查它在世界系里是否连续
- 不改任何 `RISK_*` 常量

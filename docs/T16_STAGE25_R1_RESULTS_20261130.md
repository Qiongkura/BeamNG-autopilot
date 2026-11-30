# 阶段 25 实车 r1 结果与勘误（2026-11-30）

本文件同时承担两个职责：

1. **勘误**：撤回作者本人在 r1 结束后给出的三个错误结论——
   §1 的"推断车道 86% 把中心算到路线左侧"、§3.2 的"2.51 m 配对把参考
   中心带偏"、§3.3 原版的"被拒原因数据没留"。三条都已进入对话记录；
   本文件把它们永久改正，避免以后被当作结论引用。
2. **结果**：s25 r1 的逐帧归因、V-25-1..V-25-5 判定，以及三个已定位的
   结构缺陷。

数据：`logs/stage16/s25_verify_r1`（74 帧）、`s25_trace_r1/track_trace.jsonl`、
`s25_mask_r1/`（17 帧冻结 mask），以及 `s24s9_verify_r1/r2/r3`（220 帧）
用于对照。**0 次新实跑**，全部读既有遥测 + 冻结帧离线复算。

复算脚本（只读，产物不提交）：
`scripts/_s25_replay_constraints_dev.py`（单帧拒绝分解）、
`scripts/_s26_counterfactual_dev.py`（全帧反事实）。

前置：`docs/T16_STAGE25_PREREG_20261129.md`（判据冻结）、
`docs/T16_STAGE24_CLOSEOUT_20261129.md`（V-5 转交）。

---

## 1. 撤回：推断车道"86% 翻左"不成立

### 1.1 原来的说法

r1 结束后给出的统计：

| 帧类型 | 帧数 | `side_off > 0`（判为对向车道） |
|---|---|---|
| 推断车道（`inferred=1`） | 56 | **48（86%）** |
| 双侧实测（`two_sided=1`） | 18 | 1（5.6%） |

结论是"推断车道有 86% 的帧把中心算到了路线左侧，因为 `part_width=3.5`
是默认值，用错误宽度镜像必然偏移"。

### 1.2 错在哪

**分母错了。** 那 56 帧里有 46 帧是车**已经停死之后**的静止帧
（车从 i=28 / t=15.99 s 起位置恒为 `(−236.58, 920.46)`）。
车不动、参考不动、符号当然不变——它们不是 46 次独立观测，
是同一帧被重复计数 46 次。

按"车是否在动（相邻帧位移 > 0.02 m）"重新切分：

| 帧类型 | 帧数 | `side_off > 0` |
|---|---|---|
| 推断车道 · **运动中** | **10** | **2** |
| 推断车道 · 静止 | 46 | 46 |

那 2 帧是 i=26 / i=27（t≥14.9 s），此时车已经左转 35° 骑到对向侧，
参考跟着车走，符号为正**是正确反映**，不是镜像错误。

### 1.3 改正后的说法

**从起步到 i=24（车仍在正确一侧行驶的 25 帧）里，`side_off` 全部为负，
最大 −1.094 m。** 逐帧取值：

```
i=0..14   two_sided   side_off  -2.527 … -2.621
i=15..20  inferred    side_off  -1.557 … -1.094      ← 推断车道，全在路线右侧
i=21..23  two_sided   side_off  -2.136 … -1.821
i=24      inferred    side_off  -1.282               ← 推断车道，仍在右侧
i=25      two_sided   side_off  +2.830               ← 第一次翻正：车已左转 35°
```

推断车道用 3.5 m 默认宽度镜像确实会带来中心偏移，量级是
`(5.18 − 3.5) / 2 ≈ 0.84 m`（5.18 m 是本 run 双侧实测宽度中位数），
这**不足以**把 −1.5 m 的偏移翻成正值。它是一个真实的精度缺陷，
但**不是** r1 停死的原因。

`side_limit = −0.2`（strict）在这个 run 里**从未拒绝过一条正确参考**。

---

## 2. r1 实际发生了什么

### 2.1 总账

| 指标 | s24s9 r1 | s24s9 r2 | s24s9 r3 | **s25 r1** |
|---|---|---|---|---|
| 帧数 | 71 | 75 | 74 | **74** |
| 里程 | 68.6 m | 16.4 m | 53.9 m | **74.5 m** |
| 永久停死起点 | i=41 / 24.14 s | i=11 / 6.54 s | i=22 / 12.71 s | **i=28 / 15.99 s** |
| `perception-unavailable` | 33（46.5%） | 67（89.3%） | 56（75.7%） | **49（66.2%）** |
| 行驶速度峰值 | — | — | — | **6.96 m/s** |

**里程是四次里最高的（+8.6% vs 此前最好），但永久停死比 s24s9 r1 早 8.1 s，
不可用帧占比也更高。V-5 仍然 FAIL。**

### 2.2 逐帧链条

```
i=0..14   lane_src=sensor，two_sided/inferred 交替，side_off −2.5±0.5，6.3 m/s
          ~74 m 正常行驶；这是四次运行里最健康的一段
i=15..20  steer = ff_steer = 0.0，连续 6 帧（2.3 s）
          同期 plan_dev_m 0.357 → 5.577 m，bc_steer 要求到 −0.42
          → 规划路径在持续偏离车道参考，控制器不修正
i=21      ref_side center→left（ref_lat 0.291→0.704）
          cand_switch=1 / previous_infeasible，n_eval 5→2，planner arc→lane_center
i=22      lane_ref_fresh_obs=0（参考是"保持"的，不是本帧观测）
          本帧 fresh vision 被判 unusable（conf 0.29）
          但 held 参考 span 只有 2.51 m
          best_bear −131.5 vs lane_bear −176.4 → 选定路径比车道左偏 45°
          n_eval=1（只剩一个可行候选）
          steer −0.478，ff −0.400（最大前馈）
i=23      steer −0.550（触顶），yaw rate +8.9°/s
i=24      ff 翻到 +0.400（1 s 内符号反转），steer −0.034，yaw +31.7°/s
i=25      steer +0.505（0.6 s 内摆 1.06），lane_side_off_m=+2.83
          lane_reject=side → perception-unavailable → no_perception_lane
i=26      brake=1.0，no_path_mechanism=perception_lane_missing，永久停死
```

航向：`176.6° → −177.4° → −157.8° → −148.9°`，
即 **1.2 s 内左转约 35°**，从本车道横到对向侧。

### 2.3 侧向门不是元凶，它是最后一个正确动作

`side` 是 r1 里唯一出现过的拒绝理由（49 帧），第一次出现在 i=25，
而那正是车**已经**骑到对向侧的第一帧。它拒绝了一条真的在对向侧的车道。

**把它调宽就能"通过"这个 run——那等于允许车在对向车道里继续开。
这条路径是禁止的**（预注册 §3.2，且违反 AGENTS.md 的安全门纪律）。

---

## 3. 新暴露的层（按时间顺序）

### 3.1 层 A（已定为伪异常）：控制器连续 6 帧零转向

i=15..20 的 `steer == ff_steer == 0.0`，一度被当作缺陷。**重新核对后
这是正确的**：把 `pp_tgt` 投到车体系，那 6 帧的纯追踪目标都在正前方
横向 0.00 m / 角度 0.0°——车确实在沿它选中的路径走，不需要转向。

| i | 目标纵向 | 目标横向 | 目标角度 | `steer` |
|---|---|---|---|---|
| 15 | 8.83 m | 0.00 | 0.0° | 0.0 |
| 16 | 8.46 m | 0.00 | 0.0° | 0.0 |
| 17 | 8.44 m | −0.00 | −0.0° | 0.0 |
| 18 | 8.48 m | −0.00 | −0.0° | 0.0 |
| 19 | 8.47 m | 0.00 | 0.0° | 0.0 |
| 20 | 8.46 m | −0.00 | −0.0° | 0.0 |

**真正的问题不是"不转向"，是"选中的路径本身在横移"**：同期
`best_bear` 从 175.6° 漂到 177.1°，而 `lane_bear` 是 179.0°；
`plan_dev_m` 从 0.357 涨到 5.577 m（这是"所选路径到车道参考的距离"，
不是"车到路径的距离"）。控制器忠实地跟踪了一条越来越偏的弧。

这条弧是谁选的：i=15 起 `planner_kind` 从 `lane_center` 变成 `arc`，
且 `cand_reason` 在 i=15 是 `previous_infeasible`——**上一个
`lane_center` 候选变得不可行，迟滞（`hysteresis.py`）立刻换成最优 `arc`**。
随后 6 帧 `cand_reason` 一直是 `cost_margin`（保持），
即选定的 `arc` 靠迟滞的 `HYSTERESIS_COST_MARGIN = 0.6` 被保住了，
即使它的代价从 0.357 单调涨到 0.617。

**这一步是设计好的行为（迟滞防抖），不是崩溃。** 但它在下面这个条件下
起了反作用：`lane_center` 候选一旦不可行，就没有机制把车拉回车道中心，
而 `arc` 候选是**纯运动学前推**、不携带车道信息，它允许自己越来越偏。
**这一层的性质是"候选退化后缺少回中手段"，待裁。**

### 3.2 层 B（已更正）：2.51 m 的漆片**横向位置是对的**

> **勘误（本轮补做，推翻本条原结论）。** 原文把这一层写成
> "2.51 m 漆片取得完整双侧权限 → 参考中心偏到车左侧 → 车左转"。
> 逐帧复算后**不成立**，分三处改正：
>
> 1. **`ref_authority` 在 i=21/i=22 是 `limited`，不是 `full`。**
>    原文"完整双侧权限"是错的。i=14/i=16/i=18 才是 `full`。
> 2. **短跨度配对的横向位置本来就是对的。**
>    全部 4 个 run 里 `span < 6.0 m` 的双侧帧共 **15 帧**，
>    `side_off` 全部落在 `−2.13 … −2.69 m`（本车道内），
>    **15/15 没有一帧把中心算错**。这 15 帧里包括 i=21/i=22 本身。
>    所以"短跨度 + 位置也错"这个组合在这批数据里**不存在**。
> 3. **`REF_STABILITY_ENABLED = False`（`BEAMNG_REF_STABILITY` 未设）**，
>    所以 `limited` 这个等级在本 run 里**没有产生任何转向钳位**——
>    i=22/23/25 的 `steer` 分别到 −0.478 / −0.550 / +0.505，
>    远超 `REF_STABILITY_LIMITED_STEER = 0.15`。钳位器没开。
>
> 真正的因果链改由 §3.3 承担：`lane_center` **候选根本不存在**（见下），
> 车不是被一个错的参考带偏，是被**没有参考可选**逼到了纯运动学弧上。

**只有 i=21 是那一帧配对。** i=22 的 `pair` 已经变成 `mirror_left`
（本帧 fresh 视觉 conf 0.29 被判 unusable，参考是从 i=21 保持下来的）。
两个帧的候选表不同，必须分开读：

| | i=21（配对成立） | i=22（保持参考） |
|---|---|---|
| `ref_authority` | **`limited`**（1/2 ticks） | **`limited`**（不新鲜） |
| `mode` | `pair` | `mirror_left` |
| 左候选 | `med_lat=3.39`，**span=2.5 m**，yellow solid，conf 0.95，`near_n=21` | `med_lat=3.9`，span=35.8，yellow solid |
| 右候选 | `med_lat=−1.58`，span=35.5，white solid，conf 0.91，`near_n=47` | `med_lat=−1.45`，span=33.5，yellow solid |
| 结果 | `paired=true, inferred=false, conf=0.579, span=2.51, width=4.68` | `paired=false, inferred=true, conf=0.29, span=35.78, width=3.5` |

所以"2.51 m 取得双侧权限"这件事**发生在 i=21**；i=22 只是把它当
`fresh_obs=0` 的保持参考继续用。

它通过了现有的每一道门：

| 门 | 阈值 | 本帧 | 结果 |
|---|---|---|---|
| `LANE_PAIR_OVERLAP_M` | 1.5 m | 2.51 m | 通过 |
| `LANE_SHORT_PAIRED_SPAN_M`（双侧皆漆线 + conf≥0.52 时启用） | 1.5 m | 2.51 m | 通过 |
| conf 门槛 | 0.52 | 0.579 | 通过 |
| `LANE_VISION_PAIR_WIDTH_MAX_M` | 6.5 m | 4.68 m | 通过 |

**一条 2.5 m 的黄色漆片 + 一条 35.5 m 的白线，在 i=21 被认定为"双侧实测"。**
随后 i=22 本帧 fresh 视觉被判 `unusable`（conf 0.29），但配对结果作为
`fresh_obs=0` 的**保持**参考继续被使用——参考活过了探测失效。

#### 已定位：放行它的是 `lane_frame_usable` 的路口 carve-out

`beamng_autopilot/lane/tracking.py:332-348`：

```python
min_span = (LANE_PAIRED_VISION_MIN_SPAN_M      # 6.0
            if frame.paired and (frame.sources == ("vision",) ...)
            else LANE_FRAME_MIN_SPAN_M)
# "A real US junction can expose both painted edges for only 2-3 m while
#  the car is already inside the lane."
if (frame.paired and frame.sources == ("vision",)
        and frame.left_kind in ("solid", "dashed", "thin")
        and frame.right_kind in ("solid", "dashed", "thin")
        and (frame.left_kind != "thin" or frame.right_kind != "thin")
        and frame.confidence >= 0.52):
    min_span = min(min_span, LANE_SHORT_PAIRED_SPAN_M)   # 1.5
```

逐条对照本帧（数值全部取自遥测，逐项可复算）：

| carve-out 条件 | 本帧 | 结果 |
|---|---|---|
| `frame.paired` 且 `sources == ("vision",)` | true | 满足 |
| `left_kind` ∈ solid/dashed/thin | `solid` | 满足 |
| `right_kind` ∈ solid/dashed/thin | `solid` | 满足 |
| 非两侧皆 `thin` | solid+solid | 满足 |
| `confidence >= 0.52` | **0.578** | 满足 |
| → `min_span` 降到 | **1.5 m** | 触发 |
| 实际 span | 2.51 m | **通过** |

复算 conf：`(0.55 + 0.25·min(1, 2.51/14)) · (0.6 + 0.4·0.93) = 0.5782`，
与遥测 `0.579` 一致（`pairing.py` 的公式）。

**这个 carve-out 不是本 run 的元凶（本轮更正）。** 它唯一做的事是让
这一帧成为 `two_sided`；而那 15 帧短跨度配对的横向位置全部正确
（`side_off` ∈ −2.13…−2.69 m）。**收紧它不能修好任何东西，
反而会杀掉这 15 帧里正确的双侧判定**（`pair_lane_markings` 已经给出配对，
再退回单侧会让 `choose_sensor_lane` 连那条 35.5 m 的右侧白线一起丢掉）。

#### 更正：`ref_lat` 的跳变不是"参考偏了"

`ref_lat_m` 从 i=20 的 +0.261 跳到 i=21 的 +0.704，`ref_side` 随之
从 `center` 变 `left`。原文据此说"参考中心偏到车左侧"，**这个推断过头了**：
`ref_lat` 是"参考相对**车辆航向**的横向偏移"，车在 i=20→21 之间本身就
转了向（`heading` 176.6°→177.4° 且此前有 5°/s 的 yaw），同一个参考
在不同航向下自然会投影出不同的 `ref_lat`。硬证据是 `side_off`
**仍然 −2.136 m**（车道整体在路线右侧没变），而 §1.2 已经证明
"参考中心偏 0.84 m"不足以解释 −1.5 m 的符号——更不足以解释 35° 转向。

**这一层的净结论**：2.51 m 配对在这批数据里**没有被证明是错的**。
它与停死同时出现，但不是原因。原"短跨度 + 位置也错"的写法和
"取得完整双侧权限"的写法都撤回。

### 3.3 层 C：能对正的那条参考**从来没被造出来**

> **标题已改**（原为"唯一可行候选比车道左偏 45°"）。那个描述本身没错，
> 但它把注意力放在"选错了"，而实际情况是"对的选项不存在"。两个结论
> 在数值上一致、在修法上完全不同：前者像调参问题，后者是结构问题。

i=22 `n_eval=1`、`best_bear=−131.5` vs `lane_bear=−176.4`。
`plan_src` 两帧都是 `perception-curve`，`ref_gap_m=0.0`
（规划层与监控层用的是**同一份**参考，不是双参考不一致）。

`pp_tgt` 在该帧投到车体系是 **纵向 6.52 m、横向 +4.79 m、角度 36.3°**
——纯追踪被要求左转 36°。这是 `lane_center` 候选消失后唯一剩下的 `arc`。

#### 已知：候选塌缩的时序

| i | `cand_reason` | `cand_switch` | `n_eval` | `planner_kind` |
|---|---|---|---|---|
| 14 | `cost_margin`（保持） | 0 | 6 | `lane_center` |
| 15 | `previous_infeasible` | 1 | 6 | `arc` |
| 16 | `min_dwell` | 0 | 3 | `arc` |
| 17–20 | `cost_margin`（保持） | 0 | 5,5,5,5 | `arc` |
| 21 | `previous_infeasible` | 1 | 2 | `lane_center` |
| **22** | `previous_infeasible` | 1 | **1** | `arc` |
| 23 | `previous_infeasible` | 1 | 3 | `arc` |
| 24 | `previous_infeasible` | 1 | 3 | `arc` |

**`n_candidates` 一直是 13–14，`n_eval` 却塌到 1**——即 12 个候选
被 `Constraints.score` 判为不可行。

#### 已补齐：拒绝分解（0 方差离线复算）

`plan_rejects` 当时是 `null`，但只要把 `geometry_probe` 里冻结的
grid / `scene_ref` / `lane_left` / `lane_right` / 候选路径喂回生产
`Constraints.score`，分解就能**逐帧复现**。脚本：
`scripts/_s25_replay_constraints_dev.py`。

> **复现口径（这一条曾让重放对不上，记录下来免得以后再踩）**：
> ① `Scene` 必须带 `lane_left` / `lane_right`，否则 `lane_cross_dist_m` 和
> `body_lane_cross_dist_m` 因 `_scene_boundaries` 返回 `None` 而**静默返回 0**
> ——门变成了空转；② 权重必须用生产值 `w_collision=5.0, w_curvature=0.5,
> w_lane_align=1.0`（`fsd_stack.py:890`），`Constraints()` 默认值是
> `w_curvature=1.0, w_lane_align=2.0`。这两条修好后，
> **全部 74 帧的 `n_eval` 与遥测逐帧一致**（`s25_verify_r1`），
> 再扩到 s24s9 三个 run 共 **294 帧**同样全中。

| i | `n_candidates` | `n_eval` | Σ`reject_counts` | 分解 | **未计数** |
|---|---|---|---|---|---|
| 21 | 14 | 2 | 10 | `body_cross: 6`, `lane_cross: 4` | **2** |
| 22 | 13 | 1 | 8 | `lane_cross: 4`, `body_cross: 4` | **4** |

**这 2 / 4 个"未计数"的候选就是层 C 的实体**：它们不是被哪个门拒的，
是被 `constraints.py:318-321` 的 `align > self.lane_dev_max_m` 判死——
而这个分支**不 record 理由**（`feasible = False` 直接赋值，没走 `_reject()`）。
`n_eval` 塌到 1 的 12 个候选里，**4 个死在一个不报警的门上**。

#### 根因：`cost_lane_align` 拿长路径去量短参考

`cost_lane_align` 取候选路径 25 m 内的样本，算它们到参考折线的**中位数**距离。
问题在于 i=22 的参考（经 `lateral_reference` 重锚后）只有 **3 个点、2.54 m 长**：

| i=22 候选 | `align` 现值 | 剔除"越过参考末端"样本后 | 是否仍 > 4.0 |
|---|---|---|---|
| `arc:-0.042` | 8.907 | **1.191** | 否 → 可活 |
| `arc:0.0` | 7.569 | **0.884** | 否 → 可活 |
| `arc:+0.042` | 8.070 | **0.571** | 否 → 可活 |
| `arc:+0.083` | 4.250 | **0.258** | 否 → 可活 |

44 个近场样本里 **37 个投影到参考最后一段的末端之外**——参考在车前 2.5 m
就结束了，而 `polyline_point_distances` 把"越过去"的点仍然算成到端点的
距离。**`align` 量到的其实大半是"路径比参考长"，不是横向偏差。**

这也解释了 §3.1 留下的疑问：i=15..20 选中的 `arc` 为何"越来越偏"却
一直赢——它的 `align` 同样被这个外推污染，只是污染得比对手少。

**这本身是一个可修的诊断 + 度量缺口**（不改任何判据、不改任何阈值）：
把 `rejects` 无条件发布到 `planner` meta 里；让 `cost_lane_align`
剔除远端正外推的样本。

**已修（`planning/selector.py`）**：`meta` 现在无条件带 `"rejects"`。
新单测 `test_a_partially_declined_tick_still_reports_why` 钉住它，
变异检验：回退该行 → 该测试 RED，恢复 → GREEN。债务门保持 OK
（函数行数零增长，新键并与 `n_eval` 同一行）。

**反事实（0 方差，`scripts/_s26_counterfactual_dev.py`）**：仅把远端正外推
剔除、其余一字不改，i=22 的 4 个候选复活，其中 `arc:+0.042` 代价 1.152，
**低于当时选中的 `arc:+0.125`（2.265）**——即停死那一帧的选择会被推翻。

#### 更上游的一层：`lane_center` 候选根本没被生成

i=22 的 13 个候选**全部是 `arc`**（steer −0.25…+0.25），一个 `lane_center`
都没有。原因在 `fsd_stack.py:2367`：

```python
if lane_center_ref is not None and len(lane_center_ref) >= 4:
    fans.add(np.asarray(lane_center_ref, dtype=float)[:, :2], "lane_center", ...)
```

i=22 的参考经重锚后是 **3 个点**，`>= 4` 不满足，于是车道中心候选被
整条跳过。而 `lane/reference.py:643` 的 `publishable_sensor` 门槛是
**`len >= 3`**——**上游认为 3 点够用并发布了它，下游 fan 用 4 点门槛
把它扔了**。两份门槛不一致，中间那一个点就是 i=22 的全部候选。

这不只是诊断问题：把这条参考按同一套判据送进 `Constraints.score`：

```
i=22  lane_center（参考本身作路径）  cost = 0.175  ok = True
      align = 0.000   best_bear = −176.4 = lane_bear   ← 完全对正
      当时选中的 arc:+0.125        cost = 2.265  best_bear = −131.5  ← 偏 45°
```

**只要让它进候选集，它就以 13 倍代价优势胜出，且方向完全正确。**
i=24 也有同一个病：参考 10 个点够长，但首点是车**身后 3.47 m** 的旧锚点
（`starts_near_m = 3.0`），整条 20 m 参考被 `no_forward_progress` 判死；
按 ego 重锚后代价 0.053、`bear = −176.0`（`lane_bear = −174.7`），可行。

**层 C 的最终定性改为**：不是"唯一可行候选偏 45°"这么简单，而是
**"能对正的那个候选从来没有被造出来；造出来就能赢"**。这是三个独立的
结构缺陷，都不是阈值问题：

1. `fsd_stack.py` fan 的 `len >= 4` 与 `reference.py` 的 `len >= 3` 不一致；
2. `lateral_ref.limit_reference_slew` 返回 `prev_ref` 时不按 ego 重锚，
   旧锚点落到车身后 → `no_forward_progress` 判死整条有效参考；
3. `constraints.py` 的 `align > lane_dev_max_m` 分支不记录拒绝理由，
   且 `cost_lane_align` 把"路径超出参考末端"算成横向偏差。

---

## 4. V-25 判据判定

| 判据 | 判定 | 依据 |
|---|---|---|
| **V-25-1** 降级帧不得由 `n_obstacle` 触发 | **PASS** | 49 次降级的理由全部是 `side`；`n_obstacle` 在本 run 里恒为 0，从未参与 |
| **V-25-2** 真障碍仍然否决 | **离线 PASS，实车未触发** | 11 条单测覆盖正反例；但 r1 里 `n_obstacle>0` 的帧数 = 0，实车未检验 |
| **V-25-3** 单侧推断可降级 | **PASS（效果可忽略）** | s25 r1 有 2 帧走通（i=19,20，vs s24s9 r1 的 0 帧）；但这 2 帧 `side_off` 本来就是 −1.09/−1.27，本来就不会降级 |
| **V-25-4** 路径级安全检查一字不动 | **PASS** | `git diff f63c6ad..HEAD` 只动 `lane/reference.py` + 两个测试文件；`RISK_*`、`temporal.py`、`constraints.py` 无改动 |
| **V-25-5** 回归 | **PASS** | 全量门禁 `4720 passed, 1 skipped`，四门全绿 |

**V-25-1..5 全部满足，但 V-5（3×40 s 闭环里程/停死）仍然 FAIL。**
这两件事不矛盾：V-25 冻结的是**机制**（"这一层的错误不能再撤销车道"），
V-5 测的是**结局**。机制修好了，结局没修好——因为后面还有未定位的层。

### 4.1 一条必须并存的观察：i=23 的障碍否决是**真**的

用反事实把 3 点参考补进候选集后，**i=23 仍然选 `arc` 而不是 `lane_center`**，
而且这次是对的：`lane_center` 路径的扫掠车身在 21 个位姿里
**9 个**有角点落在障碍格里（`s=4.8…7.2 m` 和 `s=9.6…11.4 m` 两段），
`w_body_collision` 给出 5.0 惩罚，代价 5.015 vs `arc:0.25` 的 1.217。

**这说明障碍层在这批数据里是活的、判得对的**，与 §5 记录的
`lane_drivable` 层从未触发并不矛盾——前者是 BEV 障碍格，
后者是路面语义门，两个不同的层。i=23 的否决**不能**被算成误拒。

（`n_obstacle` 在 r1 里恒为 0，但那是**侧向门**的计数；
障碍格本身有 1422–1545 个非零单元，一直在参与代价。）

---

## 5. 一个必须说清的局限：本 run 没有检验铺装门修复

r1 的 25 个 `lane_drivable` 记录里：

| 项 | 计数 |
|---|---|
| `n_obstacle > 0` 的帧 | **0** |
| `n_off_mask > 0` 的帧 | **0** |
| `obstacle_veto = True` 的帧 | **0** |
| `frac` 取值 | 只有 `1.0` 与 `None`（样本不足弃权） |

**BEV 障碍语义层在这个 run 里一次都没触发，所以 `e3be08f` 的修复
在实车上没有被检验过**——它在离线 11 条单测上是绿的，仅此而已。
不能把它记成"实车已验证"。

---

## 6. 下一步的边界（不在这里改任何阈值）

按预注册 §5（判据不得事后修改）与 §3.5（离线判据全绿前不跑实车）：

1. **不跑 r2/r3。** 新暴露的层没有离线定位之前再跑，就是阶段 24 明令
   禁止的"3×40 s 实跑盲调"。
2. **层 B 已结案（不是缺陷）**：15/15 短跨度配对的横向位置全部正确，
   收紧 `tracking.py` 的 carve-out 只会杀掉这些正确帧。不再需要重放 mask。
3. **层 A 已定性（伪异常）。**
4. **层 C 的三个结构缺陷已用 0 方差反事实定位**（见 §3.3），
   三个都不是阈值问题：
   (a) `fsd_stack.py:2367` 的 `len >= 4` 与 `reference.py:643` 的 `len >= 3` 不一致；
   (b) `lateral_ref.limit_reference_slew` 返回旧参考时不给按 ego 重锚；
   (c) `cost_lane_align` 把远端正外推算成横向偏差，且该分支不 record 拒绝理由。
5. **任何一层都不许靠调阈值通过。** 若定位结果显示必须动某个几何门阈值，
   那要照预注册 §5 先写勘误说明理由，再请裁。

> **边界说明（Carbon 裁定）**：阶段 25 的允许改动范围只覆盖
> `lane/reference.py`，而 V-25-1..5 已全部 PASS。上述三个缺陷位于
> `planning/` 与 `fsd_stack.py`，**必须先关闭阶段 25、另开阶段 26
> 预注册后再动**，不能顺手改在阶段 25 的提交里。

### 6.1 阶段 26 已落地（D1/D2），以及残留的 4 帧方向偏差

阶段 26 预注册（`docs/T16_STAGE26_PREREG_20261130.md`）只采纳了
§6 第 4 条的 (a)(b)，**明确撤回了 (c)**——分项消融证明"门+代价同时修"
会把方向错帧从 8 推到 9，因为短参考下落在范围内的样本只剩 3 个，
中位数失去统计意义。(c) 改为只补记账，度量与阈值一字不动。

D1+D2 合起来在 294 帧上的效果（`scripts/_s26_counterfactual_dev.py`）：

| | 方向错帧（`dev > 10°`） |
|---|---|
| 修复前 | **8** |
| 仅 D2（重锚） | 5 |
| 仅 D1（门槛 4→3） | 7 |
| **D1 + D2** | **4** |

**残留的 4 帧逐帧查过，全部是"真实障碍否决"，不是误拒：**

| run | i | `lane_center` 判定 | 证据 |
|---|---|---|---|
| s25 r1 | 23 | 可行但代价 5.015 | `_path_body_collision` = **9/21** 位姿角点落在障碍格 |
| s24s9 r1 | 34 | 可行但代价 5.002 | **7/21** 位姿角点命中 |
| s24s9 r1 | 35 | 可行但代价 5.004 | **10/21** 位姿角点命中 |
| s24s9 r2 | 4 | **不可行**（`body_cross`） | 车道中心路径真的把车身压过边界 |

前 3 帧的 5.0 恰好等于 `w_body_collision` 的满额罚分，所以
`lane_center` 输给 `arc`；角点的车体坐标全部落在 `x≈−7…−15`、
`|y|≤1.5`（即正前方车体宽度内），**这是真的会撞**。

**一个必须并列说明的、看起来矛盾但其实不矛盾的观测**：s25 r1 i=23 的
`lane_drivable` 记录是 `frac=1.0, n_obstacle=0, obstacle_veto=False`。
那是**路面语义层**（相机 road mask 抬进 BEV），它说"这条路是铺装路面"；
而 `_path_body_collision` 用的是**障碍格层**（同帧 1422 个非零单元）。
两个层回答不同问题，前者为真不代表车辙上没东西。

---


## 7. 结论一句话

阶段 25 的机制修复生效且没有放松任何安全门（V-25-1..5 全 PASS），
但 r1 揭示停死的**真实链条在更上层，而且不是"参考算错了"**：

**能对正车道的那条参考从来没有被造出来。** i=22 的 13 个候选全是纯运动学
`arc`——因为参考只有 3 个点，`fsd_stack.py:2367` 的 `len >= 4` 把
`lane_center` 整条跳过（上游 `reference.py:643` 用 `len >= 3` 已经发布了它）。
把这条参考按同一套判据送进去，代价 0.175、方向完全对正，**以 13 倍优势
胜过当时选中的 `arc:+0.125`（偏 45°）**。i=24 是同一病的另一形态：参考
首点落在车身后 3.47 m，整条 20 m 参考被 `no_forward_progress` 判死。

**链**：`lane_center` 不可生成 → 只剩 `arc` → 迟滞靠 `cost_margin` 保住
一条正在横移的弧 → 车横到对向侧 → 侧向门（正确地）拒绝 → fail-closed 停死。
**侧向门是这条链上唯一做对了的一环。**

**本轮同时撤回两个我自己的错误结论**：① 2.51 m 配对"取得完整双侧权限、
参考中心偏左"——`ref_authority` 当时是 `limited`，且 15/15 短跨度配对
位置正确，配对不是元凶；② "12 个候选被拒原因数据没留"——`geometry_probe`
里全都存着，修正重放口径后 294 帧 `n_eval` 零方差全吻合。

先前的"控制器 6 帧不转向"已核实为**伪异常**：那 6 帧纯追踪目标就在
正前方 0°，控制器忠实地跟踪了一条正在横移的路径。

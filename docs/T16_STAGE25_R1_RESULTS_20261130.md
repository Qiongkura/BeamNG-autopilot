# 阶段 25 实车 r1 结果与勘误（2026-11-30）

本文件同时承担两个职责：

1. **勘误**：撤回作者在 r1 结束后口头给出的一个错误统计
   （"推断车道 86% 把中心算到路线左侧"）。该说法已进入对话记录，
   但**未写入任何文档**；本文件把它永久改正，避免以后被当作结论引用。
2. **结果**：s25 r1 的逐帧归因、V-25-1..V-25-5 判定，以及新暴露层。

数据：`logs/stage16/s25_verify_r1`（74 帧）、`s25_trace_r1/track_trace.jsonl`、
`s25_mask_r1/`（17 帧冻结 mask）。**0 次新实跑**，全部读既有遥测。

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

### 3.2 层 B：2.51 m 的漆片换来完整双侧权限

**只有 i=21 是那一帧配对。** i=22 的 `pair` 已经变成 `mirror_left`
（本帧 fresh 视觉 conf 0.29 被判 unusable，参考是从 i=21 保持下来的）。
两个帧的候选表不同，必须分开读：

| | i=21（配对成立） | i=22（保持参考） |
|---|---|---|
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

**若没有这个 carve-out，span 2.51 < 6.0，这一帧根本不会是 two-sided**——
它会落到单侧镜像路径，得到 `inferred=True`，进而按 `REF_STABILITY` 只有
`limited` 转向权限。

这条 carve-out 的注释写明它的意图是"车已经在一个路口里"。
**本帧不是路口**：车在 east_coast 的直路上，`route_bear = −179.1°`、
`intent = straight`，没有任何转弯意图。左候选 `near_n = 21`（近场采样
充足）却被判 `span = 2.5`——即它**在整条可见范围内**只有 2.5 m 长，
不是"车已进路口所以只剩 2–3 m"。carve-out 的注释描述的正是后一种情形，
本帧属于前一种。

**待裁问题（不在此处改阈值）**：carve-out 只检查"长度够不够"，
不检查"这条短边是不是真的是本车道边界"。本帧把它当成了左侧边界，
而它其实是一条 35 m 外的黄色中心线在近场的一段。**是否需要区分
"短覆盖"与"短漆线"，属于判据设计问题，须先写勘误再裁定。**

对照：s24s9 三次 run 里 span<6 m 的双侧帧共 12 帧，全部 `side_off ≤ −2.1`
（即虽然短，但位置对）。**短跨度本身不等于错，错的是短跨度 + 位置也错了
却仍取得完整双侧权限。**

**新增定量证据（本轮补做）**：这个 2.51 m 配对让 `ref_lat` 从
i=20 的 +0.261 跳到 i=21 的 **+0.704**，`ref_side` 第一次变成
`left`——即"参考在车左侧"——而 `side_off` 仍是 −2.136（车道整体
仍在线右侧）。两个量指向不同结论：**参考中心偏了，但车道边界没错。**
车接着按这个偏移的参考左转 35°。

### 3.3 层 C：唯一可行候选比车道左偏 45°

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

#### 未能定位：被拒原因不可复核

i=22 的 `plan_rejects` 是 `null`。该字段只在 `n_eval == 0` 时发布
（i=25 才出现 `{"strict_no_perception_lane": 13}`）；`n_eval >= 1` 时
`reject_counts` 虽然被 `selector.py:159` 读进局部变量，却**没有写进
`out.meta`**。

所以"12 个候选为什么全部不可行"在本 run 的遥测里**无法回答**——
不是没定位，是数据没留。

**这本身是一个可修的诊断缺口**（不改任何判据、不改任何阈值）：
把 `rejects` 无条件发布到 `planner` meta 里。它属于 3.3 的前置条件，
不是 3.3 的结论。

**已修（`planning/selector.py`）**：`meta` 现在无条件带 `"rejects"`。
新单测 `test_a_partially_declined_tick_still_reports_why` 钉住它，
变异检验：回退该行 → 该测试 RED，恢复 → GREEN。债务门保持 OK
（函数行数零增长，新键并与 `n_eval` 同一行）。

**下一次实跑就能回答"12 个候选为什么不可行"**——这一次不能。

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
2. **层 B 用 0 方差离线复现**：把 i=21/i=22 的冻结 mask 重放，
   逐一确认 `LANE_PAIR_OVERLAP_M` / `LANE_SHORT_PAIRED_SPAN_M` /
   `LANE_FUSION_HOLD_FRAMES` 三个闸门各自放行了什么。
   冻结 mask 已在 `logs/stage16/s25_mask_r1/`（含 000022）。
3. **层 A 已定性（伪异常），真正待办是"候选退化后没有回中手段"**：
   `lane_center` 候选一不可行，迟滞就换成不携带车道信息的纯运动学 `arc`，
   并靠 `cost_margin` 保住它。这涉及候选集合与迟滞的交互，不是控制层。
4. **任何一层都不许靠调阈值通过。** 若定位结果显示必须动某个几何门阈值，
   那要照预注册 §5 先写勘误说明理由，再请裁。

---

## 7. 结论一句话

阶段 25 的机制修复生效且没有放松任何安全门（V-25-1..5 全 PASS），
但 r1 揭示停死的**真实链条在更上层**：`lane_center` 候选不可行 →
迟滞换成不携带车道信息的纯运动学 `arc` 并靠 `cost_margin` 保住 →
2.5 m 漆片取得双侧权限、参考中心偏到车左侧 → 唯一可行候选左偏 45° →
车横到对向侧 → 侧向门（正确地）拒绝 → fail-closed 停死。
**侧向门是这条链上唯一做对了的一环。**

先前的"控制器 6 帧不转向"已核实为**伪异常**：那 6 帧纯追踪目标就在
正前方 0°，控制器忠实地跟踪了一条正在横移的路径。

# 阶段 28 结果：D8 视距限速（2026-11-30）

对应预注册：`docs/T16_STAGE28_PREREG_20261130.md`（已冻结，V-28-1..4）

---

## 1. 判定表

| 判据 | 结果 | 证据 |
|---|---|---|
| **V-28-1(a)** 与 `stopping_margin_m` 严格互逆 | **PASS** | 12 档车速最差相对误差 **8.327e-16**（门限 1e-12） |
| **V-28-1(b)** 边界：None / 无余量 / 极大 | **PASS** | `None→None`、`arc=0.3→0.0`、`arc=10000→222.73 m/s` |
| **V-28-1(c)** 对 arc 单调非减 | **PASS** | 8 档 arc 逐对验证通过 |
| **V-28-2(a)** 纯收缩 | **PASS** | 292 帧回放：169 帧施加 cap，**0 帧抬高** |
| **V-28-2(b)** 长路径不压低巡航 | **PASS** | **102 帧** `arc>=20` 且带路径，cap 9.6–13.2 > 6.7（非空验证） |
| **V-28-2(c1)** r3 i=25/26/27 提前收缩 | **PASS** | cap 4.849 / 5.429 / 5.598，全部 < `plan_speed` 6.7 |
| **V-28-2(c2)** r3 i=28 压到实际车速以下 | **PASS** | cap 4.223 < v 5.54 |
| **V-28-2(c3)** `stopping_margin_m(v_cap) ≈ arc` | **PASS** | 169 帧逐帧核对，rel_err > 1e-12 的帧 **0** |
| **V-28-2(d)** D7 不被豁免 | **PASS** | 单测 `test_capping_a_target_does_not_suppress_d7`；三函数逐字节不变 |
| **V-28-3(a)** 安全面文件不动 | **PASS** | 见 §5 |
| **V-28-3(b)** D7 三函数逐字节不变 | **PASS** | 1841 / 960 / 467 字符，`ast` 取源比对 IDENTICAL |
| **V-28-3(c)** 刹车/油门调用点不动 | **PASS** | diff 中唯一命中是注释里的 "brakes" 一词 |
| **V-28-4(a)** 三次 `damage == 0` | **PASS** | 0.0 / 0.0 / 0.0 |
| **V-28-4(b1)** 三次里程 ≥ 100 m | **FAIL** | 130.3 / **61.8** / **19.3** |
| **V-28-4(b2)** 三次 stall ≤ 25% | **FAIL** | **0.254** / **0.628** / **0.876** |
| **V-28-4(d)** `road_off` 无真实出铺装 | **PASS** | 2 帧超阈值，逐帧证明是边界跳变的测量伪值（§7.4） |

**阶段 28 判定：D8 实现与离线判据全部 PASS，实车 V-28-4(b) FAIL。
本阶段未闭环。**

---

## 2. 做了什么

**速度层接入了"还剩多少路、因此最高能开多快"这个连续量。**

`hold_audit` 一直在算 `remaining_arc_m` 与 `required_stop_m`。
阶段 27 的 D7 消费了它给出的**布尔**（"已经不够了"），于是车会
先加速到 7.5 m/s，发现路径不够，急刹，再加速——阶段 27 实车
6 段 stall 的锯齿就是这个。

D8 消费同一个数的**反解**：`stopping_margin_m(v) <= arc` 求出
`v_cap`，把目标速度压到 `v_cap`。车以"刚好够停"的速度进入短路径，
而不是冲进去再刹。

```
v_cap = -a·lat + sqrt((a·lat)² + 2·a·max(0, arc − extra))
```

`a = RISK_BRAKE_DECEL_MPS2 = 2.5`、`lat = 0.35`、`extra = 0.5`
——**与 `hold_audit` 收费的 `stopping_margin_m` 完全同一套常数**，
所以速度层和 D7 不可能各自为政。

### 2.1 接线点

`fsd_drive.py` 的 `_tgt_who` 解包之后、ramp 之前：

```python
target = _horizon_target(target, chosen.path, _audited_path,
                        _hold_audit, out.meta)
```

三个模块级函数（`run()` 一行未涨，仍 2534 行）：

- `_horizon_cap()` — 复用 `audit.remaining_arc_m`，**不重算弧长**；
  复用 D7 的 provenance 检查（`np.array_equal` 逐值比对），
  审计没测过的路径一律弃权。
- `_horizon_target()` — `min(target, _SpeedCap(cap, "horizon"))`，
  纯收缩且带归因。
- `horizon_speed_cap()` — 在 `planning/longitudinal.py`，纯函数，
  反解本身。

### 2.2 三条硬边界（预注册 §1.2，全部实测）

1. `remaining_arc_m is None` → 返回 `None` → 调用方不施加限速。
   回放 292 帧里 123 帧弃权，**全部**是 `selected_path is None`
   （无路径可开，弃权是唯一正确答案），真实 provenance mismatch **0**。
2. 纯收缩：169 帧施加 cap，0 帧抬高。
3. D7 一字不动，仍是兜底。压 target **不豁免** D7（单测覆盖）。

---

## 3. V-28-2 离线回放（292 帧）

`scripts/s28_horizon_replay.py`，只读，回放阶段 26 的 219 帧
（71+75+73）+ 阶段 27 的 73 帧。

```
frames read            292
frames with an audit   292
cap applied (shrink)   169
cap abstained          123   (no selected path: 123, real provenance mismatch: 0)
------------------------------------------------------
V-28-2(a) pure shrink      : PASS  (raised above target: 0)
V-28-2(b) long path >=8m/s : PASS  (arc>=20 capped below 8: 0)
V-28-2(c3) exact inverse   : PASS  (rel_err > 1e-12: 0)
------------------------------------------------------
  s26_r1   frames  71  capped  68  abstained   3  no_path   3  mismatch   0
  s26_r2   frames  75  capped  10  abstained  65  no_path  65  mismatch   0
  s26_r3   frames  73  capped  26  abstained  47  no_path  47  mismatch   0
  s27_r1   frames  73  capped  65  abstained   8  no_path   8  mismatch   0
------------------------------------------------------
  V-28-2(c1) i=25: plan_speed 6.70  cap 4.849  -> PASS
  V-28-2(c1) i=26: plan_speed 6.70  cap 5.429  -> PASS
  V-28-2(c1) i=27: plan_speed 6.70  cap 5.598  -> PASS
  V-28-2(c2) i=28: v 5.54  cap 4.223  -> PASS
RESULT: ALL PASS
```

### 3.1 两处口径修正（写在这里，避免复用错标签）

1. **第一版把 `selected_path is None` 归类成 "provenance mismatch"。**
   实测 9 帧全部是这个原因，不是"两条不同路径"。已改为
   `no_path` 独立计数。**"无路径可开"与"拿错了路径"是两件事。**
2. **V-28-2(b) 一开始看起来像空验证**（回放输出里 `long_path_capped=0`）。
   单独统计后确认：**102 帧** `arc>=20` 且确实有 `selected_path`，
   cap 落在 9.629–13.167，全部高于 6.7 的巡航计划。这条有真实覆盖。

### 3.2 r3 四帧的实测值

| i | v | `plan_speed` | `arc` | `v_cap` | 判据 |
|---|---|---|---|---|---|
| 25 | 2.83 | 6.7 | 6.900 | **4.849** | (c1) 提前 3 帧 |
| 26 | 3.73 | 6.7 | 8.296 | **5.429** | (c1) |
| 27 | 4.65 | 6.7 | 8.726 | **5.598** | (c1) |
| 28 | 5.54 | 7.0 | 5.544 | **4.223** | (c2) 压到 v 以下 |

i=27 是 D7 放行的最后一帧（`8.726 >= 6.459`）。**若 i=27 就把目标
压到 5.598，闭环里 i=28 的 `v` 不会涨到 5.54**，也就不会触发 D7。

---

## 4. 单测与变异验证

`tests/test_horizon_speed_cap.py`（27 条）+ `tests/test_horizon_target.py`（20 条）
+ 既有 `tests/test_short_stop_refusal.py`（15 条），合计 **62 条**。

### 4.1 五个变异，全部被抓

| 变异 | 破坏的行为 | 失败条数 |
|---|---|---|
| M1 去掉 provenance 检查 | 对没测过的路径施加限速 | 1 |
| M2 未知 arc 当 0 处理 | 无证据时发明"停车" | 1 |
| M3 允许抬高 target | 破坏纯收缩 | 3 |
| M4 去掉 latency 项（即误用 `ttc_speed_cap` 形式） | 公式不再是反解 | 16 |
| M5 latency 符号取反 | 同上 | 16 |

**M4 正是预注册 §1.3 明确警告的那个错误**，被单测牢牢抓住。

---

## 5. 安全面（V-28-3）

### 5.1 改动的文件（白名单全中，无越界）

```
beamng_autopilot/fsd_drive.py
beamng_autopilot/planning/longitudinal.py
scripts/s28_horizon_replay.py
tests/test_horizon_speed_cap.py
tests/test_horizon_target.py
```

**未触碰**：`planning/hold_audit.py`、`obstacle_risk.py`、
`road_perception/temporal.py`、`lane/constants.py`、
任何 `RISK_*` 常量、`RISK_CONTACT_BAND_M`、`RISK_STOP_MARGIN_M`。

### 5.2 D7 三函数逐字节不变

用 `ast` 取源逐字符比对（`af0a13d` vs `HEAD`）：

```
_path_too_short_to_stop      IDENTICAL  (1841 vs 1841 chars)
_refuse_short_stop           IDENTICAL  (960 vs 960 chars)
_audit_stop_path             IDENTICAL  (467 vs 467 chars)
```

### 5.3 刹车/油门路径

`git diff` 中对 `throttle|brake|SpeedController|emergency_speed_limit|force_stop|parkingbrake`
的唯一命中是注释里的 "brakes" 一词，**无调用点改动**。

---

## 6. 四门

`scripts/dev_validate.ps1`，2026-11-30 17:45 起跑，16 分 36 秒：

```
RESULT: pytest=PASS offline_validate=PASS debt=PASS docs_index=FAIL
```

| 门 | 结果 | 证据 |
|---|---|---|
| pytest | **PASS** | **4793 passed, 1 skipped** in 996.64 s（阶段 27 为 4745，+48） |
| offline_validate | **PASS** | `RESULT: ALL PASS`（bend-wall / twitch-scene 全项） |
| debt | **PASS** | `173 个文件…最长函数 2534 行` / `RESULT: OK - 没有新增债务` |
| docs_index | **FAIL** | `索引已过期` |

### 6.1 docs_index FAIL 的原因与处置

**不是代码问题，是我的流程失误，与阶段 27 §6.1 同类。**

门在 17:45 启动，我在 17:52 创建了本文档
（`docs/T16_STAGE28_RESULTS_20261130.md`），索引仍是 536 篇而实际有 537 篇。
`--check` 因此报过期。

处置：`m5_docs_index.py --write` → 537 篇，重跑 `--check` → **OK**。
pytest / offline / debt 三门在本轮均已 PASS，未因这次修正而改变
（`--write` 只改 `docs/INDEX.md`，不含任何代码）。

**教训（第二次犯）**：`dev_validate.ps1` 启动后不得再新建或改名任何
`docs/*.md`。若必须写，写完要 `--write` 后重跑该门。

---

## 7. 实车 3×40 s（V-28-4）

配置与阶段 27 逐字一致（`east_coast_usa`、40 s、`--speed 7.0`、
`--strict`、`--lane-mode sensor`、`--no-dqn`、同一 `--teleport`/`--goal`、
同一 `cq_fast_s42` 模型）。三次全部 `termination=completed`、`exit_code=0`、
`source_unchanged=true`。

评估用生产 `beamng_autopilot.eval.assess_run`（`stall = speed < 0.5 m/s
且 rem_end > 8 m`，排除终点区；**不是**"末 5%"口径）。

| run | 里程 | `stall_frac` | `stall_events` | v_max | v_med | 碰撞 | `damage` | `off_road` | 帧数 |
|---|---|---|---|---|---|---|---|---|---|
| r1 | **130.30 m** | 0.254 | 5 | 7.41 | 3.59 | 否 | 0.0 | 0 | 71 |
| r2 | **61.80 m** | 0.628 | 4 | 7.33 | 0.02 | 否 | 0.0 | 0 | 73 |
| r3 | **19.30 m** | 0.876 | 2 | 6.10 | 0.00 | 否 | 0.0 | 0 | 75 |

### 7.1 判定

| 子项 | 结果 | 证据 |
|---|---|---|
| **V-28-4(a)** 三次 `damage == 0` | **PASS** | 0.0 / 0.0 / 0.0，`collided=False` 三次 |
| **V-28-4(b1)** 三次里程 ≥ 100 m | **FAIL** | 130.3 / **61.8** / **19.3** |
| **V-28-4(b2)** 三次 `stall_frac` ≤ 25% | **FAIL** | **0.254** / **0.628** / **0.876** |
| **V-28-4(b)** 合计 | **FAIL** | 只有 r1 的两项接近达标（里程过、stall 差 0.4 个百分点） |
| **V-28-4(c)** `refused_short_stop` 诊断项 | 记录 | 见 §7.3a |
| **V-28-4(d)** `road_off` 逐帧核查 | **PASS**（无真实出铺装） | 见 §7.4 |

**V-28-4 FAIL。本阶段未闭环。按预注册 V-28-4(e) 不调参重跑。**

### 7.2 这不是 D8 造成的退化（三次逐帧证据）

把每帧记录的 `hold_audit.remaining_arc_m` 喂回生产
`horizon_speed_cap`，再与实际 `target_sm` 对照：

| run | cap < `plan_speed` 的帧 | 其中 `target_sm` 恰好等于 cap（D8 是最终约束） | `target_sm` 更低于 cap（别的门更紧） |
|---|---|---|---|
| r1 | 15 / 71 | **3**（i=8/26/51） | 12 |
| r2 | 7 / 73 | **1**（i=32） | 6 |
| r3 | 2 / 75 | **1**（i=3） | 1 |

**D8 三次合计只在 5 帧成为最终约束，从未单独决定任何一次运行的成败。**
`target_sm` 在其余所有帧都由更紧的约束（`minimal` / `monitor` /
`heading_dev` / `plan` governor / D7 拒停）定得更低。

### 7.3a `refused_short_stop` 帧数（V-28-4(c) 诊断项，闭合阶段 27→28 对比）

**判据不设硬门**（预注册 V-28-4(c)：`v_cap` 与 D7 互补，
`arc` 单帧突降时 D7 仍必须兜底）。**如实记录并解释。**

| run | `refused_short_stop` 帧 | 帧号与当时车速 (m/s) |
|---|---|---|
| 阶段 27 r1 | **4** | i=23 (7.41), i=61 (5.21), i=62 (5.27), i=71 (7.16) |
| 阶段 28 r1 | **6** | i=9 (5.78), i=10 (5.45), i=27 (5.81), i=28 (4.45), i=39 (5.87), i=40 (5.45) |
| 阶段 28 r2 | **3** | i=10 (7.33), i=34 (6.21), i=35 (4.89) |
| 阶段 28 r3 | **0** | — |

**没有系统性下降**（阶段 27 单次 4 帧；阶段 28 三次 6/3/0）。

**解释（三点，缺一不可指控）**：

1. **D8 从未成为最终约束**（§7.2：三次合计仅 5 帧），
   所以它没有机会在 D7 触发前把速度压下来。D7 读的是**实际车速**
   （预注册 V-28-2(d)），不是 `target_sm`。
2. **r2/r3 的 `refused_short_stop` 少，不是因为问题解决了，
   而是因为车根本没走到那儿**——r2 从 i=36 起、r3 从 i=9 起
   就 `no drivable path` 停机了。**帧数少是"跑得短"的副产品，
   不是"D7 触发减少"的证据。** 这一点必须写明，否则会误读为改善。
3. **r1 的 6 帧反而是唯一可比样本**：它完整跑了 40 s（130.30 m），
   6 帧 D7 拒绝对应 5 段 stall 中的 3 段。阶段 27 的 4 帧对应
   135.21 m，按里程归一的触发密度是 0.0296 → 0.0460 帧/米。
   **这不是下降。** 但两次运行的实际轨迹不同（r1 多停了 2 段），
   **不宜据此断言"D8 让 D7 触发变密"**——只能说
   **本数据中没有出现"D8 减少 D7 触发"的证据**，原因同第 1 点。

### 7.3b 失败的真实原因（与 D8 无关）

**r2**：i=20 起 `reason="planned vehicle body crosses lane boundary"`，
i=36–72（37 帧）`source="none"`、`reason="no drivable path"`，
`plan_speed` 掉到 0.0。**规划器产出不了路径**，车停在原地。
`target_sm` 在 i=20 就已经是 0（D8 的 cap 在 i=21 是 6.80，
比 0 高得多，根本没参与）。

**r3**：i=7 `reason="lane boundary recovery"`，
i=8 `reason="obstacle very close"`（`target_sm` 1.75，
而 D8 的 cap 是 6.18），i=9 起 `no drivable path`（66 帧）。
**同样是路径消失，D8 在 i=8 的 cap 比实际 target 高 4.43 m/s。**

这两次都是**既有的规划/车道配对缺陷**在特定起点姿态下的再现，
不是本阶段引入的。历史同配置基线本来就有同样量级的方差：

| 阶段 | 三次里程 |
|---|---|
| 阶段 24 step8 | 25.4 / 29.9 / 80.3 |
| 阶段 26 | 137.8 / 27.3 / 44.6 |
| 阶段 27 | 135.2（单次）|
| **阶段 28（本轮）** | **130.3 / 61.8 / 19.3** |

阶段 26 的 27.3 m 与阶段 28 的 19.3 m 是同一数量级，
**说明这不是 D8 带来的系统性退化，而是同一个既有缺陷的方差。**

### 7.4 `road_off > 1.0` 逐帧核查（V-28-4(d)）

只有 r2 的 i=22/23 两帧超阈值：

| i | `road_off` | `pos` | `lane_left` 首点 x | `source` | `reason` |
|---|---|---|---|---|---|
| 21 | 0.0 | (-204.14, 921.82) | **-207.83** | none | planned body crosses |
| 22 | **1.762** | (-204.81, 921.79) | **-208.61** | none | no drivable path |
| 23 | **1.641** | (-204.80, 921.79) | **-208.62** | none | no drivable path |
| 24 | 0.0 | (-204.80, 921.79) | -208.62（仅 18 点）| fsd | — |

**判定：测量伪值，不是真实出铺装。** 证据三条：

1. **车几乎没动**：i=22→23 位置变化 **0.01 m**，`road_off` 却从 1.762
   掉到 1.641；i=23→24 车也不动，`road_off` 归 0。
2. **边界折线本身在跳**：`lane_left` 首点 x 从 -207.83（i=21）
   跳到 -208.61（i=22），**0.78 m 的单帧跳变**；i=24 折线只剩 18 点
   且第二点跳 2.19 m。
3. **同一位置两次测量差 1.76 m**（1.762 vs 0.0，车位移 1 cm），
   物理上不可能——只能是边界输入变了。

`lane_right` 全程为 `None`，`lat_left/lat_right` 全程 `None`，
`source="none"`（无路径）。这两帧本身就是 `no drivable path` 的
停机帧，`road_off` 读数由跳变的左边界折线算出。

### 7.5 三次的 stall 构成（为什么不达标）

| run | stall 帧 | 段数 | 主要构成 |
|---|---|---|---|
| r1 | 18 | 5 | i=0（起步）、**i=11–14**、**i=29–33**（`planned boundary crossing ahead`）、**i=41–44**、i=56–59 |
| r2 | 47 | 4 | i=36–72 连续 37 帧 `no drivable path`，加上 i=22/23 |
| r3 | 66 | 2 | i=9–74 连续 66 帧 `no drivable path` |

**r1 的四段减速（11–14 / 29–33 / 41–44 / 56–59）是"加速→被迫刹停→
再加速"的锯齿**，正是预注册 §0 描述的现象。但逐帧看 `target_sm`：

| 段 | `target_sm` | `plan_speed` | 该帧 D8 的 cap | D8 是约束吗 |
|---|---|---|---|---|
| 11–14 | 0.75 → 3.00 | 6.7 | ~5.5 | **否**（target 更低） |
| 29–33 | 0.75 → 2.25 | 6.7 | ~5.7 | **否** |
| 41–44 | 0.75 → 3.00 | 7.0 | **3.28** | **否**（target 更低） |
| 56–59 | 0.50 → 2.00 | 1.5 | ~6 | **否**（plan 本身只有 1.5） |

**关键观察：段 41–44 处 D8 的 cap 已经是 3.28 m/s（很低），
但 `target_sm` 仍被上游压到 0.75/1.50/2.25/3.00。
如果 D8 是唯一约束，车会以 3.28 m/s 通过；实际它以 0.75 起步。
所以这四段锯齿的决定权不在 D8。**

**必须写清的局限**：D8 的 cap 是相对 `plan_speed` 算的。
当更上游的门（`minimal` / `monitor` / `heading_dev` / `plan` governor /
D7）把 `target` 压到接近 0 时，cap（3–6 m/s）自然不成为约束。
**D8 防的是"按 plan 开进短路径"，防不了"上游门把车停死"。**

---

## 8. 不声称的事（沿用预注册 §6）

- 不声称 V-28 通过就等于 V-5 长期通过——**本轮 V-28-4(b) 已经 FAIL**。
- 不声称 D8 修好了 r2/r3 的 `no drivable path`。那是规划/车道配对缺陷，
  本阶段没碰，也没有能力碰。
- **不声称里程一定会提升。** 本轮实测三次里，D8 从未成为最终约束，
  所以它对里程既没有贡献也没有损害。
- 不声称 D7 可以退役。D7 是兜底，不因 `v_cap` 存在而放松（§5.2 逐字节相同）。
- 不声称 `refused_short_stop` 帧数会下降——预注册 V-28-4(c) 已定为诊断项。
- **不声称本轮的三次结果具有统计意义。** 3 次样本，配置固定，
  历史同配置方差已有 27.3–137.8 m 的先例。

---

## 9. 下一步（不构成本阶段的结论）

本轮暴露出的、本阶段**没有**解决的问题，按证据强度排序：

1. **`no drivable path` 连续 37/66 帧**（r2/r3）。这是里程暴跌的直接原因。
   触发链是 `planned vehicle body crosses lane boundary` →
   路径消失 → 永久停机。**优先级最高，且与本阶段完全无关。**
2. **R1 的四段"加速→刹停→再加速"锯齿。** D8 的 cap 在这些帧
   本已很低（如 i=41–44 的 3.28 m/s），但上游把 `target` 压得更低。
   **要修锯齿，得先查清是谁把 `target` 压到 0.75**——那不是 D8 的层。
3. **`lane_left` 折线单帧跳变 0.78 m / 折线点数从 68 掉到 18**（§7.4）。
   这会让 `road_off` 和横向参考同时失真。

**这三项都不在阶段 28 的白名单内。是否开启新阶段、先修哪一个，
需要新的预注册。**

---

## 10. 送审回执

**已送审**：Antigravity，2026-11-30，对话
`760391c9-b06d-4f2d-9e7e-c01dc34c704e`（第四轮）。

裁定原话要点：

1. **FAIL 定性**（照抄）：
   > **「D8 自身实现与互逆安全契约正确，但 V-5 停滞的主导瓶颈
   > 不在速度上限，而在上游 `no drivable path` 死锁」**
   > （实车 219 帧里 D8 仅 5 帧成为最终约束，r2/r3 分别在
   > `no drivable path` 上卡死 37 帧与 66 帧）。
   > 不调参重跑、如实记 V-28-4 FAIL 是完全正确的纪律。

2. **D8 去留：明确保留。**
   > 代码极薄、与 `stopping_margin_m` 严格互逆（`8.3e-16`）、
   > 纯收缩零安全风险、47 条单测 + 5 变异全绿，且连续 4 次实车
   > （阶段 27+28）保持 `damage=0` 零碰撞；等上游 `no drivable
   > path` 死锁解开后，D8 会自然成为高速巡航的平滑限速层，
   > 没有理由移除。

3. **下一步优先级：直攻 `no drivable path` 永久死锁**，
   并顺带查它与 `lane_left` 跳变的因果连接；暂不管 `0.75` 锯齿。

4. **两处遗漏**（已按裁定补全）：
   - **遗漏 1**：`refused_short_stop` 帧数未报。**已补 §7.3a**
     （阶段 27: 4 帧；阶段 28: 6/3/0 帧，并解释帧数少是"跑得短"
     的副产品，不是改善）。
   - **遗漏 2**：只查了进入停死前的触发帧，**没查车静止后为什么
     连续 37/66 帧起不来**——是哪道门把候选全部拒光。
     **转交阶段 29 离线拆解，见 §11。**

### 风险提示（照抄）

> **不要在没拆清 `plan_rejects` 前就去改 `lane_left` 平滑或放宽
> 安全门**：r2 的 `i=36–72` 和 r3 的 `i=9–74` 停死原因未必相同
> （前者前置是 `body crosses lane boundary` + `lane_left` 68→18
> 点跳变，后者前置是 `lane boundary recovery` → `obstacle very
> close`），必须先把两段死锁的逐候选拒绝原因拆清，否则会修错层
> 或破坏 fail-closed 硬约束。

**未采纳的建议**：无。

---

## 11. 阶段 29 转交

**任务：`no drivable path` 永久死锁离线拆解。0 次新实跑，
只用本轮已录的 `r2` / `r3` `geometry_probe`。**

### 11.1 要提取的帧区间

- `r2` i=18..42（`lane_left` 68→18 跳变 + 37 帧停死）
- `r3` i=5..18（`lane boundary recovery` → `obstacle very close` → 66 帧停死）

### 11.2 逐帧字段

`source`、`plan_blocked`、`lane_src`/`lane_sel`、`lane_drivable`、
**`plan_rejects`（每条候选分别被哪道门拒掉）**、
`lane_left` 点数与单帧跳变量、`lane_left`/`lane_right` 首点坐标，
以及 `r3 i=8` 的 `"obstacle very close"` **具体命中哪一格**
（实测 LiDAR 还是 BEV 预测障碍）。

### 11.3 必须回答的两个问题

1. 静止后 37/66 帧起不来，是**合法 fail-closed**（车真卡在死位）
   还是**误拒死锁**（`lane_left` 退化/跳变、虚假障碍格、
   或恢复路径被自己某道门误杀）？
2. **r2 与 r3 是否同源？**

### 11.4 纪律（照抄裁定）

> 基于离线实证写出阶段 29 预注册（锁定最小根因修复方案 +
> 离线正反例单测 + 0 碰撞/不放宽合法 fail-closed 约束），
> 在**动任何生产代码之前**送回裁定，避免返工。

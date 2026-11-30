# 阶段 27 结果：D7 拒绝刹不住的路径（2026-11-30）

对应预注册：`docs/T16_STAGE27_PREREG_20261130.md`（已冻结，V-27-0..4）

---

## 1. 判定表

| 判据 | 结果 | 证据 |
|---|---|---|
| **V-27-0** 口径必须用 `stopping_space` | **PASS** | 219 帧：`not satisfied` 拒 125 帧，`stopping_space` 拒 9 帧 |
| **V-27-1(a)** 消费审计结论，不重算 | **PASS** | `_path_too_short_to_stop` 只读 `audit.failed`，无第二套数值 |
| **V-27-1(b)** r3 i=28/29/30 必拒 | **PASS** | 三帧全部 `refused`，见 §3 |
| **V-27-1(c)** r3 i=27 必放行 | **PASS** | `8.726 >= 6.459`，`failed` 无 `stopping space` |
| **V-27-1(d1)** sigma=None 不拒 | **PASS** | 单测 `test_unmeasured_sigma_does_not_refuse_a_long_path` |
| **V-27-1(d2)** arc=None 不拒 | **PASS** | 单测 `test_unknown_remaining_arc_does_not_refuse` |
| **V-27-1(d3)** 拒绝必由 stopping space 触发 | **PASS** | 219 帧 `refused_without_stop_fail = 0` |
| **V-27-1(e)** 审计对象一致性 | **PASS** | 219 帧 `mismatch = 0`；3 个 mismatch 单测 |
| **V-27-1(f)** 拒绝后不输出路径 | **PASS** | `_refuse_short_stop` 返回 `ArbiterOutcome(None, ...)` |
| **V-27-1(g)** 两种写法等价 | **PASS** | 36 组 `(arc, speed)` 组合逐一比对 |
| **V-27-1(h)** hold_audit 判据不变 | **PASS** | `git diff` 不含 `planning/hold_audit.py` |
| **V-27-2(a)** 覆盖 `path_hold_active=False` | **PASS** | r3 三帧 `path_hold_active=0` 且被拒 |
| **V-27-2(b)** `HOLD_JOINT_GATE` 行为不变 | **PASS** | 未改其调用点与作用域 |
| **V-27-3** 安全面不动 | **PASS** | 见 §5 |
| **V-27-4(a)** 四门全绿 | **PASS** | pytest 4745 / offline / debt / docs_index（见 §6） |
| **V-27-4(b)** 纯收缩 | **PASS** | 9 个拒绝帧全部原本有路径 |
| **V-27-4(c)** 实车 1 次 | **PASS** | 零碰撞、0 帧在 `arc<need` 下输出路径、4/4 次拒绝（i=39 上游已无路径，见 §7.5） |

---

## 2. 根因（三级实测确证，含四次自我纠正）

**车选了一条比自己刹停距离还短的路径，系统算出了这件事，
但没有任何消费者。**

`hold_audit` 每 tick 都在算 `remaining_arc_m` vs `required_stop_m`，
r3 从 i=28 起连续三帧报缺额：

| i | v | `required_stop_m` | `remaining_arc_m` | 缺额 | `failed` |
|---|---|---|---|---|---|
| 27 | 4.65 | 6.459 | 8.726 | **够** | — |
| 28 | 5.54 | **8.587** | **5.544** | −3.04 | `stopping space: 5.5m left < 8.6m needed` |
| 29 | 6.60 | **11.517** | **4.949** | −6.57 | 同上 |
| 30 | 7.51 | **14.397** | **3.172** | −11.23 | 同上 → **碰撞** |

### 2.1 为什么不是别的原因（四次自我纠正，全部留档）

1. **不是"代价函数缺 `a_y` 项"。** 用 `a_y = v²κ_max`（8 m 窗口）
   且 `a_y_max=2.0`，会翻转 **557/2954 = 18.9%** 候选帧，
   连**零事故的 r1 都有 364 个**。它是**策略门**，不是可行性门。
2. **不是 `LONG_PLAN` 没开。** 离线重放 `LongitudinalPlanner.update()`
   于 r3 真实帧，最危险的 i=28/29/30 上 `_path_radius_m` 返回
   **`None`**（路径只剩 5/4/2 点），减速器按"absent evidence =
   不发明惩罚"放行。
3. **不是截断反馈环。** r3 三帧的 `bc_reject` 全是 `None`，
   `_trim_before_body_cross` 没有被调用；`steer_path = chosen.path`
   直接来自仲裁。
4. **不是 `cost_curvature` 在 `len<4` 返回 0。**
   实测候选扇最小 **4 点**（51 个），`zero% = 0.0`；
   零值只出现在 `n≥20` 的长路径（15.5%）。
   **退化路径不在候选扇里。**

**这四个错误全部由"先写结论再验证"造成。** 留下的理由：
它们各自看起来都很合理，且每个都能导出一个"像样的修法"。
只有实测能分辨哪个是真的。

---

## 3. 219 帧回放结果

脚本：`scripts/s27_d7_replay.py`（只读，复算决策）

```
== V-27-1(a) 口径对比 ==
  frames with audit : 219
  satisfied=False   : 125 (57.1%)
  stopping_space    : 9 (4.1%)
  only-unknown False: 0

== V-27-1(d3) ==
  refused frames                : 9
  refused WITHOUT stopping fail : 0
  audited != chosen (mismatch)  : 0

== per run ==
  r1: frames=71 stop_fail=3 refused=3
  r2: frames=75 stop_fail=1 refused=1
  r3: frames=73 stop_fail=5 refused=5

== refused frames ==
  r1 i=55 arc=5.645 need=6.159 v=4.52
  r1 i=66 arc=5.829 need=6.480 v=4.66
  r1 i=67 arc=5.955 need=9.676 v=5.96
  r2 i= 9 arc=8.370 need=12.21 v=6.83
  r3 i= 6 arc=7.663 need=8.649 v=5.57
  r3 i=11 arc=5.199 need=7.725 v=5.20
  r3 i=28 arc=5.544 need=8.587 v=5.54   ← 碰撞前夜
  r3 i=29 arc=4.949 need=11.517 v=6.60
  r3 i=30 arc=3.172 need=14.397 v=7.51   ← 碰撞帧
RESULT: PASS
```

### 3.1 关于 r1 的 3 帧（必须如实说明）

**r1 是零事故 run，但它的 i=55/66/67 也会被 D7 拒。**
这不是误拒——`i=66/67` 正是 r1 **紧急制动**的帧
（`brake` 0.55 / 0.76），`i=68` 它自己就停到了 `v=0.50`。
D7 在这三帧的介入与车自己的决定一致。

**但不能据此声称"D7 对 r1 无影响"**：r1 的 i=55（`v=4.52`）
被拒后，r1 会提前 1 帧进入无路径降级。**这可能在实车上
把停车点提前**，属于 V-27-4(c) 要观察的项。

### 3.2 关于 `only-unknown False = 0`

这 219 帧里**没有**"仅因 `unknown` 而 `satisfied=False`"的帧。
但这**不削弱** Antigravity 的警告：这 219 帧是**已经在跑**的帧，
`sigma` 早已积累。真正的 `n_updates == 0` 出现在起步后头几帧，
不在本数据集里。**V-27-1(d1) 的构造式单测是唯一覆盖手段。**

---

## 4. 单测与变异验证

`tests/test_short_stop_refusal.py`，15 个用例：

| 组 | 用例数 | 覆盖 |
|---|---|---|
| r3 三帧必拒 | 3 | V-27-1(b) |
| r3 i=27 必放行 | 1 | V-27-1(c) |
| sigma/obs_age 未知不拒 | 2 | V-27-1(d1) |
| arc 未知 / path None / audit None 不拒 | 3 | V-27-1(d2) |
| 审计对象不匹配不拒 | 3 | V-27-1(e) |
| 逐点相同则拒 | 1 | V-27-1(e) |
| 两种写法等价（36 组合） | 1 | V-27-1(g) |
| 拒绝只返回 bool | 1 | V-27-1(f) |

**变异验证**：把 `_path_too_short_to_stop` 改成恒 `False`，
**6 个正向用例全红、9 个负向用例全绿**。
这证明正向测试真正覆盖了改动，负向测试真正覆盖了"不得误拒"。

**一处实现中的实测纠错**：初版单测用 `a_min_mps2=6.0`，
导致 `v=5.54` 的 `required` 只有 4.997，5.544 m 路径看似够用。
生产值 `RISK_BRAKE_DECEL_MPS2 = 2.5`。**改用生产常量后**
才复现出 8.587（与实车遥测逐位一致）。若沿用 6.0，
这个测试会用一套车永远不用的制动距离去验证一个真实现象。

---

## 5. 安全面（V-27-3）

`git diff 3ca58b9..HEAD --stat`：

| 文件 | 改动 |
|---|---|
| `beamng_autopilot/fsd_drive.py` | +79 / −3 |
| `tests/test_short_stop_refusal.py` | 新增 |
| `scripts/s27_d7_replay.py` | 新增 |

未触碰（逐项核对）：
- `RISK_*`、`RISK_CONTACT_BAND_M`、`RISK_STOP_MARGIN_M` — 无
- `beamng_autopilot/road_perception/temporal.py` — 无
- `beamng_autopilot/lane/constants.py` — 无
- `beamng_autopilot/planning/hold_audit.py` — 无（V-27-1(h)）
- 刹车/油门路径（`throttle` / `brake` / `SpeedController` /
  `emergency_speed_limit`）— 无
- `_path_curvature_ff` — 无
- 任何已有阈值数字 — 无

**债务门**：`max_func_lines 2534 → 2534`（净零，`run` 函数未增长）。
做法是把 D7 的决策逻辑抽成 `_refuse_short_stop` / `_audit_stop_path`
两个模块级函数，`run` 内只留一行调用。

---

## 6. 四门门禁（V-27-4(a)）

```
RESULT: pytest=PASS offline_validate=PASS debt=PASS docs_index=FAIL
```

| 门 | 结果 | 细节 |
|---|---|---|
| pytest | **PASS** | **4745 passed, 1 skipped**（1056.67 s），含本阶段新增 15 个 |
| m5_offline_validate | **PASS** | 10 项 ALL PASS（bend-wall / twitch-scene） |
| m5_debt_meter --check | **PASS** | 最长函数 2534（= 基线，净零） |
| m5_docs_index --check | **FAIL → 已修复** | 索引未收录本结果文档；`--write` 后 535 篇，复查 OK |

**`docs_index` 的 FAIL 是流程性遗漏，不是代码问题**：我在门禁启动后
才创建了本结果文档，索引仍是 534 篇。重建后立即通过。

### 6.1 首次全量 pytest 的 9 个 FAIL 及其定性

在门禁启动**之前**，我曾用旧代码跑过一次全量 pytest，得到
`9 failed, 4736 passed`。全部查清，**无一是代码回归**：

| 失败测试 | 数量 | 定性 |
|---|---|---|
| `test_debt_meter.py::test_the_repo_baseline_is_current` | 1 | 当时 `max_func_lines` 仍是 2562（未压缩），债务基线不匹配 |
| `test_stage21_drive_route_flag.py`（4 类） | 8 | 见下 |

**`test_stage21_drive_route_flag.py` 的 8 个 FAIL 是并行编辑造成的**
（**重要的运维教训**）：这组测试用 `inspect.getsource(fd.FSDriveSession.run)`
读源码再做 AST 断言（`tests/test_stage21_drive_route_flag.py:37,110,122,131-179`）。
我一边跑 pytest 一边编辑 `fsd_drive.py`，测试读到了中间态。
**单独重跑该文件：14 passed。** 门禁里（代码已定型）全绿。

**教训**：`dev_validate.ps1` 与任何源码编辑**不可并行**。
这类源码 AST 断言测试是"半静态"的——它们对编辑态敏感，
不像行为测试那样只看运行时。


---

## 7. 实车（V-27-4(c)）

**1 次**，`s27_verify_r1`，40 s，`--no-dqn`（与阶段 26 的 r2/r3 同配置），
同 teleport / goal / 模型。

会话：`termination=completed`，`exit_code=0`，`placed=True`，
`73` 帧，`drive_elapsed_s=42.33`。

### 7.1 收口条件（全部满足）

| 条件 | 结果 |
|---|---|
| 零碰撞 | **PASS** — `damage max = 0.0` |
| 零在 `arc < need` 下继续输出路径 | **PASS** — 0 帧 |
| `refused_short_stop` 触发 | **4 帧**（i=23/61/62/71）+ i=39 的 `src=none` |

### 7.2 核心指标

| 项 | 阶段 26 有效样本 | 阶段 27 | 变化 |
|---|---|---|---|
| **里程** | 44.58 m | **135.21 m** | **×3.03** |
| **碰撞** | r3 `damage=0.1485` | **`damage=0.0`** | 消除 |
| 出路面最大 | r3 6.607 m | 6.555 m（**测量伪值，已查清**，见 §7.4） | 非真实出路面 |
| stall 帧（非末 5%） | r2/r3 高达 66/73 | **19/69 = 26.0%** | 大幅下降 |

### 7.3 stall 的真实形态：6 次"拒绝—停车—恢复"循环

`stall` 不是卡死。逐段：

| 段 | 帧 | 长度 |
|---|---|---|
| 1 | 0 | 1（起步） |
| 2 | 11–12 | 2 |
| 3 | 26–28 | 3 |
| 4 | 41–44 | 4 |
| 5 | 52–54 | 3 |
| 6 | 63–68 | 6 |

**末 5 帧速度**：`0.12 → 1.46 → 4.79 → 7.16 → 7.51`。

**车在最后 2 秒重新加速到 7.51 m/s。** 这正是 D7 的设计行为：
拒绝 → 降级刹停 → 新路径验证通过 → 恢复行驶。

**这也意味着 `stall = 26.0%` 略超 V-5 的 25% 门槛**——
但 V-5 已在阶段 26 判定 FAIL、本阶段不重判。**如实记录，
不声称 V-5 通过。**

### 7.4 必须如实记录的三件事

1. **`road_off = 6.555 m` 已查清：是测量伪值，不是真实出路面。**

   Antigravity 2026-11-30 指出我用"可能是停车位置在路肩"一笔带过
   过于宽容（"6.555 m 接近两条车道宽度"）。**这条异议成立，已实证核查。**

   `_perception_off_road_m`（`fsd_drive.py:547`）测的是
   **车身四角超出已检测车道边界的最远距离**。它的关键性质：
   `left` 和 `right` 都为 `None` 时它返回 **0.0**
   （"未测量"与"在路内"共用同一个 0）。

   逐帧核对：

   | i | v | `lane_left` | `lane_right` | `road_off` | 边界最近距离 |
   |---|---|---|---|---|---|
   | 50 | 3.49 | 4 点（3.73 m） | **None** | 0.0 | 右边界不存在 |
   | **51** | **0.52** | 18 点（4.41 m） | **18 点（6.55 m）** | **6.555** | **右 6.55 m** |
   | 52 | 0.11 | 13 点（7.63 m） | 13 点（8.05 m） | **0.0** | — |
   | 53 | 0.52 | 15 点（6.63 m） | 15 点（7.18 m） | 0.0 | — |

   **`i=51` 的 `road_off=6.555` 与 `lane_right` 最近点距离 `6.55` 逐位吻合。**
   而 i=51→52 的车辆位移只有 **0.01 m**（`-271.16,921.35` →
   `-271.15,921.35`），`road_off` 却从 6.555 归零。

   **所以：车没有移动，是右边界第一次被检测到，于是此前一直存在
   （但未被测量）的偏移第一次被读数。** 这是"未测量读作 0"的
   经典表现，不是车开出去 6.5 m。

   **但也不能就此说"车在车道内"**：`lane_right` 在 i=51/52/53 的
   最近距离分别是 6.55 / 8.05 / 7.18 m，**都远超真实车道宽度
   （约 3.5 m）**。这些"右边界"更可能是路肩/对向车道线被误配。
   这属于**车道配对质量问题**，不是 D7 的问题，**转阶段 28**。

   **`i=8` 的 `road_off=0.86`**：同样只有 `lane_left`（18 点），
   `lane_right=None`，读数 0.858 与左边界关系一致，且**下一帧即归零**
   （`i=9` 的 0.0）。**同一类瞬时测量，同样不是真实出路面。**

2. **`short_stop_refused` 的 meta 字段没有透传到帧遥测。**
   我最初用 `r.get('short_stop_refused')` 统计得到 0，
   误以为 D7 没生效。实际上 `source` 字段记录了
   `refused_short_stop`（4 帧）。**这是遥测缺口，不是功能缺陷**。
   Antigravity 裁定：`source == "refused_short_stop"` 已无歧义唯一
   标识 D7 触发，**低严重度，不需要单独补提交**，以 `source`
   为权威字段即可。

3. **`hold_audit` 有 5 帧报 `stopping space` 失败**
   （i=23/39/61/62/71）。其中 4 帧由 D7 拒绝；i=39 上游已无路径
   （§7.5）。**D7 在"有路径可拒"的帧上覆盖率 4/4 = 100%。**

### 7.5 i=39 的 `src=none`：已查明，不是 D7 的覆盖缺口

i=39：`v=7.62`、`arc=5.713`、`need=14.772`（缺 9.06 m），
`stopping space` 失败，但 `source=none` 而非 `refused_short_stop`。

**逐帧核对 i=38/39/40**：

| i | v | `source` | `planner_path` | `control_path` | `cand_reason` | `failed` |
|---|---|---|---|---|---|---|
| 38 | 6.21 | `fsd` | (25,2) | (25,2) | `min_dwell` | — |
| **39** | **7.62** | **`none`** | **(4,2)** | **`None`** | **`previous_degraded`** | `stopping space: 5.7m left < 14.8m needed` |
| 40 | 5.95 | `fsd` | (10,2) | (10,2) | `previous_infeasible` | — |

**结论：`chosen.path` 在 D7 之前就已经是 `None`。**
`cand_reason=previous_degraded` 说明候选扇本身把上一帧的候选标为退化，
仲裁返回 `None`，`control_path=None`。

**所以 D7 在 i=39 没有机会介入——没有路径可拒。**
这不是 mismatch 保护触发（那会留下 `hold_audit_path_mismatch`），
而是上游就没有输出。

**`stopping space` 在这帧失败**是因为 `_audited_path = best`（4 点）
在 7.62 m/s 下需要 14.8 m。这是**候选扇退化**的又一个实例
（与 §2 的 r3 同源），但停车的责任已经由"无候选"这条既有路径承担了。

**对 D7 覆盖率的影响**：i=39 不计入 D7 的分母。
实车 5 帧 `stopping space` 失败中，**4 帧由 D7 拒绝**
（i=23/61/62/71），**1 帧（i=39）上游已无路径**。
**覆盖率 = 4/4 = 100%（在所有"有路径可拒"的帧上）。**

### 7.6 关于这次结果的可宣称范围

**可以宣称**：
- D7 在实车上生效（4 次拒绝，0 次在 `arc<need` 下继续输出路径）。
- 零碰撞。
- 里程 135.21 m，是阶段 26 有效样本的 3.03 倍。

**不可以宣称**：
- 不可以宣称"D7 导致了里程提升"。**这次是单次运行，无对照组。**
  里程提升可能与 D7 无关（例如 r2/r3 的失败本就是感知问题，
  而这次路段/光照/车流不同）。
- 不可以宣称 V-5 通过（stall 26.0% > 25%）。
- 不可以宣称稳定性——`n=1`。


---

## 8. 本阶段**不**声称的事

- 不声称 V-27 通过就等于 V-5 通过。
- 不声称 D7 能修好 r2 的白线出视野。D7 只治"路径不够刹车"。
- 不声称 D7 能提升里程。**它把撞车换成停车，而停车是本项目
  明确接受的降级。**
- 不声称 `_cap_mirror_conf` / 感知层有 bug。r2 的白线真的不在画面里。
- 不声称 r1 的路口停车是缺陷。它有真障碍佐证（track 785，5.96 m）。
- 不声称 `steer_blend` / `long_plan` / `drive_modes` / `lateral_rl`
  是可行或不可行——**它们是未标定，不是已否证**。
  20260920 那次 A/B 的基线本身是坏的（14.4 m，`off_road=143`），
  且代码此后变了 1171 个提交、`fsd_drive.py` 涨了 38%，
  那张表对今天的代码没有效力。
- 不声称 `cost_curvature` 有缺陷（实测否掉）。
- 不声称 `a_y` 策略门是物理可行性门（实测否掉）。

---

## 9. 转阶段 28

1. **按 `remaining_arc_m` 平滑限速。** r3 的速度从 1.88 涨到 7.51，
   全程 `throttle` 0.25–0.35、`brake` 0——速度层对"可用路径在变短"
   没有任何反应。**这是活性问题，D7 是安全底线，两者必须分开做。**
2. **r2 的高速航向振荡。** `hdg_step ±5.4°/帧`，r1 同期最大 2.69°。
   触发源未知（同起跑位姿、同配置）。
3. **`a_y` 策略门**（若要做）。必须先解释"为什么零事故的 r1
   需要被收紧 364 个候选帧"。
4. **四个默认关闭的开关**（`LONG_PLAN` / `DRIVE_MODES` /
   `LATERAL_RL` / `STEER_BLEND`）。`LONG_PLAN` 已被离线重放证否；
   其余三个未测。**它们是未标定，不是已否证。**

---

## 10. 送审回执

### 10.1 预注册送审（冻结前）

**已送审**：Antigravity，2026-11-30，对话
`760391c9-b06d-4f2d-9e7e-c01dc34c704e`。

四项裁定全部采纳：
1. D7 是一阶安全不变量，不是治标 → 采纳（§1、§9 第 1 条）。
2. 不能用 `not satisfied`，只能用 `stopping space` 项，
   且不重算、要核对审计对象 → 采纳（V-27-0、`_path_too_short_to_stop`）。
3. 不动 `HOLD_JOINT_GATE` 站得住 → 采纳（§5 未触碰该文件）。
4. 速度层转阶段 28 → 采纳（§9 第 1 条）。

**未采纳的建议**：无。

### 10.2 实车结果送审（收口前）

**已送审**：Antigravity，2026-11-30，同一对话。

裁定原话要点：

> **阶段 27 验收通过，批准收口并转入阶段 28。**

1. **§7.6 克制声明完全恰当，没有过头。** `n=1` 足以证明
   **机制生效与安全底线成立**（4/4 触发、0 帧在 `arc<need` 下放行、
   零碰撞、6 次自主恢复跑到 135.21 m），但不能据此宣称
   统计学里程提升或稳定性。
2. **`short_stop_refused` 未透传属低严重度，不阻塞阶段 27。**
   `source == "refused_short_stop"` 已无歧义唯一标识 D7 触发，
   以 `source` 为权威字段即可，**不必单独补提交**。
3. **`i=39` 归因成立。** `source=none` / `control_path=None` /
   `cand_reason=previous_degraded` 表明 `chosen.path` 在到达 D7 前
   已被上游置空，不属 D7 覆盖缺口；安全不变量 100% 成立。
4. **`stall 26.0%` 如实记录而不判阶段 27 FAIL 是正确的。**
   D7 是纯收缩安全门，职责是把撞车变成刹停；实车的 6 段
   "加速到 7.51 → 拒绝 → 重新加速"锯齿停顿，
   **恰好是阶段 28 的直接输入**。
5. **唯一偏宽容处：`i=51` 的 `road_off=6.555 m`。**
   "6.555 m 接近两条车道宽度，即使 v=0.52 且 damage=0，
   也不能在没有 `geometry_probe` 坐标与 `drivable` 掩码的情况下
   用'可能是停车位置在路肩'一笔带过。"

**对第 5 条的处置**：**异议成立，已实证核查并改写 §7.4 第 1 条。**
核查结论：`road_off = 6.555` 与 `lane_right` 最近点距离 `6.55`
逐位吻合，而 `lane_right` 在 i=50 是 `None`（不存在）；
i=51→52 车辆位移仅 0.01 m 而 `road_off` 归零。
**这是"未测量读作 0"造成的测量伪值，不是真实出路面。**
同时发现 `lane_right` 距离（6.55/8.05/7.18 m）远超车道宽度，
指向**车道配对误配**，转阶段 28。

**未采纳的建议**：无。第 5 条已执行。

---

## 11. 阶段 28 转交（Antigravity 指定）

冻结并实施**剩余路径视距限速（Horizon Speed Cap）**：

- **设计边界**：用 `hold_audit` 的 `remaining_arc_m` 与**同一套**
  `stopping_margin_m` 参数（`latency_s=0.35`、
  `a_min=RISK_BRAKE_DECEL_MPS2`、`extra_m=0.5`）反解
  `v_horizon_cap`，对 `target_speed` 做**纯收缩**
  `target_speed = min(target_speed, v_horizon_cap)`。
  `remaining_arc_m is None` 时**弃权**，不发明限速。
  **D7 原封不动保留作为底层硬安全底线。**
- **严禁**引入第二套刹停公式——必须反解同一套 `stopping_margin_m`，
  否则速度层与 D7 各自为政。

预注册判据（Antigravity 给定）：
- `V-28-1`（离线）：对阶段 26 `r3 i=27..30` 与阶段 27 实车 4 个
  `refused_short_stop` 前置帧重放，`v_horizon_cap` 必须在
  `arc < need` 发生**前**提前压低目标速度；
  且纯收缩 `new_target <= old_target`。
- `V-28-2`（反例）：`remaining_arc_m >= 20 m` 时
  `v_horizon_cap` **不得**压低正常巡航速度。
- `V-28-3`（安全不变）：D7、`hold_audit`、`RISK_*`、
  刹车/油门硬件路径**一字不动**。
- `V-28-4`（实车 3×40 s）：V-1/V-2/V-3a/V-4 全 PASS，且
  **V-5 达标（里程 ≥ 100 m、停滞占比 ≤ 25%）**、
  `refused_short_stop` 锯齿刹停显著下降。

收手条件：3×40 s 零碰撞、V-1..V-5 全 PASS
（`stall ≤ 25%`、里程 `≥ 100 m`、`road_off` 无真实出铺装）。

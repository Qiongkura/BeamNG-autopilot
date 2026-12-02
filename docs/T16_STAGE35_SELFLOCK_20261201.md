# 阶段 35 停止帧上升的归因：两条独立的纵向自锁（已修）

> 日期：2026-12-01。上游：`T16_STAGE35_LIVE_20261201.md` §3.1，
> 那里写的是「**无法用现有数据归因**」。**本条撤回那句话。**
> 修复提交：`8ec766d`（`safety_monitor.py`）、`586a992`（`planning/longitudinal.py`）。

## 0. 先认账：§3.1 的「无法归因」是错的

`s35_live_r1` 停止帧从 s34 的 1 帧涨到 14 帧。我当时写了三条**未验证的假设**
（去游离让线变短、场景切片不同、既有方差），并以「`geometry_probe` 存的是
修复后的几何，拿不到修复前版本」为由判定无法归因。

**缺的不是数据，是我没去看纵向链路。** 遥测里 `lat_err_cap` 和
`final_target_speed` 每一帧都在，把它们和 `speed` 并排看，机制一眼可见。
我把「横向修复」当成了唯一嫌疑，没做排除法。

## 1. 自锁 A：横向误差上限被钳成当前车速

### 1.1 现象

三个 s35 run 里，**凡是有 `lat_err_cap` 的帧，它几乎总等于 `speed`**：

| run | 有 cap 的帧 | `cap == speed` | `target` 被它锁死 |
|---|---|---|---|
| r1 | 36 | **36（100%）** | 29 |
| r2 | 40 | **37（92%）** | 34 |
| r3 | 46 | **45（98%）** | 36 |

逐帧对照（`logs/stage16`）：

| run | i | speed | `ref_lat_m` | 遥测 `lat_err_cap` | 按模型的天花板 |
|---|---|---|---|---|---|
| r1 | 6 | 0.281 | −0.456 | **0.281** | **17.07** |
| r1 | 7 | 0.046 | −0.755 | **0.046** | **11.82** |
| r1 | 8 | 0.030 | −0.670 | **0.030** | **20.45** |
| r2 | 41 | 0.001 | −0.939 | **0.001** | **9.20** |
| r2 | 43 | 0.011 | −0.935 | **0.011** | **9.28** |
| r2 | 53 | 0.028 | +0.836 | **0.028** | **11.66** |
| r3 | 9 | 1.876 | −1.055 | **1.876** | **7.44** |

**「按模型的天花板」全部是当前速度的 4–750 倍**——也就是说横向误差
根本没有要求减速，但车就是起不来。

### 1.2 机制

`planning/longitudinal.py:_lat_cap_clamp` 原有的两行：

```python
cap = min(cap, v)
return float(max(cap, min(floor, v)))
```

当 `v <= floor`（`LAT_ERR_MIN_CAP_MPS = 1.5`）时 `min(floor, v) == v`，
于是结果被夹在 `[v, v]` —— **恒等于当前速度**。

调用点（`fsd_drive.py:4520`）：
```python
target = min(..., _SpeedCap(dplan, "…"), _lat_err_cap_step(out.meta, now_t, v, …))
```
`min()` 拿到 `v` 就等于「本帧不得加速」。

### 1.3 为什么这两行是错的

「上限不得高于当前速度」这个职责**本来就不是它承担的**：

- `compose()` 把 `plan_speed` 作为自己的 `terms.plan`，最后
  `terms.target = min(plan, curvature, obstacle, lateral) * confidence`；
- 驱动循环最后再做一次 `min()` 汇总十几个来源。

`_lat_cap_clamp` 重复了一遍这个职责，代价是把物理天花板抹掉了。
它应当和 `curvature`（`sqrt(a_lat*R)`）、`ttc_speed_cap`、
`horizon_speed_cap` 语义一致：**给出当前几何允许的最高车速，与车正好在开多快无关。**

### 1.4 修复（`586a992`）

```python
cap = max(cap, v - removal)
return float(max(cap, floor))
```

`max_removal_mps`（3.0）仍保护高速单帧向下跳变；
`min_cap_mps`（1.5）仍避免横向纠偏变成停车。

### 1.5 离线回放对照（s35 三趟全部有 cap 的帧，带真实跨帧 rate）

| 指标 | 旧 | 新 |
|---|---|---|
| 锁死帧（`cap == speed`）| 36 / 37 / 45 | **0 / 0 / 0** |
| 真正减速的帧 | r2 i=4,5,6；r3 i=5 | **完全相同这 4 帧** |
| 新增减速帧 | — | **0** |

真正减速那 4 帧的新旧值：

| 帧 | speed | 旧 cap | 新 cap |
|---|---|---|---|
| r2 i=4 | 4.791 | 4.566 | 4.772 |
| r2 i=5 | 5.672 | 3.459 | 3.286 |
| r2 i=6 | 4.680 | 2.503 | 2.493 |
| r3 i=5 | 3.929 | 3.702 | 3.591 |

**这 4 帧的新旧差值不能归因于那两个被删的钳制。** 用遥测 `t` 复算
`i=4/5/6` 时 `raw == 旧钳制结果 == 新钳制结果`（4.772 / 3.286 / 2.493），
说明钳制在这三帧**从未触发**；`i=4` 的旧值 4.566 甚至低于新值。

差值的真实来源：**实车 `_lat_err_cap_step` 用墙钟 `now_t` 算 `dt`，
离线回放用遥测 `t`**，两者的帧间隔不同，rate 项随之不同；另有
`ref_lat_m` 只存 3 位小数的取整误差。

**这 4 帧在两种算法下都 < 当前速度，所以"仍减速"的结论成立**，
但数值不可逐位对照——它们是**同一模型在两个不同 `dt` 下的输出**，
不是同一输入的两个实现。

## 2. 自锁 B：远场规划压线把近零速车钉死

### 2.1 现象

| run | i | speed | `body_cross_planned` | `first_cross_m` | target | `brake` |
|---|---|---|---|---|---|---|
| r1 | 44 | **0.012** | 1 | **5.74** | 0.012 | 0.200 |
| r1 | 46 | **0.012** | 1 | **5.57** | 0.012 | 0.600 |
| r2 | 55 | **0.069** | 1 | **5.68** | 0.069 | — |

越界点在**前方 5.6–5.7 m**（`FSD_PLANNED_CROSS_HARD_M = 4.0`，属远场），
车却完全不能动，而且 r1 i=44/46 还在踩刹车（0.200 / 0.600）。

### 2.2 机制

`_planned_crossing_cap` 由 `6fa90e6`（U-31-4b）改成：

```python
return min(float(min_risk_speed) * 2.0, ego)      # 4.0 vs ego
```

目的是防「3.0 m/s 行驶中被警告加速到 4.0」（U-31-4，真实缺陷）。
但在 `ego ≈ 0` 时它退化成 `min(4.0, 0.012) = 0.012` —— **不是"不许加速"，是"永远不动"**。

这与 `FSD_PLANNED_CROSS_HARD_M` 的设计意图冲突：
远场越界只能 `degraded`，不得把车站死（`safety_monitor.py` 217-238 的
Phase C1 注释与 `tests/test_path_hold.py:230-261` 都明写「must not stand
the car dead」）。

顺带暴露一个仲裁顺序缺陷：`far_crossing` 先发布 `min(4.0, ego)`，
`stationary_recentre` 随后 `_cap_verdict(v, 1.0)` 只能 `min(0.012, 1.0) = 0.012`，
设计的 1.0 m/s 蠕行永远出不来；且单调性反转——2.5 m 越界给 1.0，
5.0 m **更远**越界反而锁成 0.0。

### 2.3 修复（`8ec766d`）

1. `_planned_crossing_cap(..., *, allow_creep=False)`：
   `allow_creep` 时底限提到 `min_risk_speed * 0.5`（1.0 m/s），
   上限仍是 `min_risk_speed * 2.0`（4.0）。`ego_speed_mps is None` 仍返回 0.0。
2. `creep_ok` 仅当 `lane_ref_src == REF_SENSOR and not stale_sensor and
   not stale_planner` —— 没有新鲜感知就没有可蠕行的目标。
3. 两个布尔值**先算**（`rules_evaluated` 顺序不变），
   `far_crossing` 仅在 `not stationary_recentre` 时限速。

`STATIONARY_RECENTRE` 默认值**未改**（仍为 OFF），符合「不改配置默认值」铁律；
上述第 3 点是结构修正，开关打开时行为才不同。

### 2.4 数值兼容性

| ego | 旧 | 新（`allow_creep`）|
|---|---|---|
| `None` | 0.000 | **0.000**（fail-closed）|
| 0.0 | 0.000 | 1.000 |
| 0.012 | 0.012 | 1.000 |
| 0.069 | 0.069 | 1.000 |
| 0.3 | 0.300 | 1.000 |
| 1.0 | 1.000 | **1.000** |
| 3.0 | 3.000 | **3.000** |
| 5.0 | 4.000 | **4.000** |
| 8.0 | 4.000 | **4.000** |

单调递增、无台阶；`ego >= 1.0` 时与旧实现逐位相同；
`allow_creep=False` 时与旧实现**逐位相同**（已断言）。

## 3. 这两条与横向修复的关系：**无关**

`s35` 三趟跑的是 `d26643e`（剔除游离顶点版）。两条自锁在 s34 就已存在：
`_lat_cap_clamp` 的钳制是阶段 33 引入的，`_planned_crossing_cap` 的
`min(4.0, ego)` 是 `6fa90e6`（阶段 31 U-31-4b）引入的。

**所以「r1 停止帧从 1 涨到 14」不能用横向修复解释，也不能用它免责**：
两次实车的 `lane_left` 几何不同，停止帧的**分布**由感知可用性决定，
而**每次停下的持续时间**由这两条自锁决定。修复后停下的次数未必减少，
但每次停下后能重新起步。

## 4. 测试

### 4.1 新增用例

`tests/test_safety_monitor.py`（提交 2）：
- `test_a_stopped_car_under_a_far_planned_crossing_may_creep`
  —— `ego ∈ {0, 0.012, 0.069, 0.3, 1.0}` 全部给 1.0
- `test_the_creep_never_raises_a_crossing_ceiling_above_the_old_one`
  —— `1.0/3.0/5.0 → 1.0/3.0/4.0`
- `test_a_stopped_car_stays_stopped_without_fresh_perception`
  —— `None → 0`、stale → 0.012、无感知参考 → ≤0.012
- `test_stationary_recentre_wins_the_arbitration_when_enabled`
  —— 开关 ON 时 `effective_rule == "stationary_recentre"` 且 target 1.0

`tests/test_longitudinal.py`（提交 3）：
- `test_lateral_cap_is_a_ceiling_not_a_restatement_of_the_current_speed`
  取代 `test_lateral_cap_never_exceeds_the_current_speed`
  （后者断言的正是被删除的行为），并额外断言 `compose().target` 仍取 `plan_speed`

`tests/test_fsd_drive_helpers.py`（提交 3）：
- `test_lat_err_cap_step_does_not_pin_the_target_at_the_current_speed`
  —— 7 个 s35 实测帧
- `test_lat_err_cap_step_still_commands_a_real_slow_down`
- `test_lat_err_cap_step_keeps_the_removal_bound_on_a_wild_sample`

### 4.2 变异

| # | 变异 | 结果 |
|---|---|---|
| 1 | 恢复 `min(cap, v)` + `min(floor, v)` | ✅ 2 条用例失败 |
| 2 | 删除 `max(cap, v - removal)` | ✅ 3 条失败 |
| 3 | 删除 `max(cap, floor)` | ✅ 1 条失败 |
| 4 | `allow_creep` 永不生效（恢复旧 `min`）| ✅ 失败 |
| 5 | `creep_ok = True`（忽略新鲜度）| ✅ 失败 |
| 6 | 上限失效（`max(limit, ego)`）| ✅ 4 条失败 |
| 7 | 恢复旧执行顺序（两个 cap 都跑）| ✅ 失败 |

**7/7 全部捕获。**

### 4.3 回归

- `tests/test_safety_monitor.py` + `test_path_hold.py` +
  `test_arbitration_trace.py` + `test_selector_safety.py`：**130 passed**
- `tests/test_longitudinal.py`：**26 passed**
- `tests/test_fsd_drive_helpers.py`：**78 passed**

## 5. 明确不做

- **不改 `STATIONARY_RECENTRE` 默认值**（仍 OFF）。
- **不动任何 `RISK_*` 常量**：`RISK_CONTACT_BAND_M`、`RISK_STOP_MARGIN_M` 一字不动。
- **不改 `fsd_drive.py`**（2532 行的 `run()` 未动一行）。
- **不碰 `TemporalRoadTracker`**。
- **不放宽任何安全门**：`< 4.0 m` 近场越界、`body_cross_current` 硬刹、
  `path_blocked`、`obstacle_risk` 全部保持原判定。
- 不因这两条修改回滚任何阶段 33/34/35 修复。

## 6. 不声称

- **不声称**：修完这两条，s36 就不会停车。按 `93a3bf4` 的结论，当前没有
  任何分割模型通过晋级门，s36 仍以 `seg_model=None`（经典 CV 兜底）运行。
  `no_drivable_path`（`perception_lane_unavailable` 与 `local lane_cross` 拒绝）
  仍可能出现——**那是感知问题，与本轮纵向修复无关**。
- **不声称**：s35 的停止帧会降到 s34 的水平。停下的**次数**由感知可用性决定，
  这两条修的是**每次停下后能不能起步**。
- **不声称**：1.0 m/s 蠕行在所有场景都安全。它只在「远场越界 ≥ 4.0 m +
  新鲜感知」时生效，制动距离约 1 m，远小于 4.0 m；但**未在实车上验证**。
- **不声称**：`lat_err_cap` 的新值（可到 750 m/s）在物理上合理。
  它是「无信息时不限制」的数学结果，不会被执行（`plan` 项与 `args_speed`
  仍在 `min()` 里）。但它出现在遥测里，读数时需注意。

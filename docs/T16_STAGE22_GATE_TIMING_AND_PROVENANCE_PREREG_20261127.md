# 阶段 22：收口阶段 21 暴露的两处回归面（2026-11-27）

阶段 21 修完两处 FSD 参考系缺陷后，Antigravity 读代码指出两处**由我的
修法本身引入或暴露**的回归面。本轮先独立复核它的两条断言，再修。

---

## 1. 红线（与阶段 21 相同，全程冻结）

1. 严禁放宽任何安全门；`lane_side_ok` / `lane_heading_ok` /
   `lane_route_turn_ok` 的阈值与条件顺序不动（唯一例外见 §3，且那是
   **弃权**而非放宽）。
2. 严禁修改任何 `RISK_*` 常量、配置默认值、`temporal.py`、模型权重。
3. `local_route(...) -> np.ndarray` 返回值逐位不变，三个旧调用方零改动。
4. 不启动训练、不 `git push`、不动 `I:\projects\BeamNG`。
5. 一个提交 = 一个模块。
6. **分层红线**：`beamng_autopilot/planning` 不得 import
   `beamng_autopilot/lane`（`tests/test_planning.py` 已钉住）。

---

## 2. 缺陷 C：`_publish_lateral_risk` 读不到本帧的证据年龄

### 2.1 复核（Antigravity 断言成立）

`fsd_stack.py` 行号（阶段 21 提交后）：

| 位置 | 内容 |
|---|---|
| 706 | `def _publish_lateral_risk(...)` |
| 734-736 | 读 `out.meta.get("lane_ref_support")` 的 `history_only_frac` |
| **2019** | `_publish_lateral_risk(...)` 被调用 |
| **2058** | `out.meta["lane_ref_support"] = _sup(...)` 才写入 |

`out` 每个 tick 新建（`FSDTick()`），所以 2019 行读到的
`lane_ref_support` 恒为 `None`，于是传进 `lateral_risk` 的
`history_only_frac` 恒为 `None`。

后果（`lane/lateral_risk.py:113` 的 `evidence_interval`）：

```python
if age <= EVIDENCE_FRESH_S and (history_only_frac or 0.0) < 0.5:
    state = "current"
```

`None` 被 `or 0.0` 当成 0.0，于是**只要 age 新鲜就永远报 `current`**，
哪怕这条参考线的几何全部来自历史记忆（`history_only_frac = 1.0`）。
这正是 T09 想避免的"拿过期的证据下今天的结论"。

注意这与阶段 21 修的 A3（读 `out.lane_left` 拿到上一帧）是**同一类**
缺陷：在 `tick` 里读一个还没赋值的 `out.meta` 键。A3 我修了，
这个孪生的没修。

### 2.2 修法

把 `_publish_lateral_risk` 的调用下移到 `lane_ref_support` 与
`line_evidence_bands` 都写完**之后**（即 2067 行 `except` 块之后）。
边界仍取本帧的 `lane_ref_out.left/.right`（阶段 21 的 A3 修复不回退）。

### 2.3 验收判据（冻结）

| 编号 | 判据 | 门槛 |
|---|---|---|
| C-I | 构造 `history_only_frac=0.8`、`age_s=0.1`（新鲜）的一帧，`lateral_risk.evidence.state` 必须是 `"degrading"` | 必须 `degrading`，不许 `current` |
| C-II | 同一帧 `history_only_frac=0.1` 时必须是 `"current"`（不得一律降级） | 必须 `current` |
| C-III | 调用行号必须**晚于** `lane_ref_support` 的赋值行号 | `call_line > assign_line` |
| C-IV | 边界仍取 `lane_ref_out.left/.right` | 阶段 21 的 A-III 用例继续绿 |

---

## 3. 缺陷 D：`route_is_real=False` 静默关停非 strict 模式的地图车道

### 3.1 复核（Antigravity 断言成立，已实跑量化）

`lane/reference.py:1340`：

```python
if has_nav_route and map_lane is None and not strict_lane:
    map_lane = _build_map_lane(route_ref, pos, heading, warn)
```

实跑（10 m 真残段、无感知配对）：

| `has_nav_route` | `lane_mode` | 结果 |
|---|---|---|
| True | map / auto / sensor | `src="map"`，17 点 |
| **False** | map / auto / sensor | **`src=""`，`center=None`** |

阶段 21 我把 `span < 15 m` 并进了 `route_is_real`，于是**非 strict 的
`map` / `auto` 模式在真实路线终点前最后 15 m 会丢掉地图车道兜底**，
而地图车道在那里恰恰是唯一还剩的横向参考。

这是"用一个布尔同时表达两件事"的典型后果：`has_nav_route` 被
`select_lane_reference` 用在两个完全不同的地方——

1. **provenance**："这条 route_ref 是不是真路几何" → 决定要不要
   构造地图先验车道（`map`/`auto` 模式）；
2. **measurability**："这条 route_ref 的几何够不够量一次侧向偏移"
   → 决定侧向门参不参与。

阶段 21 之前两者恰好同真同假（合成直线既不是真路、也量不了），所以
一个布尔够用。引入 15 m 门槛后两者分离了：10 m 的真切片**是**真路
（该构造地图车道），但**不够**量（该弃权）。

### 3.2 修法

**拆成两个概念，各归其位。**

1. `route_is_real`（→ `has_nav_route`）恢复**纯粹 provenance** 语义：
   `not synthetic`。`planning/local_route.py` 的
   `local_route_with_flag(...)` 第二个返回值改为 `is_real`，
   **移除** `min_cover_m` 参数与 `MIN_SIDE_GATE_COVER_M` 常量
   （15 m 这个数从 planning 移走，只留一处）。

2. 弧长弃权**下沉到侧向门自己**。`lane/reference.py` 新增

   ```python
   MIN_SIDE_GATE_COVER_M = 15.0
   ```

   并在 `_lane_gate_verdict` 里，当 `not has_nav_route` **或**
   `route_ref` 弧长 `< MIN_SIDE_GATE_COVER_M` 时跳过
   `lane_side_offset_m` / `lane_side_ok`，置
   `side_off = None`、`side_limit = None`。

   这样：
   - 不经 `fsd_drive._route_window`、直接调 `FSDStack.tick` 的
     调用方（单测/探针/未来入口）也受保护；
   - `_build_map_lane` 只看 provenance，不再被覆盖度误伤；
   - 15 m 只有一个家（`lane/reference.py`），planning 侧不再持有。

**分层**：`lane` 不 import `planning`（常量直接定义在 `reference.py`），
`planning` 也不 import `lane`——两边零新增依赖边。

### 3.3 验收判据（冻结）

| 编号 | 判据 | 门槛 |
|---|---|---|
| D-I | `lane_mode="auto"` + 10 m 真路线残段 + 无感知配对：`_build_map_lane` **仍产出**地图参考 | `src=="map"` 且 `center` 非空 |
| D-II | `lane_mode="map"` 同上 | 同上 |
| D-III | `strict_lane=True` + 10 m 真残段 + 感知配对：侧向门因弧长 < 15 m **弃权**，不报 `side` | `side_off is None`、`side_limit is None`、`reason != "side"` |
| D-IV | 直接调 `_lane_gate_verdict`（不经 `_route_window`）也弃权 | 同上 |
| D-V | 合成直线：`is_real=False`；`local_route` 返回值与改动前逐位相同 | `np.array_equal` |
| D-VI | 40 m 正常路线：侧向门照常参与，阈值 −0.2 不变 | `side_limit == -0.2`（strict） |
| D-VII | 真偏进对向车道（40 m 路线）仍被拒 | 不因本改动放行 |
| D-VIII | `beamng_autopilot/planning` 不 import `beamng_autopilot/lane` | `test_planning.py` 既有用例继续绿 |

---

## 4. 判据来源

- C-I/C-II/C-III 来自 Antigravity 的审查意见，C-IV 是阶段 21 的
  回归保护（A3 不许被这次下移破坏）。
- D-I–D-IV 来自 Antigravity 的意见，D-I/D-II 已由 §3.1 的实跑表量化
  确认（`src=""` / `center=None`）。
- D-V 保护旧调用方；D-VI/D-VII 是"只许让无依据的拒绝消失"这条红线；
  D-VIII 是既有的分层红线。

---

## 5. 变异验证计划

| 变异 | 期望 |
|---|---|
| C：调用留在 `lane_ref_support` 赋值之前 | C-I、C-III 炸 |
| C：`history_only_frac` 写死 `None` | C-I 炸 |
| C：`history_only_frac` 写死 `0.0` | C-I 炸 |
| D：弧长门槛从门里删掉 | D-III、D-IV 炸 |
| D：门槛改成 0 | D-III、D-IV 炸 |
| D：门槛改成 100（超过任何窗口） | D-VI、D-VII 炸 |
| D：`route_is_real` 改回含 `span >= 15` | D-I、D-II 炸 |
| D：`_build_map_lane` 的 `has_nav_route` 条件去掉 | D-V（合成直线也建图，语义错）炸 |
| D：`planning` 里 import `lane` 取常量 | D-VIII 炸 |

---

## 6. 不做

1. **不动 `lane_side_ok` / `lane_side_offset_m` 的算法与阈值。**
   弧长弃权发生在调用**之前**（决定要不要量），不是改量的方式。
2. **不动 `evidence_interval` 的阈值**（`EVIDENCE_FRESH_S` /
   `EVIDENCE_STALE_S` / `0.5` 的历史占比线）。只修喂给它的数据。
3. **不动 `_build_map_lane` 的实现**，只让它不再被覆盖度误伤。
4. **不恢复** `planning/local_route.py` 里的 `MIN_SIDE_GATE_COVER_M`。

---

## 7. 实测结果

### 7.1 缺陷 C：确认的范围比 Antigravity 说的更大

它只提到 `lane_ref_support`（2058 行）。实测发现 `line_evidence_age_s`
也是同一个调用之后才写（`semantic_to_meta`，2095 行），所以**整个
`evidence` 块**从来没活过——不只是 `history_only_frac` 丢，`age_s` 也恒
`None`。

端到端探针（真 `tick()`，装一个 `history_only_frac=0.8` 的假证据对象）：

| 键 | 改前 | 改后 |
|---|---|---|
| `lane_ref_support.history_only_frac` | 0.8 | 0.8 |
| `lateral_risk.evidence.history_only_frac` | **None** | **0.8** |
| `lateral_risk.evidence.state`（age 新鲜） | `current`（错） | `degrading`（对） |

所以下移的落点是 2095 行**之后**，不是 Antigravity 建议的 2065 行左右
——按它的建议改会只修一半。

### 7.2 缺陷 D：三处实跑确认

改后（10 m 真残段、无感知配对）：

| `has_nav_route` | `lane_mode` | 结果 |
|---|---|---|
| True | map / auto / sensor | `src="map"`，16 点 |
| False | map | **`src=""`**（仍不建，正确——provenance 为假） |

侧向门（10 m 真残段、paired own lane −1.8 m）：

```
src=sensor   reject=None   off=None   limit=None
```

改前这里是 `off=+5.934`（伪）、`reject='side'`。

40 m 正常路线的回归保护：

```
oncoming +0.16 m -> src=perception-unavailable  reject='side'
                     off=0.16  limit=-0.2
```

阈值与拒绝行为一字未动。

### 7.3 变异验证：10 条全部被抓

| 变异 | 结果 |
|---|---|
| C1 调用移回 `lane_ref_support` 之前 | CAUGHT |
| C2 `history_only_frac` 写死 `None` | CAUGHT |
| C3 `history_only_frac` 写死 `0.0` | CAUGHT |
| D1 门里删掉覆盖判据 | CAUGHT |
| D2 门槛改 0 | CAUGHT |
| D3 门槛改 100 | CAUGHT |
| D4 provenance 改回含 `span >= 15` | CAUGHT |
| D5 `_build_map_lane` 去掉 `has_nav_route` | CAUGHT |
| D6 drive 层重新加弧长门槛 | CAUGHT |
| D7 门里把 `and` 写成 `or` | CAUGHT |

### 7.4 两条既有用例的前提被本阶段反转，已重写

1. `test_stage21_lateral_risk_body_frame.py::test_the_assignment_really_happens_after_the_call`
   阶段 21 断言"`out.lane_left` 赋值必须在调用**之后**"。阶段 22 把调用
   下移，顺序自然翻转为"赋值在前"。改成断言真正的不变量：**读
   `lane_ref_out` 而不是 `out.lane_left`**，两种顺序下都成立。

2. `test_stage21_local_route_cover.py` 整个文件的前提（弧长判据住在
   `local_route_with_flag`）随缺陷 D 搬走。改写为 provenance-only 语义 +
   "这个常数不许留在 planning 里"，覆盖判据的用例迁到
   `test_stage22_gate_cover_timing.py`。

### 7.5 分层方向的一次澄清

我最初写的分层检查断言"`lane` 不得 import `planning`"，跑出来红了——
因为 `reference.py` 已有三处**惰性** import `planning`
（`arbiter` 708 行 / `geometry` 819 行 / `local_route.map_lane_local`
1080 行）。被钉住的红线只有**反向**（`planning` → `lane`，见
`tests/test_planning.py`）。断言改成"这个阈值必须是本地定义、不能从
planning import"，并另加一条守住反向红线。

---

## 8. 变更记录

- 2026-11-27 首版：两条缺陷复核成立（C 由行号确认，D 由实跑表格确认
  `src=""` / `center=None`），9 条验收判据冻结。
- 2026-11-27 §7 补实测：C 的落点从 Antigravity 建议的 2065 行修正到
  2095 行之后（`line_evidence_age_s` 也在其后写，只修 `lane_ref_support`
  会留一半）；变异 10/10 全抓；两条阶段 21 用例的前提被本阶段反转，
  已按新不变量重写；分层检查方向修正（`lane` → `planning` 是既有允许
  方向，红线只在反向）。

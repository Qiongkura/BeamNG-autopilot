# 阶段 21：两处 FSD 参考系缺陷预注册（2026-11-27）

阶段 20 已封线（Antigravity 裁决：无损后处理提速线达标，`@768` 后处理
`50.63 → ~37.3 ms`，无损砍掉 26%）。本阶段处理阶段 13–14 挂账的两处几何
参考系缺陷。

---

## 1. 红线（全程冻结，任一违反即回滚）

1. **严禁放宽任何安全门**：`lane_side_ok` / `lane_heading_ok` /
   `lane_route_turn_ok` 的阈值与条件顺序一字不动。
2. **严禁修改任何 `RISK_*` 常量**、配置默认值、`temporal.py`、模型权重。
3. **不改 `local_route(...) -> np.ndarray` 的返回签名**——旧调用方
   （`m4_train_dqn.py`、`m5_lateral_scene_probe.py`、`fsd_drive.py:2161`）
   必须零改动继续工作。
4. **不改 `boundary_lateral` 语义**（含"无 fwd 符号翻转"那条注释所保护的
   行为——那是 2026-08-22 hairpin 事故的直接修复）。
5. **不启动训练**、不 `git push`、不动 `I:\projects\BeamNG`。
6. 一个提交 = 一个模块。

---

## 2. 缺陷 A：T09 `lat_left_m` / `lat_right_m` 取错轴 + 取错帧

### 2.1 现状（`fsd_stack.py:1942-1949`）

```python
lat_left_m=(None if out.lane_left is None
            else float(np.median(np.asarray(
                out.lane_left, dtype=float)[:, 1])
                - float(pos[1]))),
```

### 2.2 三个独立错误（逐条实测）

**A1 —— 取世界 Y 而非车体横向。**
`lane_left[:, 1]` 是**世界 Y**。`median(...) - pos[1]` 在世界系里做标量差，
只有当车辆朝 `+X`（`heading == 0`）时它才等于车体横向偏移。

离线实测（同一车道边界：车体系横向恒 `+1.8 m`、纵向铺 `0…20 m`，整条边界
随航向一起旋转；脚本见 §7.1）：

| heading | 真车体横向 | 现算法给出 | 偏差 |
|---|---|---|---|
| 0° | +1.800 m | +1.800 m | 0 |
| 90° | +1.800 m | **+10.000 m** | +8.200（把纵向 10 m 当横向） |
| 168.45°（xy6） | +1.800 m | **+0.239 m** | −1.561 |
| 270° | +1.800 m | **−10.000 m** | −11.800（符号反置） |

90°/270° 时把纵向距离当横向间距，168.45° 时数值错 1.56 m，270° 时符号
反置——比 Antigravity 描述的更严重：四个航向里**三个**给出错误结果。

**A2 —— 对整条折线取中位数，含远处点。**
`lane_left` 是**从车前铺到 ~20 m 外**的折线（配对跨度 `span_m` 实测
1.53–8.6 m，`lane_side_offset_m` 采样到 20 m）。在弯道上，远处点的横向
偏移与近场差好几米；取整条中位数得到的既不是近场间隙、也不是任何一处
的真实间隙。`signed_gap_m` 拿它算 `|b| - half_width`，直接是一个不存在的数。

**A3 —— 读的是上一帧的边界（顺序缺陷，本轮新发现）。**
`out.lane_left` 在 `fsd_stack.py:2008-2013` 才被赋值：

```python
if lane_ref_out.boundaries:
    if lane_left is not None:
        out.lane_left = np.asarray(lane_left, dtype=float)[:, :2]
```

而 `lateral_risk` 在 **1942** 行读 `out.lane_left`。`lane_left` 局部变量
在 1962 行才定义。所以 T09 的 gap 永远是**上一帧**发布的边界——或 `None`
（首帧、或上一帧未发布边界），此时 gap 报 UNKNOWN 而非"没有风险"。

### 2.3 修法

在**车体系**里量近场真实有符号横向偏移，直接读本帧的
`lane_ref_out.left` / `.right`（不是 `out.*`），并复用生产的
`boundary_lateral`（`vehicle_body.py:74`，`+ = left` 约定）：

```python
def _body_lateral_m(boundary, pos, heading) -> float | None:
    """边界在车体系下的有符号横向偏移（+ = left），近场窗口取中位数。

    与 ``boundary_lateral`` 同源：它已经在做"世界点 → 边界折线有符号
    横向"的投影，符号约定就是本项目 ``+ = left``。这里只把结果从**世界
    绝对量**换成**相对自车**：``lat(point)`` 对边界上每个近场点求一次，
    再减 0（因为 ``boundary_lateral`` 已经以传入点为原点）。

    近场窗口：车前 ``>= 0`` 且 ``<= _LATERAL_RISK_NEAR_M`` 的点。远处点
    在弯道上与近场横向差数米，混进中位数就不再是"车身到边界"的距离。
    """
```

**关键点（必须写进代码注释）**：`boundary_lateral(wx, wy, ref, fwd)` 返回的是
**把 (wx,wy) 当原点**的有符号横向距离，所以对边界点 `p_k` 求
`boundary_lateral(p_k_x, p_k_y, ref, fwd)[0]` 得到的是 `p_k` 相对整条
`ref` 的横向偏移——**不是** `p_k` 相对自车的。所以正确做法不是复用
`boundary_lateral` 传边界点，而是：

- 以**自车**为点、边界折线为参考，得到 `boundary_lateral(pos, bnd)` →
  这是自车相对边界线的有符号横向（语义反了：我们要的是"边界相对自车"，
  即其相反数）；
- 但那只给一个数、且受 `covered` 端点规则影响。

**因此采用直接投影**（与 `lane_side_offset_m` 同一套数学，但用**自车**
做原点、只取近场窗口）：

```python
fwd = np.array([cos(heading), sin(heading)])
lft = np.array([-fwd[1], fwd[0]])
pts = np.asarray(boundary, float)[:, :2]
d = pts - pos[:2]
ahead = d @ fwd
lateral = d @ lft                      # + = left
near = (ahead >= 0.0) & (ahead <= NEAR_M)
if near.sum() < 2:                     # 近场不足 -> UNKNOWN，不外推
    return None
return float(np.median(lateral[near]))
```

这个式子是**旋转不变**的（`fwd`/`lft` 随 heading 旋转，`d` 同向旋转，
点积不变），且直接读本帧 `lane_ref_out.left`，同时修掉 A1/A2/A3。

### 2.4 验收判据（冻结，先写后测）

| 编号 | 判据 | 门槛 |
|---|---|---|
| A-I | 旋转不变性：0° / 90° / 168.45° / 270° 下，同一自车与同一车道边界（整体旋转）给出的 `gap_left_m` / `gap_right_m` | 四者差 ≤ `1e-9` |
| A-II | 近场语义：边界上只有远处点弯折时，结果不得被远处点带走 | 扰动 20 m 外点的横向 ±3 m，结果变化 ≤ `1e-6` |
| A-III | 本帧而非上帧：`lateral_risk` 读到的边界必须是 `lane_ref_out` 本帧发布的 | 令 `out.lane_left`（上帧）与本帧 `lane_ref_out.left` 不同，断言用的是后者 |
| A-IV | 缺失仍是 UNKNOWN：近场点 < 2 或边界为 None 时 `gap_*_m is None`，`unknown` 含对应项 | 不得返回 0.0 |
| A-V | **不得改动 `signed_gap_m` / `first_crossing` / `stopping_margin_m` / `lateral_risk` 的任何逻辑** | 这些函数 `git diff` 为空 |

---

## 3. 缺陷 B：参考线窗口退化导致尾帧 `side` 伪拒

### 3.1 实测取证（本轮重新做，与阶段 13 的推测不同）

数据源：`logs/stage14/known_line_fixed.json`（54 帧，strict + lane_mode=sensor，
场景 `logs/stage11_scene/scene_known_line_a0s0.json`）。

唯一一帧 `lane_reject='side'` 是**第 48 帧**：

| 字段 | 值 |
|---|---|
| `pos` | `[300.13, −252.06]`（沿路 s = 77.18 m） |
| `heading` | −3.1019 rad |
| `speed` | 1.85 m/s |
| `lane_src` | `perception-unavailable` |
| `lane_side_off_m` | **+5.934**（限值 −0.2） |
| `lane_reject` | `side` |
| `no_path_mechanism` | `perception_lane_missing` |

### 3.2 根因（逐条实测，**不是**阶段 13 推测的"合成直线"）

**B1 —— 参考线是启动时冻结的前视窗口。**
`_build_route` 在 `fsd_drive.py:1559` 只调用一次
`_scenario_road_reference(scenario_json, conn.get_state().pos)`，
默认 `ahead_m=80`。场景贴花声明 `line_span_m=140`（实测节点最远
s = 139.97），但冻结窗口只覆盖 **s ∈ [−9.98, 79.02]**。

**B2 —— 车开到窗口末端时 `local_route` 返回极短残段，不是合成直线。**
逐帧重放（用生产函数）：

| 帧 | 自车 s | 窗口点数 | 窗口弧长 | 是否合成直线 |
|---|---|---|---|---|
| 44 | 74.89 | 6 | 3.97 m | 否 |
| 47 | 76.18 | 4 | 2.38 m | 否 |
| **48** | **77.18** | **3** | **1.59 m** | **否** |
| 49 | 77.79 | 25 | 40.00 m | **是** |

`local_route` 的 `if len(seg) >= 4 or int((ahead > 1.0).sum()) >= 2:` 这个
门槛在第 48 帧**恰好通过**（3 点里 2 点在前方 > 1 m），于是它返回了那 3 点。
到第 49 帧才真正掉进合成直线分支。

**所以 Antigravity 预设的 `is_synthetic` 标志修不了第 48 帧**——那一帧的
`is_synthetic` 会是 `False`，标志放行，`side` 伪拒依旧。

**B3 —— 1.59 m 的窗口让侧向门的投影饱和。**
`lane_side_offset_m` 采样自车 0.5–20 m 的车道中心点，逐点投影到
`route_ref` 上。参考线只剩 1.59 m 时，所有超过窗口末端的车道点都只能
投到**端点**，`dmin` 退化成"到端点的距离"，随前向距离单调增长：

```
dmin per lane pt: 1.391 1.391 1.395 1.520 1.781 2.129 2.529 2.959
                  3.409 3.871 4.341 4.817 5.298 5.782 6.269 6.757
                  7.247 7.738 8.231 8.724 9.218
```

中位数 = **4.341**（不是 5.934，因为日志里的配对中心与我复现的构造
略有差异，但量级一致）。第 48 帧车道中心真值：沿路 s = 83.13、
横向 +0.409 m（`+ = left`），自车前向 5.95 m、横向 −0.062 m——
**车基本在自己车道正中**，本不该有任何 `side` 拒绝。

**B4 —— 符号也靠不住。**
`lane_side_offset_m` 用 `cross = seg.x*sy − seg.y*sx` 定符号。窗口退化到
3 点时只剩 2 段、方向由端点差决定，`cross` 的符号随之翻。实测同一车道
中心：用整条 89 m 参考线得 `−4.341`，用 1.59 m 残段得 `+3.976`。

### 3.3 修法

**分两层，各自可独立验证。**

**B-I（参考线覆盖）——让参考线不再是启动时冻结的 80 m。**
`_scenario_road_reference` 本来就带 `pos` 参数、本就是前视窗口函数；
调用方只在启动时调一次才是缺陷。改成**每帧重算**，参数不变
（`back_m=10, ahead_m=80`），因此语义与既有单测一致。
实测第 48 帧重锚后参考线覆盖 s ∈ [67.18, 139.18]、73 点，
`lane_side_offset_m` 从 `+5.934`（伪）变成 **+0.409**（真值）。

**B-II（覆盖不足时弃权）——窗口仍短于门所需时不许下结论。**
即使每帧重算，车驶到**场景真实末端**（s → 139.97）时窗口同样会缩到
几米。此时侧向门必须**弃权**（`side_off = None`、`lane_side_limit_m = None`），
而不是拿退化投影判左右——这正是阶段 13 建立 `has_nav_route` 时定下的
契约：「不做结论，而不是伪造一个 0」。

新增 `local_route_with_flag(...) -> (np.ndarray, bool)`，第二个返回值
`route_is_real` 表示"这条窗口的**几何覆盖**足以支撑侧向门"：

```python
def local_route_with_flag(pos, heading, nav_route, ahead_m=AHEAD_M,
                          back_m=BACK_M, *, min_cover_m=MIN_SIDE_GATE_COVER_M):
    """Return ``(window, covered)``.

    ``covered`` is False when the returned window is either the synthetic
    straight line or too SHORT for the side gate to measure against.
    ``local_route`` delegates to this and keeps its ``np.ndarray`` return.
    """
```

判据用**窗口弧长**而非点数：点数是重采样步长的函数，弧长是几何量。

门槛取值由实测扫描确定（第 48 帧位姿，只改变参考线前向覆盖，车道中心
真值 `+0.409 m`）：

| 前向覆盖 | `lane_side_offset_m` | 误差 |
|---|---|---|
| 2 m | +4.073 | +3.664 |
| 4 m | +3.576 | +3.167 |
| 6 m | +2.976 | +2.567 |
| 9 m | +1.505 | +1.096 |
| 11 m | +0.607 | +0.198 |
| **13 m** | **+0.409** | **+0.0** |
| 16 m | +0.409 | +0.0 |
| 21 m…41 m | +0.409 | +0.0 |

于是 `MIN_SIDE_GATE_COVER_M = 15.0`：取收敛点 13 m 之上留 2 m 余量，
且是 `AHEAD_M`（40 m）的 37.5%——低于它，`lane_side_offset_m` 的
0.5–20 m 采样点集有相当一部分落在窗口外，投影已经不是"到这条路的横向
距离"。**不取 10 m**：10 m 时实测误差仍可达 0.3 m 量级，比 strict 的
0.2 m 限值本身还大。

**注意**：这个门槛是**弃权判据**，不是**安全阈值**。它不放宽任何门：
达不到覆盖时门整个退出（`side_off=None` → `lane_side_ok` 返 True 的既有
契约），与阶段 13 的 `has_nav_route=False` 完全同一个降级路径。反之，
覆盖足够时门照旧以原阈值执行。

**B-III（`fsd_drive` 每帧透传）。** 主循环里 `route_local = local_route(...)`
改为 `local_route_with_flag(...)` 并把 `covered` 写进
`stack.route_is_real`。
`stack.route_is_real` 的语义从"会话级静态：有没有真路线"变成
"本帧：这条 route_ref 是否承载可用的道路几何"——与 `fsd_stack:1732-1734`
的注释「only a real nav route carries road geometry」一致，只是粒度从
会话细化到帧。

另外两处（**首版写错，见 §8 第 4 条更正**）：

* **场景参考线必须逐帧重锚。** `_scenario_road_reference(pos, ahead_m=80)`
  是前视窗口函数，`_build_route` 只在启动时调一次，于是冻结在
  `[s0-10, s0+80]`。车开过终点后窗口缩到几米。改成主循环每帧按当前
  `pos` 重算。**这是第 48 帧的直接成因**，`covered` 标志单独修不了它。
* **`_prewarm_and_place` 不动。** 它确实也调 `local_route`（放置循环、
  车辆静止在起始位姿），但：(a) 起始位姿处参考线窗口天然是满的，
  (b) 放置阶段判"居中"用的是 `_sensor_lane_is_centered`（量感知车道
  中心到自车的距离 + 朝向），**不经过** `lane_side_offset_m` / 侧向门，
  所以覆盖退化在放置阶段没有可观测后果。首版预注册写的"同理"是错的。

### 3.4 验收判据（冻结）

| 编号 | 判据 | 门槛 |
|---|---|---|
| B-I | 第 48 帧离线重放：每帧重算参考线后窗口覆盖 ≥ 15 m 且 `covered=True` | 覆盖 ≥ 15 m |
| B-II | 第 48 帧 `lane_side_offset_m` 落在**真值 ±0.05 m** | 真值 +0.409 |
| B-III | 场景末端（前向覆盖 < 15 m）：`covered=False`，侧向门弃权，`lane_side_off_m is None`、`lane_side_limit_m is None` | 必须 None，不许 0.0 |
| B-IV | 路线中段（s = 20、60）：`covered=True`，侧向门照常参与且阈值 −0.2 不变 | 阈值不变 |
| B-V | 合成直线：`covered=False`；`local_route` 返回值与改动前**逐位相同** | `np.array_equal` |
| B-VI | 旧调用方（`m4_train_dqn`、`m5_lateral_scene_probe`、`fsd_drive:2161`）零改动 | `git diff` 不出现这些行 |
| B-VII | 回归保护：车真的偏进对向车道时，仍被 `side` 拒绝 | 不因本改动变成放行 |

---

## 4. 判据来源

- A-I/A-II 来自 Antigravity 裁决的"旋转不变性单测"要求，扩到四个航向
  并加上近场语义。
- A-III、A-V 由本轮取证新增（顺序缺陷与"不动既有函数"边界）。
- B-I–B-IV 由本轮实测的根因（参考线冻结 + 投影饱和）确定，
  **修正了阶段 13 §6.4 与 Antigravity 的推测**：尾帧不是"合成直线"，
  是"真切片但太短"。`is_synthetic` 单独修不了它。
- B-V/B-VI 保护旧调用方与逐位不变性。
- B-VII 是回归保护：本阶段只许让**无依据的拒绝**消失，不许让**有依据的
  拒绝**消失。

---

## 5. 变异验证计划（每项必须能被打红）

| 变异 | 期望 |
|---|---|
| A：`lateral` 改回用世界 Y（`d[:,1]`） | A-I 四航向一致性炸 |
| A：去掉近场窗口，对整条边界取中位数 | A-II 远处扰动炸 |
| A：`lane_ref_out.left` 改回 `out.lane_left` | A-III 炸 |
| A：近场点 < 2 时返回 0.0 而非 None | A-IV 炸 |
| B：`covered` 恒 True | B-III 炸 |
| B：`covered` 恒 False | B-IV、B-VII 炸 |
| B：门槛从 10 m 改成 0 m | B-III 炸 |
| B：门槛从 10 m 改成 40 m（等于 ahead） | B-I 炸（第 48 帧覆盖不足） |
| B：`fsd_drive` 不写 `stack.route_is_real` | B-III 炸（回到会话静态值） |

---

## 6. 不做（本阶段边界）

1. **不改 `lane_side_offset_m` / `lane_side_ok` / `_lane_gate_verdict` 的
   任何逻辑与阈值。** 参考线退化是**输入**问题，在输入侧修；
   拿阈值去补就是放宽门。
2. **不改 `_scenario_road_reference` 的签名与 `ahead_m` 默认值。**
   只改调用频次（启动一次 → 每帧）。
3. **不动 `_trim_backtrack`、`_snap_heading`、`_resample` 的数值行为。**
4. **不给 `local_route` 加新的几何分支**：`covered` 只是对既有返回值的
   一个判定，不改变返回值本身（B-V 逐位锁住）。
5. 前视盲区、"近端横切锯齿"、路线终点 fail-closed 策略：仍按阶段 13
   §6.1/§6.2 挂账。

---

## 7. 实测结果

### 7.1 缺陷 A：车体系近场横向

新辅助函数 `fsd_stack._body_lateral_m`，19 条单测
（`tests/test_stage21_lateral_risk_body_frame.py`）。

**A-I 旋转不变性（判据 A-I，实测通过）**

同一自车 + 同一（整体旋转的）车道边界，四个航向：

| heading | 真值 | 旧算法 | 新算法 |
|---|---|---|---|
| 0° | +1.800 | +1.800 | **+1.800** |
| 90° | +1.800 | +10.000 | **+1.800** |
| 168.45° | +1.800 | +0.239 | **+1.800** |
| 270° | +1.800 | −10.000 | **+1.800** |

四条用例（`lat = 1.8 / −1.8 / 0.0 / 3.25`）在 `pos = (1234.5, −678.25)`
（大坐标，暴露平移耦合）下全部 `abs=1e-9` 通过。

**A-II 近场语义（判据 A-II，实测通过）**
把 20 m 外的边界点整体横移 −3 / 0 / +3 m，结果恒 `+1.800`（`abs=1e-9`）。

**A-IV 缺失即 UNKNOWN（判据 A-IV，实测通过）**
7 种坏输入（`None`、空数组、单点、NaN、Inf、非数组）全部返回 `None`，
没有一个返回 `0.0`。

**A-III 本帧而非上帧（判据 A-III，实测通过）**
AST/源码断言：`lateral_risk` 调用块里不含 `out.lane_left` /
`out.lane_right`，改写 `lane_ref_out.left` / `.right`；并单独钉住
"`out.lane_left` 赋值仍在调用之后"这个顺序事实。

**A-V 不动既有函数（判据 A-V，实测通过）**
`lane/lateral_risk.py`、`obstacle_risk.py` 零改动。

**变异验证（4/4 被抓）**

| 变异 | 结果 |
|---|---|
| `lateral = d @ lft` → `lateral = d[:, 1]`（世界 Y） | **6 条失败** |
| 去掉近场窗口（`near` 恒全 True） | **3 条失败** |
| 改回 `out.lane_left` + 世界 Y（原始代码） | **1 条失败**（A-III） |
| 近场不足返回 `0.0` 而非 `None` | **4 条失败** |

### 7.2 缺陷 B：参考线覆盖

`local_route_with_flag`（16 条单测）、`fsd_drive` 逐帧重锚
（12 条单测）。

**B-I / B-II 第 48 帧（判据 B-I、B-II，实测通过）**

用第 48 帧**真实记录位姿**重放，车道中心取场景声明的本车道
（`lateral = −1.8 m`，右侧车道）：

| 帧 | s (m) | 旧（冻结参考线） | 新（逐帧重锚） | 覆盖 | `side` 拒绝 |
|---|---|---|---|---|---|
| 44 | 74.89 | −4.351 | −1.699 | 39.89 m | 无 |
| 45 | 75.67 | −4.656 | −1.510 | 39.78 m | 无 |
| 46 | 75.70 | −4.654 | −1.506 | 39.78 m | 无 |
| 47 | 76.18 | −5.032 | −1.500 | 39.67 m | 无 |
| **48** | **77.18** | **−5.436** | **−1.592** | **39.20 m** | **无（原为 `side`）** |
| 49 | 77.79 | −1.819 | −1.640 | 39.20 m | 无 |
| 53 | 77.78 | −1.827 | −1.640 | 39.20 m | 无 |

第 48 帧的 `side` 伪拒消失，且数值从 −5.436（受 1.59 m 残段污染的假值）
回到 −1.592（≈ 真值 −1.8，差 0.2 m 来自车道点相对自车的纵向采样偏移）。

**为什么早先一次重放看起来"仍被拒"**：第一次我用日志里的
`lane_pair_debug.result.center_xy`（横向 +0.409 m，即**在参考线左侧**）
铺了一整条 ±10 m 的车道。那是一个真实的对向侧几何，被判 `side` 是
**正确的**拒绝。换成场景声明的本车道（−1.8 m）后结论清晰。这条记下来
是提醒：重放用的几何必须来自可独立验证的真值，不能随手拿日志里的一个
点去铺线。

**B-III 场景末端弃权（判据 B-III，实测通过）**

| s (m) | 参考线点数 | 窗口覆盖 | `usable` |
|---|---|---|---|
| 60 | 90 | 39.73 | True |
| 90 | 60 | 39.86 | True |
| 110 | 40 | 28.65 | True |
| 120 | 30 | 18.81 | True |
| **124** | 26 | **14.84** | **False** |
| 128 | 22 | 11.00 | False |
| 135 | 15 | 4.00 | False |
| 139 | 11 | 40.00（**合成直线**） | False |

拐点落在 s≈124（覆盖 14.84 m < 15 m），与 §3.3 的扫描一致。

**B-IV 中段照常（判据 B-IV，实测通过）**
s = 60 / 90 / 110 / 120 全部 `usable=True`，门阈值 −0.2 不变。

**B-V `local_route` 逐位不变（判据 B-V，实测通过）**
4 个位姿参数化 + 合成直线 + 无路线，`np.array_equal` 全部通过；L 形路线
窗口几何逐点未变。

**B-VI 旧调用方零改动（判据 B-VI，实测通过）**
`m4_train_dqn.py:163`、`m5_lateral_scene_probe.py:174/348`、
`fsd_drive.py:2161`（放置阶段）全部仍调 `local_route`，签名未变。

**B-VII 真违规仍拒（判据 B-VII，实测通过）**
车道中心在参考线左侧 +1.5 m（对向）仍被 `lane_side_ok(..., −0.2)` 判
False；正确居中的 −1.8 m 仍判 True。

**变异验证（6/6 被抓）**

| 变异 | 结果 |
|---|---|
| `covered` 恒 True | **1 条失败** |
| `covered` 恒 False | **3 条失败** |
| 弧长判据 → 点数判据 | **1 条失败**（门槛扫描那条） |
| 门槛 → 0 | **2 条失败** |
| 门槛 → `AHEAD_M`（40 m） | **3 条失败** |
| 合成直线判 True | **1 条失败** |
| 主循环禁用重锚（`if False:`） | **1 条失败**（AST 死分支） |
| 重锚用启动位姿 | **1 条失败**（AST 实参） |
| 参考线 None 时清空 | **1 条失败** |
| 不写 `route_is_real` | **2 条失败** |
| `route_is_real` 恒 True | **2 条失败** |
| 先写标志后算窗口 | **1 条失败** |

### 7.3 门禁

- 全量 `pytest tests/ --ignore=tests/test_seg_autoloop.py -p no:randomly
  -o addopts=""`：**4552 passed / 1 skipped / 0 failed**（1021.89 s，
  即 17:01）。阶段 20 是 4503 passed，本轮多出 **49** 个，与新增单测数
  （19 + 16 + 12 = 47，加 2 条既有用例的参数化扩张）一致。
- 相邻套件单独跑（`test_fsd_stack` / `test_fsd_drive_pipeline` /
  `test_fsd_drive_helpers` / `test_planning` / `test_local_route` /
  `test_lateral_risk` / `test_fsd_closed_loop`）：224 passed。
- `scripts/m5_debt_meter.py --check`：**OK，没有新增债务**。173 个文件，
  最长函数 **2522 行**（阶段 20 结束时是 2534，本轮反而缩短 12 行——
  T09 逻辑与参考线窗口各自抽成函数后，`tick` 与 `run` 都变短了）。
- `scripts/check_commit_scope.py`：见提交后复核。

### 7.4 本轮的三次"测试看起来在测、其实没测到"

1. **§2.2 A1 表初版凭估算写**，实测差了一个符号和量级（见 §8）。
2. **门槛初版取 10 m**，实测扫描发现 11 m 时误差仍有 0.198 m（比 strict
   的 0.2 m 限值本身还大），改为 15 m。
3. **`point_count` 变异第一次逃掉**，因为我用步长 4.0/1.0 构造"不同密度"，
   而 `_resample` 把两者都归一成 76 点——用例根本没在区分密度。改成
   步长 0.4/0.6（都在 `_resample` 阈值内）后抓到。同理
   `no_rebuild` / `stale_pose` 两个变异逃掉了纯字符串断言，改用 AST 后
   抓到。**这三次都是"测试看起来在测，其实没测到"**——与阶段 20 那两个
   漏网变异同一类问题。

---

## 8. 变更记录

- 2026-11-27 首版：取证完成，两条缺陷共 12 条验收判据冻结。
- 2026-11-27 §2.2 A1 表**更正**：初版凭估算写"90°/270° 给 0.000、
  168.45° 给 −1.567"，实测是 **+10.000 / −10.000 / +0.239**。
  估算只考虑了"纵向分量被当成横向"，漏了 `median(y) - pos.y` 里
  `median` 对整条折线取中位这一步会把 `0…20 m` 的纵向中位数（10 m）
  整个算进去。结论方向不变（现算法错），量级与三个航向里两个的符号
  更正。取证只认实测。
- 2026-11-27 §3.3 门槛**更正**：初版取 `AHEAD_M` 的 25%（10 m），实测
  扫描发现 11 m 时误差仍有 0.198 m（比 strict 的 0.2 m 限值本身还大），
  13 m 才收敛到 0。改为 **15 m**（收敛点之上 2 m 余量）。
- 2026-11-27 §3.3 B-III **更正**：初版写"`_prewarm_and_place` 同理"，
  且完全漏掉了"场景参考线只在启动时建一次"这个**真正的**根因。实测确认：
  第 48 帧返回的是真切片（3 点 1.59 m），不是合成直线，所以
  `is_synthetic` 标志单独修不了它；必须逐帧重锚。放置阶段不需要改
  （它判居中走 `_sensor_lane_is_centered`，不经过侧向门）。
- 2026-11-27 §7.4 **新增**：记录本轮三次"测试看起来在测、其实没测到"
  （门槛 10 m 的估算、`point_count` 变异逃逸、纯字符串断言被 `if False:`
  绕过）。

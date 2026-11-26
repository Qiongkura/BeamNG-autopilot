# T16 阶段 13 预注册：无 nav route 时侧向门失据

**日期**：2026-11-26
**状态**：预注册（实施前冻结）
**前置**：`docs/T16_STAGE12_PAINTED_BODY_CROSS_PREREG_20261126.md`、
`docs/T16_STAGE10_CLOSED_LOOP_FIRST_DRIVE_20261125.md` §12.8–§12.9

---

## 0. 一句话

阶段 12 清掉 `painted_body_cross` 误报后，xy6 的下一道瓶颈是
`lane_reject='side'`（帧 8–19，`no_drivable_path` 47 帧）。取证结论：
**这不是车的问题，是侧向门拿一条穿过自车的合成直线当成了道路中心线**。
本阶段只消除这条无依据的判定，**不动任何阈值、不动任何安全门**。

---

## 1. 根因（实证，来自 `logs/stage12/xy6_fixed.json` 自身字段）

### 1.1 配对是成功的

帧 7–11 的 `lane_pair_debug.result.paired` 全为 `True`，
`pair_width_m` 4.63 / 4.44 / 4.60，`center0` −0.27…+0.01。配对没有失败，
失败的是门。

### 1.2 几何：车的位置与门的结论完全相反

`left_med`（黄）在车左、`right_med`（白）在车右——这是右行制下**正确的
本车道形态**。侧向门的裁决却是：

| 帧 | left_med(黄) | right_med(白) | 中点 | center0 | `side_off` | 门 | 车实际位置 |
|---|---|---|---|---|---|---|---|
| 5 | +1.08 | −2.86 | −0.89 | −1.03 | **−0.715** | **通过** | 压在中心线上 |
| 6 | +1.11 | −2.82 | −0.85 | −0.87 | **−0.709** | **通过** | 压线 |
| 7 | +1.77 | −2.28 | −0.25 | −0.27 | **+0.026** | **拒绝** | 开始进入本车道 |
| 8 | +2.23 | −2.00 | +0.11 | −0.21 | **+0.159** | **拒绝** | 本车道中央 |
| 10–19 | +2.24~2.35 | −1.96~−2.00 | +0.13 | +0.01 | **+0.12~+0.48** | **拒绝** | 稳定居中 |

**压线时放行、居中时拒绝**——判定被反过来了，这只能是参照系错了。

### 1.3 参照系错在哪

`fsd_stack.py:1735-1740`：

```python
has_nav_route = route_ref is not None and len(route_ref) >= 2
if route_ref is None or len(route_ref) < 2:
    xs = np.linspace(0, 40, 41)
    route_ref = np.column_stack([pos[0] + xs * np.cos(heading),
                                 pos[1] + xs * np.sin(heading)])
```

`--teleport` 无 `--goal` → `read_navigation_route()` 返回 None →
日志 `no nav route set; falling back to straight-ahead reference` →
`route_ref` 变成**穿过当前车位置**的直线。`lane_side_offset_m` 量的是
「感知车道中心相对这条直线的偏移」。车正确居中时，车道中心 ≈ 车位置 ≈
直线，`side_off ≈ 0`，恒不满足 strict 的 `<= -0.2`。

### 1.4 代码自己已经知道这条线不算数，只是没用在门上

`has_nav_route` 在 `reference.py` 中**只出现一次**（`L1319`，决定是否
构建地图先验车道），从未传给侧向门。语义与 `arbiter.lane_side_ok` 既有
契约完全一致：`off is None → True`（"量不出来就不下结论"）。当前缺陷
正是把"量不出来"伪造成了"量出来是 +0.16"。

### 1.5 这不是"门本身坏了"

`repro_side_gate_fallback.py` 与遥测双重确认：**有真 nav route 时**，本
车道中心 left=−1.8 给出 `side_off=−1.800`，`-1.800 <= -0.2` → **通过**。
缺陷被严格限定在"无真 nav route 的合成 fallback"这一种情形。

---

## 2. 方案（冻结）

### 2.1 改动范围

| 文件 | 改动 |
| --- | --- |
| `beamng_autopilot/lane/reference.py` | `_lane_gate_verdict` 与 `_gate_lane_candidate` 新增 `has_nav_route: bool = True`；`select_lane_reference` 调用处显式传入 |
| `tests/test_lane_reference.py` | 4 条契约单测 |
| 不动 | `arbiter.py` / `pairing.py` / `fsd_stack.py` / 任何常量 |

### 2.2 判据

```python
if has_nav_route:
    try:
        side_off = lane_side_offset_m(lane_ref, route_ref, pos)
    except Exception:
        side_off = None
    side_limit = (-0.2 if strict_lane
                  else (-0.4 if lane_mode == "map" else 0.5))
else:
    # route_ref 是 fsd_stack 合成的直线（穿过自车），不含道路中心线
    # 信息——拿它判左右无依据。与 lane_side_ok 在 off is None 时
    # 返回 True 的既有契约一致：不下结论，而不是伪造一个 0。
    side_off = None
    side_limit = None
```

- `side_bad` 在 `has_nav_route=False` 时恒 `False`；
- `lane_side_off_m` 发布 `None`（**不是 0.0**）——0.0 会被读成"压在中心
  线上"，`LATERAL_FIELD_CONTRACT.md` 对此有明文要求；
- `lane_side_limit_m` 发布 `None`，表明这一帧侧向门未参与；
- `heading` 门与 `corner` 门**原样保留**，任何模式下都不跳过。

### 2.3 为什么默认 `True`

`_lane_gate_verdict` / `_gate_lane_candidate` 是内部函数但被单测直接调用。
默认 `True` 保证：**任何忘记传参的调用点行为与今天完全一致**（含侧向门），
只有显式声明"这条 route_ref 不是真路线"时才短路。

### 2.4 为什么覆盖所有模式，而不只是 strict

`has_nav_route=False` 时 `route_ref` 在任何模式下都不是道路中心线。`map`
/ `auto` 的 `-0.4` / `0.5` 容差同样没有几何依据。`has_nav_route=True`
时行为 100% 不变。

### 2.5 为什么不 fail-closed 拒绝启动

无导航线的纯感知巡航（`--teleport` 无 `--goal`、`--scenario-json`）是
`docs/fsd_realism.md` 与 `select_lane_reference` 文档字符串明确支持的合法
运行模式（第 5 级 BEV fallback 就是为它存在的）。拒绝启动会砍掉一整条
已验收的路径。

---

## 3. 红线

1. **不放宽任何阈值**：`-0.2 / -0.4 / 0.5`、`LANE_HEADING_MAX_YAW_DEG`、
   `LANE_ROUTE_TURN_MAX_DEG` 全部不变。
2. **不跳过 heading / corner 门**。
3. **不把 `side_off` 填 0.0**（必须是 `None`）。
4. **不动 `lane_side_ok` / `lane_side_offset_m` 本身**——它们在有真 route
   时工作正常。
5. 有真 `nav_route` 时行为逐字节不变。

---

## 4. 验收

### 4.1 单测（4 条契约）

| # | 场景 | 期望 |
| --- | --- | --- |
| ① | `has_nav_route=False` + 穿过自车的合成直线 + 车居中 | 不被 `side` 拒；`lane_side_off_m is None`、`lane_side_limit_m is None` |
| ② | `has_nav_route=True` + 车居中（`side_off=-1.8`） | 通过 |
| ③ | `has_nav_route=True` + 偏入对向（`side_off≈+0.16`） | **仍被 `side` 拒绝**（回归保护） |
| ④ | `has_nav_route=False` + 航向大偏 | 仍被 `heading` 拒绝 |

### 4.2 实车

1. **xy6 无 `--goal`**：帧 7–19 不再 `side` 拒绝；测 `placed=True`、
   连续巡航时长、`lane=sensor/P`、停车次数。
2. **xy6 + 前方 150–250 m 真 `--goal`**：有真 nav route 时
   `lane_side_ok` 正常参与且通过（`side_off < -0.2`）。
3. **同一份 140 m `known_line` 场景 JSON**：无回归。

### 4.3 门禁

全量 `pytest tests/ --ignore=tests/test_seg_autoloop.py -p no:randomly`、
`check_commit_scope.py`、`m5_debt_meter.py --check`；单模块提交；不 `git push`。

---

## 5. 实施记录（预注册后的追加，不改上文判据）

### 5.1 实施中发现的第二个断点：`has_nav_route` 被算成 True

按 §2 实施后第一次实跑，`lane_reject='side'` 仍是 20/55、`lane_side_off_m`
全部有值——说明 `has_nav_route` 在实跑路径上恒为 True。追下去发现
`fsd_stack.py` 的判断本身没错，**它拿到的 `route_ref` 已经不是原始 nav
route**：

```
fsd_stack: has_nav_route = route_ref is not None and len(route_ref) >= 2
```

而 `fsd_drive.py:2887` 传的是
`local_route(pos, heading, nav_route if nav_route is not None else nav_route_ref)`，
`local_route` 在**没有路线时自己合成一条直线返回**
（`planning/local_route.py` 末尾 `xs = np.linspace(0, ahead_m, 25)`）。
于是"没有路线"在 stack 眼里变成了"有一条 40 m 的路线"。

**这是预注册之外的补充改动**，同属"消除无依据判定"，不涉及任何阈值：

| 文件 | 改动 |
| --- | --- |
| `beamng_autopilot/fsd_stack.py` | `has_nav_route` 改为读 `self.route_is_real`（默认 True），再与 `route_ref` 非空相与 |
| `beamng_autopilot/fsd_drive.py` | 栈创建后设一次 `stack.route_is_real = bool(nav_route is not None or nav_route_ref is not None)` |

`route_is_real` 默认 True，所以**所有不设它的调用方（含全部单测、probe、
其它入口）行为逐字节不变**；只有 `fsd_drive` 声明它的真实知识。

### 5.2 实车结果

三臂，均为 30 s、`--lane-mode sensor --strict --speed 7`。

| 指标 | xy6 无 goal 修复前 | xy6 无 goal 修复后 | xy6 + 179.9 m 真 goal | known_line 140 m |
| --- | ---: | ---: | ---: | ---: |
| 帧数 | 55 | 54 | 54 | 53 |
| `lane_reject='side'` | **20** | **0** | **0** | **0** |
| `lane_side_off_m` 为 None | 0 | **54** | 0 | 0 |
| `lane_side_limit_m` 为 None | 0 | **54** | 0 | 0 |
| `side_off` 范围 | — | — | −2.81…−1.36（全 ≤ −0.2） | −6.15…−0.25 |
| `lane=sensor` | 35/55 | **54/54** | 54/54 | 53/53 |
| `no_drivable_path` | 16 | **1** | 0 | 3 |
| 停车帧（v<0.2） | 23 | **5** | **3** | 7 |
| 平均速度 m/s | 0.752 | 1.023 | **2.433** | 2.611 |
| 行驶距离 m | 23.2 | 30.9 | **73.6** | 77.5 |
| 最长连续移动 | 8 帧 ≈4.5 s | 17 帧 ≈9.5 s | **28 帧 ≈15.7 s** | — |

**关键对照**：有真 route 时侧向门 54/54 参与、54/54 通过
（`side_off` 全在 −2.8…−1.4），证明 §2 的短路**没有削弱**这个门——它只是
在没有参照系时不说话。

### 5.3 诚实结论

- ✅ `side` 伪拒绝已消除（20→0），`no_drivable_path` 16→1；
- ✅ 有真 nav route 时侧向门照常参与且通过（54/54）；
- ✅ known_line 受控长场景无回归（`side` 仍 0，距离 48.2→77.5 m）；
- ❌ **仍未达成 ≥20 s 连续巡航 + 0 停车**：最好的一臂（xy6 + 真 goal）
  是 28 帧 ≈15.7 s、3 个停车帧；
- **新瓶颈**：`obstacle_risk`（xy6 无 goal 22/54 帧、有 goal 16/54 帧）
  与 `planned_boundary_crossing`（known_line 7/53 帧）。这两条属于下一阶段，
  本阶段不动。

### 5.4 全量门禁

- `pytest tests/ --ignore=tests/test_seg_autoloop.py -p no:randomly`：
  **0 FAILED，0 ERROR**（第一次跑有 1 个 `test_seg_collect_unattended`
  失败，确认是三次实跑留下的 9 个 BeamNG 进程——杀掉后该测试单独通过，
  再跑全量亦通过）；
- `scripts/check_commit_scope.py --last 4`：OK（4 个提交各一个模块）；
- `scripts/m5_debt_meter.py --check`：OK，无新增债务。

---

## 6. 遗留（本阶段不修）

1. **前视盲区**：最近可见漆线恒在 fwd ≥ 3.55 m，`painted_body_cross` 对
   "真骑线"仍漏报（阶段 12 §1.4 已记录）。需多帧历史或鸟瞰投影，另立阶段。
2. **`_order_world_polyline` 近端横切锯齿**：阶段 12 用段级判据绕开了它，
   源头排序未改；若其它消费方也吃这个锯齿，需要单独评估。
3. **`fsd_stack` 合成 fallback 的语义污染**：本阶段只让侧向门不再误用它；
   其它把 `route_ref` 当道路中心线的消费者需逐个排查。
4. **路线终点附近的局部退化（审查发现，未触发）**：
   `planning/local_route.py:91-95` 在**真 nav route 临近终点、前向点不足**
   时同样退回合成直线，而 `stack.route_is_real` 是会话级静态值——那种帧
   侧向门会重新拿到一条穿过自车的直线。本次 179.9 m 目标未走到终点故未
   触发（`side` 拒绝 0/54）。若将来测到终点尾帧出现 `side` 伪拒，正确
   修法是把 `route_is_real` 改为逐帧透传（由 `local_route` 返回
   `is_synthetic`），而不是放宽门。
5. **T09 `lat_left_m` / `lat_right_m` 取错轴（审查发现，只读）**：
   `fsd_stack.py:1942-1949` 的 `lateral_risk` 入参直接写了
   `median(lane_left[:, 1]) - pos[1]`，即**世界 Y 坐标差**，而非车体横向
   投影；在非 `+X` 航向下符号与数值都错。当前仅写入只读 meta，不影响
   控制，故审查明确要求本轮不混改。启用 T09 之前必须先修。

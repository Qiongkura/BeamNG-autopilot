# T16 阶段 14 预注册：接触带用错距离，走廊外目标被当成车前碰撞

**日期**：2026-11-26
**状态**：预注册（实施前冻结）
**前置**：`docs/T16_STAGE13_SIDE_GATE_NO_ROUTE_PREREG_20261126.md`
**触发**：阶段 13 修完侧向门后，xy6 + 179.9 m 真 goal 的下一道瓶颈是
`effective_rule=obstacle_risk`，8 个停车帧全部来自 `hard_collision`。

---

## 0. 一句话

**`RISK_CONTACT_BAND_M = 3.0` 是一个距离（米），但代码拿它去比 `gap`，
而 `gap` 是沿路径的纵向弧长，不是到车的距离。** 横向偏出去 4–6.5 m
的路侧目标，纵向投影只有 0.3–2.8 m，于是被判成"已经进入近场车身包络"，
`cap = 0.0`，车被钉死。本阶段把接触带判据换成**到扫掠走廊的真实距离**，
`RISK_CONTACT_BAND_M` / `RISK_STOP_MARGIN_M` 一个数都不动。

---

## 1. 取证（`logs/stage14/`，活体探针，未改一行生产代码）

### 1.1 探针怎么来的

`C:\Users\Administrator\AppData\Local\Temp\t16_probe\probe_obstacle_tracks.py`
（仓库外，只读）用 monkeypatch 包住 `obstacle_risk.assess_obstacles`，
记录每次调用的每条 track 在**车体系**下的 `(along, lateral)`、`(vx, vy)`、
`matches`、`lost`，以及最终裁决。跑 `scripts/m5_cq_fsd_drive.py`：

```
--map east_coast_usa --teleport ... --goal ... --lane-mode sensor
--strict --speed 7 --seconds 30
```

产出 `logs/stage14/obstacle_tracks.jsonl`（117 次调用）与
`logs/stage14/xy6_goal_probe.json`（53 帧）。

### 1.2 停车帧的构成

| 量 | 值 |
|---|---|
| 运行帧数 | 53 |
| `effective_rule=obstacle_risk` | 17 |
| 其中 `risk_stop=1` | **8**（帧 3、4、31、32、33、34、41、42） |
| 这 8 帧的 `risk_kind` | **全部 `hard_collision`** |
| 其余 9 帧 | `braking_obstacle`（限速，不停） |
| `closest_obs_m == 999.0` | **16/17**（融合占据栅格没有障碍） |
| `n_object_obstacles` | 恒为 0 |

**栅格说前方空旷，跟踪层说有碰撞。** 两者矛盾时必须查几何，不能二选一。

### 1.3 决定性证据：12 个 `hard_collision` 没有一个在走廊里

117 次调用共 5999 条打分条目，其中走廊内（`|lat| <= 1.6`）只有 116 条，
走廊外 5883 条。全部 `hard_collision` 逐条列出：

| call | id | cat | `gap` | `lat` | \|v\| | 自车速度 |
|---|---|---|---|---|---|---|
| 8 | 198 | lidar | 2.07 | **−6.28** | 2.04 | 3.21 |
| 9 | 198 | lidar | 0.57 | **−6.46** | 2.04 | 3.21 |
| 10 | 198 | lidar | 0.81 | **−6.54** | 2.04 | 1.59 |
| 71 | 211 | lidar | 2.53 | **−5.39** | 2.70 | 3.66 |
| 72 | 211 | lidar | 1.11 | **−5.40** | 2.70 | 3.66 |
| 73 | 211 | lidar | 0.29 | **−5.45** | 2.70 | 4.24 |
| 75 | 212 | raycast | 1.31 | **−4.05** | 2.57 | 0.14 |
| 77 | 212 | raycast | 1.31 | **−4.06** | 1.27 | 0.06 |
| 90 | 394 | lidar | 2.84 | **−4.57** | 1.05 | 2.87 |
| 92 | 394 | lidar | 2.79 | **−4.28** | 1.05 | 3.17 |
| 93 | 394 | lidar | 0.98 | **−4.54** | 1.05 | 3.17 |
| 94 | 394 | lidar | 1.67 | **−4.38** | 1.05 | 0.76 |

**12/12 的 `|lat|` 都 ≥ 4.05 m，走廊半宽只有 1.60 m。** 离走廊边线
至少 2.4 m，最远 4.9 m。没有一条是车前真障碍。

### 1.4 量纲错误在哪一行

`obstacle_risk.py:451`：

```python
elif gap <= float(contact_band_m) and not _contradicted(tr, i):
    kind = RISK_HARD_COLLISION
    cap = 0.0
    why = "inside contact band"
```

`gap` 来自 `_project_to_path`（有路径时）或 `rel @ fwd`（无路径时），
**是沿路径的弧长/纵向投影**。`contact_band_m` 的语义是"离车多近"。
两者只有在 `lat ≈ 0` 时才等价。

横向偏 6.5 m 的目标，`gap` 可以小到 0.57 m，于是"在 3 m 接触带内"
成立——但它的真实距离是 `hypot(0.57, 4.9) = 4.93 m`，在带外近 2 m。

这不是阈值松紧问题，是**单位用错**。放宽 `RISK_CONTACT_BAND_M` 会
同时放过真正的车前障碍，所以正确修法是改判据的几何，不是改数字。

### 1.5 为什么 `_contradicted` 没兜住

`_contradicted` 只在 `obs_speed <= RISK_STATIC_OBJ_MAX_MPS = 1.5`
时才允许用栅格推翻接触带判决。id 198/211/212 的 `|v|` 是
2.04 / 2.70 / 2.57，全部越过 1.5，被归类为"移动威胁，永不推翻"。

但它们的速度是**假的**：跟踪器 `match_m = 2.5 m`、`vx = Δx/dt` 的 EMA，
路侧静止点被反复重新关联，位置在 97 次调用里漂了 17.2 m（x 方向）
和 6.2 m（y 方向），`|v|` 于是落在 0.20–2.70 之间来回跳。

**这条不修**：把假速度的豁免放宽等于给真移动障碍开口子。留作遗留。

### 1.6 第二个独立缺陷：`predicted_intrusion` 不算自车前进

`obstacle_risk.py:416-433` 把物体位置按自身速度外推 3 s，逐 0.5 s 采样，
判"会不会横向进入走廊"。**整个外推过程里自车位置固定不动**——等于假设
车停下来等障碍物撞上来。

实测：自车 30 s 走了 46.6 m（`(−163.10, 921.13) → (−209.68, 922.76)`）。
id 198 在 call 8 时 `along = 0.93`、自车 3.21 m/s，**0.98 s 后车就驶过它**。
物体要到 3 s 外推里才横移到走廊线，那时车已在它前方 6 m 以上，它是在
车**后面**穿过——几何上从不构成冲突。

这条是阶段 13 侧向门的同族缺陷：**参考系里漏了自车的运动**。

---

## 2. 冻结方案

### 2.1 修法一：接触带用"到扫掠走廊的距离"

走廊是一个以路径为中心的带状区域，半宽 `corridor_half_m`。目标到走廊
的距离用**一个统一公式**，不分段：

```
d_corridor = hypot(gap, max(0.0, abs(lateral) - corridor_half_m))
```

> **修正（审查发现，2026-11-26）**：本节初稿把公式写成分段的
> `|lat| <= half` 时 `d_corridor = |lateral|`，与下一句自相矛盾。
> 那个写法会让**正前方 10 m 的目标**（`gap=10, lat=0`）算成
> `0.0 <= 3.0`，直接误急停。统一公式没有这个洞：
> `max(0, |lat| - half)` 在走廊内为 0，`hypot(gap, 0) == gap`。
> 感谢审查抓出。

- **走廊内逐位不变**：`max(0, |lat| - half) = 0`，`hypot(gap, 0.0)`
  返回 `|gap|`，而 `gap > 0`（`gap <= 0` 的条目早已 `continue`），
  所以 `d_corridor` 严格等于原 `gap`，116/116 条实测条目数值完全一致
  （离线已验证）。
- **走廊外只增不减**：`d_corridor >= gap` 恒成立，任何目标的紧急度
  只会下降或不降，"made more urgent" 条目数 = 0（离线已验证）。
- 把接触带分支的 `gap <= contact_band_m` 换成
  `d_corridor <= contact_band_m`（`_contradicted` 那条分支同样换）。

`RISK_CONTACT_BAND_M = 3.0`、`RISK_STOP_MARGIN_M = 2.0`、
`RISK_TTC_BRAKE_S = 3.0`、`RISK_BRAKE_DECEL_MPS2 = 2.5`
**全部不动**，一个数都不改。

### 2.2 修法二：`predicted_intrusion` 计入自车前进

在外推采样里剥掉自车沿路径的前进量；自车**车尾**已彻底越过目标后，
该采样点不再参与判定。

> **修正（审查发现，2026-11-26）**：本节初稿用
> `t_pass = (along + HALF_LENGTH_M) / ego_speed` 一个时间点截断整个外推。
> 那个写法隐含假设"目标纵向静止"，会**漏掉同向并行切入的车辆/自行车**：
> 目标以同速向前开，自车根本驶不过它，但 `t_pass` 会提前停止采样。
> 改为在采样循环内逐点判定，见下。

对每个采样时刻 `_t`，先求目标在该时刻的纵向位置，再判自车是否已越过：

```
p_along_t = 目标在 _t 时刻的纵向位置（沿路径弧长，或车体系投影）
eff_along = max(p_along_t, along)          # 保留同向前进量，同时防抖
若 eff_along < ego_speed_mps * _t - HALF_LENGTH_M:
    跳过这个采样点（自车车尾已彻底越过它，再也不会相撞）
```

要点：

- `ego_speed_mps` 用的是**自车自身速度**（实测可靠），不用物体速度（噪声大）。
- `max(p_along_t, along)` 有两个作用：保留目标同向前进的量（`p_along_t`
  可能大于 `along`，说明它在往前跑），同时防止跟踪器把目标位置向后
  噪声跳变时"越过"判定被提前满足。
- 减 `HALF_LENGTH_M`（车尾而非车头）：判断依据是**车尾**也过去了，
  保守一侧。
- `ego_speed_mps <= 0.05` 时右侧恒为负，不会有任何采样点被跳过——
  静止的车确实要担心横穿目标，`id=212` 就是这种情形，必须保留。
- 同向同速切入：`p_along_t` 随 `_t` 增长，`eff_along` 也增长，
  条件永远不成立，采样全部保留，`predicted_intrusion` 照常判定。

### 2.3 两条修法的分工

| 缺陷 | 修法 | 单独效果（离线） |
|---|---|---|
| 接触带量纲错 | 2.1 | 12 → 2 个 `hard_collision` |
| 外推漏自车运动 | 2.2 | 12 → 3 个 `hard_collision` |
| 两者都上 | 2.1 + 2.2 | **见 §4 验收** |

两条都**只收紧判据、不放松**：修法一只让走廊外目标变远，修法二只让
已在车后的目标不再参与。没有一条会让原本通过的东西变成拒绝。

### 2.4 为什么不改 `RISK_STATIC_OBJ_MAX_MPS`

把它抬高到 3.0 能让 `_contradicted` 兜住这批假速度，但那是**放宽**
安全门的豁免范围——一个真的以 2.5 m/s 移动的目标（行人、自行车）会
因此被栅格推翻，从"永不推翻"变成"可被推翻"。**禁止。**
`RISK_STATIC_OBJ_MAX_MPS` 保持 1.5。

### 2.5 为什么不改跟踪器

`match_m = 2.5` 让路侧点互相抢关联是根因之一，但改跟踪器会改变所有
下游（预测、规划、安全）的输入分布，远超本阶段。**留作遗留**，
本阶段只保证 `obstacle_risk` 不因假速度做出错误的几何判断。

---

## 3. 红线

1. `RISK_CONTACT_BAND_M`、`RISK_STOP_MARGIN_M`、`RISK_TTC_BRAKE_S`、
   `RISK_BRAKE_DECEL_MPS2`、`RISK_MIN_CLOSING_MPS`、
   `RISK_STATIC_OBJ_MAX_MPS` **一个都不改**。
2. 走廊内 116 条实测条目的 `distance_m` 必须**逐位不变**。
3. 不允许出现"修改后比修改前更紧急"的条目（`d_corridor < gap` 计数为 0）。
4. `strict` 模式的安全语义不变；不得为通过验收而降低任何门限。
5. 若实施中发现必须触碰上述阈值才能过验收，**停手，只交预注册**。

---

## 4. 验收

### 4.1 单测（`tests/test_obstacle_risk.py`）

1. 走廊内接触带目标仍然 `hard_collision` + `stop`（回归，不许变）。
2. 走廊内**远距**目标（`gap=10, lat=0`）不触发 `hard_collision`，
   且 `distance_m` 与修改前逐位相等（统一公式的 `hypot(gap, 0) == gap`）。
3. 走廊外 4 m、纵向 1 m 的目标**不再**是 `hard_collision`。
4. 走廊外但真实距离在 3 m 内的目标**仍然**是 `hard_collision`
   （`id=212` 形态）。
5. 行驶中已被车尾越过的路侧目标不再判 `predicted_intrusion`。
6. **同向同速切入的车辆仍然判 `predicted_intrusion`**（审查指出的漏检点）。
7. 自车静止时横穿目标仍然触发 `predicted_intrusion`（`id=212` 形态）。
8. 无 `path` 分支与有 `path` 分支结果一致。

### 4.1.1 一条实现前的自检

改 `_contradicted` 分支时注意：它和 `hard_collision` 分支**共用**
`gap <= contact_band_m`。两处必须同时换成 `d_corridor`，否则会出现
"接触带外被判进接触带、却走不进任何一条带内分支"的空洞。

### 4.2 活体验收（不改判据，只跑）

- `xy6 + 179.9 m 真 goal`，`--lane-mode sensor --strict --speed 7
  --seconds 30`：
  - `hard_collision` 停车帧数应显著下降（离线预测 8 → ≤2，见下文）
  - `placed=True`、连续巡航 ≥ 20 s、`lane=sensor/P`、停车 0 次
- `known_line` 140 m 回归：不得劣化（阶段 13 基线 77.5 m）。

### 4.3 诚实的预期管理

离线回放（用真实 track 数据重放）显示：两种修法各自只能清掉一部分。
`id=212` 在 call 75/77 时自车速度 0.14 / 0.06 m/s（几乎静止），物体在
4.05 m 外以 2.57 m/s 横移，真实距离 2.78 m **确实在 3 m 带内**。
按现有物理它**应该**触发停车。

也就是说：**修完这两条，xy6 上仍可能有 2 个停车帧由 id 212 造成。**
这 2 帧是判据正确的结果，不是缺陷。若 30 s 验收因此不达标，
本阶段如实记录，并把它归入"跟踪器假速度"遗留，**不靠放宽阈值去凑**。

---

## 5. 实施记录

### 5.1 审查修订（预注册后、实施前）

两处由审查抓出的漏洞，已改入 §2（上文）。原稿的
`d_corridor = |lateral|`（走廊内）会让正前方 10 m 目标算成
`0 <= 3` 误急停；原稿的 `t_pass` 单点截断会漏掉同向同速切入车辆。
两条都补了对应的单测。

### 5.2 代码改动

| 文件 | 改动 |
| --- | --- |
| `beamng_autopilot/obstacle_risk.py` | 新增 `_contact_distance_m`（到扫掠走廊的距离）与 `_predicts_intrusion`（计入自车前进的外推）；`assess_obstacles` 的接触带两条分支改用 `contact_m` |
| `tests/test_obstacle_risk.py` | 新增 11 条测试（35 → 46） |

`RISK_*` 常量**一个都没改**。外推循环抽成模块级函数是为了守住
`max_func_lines` 债务上限（原 219，抽出后回到 219）。

### 5.3 变异测试：确认新单测不是假绿

第一版两条单测**都是假绿的**——把修复撤掉照样通过：

- 「已被驶过」那条我用了 `vy=-1.551`（向**远离**走廊方向），物体本来
  就不会入侵，pass 逻辑有没有都不影响结果。
- 「走廊外远距不误触」那条走的是 `RISK_ROADSIDE`，**根本不进接触带
  分支**，改不改 `contact_m` 都一样。

修正后（`vy=+1.778` 朝走廊；改用「走廊外但会入侵」的 `gap=2.0, lat=-4.05`
进入接触带分支），撤销任一修复都会挂：

```
撤销 pass 逻辑   -> test_an_object_already_passed_is_not_predicted_to_intrude FAILED
撤销 contact_m   -> test_a_crossing_object_two_metres_along_and_four_out_does_not_stop FAILED
```

### 5.4 活体验收：五跑的完整数据（含不利于结论的部分）

**必须说明的取证偏差**：阶段 14 的取证只跑了一次带探针的运行
（`xy6_goal_probe.json`）就得到 8 个 `risk_stop`，我把它当成了"修复前
的基线"。补跑后发现 `hard_collision` 是**间歇性**的，8 不是稳定值：

| 运行 | 帧数 | 停车帧 | `risk_stop` | `hard_collision` | 距离 m | 均速 | 最长连续 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 阶段 13 基线（无探针） | 54 | 3 | **0** | **0** | 70.3 | 2.43 | 14.8 |
| 阶段 14 取证（探针） | 53 | 14 | **8** | **8** | 46.6 | 1.63 | 7.9 |
| 修复 A | 53 | 4 | **0** | **0** | 57.5 | 1.98 | 14.2 |
| 修复 B | 54 | 8 | **1** | **1** | 46.7 | 1.61 | 10.0 |
| 修复 + 探针 | 55 | 2 | **0** | **0** | 69.3 | 2.38 | 17.9 |

**诚实结论**：

1. 修复后三次运行 `risk_stop` 为 0 / 1 / 0，`hard_collision` 为
   0 / 1 / 0。修复 B 那 1 帧的几何**无法从遥测还原**（`closest_obs_m=999`
   而 `risk_closest_m=0.23`，与修复前的伪碰撞症状同形），因此本阶段
   **不能断言 `hard_collision` 已归零**，只能说显著减少且不复现 8 帧的
   规模。
2. **修复前是否真会停 8 帧也不稳定**：阶段 13 基线（同一配置、无探针）
   就是 0。8 帧那次是探针运行，探针 monkeypatch 了 `assess_obstacles`，
   165 次调用 vs 基线约 117 次——**探针改变了调用节奏**，不能当成纯
   观测。这是本阶段方法论上的真实缺陷，已记入遗留。
3. **离线回放是可靠的**：用真实 track 数据 + 修复后的代码重放，
   `hard_collision` 从 12 降到 2（只剩 `id=212` 那两个自车近乎静止的
   真停车），走廊内 116 条条目距离逐位不变，变紧急条目 0。这条不依赖
   实车运行的随机性。
4. **选项 C 仍未达成**：最好一跑 55 帧、2 停车帧、69.3 m、最长连续
   17.9 s。`placed=True`、`lane=sensor/P` 全程满足，但 **0 停车 +
   ≥20 s 连续巡航**没有达到。停车帧的 `reason` 已不再是
   `obstacle contact risk`（探针那跑是 0 次），剩余停车是 `-`（无
   规则触发）与 `body_crosses_boundary`，瓶颈已经转移。
5. `known_line` 140 m 回归：77.8 m vs 阶段 13 的 76.4 m，**未劣化**。
   但新增 1 帧 `lane_reject='side'`（53 → 1/54），需持续观察。

### 5.5 收官：剩余停车帧的归因（离线，无需开游戏）

**停车帧已不是 `obstacle_risk` 的量纲 bug。** 逐帧拆解 `final_target_speed`
与 `speed_cap` 来源：

| 运行 | `cap` 来源分布 | 停车帧的 `final_target_speed` |
| --- | --- | --- |
| 修复 A | dqn 13 / plan 30 / monitor 8 | 0.75, 0.0, 0.75, 1.5 |
| 修复 + 探针 | dqn 20 / plan 27 / monitor 7 | 0.5, 3.0 |
| `known_line` | monitor 15 / dqn 11 / plan 21 | 2.0, 1.0, 0.8, 0.0 ×5 |

**`plan_speed` 始终是 3.8–3.9（规划要往前走），实际速度却被压到 0.1。**
本文档**当初**把它归因于 DQN 决策策略，**这个归因已被阶段 16 的
`--no-dqn` 对照实验否证**（见
`docs/T16_STAGE16_NO_DQN_CONTROL_PREREG_20261127.md` §3）。两处事实错误：

1. `action_to_target` 有 `max(0.5, …)` 下界（`rl/dqn_runtime.py:50`），
   DQN **压不到 0.0**，最低 0.5–0.7 m/s。
2. 实测 `final_target_speed = 0.0` 的帧，`speed_cap` 是 `['monitor']`
   （`mon_target = 0.0`）或 `['minimal']`，**不是** `['dqn']`。

正确归因：`body_crosses_boundary`（`minimal_risk` → `target=0.0`，
`brake=1.00`）与 `obstacle_risk` 的制动带，才是急刹源；低速帧是
**急刹后的速度谷底**（`v<0.2` 帧里 5/10 前一帧 `brake>0.1`）。
DQN 只是把上限压低、**放大**了波动，不是 0 停车的来源——
`--no-dqn` 跑仍有 8 帧 `v<0.2` 即为反证。

### 5.6 40 s 实跑暴露的残留缺陷（已取证，未修）

`xy6 --seconds 40` 跑到 72 帧、89.2 m、最长连续 17.4 s，但出现
**3 帧 `hard_collision` 停车**。探针复跑（190 次调用）抓到 8 个
`hard_collision`，全部在走廊外且 `contact` 在 2.26–2.94 m：

| id | lat | contact | 世界位移（9 次调用） | 跟踪器报的 \|v\| |
| --- | --- | --- | --- | --- |
| 314 | −3.63…−3.86 | 2.26–2.94 | **0.01 m** | 1.92（`v_lat=+1.86` 稳定） |
| 323 | −3.68…−3.80 | 2.35 | ~2 m | 0.29–3.23 乱跳 |

**`id=314` 是完全静止的路侧结构物**（9 次调用世界位移 0.01 m），但
跟踪器报 `v_lat = +1.86 m/s` 且**连续 12 次调用稳定不变**——EMA 把
噪声平滑成了稳定值。于是 `predicted_intrusion` 判定它 1.5 s 后横穿
进入走廊，而 `|v| = 1.92 > RISK_STATIC_OBJ_MAX_MPS = 1.5` 又让
`_contradicted` 拒绝用栅格推翻它。

**为什么不在本阶段修**：

1. 「稳定的假速度」和「真实稳定横移」在判据层面**无法区分**——任何
   基于速度一致性/幅值的豁免，都会同时放过真实横穿的行人与自行车。
2. 抬高 `RISK_STATIC_OBJ_MAX_MPS` 直接放宽安全门，**禁止**。
3. 修跟踪器（`match_m`、速度估计）会改变所有下游输入分布，远超本阶段。

**这是地块 14 之后最该做的下一件事**，已记入遗留 §6.2。

### 5.7 门禁

全量 `pytest tests/ --ignore=tests/test_seg_autoloop.py -p no:randomly`：
EXIT=0，0 FAILED / 0 ERROR，100% 完成。
`scripts/m5_debt_meter.py --check`：OK，无新增债务。
`scripts/check_commit_scope.py --last 3`：OK，每个提交只动一个模块。
三个单模块提交，未 `git push`。

---

## 6. 遗留

### 6.1 T09 `lat_left_m` / `lat_right_m` 世界坐标 bug

按审查指示本轮未混改。

### 6.2 跟踪器假速度（**下一阶段的首要目标**）

`WorldObjectTracker` 用 `match_m = 2.5 m` 的近邻关联 + `vx = Δx/dt` 的
EMA。路侧静止点被反复重新关联，位置在 97 次调用里漂 17.2 m，速度
落在 0.20–2.70 之间乱跳，并且能被 EMA 平滑成**看似稳定**的假值
（`id=314`: `v_lat = +1.86` 连续 12 次不变，实际位移 0.01 m）。

后果：`RISK_STATIC_OBJ_MAX_MPS = 1.5` 的豁免失效，`predicted_intrusion`
据此判出真实几何不可能的横穿，走廊外的静止结构物触发 `hard_collision`
停车。

修法方向（未实施，需单独预注册）：不要只比位置幅值，要比**连续多帧
的位置残差与速度的一致性**，或引入静止假设检验；绝不能靠抬高
`RISK_STATIC_OBJ_MAX_MPS` 绕过。

### 6.3 DQN 纵向限速（已由阶段 16 更正）

~~`plan_speed` 3.8–3.9 而 `final_target_speed` 被 DQN 压到 0.0–1.5，
`throttle = 0.00`。这是选项 C「≥20 s 连续巡航 + 0 停车」当前的实际
瓶颈（与安全门无关）。~~

**上述结论部分错误，阶段 16 已核实更正**：

- DQN **压不到 0.0**（`action_to_target` 下界 `max(0.5, …)`）。
- `final_target_speed = 0.0` 的帧 `speed_cap` 是 `['monitor']` /
  `['minimal']`，不是 `['dqn']`。
- 真实瓶颈是 `body_crosses_boundary` 的**二值悬崖**（`first_cross_m`
  3.06 / 2.87 m 落在 4.0 m 阈值之内，直接刹到 0），见阶段 16 §3。
- 剥掉 DQN 后 `v<0.2` 只从 10 降到 8 帧，**DQN 不是源头**。
  但 `--no-dqn` 确实把最长连续从 18.6 s 拉到 **25.6 s**，
  说明 DQN 是重要的**放大器**。

### 6.4 前视盲区

未在本轮处理。



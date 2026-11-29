# 阶段 23A：压降 range 259 ms —— 首版前提被推翻后的重做（2026-11-28）

## 0. 缘起与本轮的自我纠正

用户实测反馈「走歪 + 乱刹车，很垃圾」，并问是否分辨率问题。

实测日志 `logs/stage16/xy6_40s_nodqn.json`（71 帧 / 40.2 s / 123.2 m）
确认**与分辨率无关**：`semantic_ms.markings` 37 ms、`prediction` 9 ms，
感知不是瓶颈；`LANE_WIDTH_DEFAULT_M = 3.5` 用对。

首因是**控制时效**，逐项量化：

| 字段 | 值 |
|---|---|
| `tick_ms.total` | 均值 **400.5** ms（max 529.3） |
| ↳ `range` | 均值 **258.7** ms（max 350.9） |
| ↳ `ring` | 均值 86.1 ms |
| ↳ `plan` | 均值 55.7 ms |
| `control_interval_s` | 0.538 s |
| **`substeps_executed` / `substeps_expected`** | **28 / 577 = 4.9%** |
| `substeps_skip_reason` | `no_control_slack` **39/71** |

车每 0.538 s 才收到一次转向修正，中间完全开环。旁证：航向逐帧 std 3.12°、
19 次转向反向、舵角 32/70 次正负翻转。

### 0.1 本文件第一版是错的（保留记录，不删）

第一版断言「异步路径是死代码、从未接线」，修法是「打开
`BEAMNG_ASYNC_HEADS`」。**两条都错**，取证如下：

**(a) 异步路径不是死代码。** `fsd_stack.py:1432` 有真实调用方：

```python
if ASYNC_HEADS_ENABLED and bool(
        getattr(self.range_prov, "range_split", False)):
    rng, _range_err, _range_state = self._range_async_step(
        pos, _budget, _tick_cost0, _budget_skips)
```

`tests/test_fsd_stack_async.py` 有 9 处用例覆盖它。

**(b) 打开那个开关不是修法，是已知会坏的做法。** 两条实测记录：

`docs/tech_ab_20260920.md:45,§3`（town 场景，120 s，同配置单因子）：

| 组 | 行驶 | stall | off-road | tick P95 |
|---|---|---|---|---|
| 默认（`seg_prob_gate`） | 89.5 m | 78 | 23 | 972 ms |
| **`ASYNC_HEADS=1`** | **49.6 m** | **99** | **63** | 938 ms |

`scripts/m5_phase1_ab.py:73`（更直接）：

> A first attempt pinned `BEAMNG_ASYNC_HEADS=1` and silently changed the
> runs (head age p50 0.5 s → 1.7 s, **every tick stale, both fail-closed
> gates reading "not checked"**), which is exactly the confound the
> handoff forbids.

所以本轮的修法**不打开这个总闸**。理由在 §2。

## 1. 红线

1. **零安全语义变更**：不动 `RISK_*`、`HYSTERESIS_*`、配对门限、
   `lane_side_limit`、`range_every_n` 默认值、`REALTIME_CTRL_HZ`、
   `STALE_RANGE_S` / `STALE_PIPELINE_S` / `STALE_SNAPSHOT_S`、
   `RANGE_REUSE_*`。
2. 不动 `obstacle_risk.py`、`lane/pairing.py`（阶段 23B 只读取证）。
3. 不改 `providers.py` 的 `fetch` / `process` / `scan` 语义。
4. 不改 `ASYNC_HEADS_ENABLED` 的默认值，不改 `_heavy_head_is_async`
   （object / semantic 的异步判定）。
5. 感知结果等价性：异步路径产出的 `RangeSample` 必须与同步 `scan()`
   一致（`providers.py:531` 已写明 `scan()` **就是**
   `process(fetch(...))`）。
6. 不 `git push`、不启动训练、不动模型权重、不碰跟踪器。
7. 一个提交 = 一个模块。

## 2. 缺陷 E：`ASYNC_HEADS_ENABLED` 是一个总闸，而三个头不该共用一个开关

### 2.1 取证：总闸同时搬走了三个头

`fsd_stack.py:328` `_heavy_head_is_async()`：

```python
if not ASYNC_HEADS_ENABLED:
    return False
if name == "object":
    return True
if name == "semantic":
    return not bool(strict)
return False
```

而 `range` 在 `fsd_stack.py:1432` **另有一个独立守卫**，但复用了**同一个**
`ASYNC_HEADS_ENABLED`。

三个头搬走的后果**完全不同**：

| 头 | 异步后的风险 | 为什么 |
|---|---|---|
| `object` | NPC 晚一帧进 BEV | `test_fsd_stack.py` 钉了同 tick 契约 |
| `semantic` | 横向安全输入变旧 | `_modality_age()`（`safety_monitor.py:755-774`）硬性要求 `semantic`，旧了直接 `stale_sensor` |
| `range` | **只有 range age 变大** | 喂给它的门是 `range_age > STALE_RANGE_S = 2.0`（`safety_monitor.py:1205-1209`），**放宽余地 2 s** |

`_modality_age` 明确**不**读 `range`：

```python
heads = freshness.get("head_age_s") or {}
if heads:
    value = heads.get("semantic")
    vals.append(float("inf") if value is None else float(value))
for key in ("bev_age_s", "lane_age_s"):
    ...
```

所以 `m5_phase1_ab.py:73` 记的「every tick stale」是 **object/semantic**
造成的，不能推出「单搬 range 也会 stale」。把 2 s 预算给 range、
0 s 预算给 semantic，本来就不该由同一个布尔决定。

### 2.2 缺陷 E1（硬缺陷）：首帧无缓存时异步路径返回 None，tick 直接抛错

`_range_async_step` 在 `fsd_stack.py:976-979`：

```python
if rng is None:
    _dt = time.time() - float(getattr(self, "_last_range_t", 0.0))
    rng = compensate_range_motion(
        getattr(self, "_last_range", None), _dt)
```

`compensate_range_motion(None, dt)` 返回 `None`（`fsd_stack.py:464`）。

实测探针（既有实现，未改动任何代码）：

```
has _last_range: False
FIRST CALL -> rng is None: True | state: async_submitted | err: None
```

于是 tick 第 1507 行 `if rng is None: raise RuntimeError("no range sample")`
——**打开开关的第一帧就崩**。同步路径没有这个问题（它必定 `scan()`）。

对比：`fetch` 已经成功、`process` 已在 worker 里跑、`poll()` 只是还没回来。
此时同步等价地 `scan()` 一次是**完全合法**的兜底（`scan()` 就是
`process(fetch(...))`），现成实现在第 998 行也有这个兜底，只是**只在
`fetch` 返回 None 时**触发，**漏了「首帧还没任何结果」这一种**。

### 2.3 缺陷 E2（设计缺陷）：range 与 object/semantic 共用总闸

即使修好 E1，打开总闸仍会把 semantic 搬走 → `_modality_age` 读到旧
semantic → `stale_sensor`（A/B 实测已证）。所以要让 range 走异步，
必须给它**自己的开关**，不能借 `ASYNC_HEADS_ENABLED`。

## 3. 修法

### 3.1 拆开关（新增，默认 OFF）

`fsd_stack.py` 新增独立常量：

```python
ASYNC_RANGE_ENABLED = os.environ.get("BEAMNG_ASYNC_RANGE", "0") == "1"
```

`range` 分支的守卫改为 `ASYNC_RANGE_ENABLED`（**不再** `and
ASYNC_HEADS_ENABLED`）。`_heavy_head_is_async` 一行不动——object /
semantic 的异步行为完全保留原语义。

### 3.2 补首帧兜底（E1）

`_range_async_step` 里「`rng is None` 且 `_last_range is None`」时，
同步 `scan()` 一次并落缓存。这与既有第 998 行的 `fetch` 失败兜底是同一条
路径、同一语义，不新增任何判据。

### 3.3 不做：不动 `range_every_n`、不动 budget 逻辑

`_range_async_step` 的 defer 判据与同步路径的 `range_schedule()` 已经
同源（都在 `_keepalive_expired` 之后），不重写。

## 4. 验收判据（冻结）

| 编号 | 判据 | 门槛 |
|---|---|---|
| E-I | `ASYNC_RANGE_ENABLED` 是**独立**常量，不读 `ASYNC_HEADS_ENABLED` | AST：`ASYNC_RANGE_ENABLED` 的赋值表达式不含 `ASYNC_HEADS` |
| E-II | `range` 分支守卫只读 `ASYNC_RANGE_ENABLED` | AST：调用 `_range_async_step` 的 `if` 里不含 `ASYNC_HEADS_ENABLED` |
| E-III | object / semantic 的异步判定**逐字不变** | `_heavy_head_is_async` 源码哈希与改前相同 |
| E-IV | **首帧不抛错**：`_last_range is None` 时 `_range_async_step` 返回非 None | 探针 + 单测 |
| E-V | 首帧兜底产出与同步 `scan()` 等价 | 同一 fake provider，`obstacles`/`ray_hits` 逐项相同 |
| E-VI | `ASYNC_RANGE_ENABLED` 默认 OFF（不设环境变量时为 False） | 单测 |
| E-VII | 默认配置下 tick 行为**零变化** | 改前/改后同一 fake 栈 `scan()` 调用次数相同 |
| E-VIII | 打开后 `range_worker` 非 None 且 `range_sched.state` 落在异步态集合 | 实跑 ≥ 90% 帧 |
| E-IX | `tick_ms.total` ≤ 200 ms（改前 400.5） | 实跑均值 |
| E-X | **可驾驶帧**上的子步执行率 ≥ 50%（改前 4.6%） | 见 §7.2：全帧率被 `control_not_eligible` 帧稀释，不是本阶段的量 |
| E-XI | `range_age_s` 全程 ≤ `STALE_RANGE_S`（2.0 s） | 实跑；超了说明异步把 range 饿死 |
| E-XII | 安全常量一格未动 | `RISK_*` / `HYSTERESIS_*` / `STALE_*` / `RANGE_REUSE_*` 逐字节相同 |
| E-XIII | 现有全量测试不回归 | 4583 passed 基线不减 |
| E-XIV | **`no_control_slack` 帧数归零**（改前 28–39 帧） | 这是 E1 之外真正的机制指标 |

~~E-VI 控制周期 ≤ 0.30 s~~ **撤销**：`_slack = 1/REALTIME_CTRL_HZ - _elapsed`
（`fsd_drive.py:4882`）是定速器，红线又禁止改 `REALTIME_CTRL_HZ`。要求
周期缩短等于要求关掉定速器，与红线自相矛盾。tick 省下的时间按设计转成
子步，不转成更短的周期。

## 5. 变异验证计划

| 变异 | 期望 |
|---|---|
| 把 `ASYNC_RANGE_ENABLED` 改回 `ASYNC_HEADS_ENABLED` | E-I、E-II 炸 |
| `ASYNC_RANGE_ENABLED` 默认改 `"1"` | E-VI、E-VII 炸 |
| 删掉首帧兜底 | E-IV 炸（回到 `RuntimeError`） |
| 首帧兜底直接 `return None` 而非 `scan()` | E-IV、E-V 炸 |
| `_heavy_head_is_async` 里顺手加 range | E-III 炸 |
| 首帧兜底改成 `fetch` 两次（重复读传感器） | E-V 炸（不一致） |

## 6. 不做

1. **不动 `HYSTERESIS_*`**。Antigravity 复核指出：`0.7 s` dwell 被 0.538 s
   tick 击穿是**结果**不是原因；数据里 `previous_infeasible(11) +
   previous_degraded(8) = 19` 恰等于 `arc` 帧数，说明切去 `arc` 是旧轨迹
   被判不可行而**被迫**切换。放大 dwell 会让车锁死在偏航弧线上多冲 6–10 m。
2. **不动 `obstacle_risk.py`**。Antigravity 复核指出：`_contradicted()`
   只管 `hard_collision`（`contact_m <= contact_band` 分支），而 22 帧
   `"obstacle stopping distance"` 出自 `RISK_BRAKING`，**根本不经过它**。
   我原先判断「否决链失效」是错的。需先取证 `(along, lateral, category,
   vx, vy)` 才能定修法（阶段 23B）。
3. **不动 `lane/pairing.py`**。Antigravity 复核指出：`ref_side` 翻 26 次
   是画龙读数（`reference_side()` 量的是感知车道中心在**自车**的左右，
   `stability.py:82-90`），不是参考系抖动。合法单侧黄线
   `_centre_line_own_lane`（21 帧，3.5 m / conf 0.83）**不能禁**——禁掉
   会让这 21 帧变 `no_drivable_path` 急停。
4. **不动 `providers.py`**。`lua_poll_ms` 68.7 与 `lidar_poll_ms` 11.6 是
   真实传感器采集，不是重复阻塞。本轮只改**调度**，不改采集。
5. **不打开 `BEAMNG_ASYNC_HEADS`**。A/B 已证它会搬走 semantic 并让每个
   tick 判 stale（§0.1b）。range 要异步就给 range 自己的开关。

## 7. 实测结果

### 7.1 配置 —— 本轮 A/B 有一处环境混杂，必须修正后才可作行驶质量对照

同 teleport（`-163.23 920.46 168.45`）、同 goal（`-310.19 950.49`）、
同 `--map east_coast_usa --seconds 40 --speed 7 --lane-mode sensor --strict
--no-dqn --ring front --traffic 0`。唯一有意变量 `BEAMNG_ASYNC_RANGE`。

**但 `runtime` 与 `cq_model` 没对齐**（Antigravity 复核指出，已核对
`.session.json`）：

| run | `runtime` | `cq_model` | `cq_long_side` |
|---|---|---|---|
| 昨测 | `tech` | `data/road_perception_models/cq_fast_s42/best.pt` | 0 |
| 23A OFF | **`auto`** | **`None`** | **`None`** |
| 23A ON | **`auto`** | **`None`** | **`None`** |

缺 `--cq-model` 使两组都在 26–37 m 处报大量 `perception_lane_missing`
并停死——这正是 ON 组 48 帧 `control_not_eligible`、ON/OFF 可驾驶帧数
26 vs 45 的原因。**所以本轮只可用于验证调度机制（tick / range /
`no_control_slack` / async state），不可用于比较行驶质量与子步率的
绝对水平。** 重跑必须补齐
`--runtime tech --cq-model data/road_perception_models/cq_fast_s42/best.pt
--cq-long-side 0`。

日志：`logs/stage16/xy6_40s_nodqn_23a_OFF.json`（70 帧）、
`..._23a_ON.json`（74 帧）；参照 `xy6_40s_nodqn.json`（昨测 71 帧）。

### 7.2 主结果

| 指标 | 昨测 | OFF | **ON** |
|---|---|---|---|
| `tick_ms.total` 均值 | 400.5 | 403.5 | **197.1** |
| `tick_ms.range` 均值 | 258.7 | 297.7 | **108.7** |
| `range_worker` 非 None | 0/71 | 0/70 | **74/74** |
| `range_sched.state` | 全 `scanned` | 全 `scanned` | 1 `async_submitted` + 73 `async_adopted` |
| **`no_control_slack` 帧** | **39** | **28** | **0** |
| 可驾驶帧上的子步执行率 | 5.0% | 4.6% | **25.4%** |
| 可驾驶帧数 | 69/71 | 45/70 | 26/74 |

**E-IX 达成**：tick 400.5 → 197.1（−51%），range 258.7 → 108.7（−58%）。
**E-XIV 达成**：`no_control_slack` 39/28 → **0**，判据的机制完全修好。
**E-XI 达成**：`range_age_s` 全程远低于 2.0 s（异步 73 帧全部 `adopted`）。
**E-VIII 达成**：74/74 帧有 `range_worker` 健康摘要。

**E-X 未达成（4.6% → 25.4%，未到 50%），且我第一版的归因是错的。**
我原先写「tick 外时间 138 → 319 ms，子步 17 → 53 次，每步 4.6 ms」——
那个 4.6 ms/步 是**错的**，因为 319 ms 里并不全是子步可用的余量。
Antigravity 指出 `local + tick + grid_mon + rest` 全部发生在进入
`_apply_control_substeps`（`fsd_drive.py:4867`）**之前**，真正留给
`_sub_until = _f0 + 500 ms` 的只有 40–125 ms。

根因是同一个：**`assess_obstacles` 在 `path` 分支上很贵**。实测
（150 个 `TrackedObject` + 30 点路径）：

| 输入 | 单次耗时 |
|---|---|
| `path=` 30 点折线 | **35.0 ms** |
| `path=None` | 4.2 ms |

`_predicts_intrusion` 对每个 track × 每个时间步单独调 `_project_to_path`
（140 tracks × 6 步 ≈ 840 次 Python 路径投影）。主循环在 `rest` 里调了
2–3 次 `monitor.evaluate`，进子步后每步又付一次，自然只跑得出 1–2 步。
`_project_to_path` 本身已支持 `(N,2)` 批量输入，一次性批处理
`(M*K,2)` 是数学等价的无损提速——那是下一步（见 §7.7）。

### 7.3 E-VI 撤销：控制周期不该、也不能缩短

`fsd_drive.py:4879-4884`：

```python
_elapsed = time.time() - _f0
_slack = (1.0 / REALTIME_CTRL_HZ) - _elapsed
if _slack > 0.0:
    time.sleep(_slack)
```

这是**定速器**：tick 提前做完就睡到 `1/REALTIME_CTRL_HZ = 0.5 s`。
实测 `control_interval_s` 542 → 516 ms 几乎没变，正是它在工作。
tick 省下的时间按设计转成**子步**（tick 外 138 → 319 ms），
不转成更短的周期。E-VI 要求周期 ≤ 0.30 s 等于要求关掉定速器，
而红线第 1 条禁止改 `REALTIME_CTRL_HZ`——首版判据自相矛盾，已撤销。

### 7.4 两组场景不同质，不能直接比行驶质量

ON 组 74 帧里 48 帧 `control_not_eligible`、`perception-unavailable`
连成 20 帧段（`src=none reason=no drivable path`），车停在中途；
OFF 组停得较少但也没跑完。**这一轮只用于验证调度机制**（tick / range /
子步率 / async state），不能用于比较「走歪」是否改善——两组走过的路
不是同一段，横向偏差与转向翻转数没有可比性。行驶质量的对照要等
23B/24 修完感知与配对之后单独做。

### 7.5 变异验证：6/6 全抓

| 变异 | 结果 |
|---|---|
| M1 range 开关改回 head 总闸 | CAUGHT |
| M2 删掉首帧兜底 | CAUGHT |
| M3 首帧兜底返回 None | CAUGHT |
| M4 `ASYNC_RANGE_ENABLED` 默认改 `"1"` | CAUGHT |
| M5 `_async_allowed` 里放行 range | CAUGHT |
| M6 首帧路径不播种缓存 | CAUGHT |

### 7.6 首帧是一次性的同步代价（既有用例的前提被本阶段改动）

`_last_range is None` 时没有缓存可服务，`compensate_range_motion(None, …)`
返回 None，调用方会 raise。所以首帧同步 `scan()` 一次并播种缓存。
这是**有意的、一次性的**代价：开局那一帧本来也没有「上一帧的结果」。

四个既有用例以「首帧也走异步」为前提，已按新语义改写并保留原意图：

1. `test_async_range_does_not_block_the_tick` → 首帧断言 `first_sample`，
   从第二帧起断言不阻塞。
2. `test_range_worker_health_is_published_for_telemetry` → 先 tick 一帧
   播种，第二帧才有 `submitted`。
3. `test_async_range_worker_is_drained_on_teleport` → teleport 后既无缓存
   又必须产出非 None，落在 `first_sample`，age 是新扫的 0.0 而非 None。
   被丢掉的是传送前的云，这一点未变。
4. `test_async_range_source_time_precedes_slow_fetch_and_worker_queue`
   → 显式预置 `_last_range` 以进入异步分支。

另外 `test_async_range_is_off_by_default` 的语义随拆开关而反转，改写为
`test_the_head_switch_alone_does_not_turn_range_async_on`，并新增反向用例
`test_range_switch_alone_does_not_turn_async_heads_on`。

### 7.7 下一步：`assess_obstacles` 的无损批量化（独立模块，单独提交）

`_predicts_intrusion` 的逐 track × 逐步 `_project_to_path` 是 `rest`
膨胀与子步慢的共同根因（§7.2）。`_project_to_path`（`obstacle_risk.py:141-168`）
已支持 `(N,2)` 批量输入，把 `lost == 0` 的全部 track 在 `steps` 上的
预测点拼成 `(M*K, 2)` 一次投影，是**数学等价**的无损提速。

红线：不改任何 `RISK_*` 常量，不改任何判定分支，`path=None` 分支同样
矩阵化，逐字段 Bit/Bool 等价单测 + 150 tracks 耗时断言（目标 `< 5 ms`）。

## 8. 变更记录

- 2026-11-28 首版。断言「`_range_async_step` 零调用方 + 打开总闸」。
- 2026-11-28 **推翻首版**。取证：调用方在 `fsd_stack.py:1432`；
  `ASYNC_HEADS_ENABLED` 默认 OFF（`fsd_stack.py:228`）；
  `docs/tech_ab_20260920.md` 与 `scripts/m5_phase1_ab.py:73` 已实测
  `ASYNC_HEADS=1` 更差且让每 tick 判 stale。改为「拆独立开关 + 补首帧
  兜底」（§2.2、§2.3、§3）。
- 2026-11-28 接受 Antigravity 三处纠偏，§6 记录：不动 `HYSTERESIS_*`
  （arc 切换是被迫，非迟滞不足）、不动 `obstacle_risk.py`
  （`_contradicted` 不触及 `RISK_BRAKING`）、不动 `pairing.py`
  （`ref_side` 是车身超调读数，合法单侧黄线不可禁）。
- 2026-11-28 修正首版的三个量化错误：`skip_reason` 应为
  `substeps_skip_reason`（`no_control_slack` 39/71）；执行率分子分母是
  `substeps_executed(28)` / `substeps_expected(577)`；`substeps`(1–28) 是
  候选数不是执行数。
- 2026-11-28 §7 补实测：tick 400.5 → **197.1** ms，range 258.7 →
  **108.7** ms，`no_control_slack` **归零**，可驾驶帧子步率 4.6% →
  **25.4%**；撤销 E-VI（与 `REALTIME_CTRL_HZ` 定速器矛盾）；新增 E-XIV
  （`no_control_slack` 归零）；记录首帧同步代价及四个既有用例的改写。
- 2026-11-28 **Antigravity 复核后的两处自我纠正**：
  1. **A/B 环境混杂**：23A 的 OFF/ON 两组都漏传
     `--runtime tech --cq-model …/cq_fast_s42/best.pt --cq-long-side 0`
     （`.session.json` 里 `cq_model=None`、`runtime=auto`），导致两组
     在 26–37 m 处报大量 `perception_lane_missing` 停死。本轮结论
     **只可用于验证调度机制**，不可用于比较行驶质量（§7.1）。
  2. **E-X 归因错误**：原先按「tick 外 319 ms ÷ 53 步 = 4.6 ms/步」
     归因是错的。`local + tick + grid_mon + rest` 全在进子步循环**之前**，
     真正余量只有 40–125 ms。根因是 `assess_obstacles` 在 `path` 分支
     实测 35.0 ms/次（`path=None` 仅 4.2 ms），已写入 §7.2 并新增 §7.7。

# 主代码拆分轻量化记录（2026-11-11）

> 目标：把最大的几个代码单元拆成可读、可测的方法，**不改行为**。
> 原则：同一语句、同一顺序、同一判据，只是换了所在函数或模块。
> 少数必要的语义变换（`sys.exc_info()` 快照、`locals()` 显式参数、
> 诊断量改为返回值、策略以 callable 注入）都在提交说明里逐条记录。

## 1. 度量前后

| 文件 | 指标 | 拆分前 | 拆分后 | 变化 |
| --- | --- | --- | --- | --- |
| `planner/core.py` | `LocalPlanner.plan` | 646 行 | **225 行** | −421（−65%） |
| | 该文件最长函数 | 646 行 | **225 行** | −421 |
| `fsd_drive.py` | `FSDriveSession.run` | 3433 行 | **2497 行** | −936（−27%） |
| | `_prewarm_and_place` | 324 行 | **100 行** | −224（−69%） |
| | 该文件最长函数 | 3433 行 | **2497 行** | −936 |
| | 文件行数 | 6191 行 | **5723 行** | −468（−7.6%；先迁出 `drive/` 包，再拆放置方法） |
| `drive/` | 新包（`geometry` / `scene` / `telemetry` / `control`） | — | 242 / 53 / 246 / 57 行 | 18 个纯函数，共 512 行 |
| `fsd_stack.py` | `FSDStack.tick` | 1378 行 | **798 行** | −580（−42%） |
| | 该文件最长函数 | 1378 行 | **798 行** | −580 |
| `planner/core.py` | 文件行数 | 2155 行 | **1535 行** | −620 |
| `lane/reference.py` | `select_lane_reference` | 374 行 | **177 行** | −197（−53%） |
| | 该文件最长函数 | 374 行 | **177 行** | −197 |
| | 文件行数 | 1330 行 | **1425 行** | +95（5 个 helper 的签名与 docstring） |
| `planner/` | 新模块 `grid_search.py` / `speed_limit.py` / `edge_correction.py` | — | 275 / 210 / 266 行 | 纯几何与搜索，不依赖 LocalPlanner |
| `vision/heads/semantic.py` | `SemanticHead.run` | 350 行 | **28 行** | −322（−92%） |
| | 该文件最长函数 | 350 行 | **91 行** | −259 |
| | 文件行数 | 443 行 | **484 行** | +41（7 个 helper 的签名与 docstring） |
| 全库 | 最长函数（债务棘轮分母） | 3433 行 | **2497 行** | −936（−27%） |
| 全库 | `except_exception` / `silent_except` / `prints` | 331 / 58 / 169 | 331 / 58 / 169 | **不变** |

债务棘轮：`m5_debt_meter.py --check` → `RESULT: OK - 没有新增债务`。
模块级拆分新增了 3 个 planner 文件和 5 个 drive 文件，按"新文件从 0 起算"的规则，每个模块都先用
一个独立的 `scripts/debt_baseline.json` 提交登记精确计量，再做搬迁提交
（见 §7、§8）。

## 2. `planner/core.py`：plan() 646 → 225

| 新方法 | 行数 | 职责 | 边界为什么安全 |
| --- | --- | --- | --- |
| `_resolve_map_and_lane_trust` | 151 | 地图合法车道 + 传感器车道信任护栏（wrong-side、nav 偏差） | 纯查询 + 局部标志；`None` = 单行路逆行 → blocked |
| `_select_initial_path` | 115 | 首选路径：传感器车道 / nav 路线 / 无 | 返回 9 元组；`None` = no-lane |
| `_prepare_path_corridor` | 133 | 走廊障碍过滤 + 靠右偏移 | 返回 `(obstacles, pts)`，不碰控制状态 |
| `_finish_plan` | 116 | 实线/地图边界规则 + 路面钳制 + 终检 | 纯函数式：输入路径 → `(path, blocked)` |

关键点：`finish` 闭包改成**晚绑定薄包装**。原闭包捕获 `pts`/`hit` 这两个
在 `plan` 后续被重新赋值的局部变量；包装在调用时才读取，语义与闭包一致
（提前捕获会读到旧值，是这次重构最容易犯的错误）。

`_grid_path` 另拆 237 → 40 行：`_GridFrame`（50 行）承载网格帧，
`_grid_occupancy`（120 行）建占位/代价栅格，`_grid_astar`（79 行）跑 A*。
三者都是纯算法，208 项离线断言直接覆盖。

## 3. `fsd_drive.py`：run() 3433 → 2497

| 新方法 | 行数 | 职责 | 风险类别 |
| --- | --- | --- | --- |
| `_build_telemetry_row` | 648 | 单条遥测行（266 个键） | 只序列化、不做判定 |
| `_apply_control_substeps` | 150 | tick 间控制子步 | 不规划、不见新证据，只用已缓存场景 |
| `_emit_run_summary` | 90 | 行驶后计数打印 | 只读 `hist` |
| `_finalize_session` | 102 | `finally` 收尾 | 每步独立 try/except 原样保留 |
| `_end_zone_steer_path` | 163 | 终点区直线停靠参考 | 纯路径变换；13 入参、4 个既进又出 |

### 3.1 三处必须说明的语义变换

1. `_finalize_session` 里的 `sys.exc_info()` 改为**调用点快照**后传入。
   在方法内部取到的是方法自己的栈帧，原实现依赖"在 `finally` 里直接调用"
   的作用域，抽出去后必须显式传递。
2. 同处的 `locals().get("watchdog_lost")` / `locals().get("fwd_gear")` 改为
   显式参数（`None` / `False` 默认），否则 `locals()` 指向新方法。
3. `_build_telemetry_row` 用 `ns=locals()` 传入帧，并在方法入口显式绑定
   105 个名字。缺名会在边界处立刻 `KeyError`，而不是像裸 `locals()` 那样
   静默写出缺键的遥测行。

### 3.2 端点区：4 个名字既进又出

`steer_path` / `_end_replaced` / `_end_dir3` / `_end_dir_src` 在块前
（3591-3600）已初始化，块内只在"进入终点区"分支里改写。四个都作为入参
传入、作为返回值带回：分支没走时返回旧值，与原地执行完全一致。

## 4. `fsd_stack.py`：tick 1378 → 798

| 新方法 | 行数 | 职责 | 边界 |
| --- | --- | --- | --- |
| `_perceive_heads` | 372 | 相机环 → HydraNet 各头 | 17 入参，全是原地修改的容器或只读标量；返回 `_tw` |
| `_build_bev` | 243 | 占据栅格 + 距离/相机融合 | 9 入参；返回 range 样本 `rng` |

`rng` 必须返回的原因：后续 tracker 阶段用 `locals().get("rng")` 动态读取
（`fsd_stack.py:1685`），这是全函数唯一的 `locals()` 依赖，静态的
"赋值后是否再读"看不到。方法内部保留同名字符串键，调用点
`rng = self._build_bev(...)` 仍在 `if include_bev:` 内，`include_bev=False`
时 `rng` 保持未绑定，与原语义一致。

## 5. 参数/返回值怎么来的：三次假阳性后才用对分析

从 300+ 行块里手工数参数不可靠，所以写了一个一次性分析器
（`logs/_block_dataflow.py`，未入库）。它自身错了三次，每次都由测试抓出：

1. **集合差**（`loads - stores`）：把 `except Exception as _exc` 和块内
   `import` 绑定的名字当成自由变量。Python 里这两者不是 `ast.Name(Store)`。
2. **源码顺序线性扫描**：把推导式目标当成读（元素表达式写在 `for` 之前，
   但执行时目标先绑定），仍漏掉跨分支的读——`end_plc_cache` 在
   `if` 分支赋值、在 `elif` 分支读取，线性扫描判成块内变量，抽出后
   `UnboundLocalError`（32 项测试里恰好有一条端点对齐用例抓到）。
3. **确定赋值分析**（最终版）：`if` 取两分支交集，循环与 `try` 体按
   "可能没执行"处理，`except` 从 `try` 之前的状态起算，推导式先绑目标。
   只有"首次读到时未确定赋值、且块前已有值"的名字才进参数表。

同一个工具回头复核了已提交的 `_perceive_heads` / `_build_bev`：参数表与
提交版本逐名一致（17 入参 + `_tw`；9 入参 + `locals()` 读的 `rng`），
说明工具现在能复现当时的人工结论。

## 6. 验证

| 项 | 结果 |
| --- | --- |
| `tests/test_planner*.py` + `test_planning*.py` | 50 passed |
| 模块级拆分后（grid_search / speed_limit / edge_correction） | 每次搬迁提交都复跑 50 项 planner + 208 项离线 + T16 |
| `tests/test_fsd_drive_pipeline.py` | 36 passed（假连接跑真实驾驶循环） |
| fsd_stack 相关 15 个测试文件 | 314 passed |
| `test_auto_truth_export` / `test_shadow_state` / `test_drive_scene_type` / `test_fsd_drive_helpers` / `test_fsd_wall_cap` 等 8 个文件 | 161 passed |
| `scripts/m5_offline_validate.py` | 208 项 `ALL PASS` |
| `scripts/check_t16_regression.py` | 7 组 `PASS` |
| `scripts/m5_debt_meter.py --check` | `OK - 没有新增债务` |
| `scripts/check_commit_scope.py --last 1` | 每个提交单模块 |

源码契约测试没有被改弱：`test_auto_truth_export.py` 两条 `read_text()`
断言、`test_controlled_scenes.py` 两条 `fsd_stack.py` 文本断言都原样通过，
没有为了过测试放宽任何一条。

## 7. 模块级拆分（第 3 阶段）

`planner/core.py` 从 2155 行降到 1535 行，拆出三个模块，都是"函数原样搬走、
依赖改成显式入参"：

| 新模块 | 行数 | 内容 | 依赖注入方式 |
| --- | --- | --- | --- |
| `grid_search.py` | 275 | `_GridFrame`、`grid_occupancy`、`grid_astar` | 路侧墙策略以 callable 注入，右偏代价传 `right_bias` |
| `speed_limit.py` | 210 | `plan_speed`（原 `LocalPlanner.speed` 的 179 行判定） | 曲率/障碍判定全用入参；3 个诊断量随结果返回 |
| `edge_correction.py` | 266 | `map_legal_lane`、`boundary_path_offset`、`right_offset_path`、`edge_clear`、`single_edge_route_dev`、`sensor_nav_deviation` | 六个纯几何；`right_offset_path` 收 `right_offset` / `right_ramp_m` |

三个模块都不 import `LocalPlanner`，因此没有循环依赖。策略仍留在
`core.py`：`_side_has_roadside_wall`、`_safe_right_offset`、
`_safe_lateral_offset`、`_apply_*`、`deform`。

`_right_offset_path` 在 `core.py` 保留了一个 8 行兼容方法：208 项离线断言
（`m5_offline_validate.py:1378`）和 `m5_route_scan_probe.py` 直接调用它。
没有为了过重构去改验证脚本——门保持原样。

**基线节奏**：债务棘轮的逐文件规则让新文件从 0 起算，所以每个模块都是
两个提交——先 `scripts/debt_baseline.json` 登记拆分后的精确计量，再搬迁。
三步的基线提交分别是 `290b015`、`be503cf`、`9924bea`，搬迁提交是
`ccb76d4`、`b288c4b`、`228c21e`。

## 8. `drive/` 包：18 个纯函数迁出 `fsd_drive.py`（第 1 阶段收尾）

`fsd_drive.py` 6191 → 5658 行，顶层 18 个不依赖会话状态的纯函数搬进新包：

| 模块 | 行数 | 函数 |
| --- | --- | --- |
| `drive/geometry.py` | 242 | `_trim_backtrack`、`_path_errors_steer_frame`、`_ref_bearing`、`_path_radius_m`、`_path_curvature_ff`、`_snap_heading`、`_climb_clearance_ok` |
| `drive/scene.py` | 53 | `_save_probe_frame`、`_scenario_road_reference` |
| `drive/telemetry.py` | 246 | `_perception_age_s`、`_sensor_snapshot_age`、`consumed_from_head_sched`、`vis_should_write`、`substep_digest`、`watchdog_verdict`、`build_fsd_shadow_provenance` |
| `drive/control.py` | 57 | `final_target_speed`、`_final_stop_controls` |

函数体逐字未改（与搬迁前 AST 逐函数比对，`args` 与 `body` 一致）。搬走的
函数之间没有互相调用，也没有调用留在原处的函数，因此不存在"包内调用绕过
`fd.*` 补丁"的路径。

### 8.1 三个函数故意留下

| 函数 | 计量 | 留下的原因 |
| --- | --- | --- |
| `_unit_dir2` | 1 个 `except Exception` | 债务棘轮比较**全库总量** |
| `resolve_provenance_env` | 1 个 `except Exception` | 同上 |
| `_spawn_traffic` | 2 个 `except Exception`、1 个静默异常、3 个 `print` | 同上 |

"新包先落地、源定义后删除"的两步走法，在中间那个提交上会让这些计量同时
存在于两个文件里，总量上升 → `--check` 失败。把基线总量改大等于放水，
所以这三处留在原地，等它们自身的异常/打印清理后再搬。

### 8.2 三个提交而不是两个

目的地 `beamng_autopilot/drive` 和源文件 `beamng_autopilot/fsd_drive.py`
在提交纪律里是两个模块，不能把"新增包 + 删源定义"放进同一个提交：

| 提交 | 模块 | 内容 |
| --- | --- | --- |
| `6dda034` | `scripts` | 基线登记 5 个新文件（文件尚不存在，预登记，总量不变） |
| `047dff0` | `beamng_autopilot/drive` | 新包落地；全库没有任何地方 import 它，行为不变 |
| `5aced6f` | `beamng_autopilot/fsd_drive.py` | 顶部 import 四个模块，删除 18 个定义（−548 / +15 行） |

`_final_stop_controls` 被 `tests/test_fsd_drive_pipeline.py:354` 用
`monkeypatch.setattr(fd, ...)` 替换。它现在是 `fsd_drive` 的模块级导入名，
`fd.<name>` 仍是同一个对象，调用点也仍在 `fsd_drive` 内查全局名，补丁照常
生效（36 项 pipeline 测试通过）。

### 8.3 验证

| 项 | 结果 |
| --- | --- |
| 18 个函数与搬迁前 AST 一致 | 全部一致 |
| `tests/test_fsd_drive_pipeline.py` | 36 passed |
| 依赖 `fsd_stack` 的 16 个测试文件 | 376 passed |
| 控制/终点/入口等 11 个测试文件 | 336 passed |
| `scripts/m5_offline_validate.py` | 208 项 `ALL PASS` |
| `scripts/check_t16_regression.py` | 7 组 `PASS` |
| `scripts/m5_debt_meter.py --check` | `OK - 没有新增债务`（331 / 58 / 169 不变） |
| `scripts/check_commit_scope.py --last 3` | 3 个提交各自单模块 |

## 9. `lane/reference.py`：select_lane_reference 374 → 177

按"信任顺序"的五个阶段拆开，函数体逐字搬移，只加 docstring 和 return：

| 新函数 | 行数 | 职责 | 返回 |
| --- | --- | --- | --- |
| `_seed_sensor_lane` | 22 | 传感器中心 +（仅双侧）硬边界 | 5 元组 |
| `_build_map_lane` | 13 | 惰性导入并构造地图先验车道；失败降级为 `None` | 1 值 |
| `_gate_lane_candidate` | 57 | heading/corner/side 门；拒绝时中心与边界一起丢弃 | 8 元组 |
| `_map_prior_reference` | 75 | `map` / `auto` / `sensor` 三种模式的车道选择 | 6 元组 |
| `_strict_perception_reference` | 115 | strict 感知链：单边漆线 → 分隔线 → 路面边界 → 走廊回退 | 9 元组 |

主函数保留最后的组装（BEV 回退、边界发布判定、几何门、`LaneReference`
构造）。这一段读 18 个状态量；抽出去会变成 20 参数函数，正是 §10 说的
"把复杂度换个地方"，所以留在原地。

### 9.1 状态传递的边界

- `gate_meta` 仍按原语义**原地可变**：门函数返回 verdict 的 dict，strict
  函数往里写 `lane_drivable`，最后交给 `_reference_meta`。
- `_divider` / `_divider_dbg` 在 strict 路径上由 helper 初始化并返回；非
  strict 路径由调用方初始化 `None` / `{}`。两条路径都保证尾部读到值。
- `map_lane` 在 strict 分支可能被清空（发布 sensor/paved 时），所以它既进
  又出；`lane_left/right/width` 与 `sensor_paired` 同理。
- `_build_map_lane` 把原来的
  `map_lane = ...; except: map_lane = None; warn(...)` 改成
  `return ...; except: warn(...); return None`，语义相同（异常分支原本也
  不会再读该局部量）。

### 9.2 参数表怎么来的

对 1005-1097 / 1101-1159 / 1167-1265 三段跑确定赋值分析（§5 的
`logs/_block_dataflow.py`），得到：第一段 0 个外部局部量；第二段 7 个
既进又出；第三段 12 个，其中 `map_lane` 不带进就会在“发布 sensor/paved”
路径上 `UnboundLocalError`。按分析结果写签名后，又对每个新函数做了一次
"读前必写"检查，未发现遗漏。

### 9.3 验证

| 项 | 结果 |
| --- | --- |
| lane / planner 13 个测试文件 | 254 passed |
| 依赖 `fsd_stack` 的 14 个文件 + pipeline | 332 passed |
| `scripts/m5_offline_validate.py` | 329 项 `ALL PASS` |
| `scripts/check_t16_regression.py` | 7 组 `PASS` |
| `scripts/m5_debt_meter.py --check` | `OK`（`reference.py` 最长函数 374 → 177） |
| `scripts/check_commit_scope.py --last 1` | 单模块 |

## 10. `fsd_drive.py`：_prewarm_and_place 324 → 100

| 新方法 | 行数 | 职责 |
| --- | --- | --- |
| `_save_probe_tick` | 28 | 按 `--pairing-probe-frames-dir` 保存 live 帧（只读） |
| `_write_pairing_probe` | 31 | 追加配对探针记录（研究臂，默认关） |
| `_print_placement_diag` | 41 | 每 20 tick 的放置诊断行 |
| `_place_ego` | 43 | 居中检查 + 漆线目标/对齐需求；`True` = 已居中 |
| `_apply_alignment` | 87 | 保持 / 传送 / 等待四种处置 |
| `_prewarm_outcome` | 53 | 日志、墙钟优先、释放刹车或中止 |

主循环保留状态机本身：两次墙钟检查、单帧 tick 失败容错、放置超时与
strict 模式"停车继续刷新感知"的契约。

### 10.1 为什么新加了 5 个测试

原以为 pipeline 测试覆盖这个方法，实际 `tests/test_fsd_drive_pipeline.py:215`
把 `_prewarm_and_place` 整体 `monkeypatch` 掉了——它测的是调用方，不是方法体。
所以新增 `tests/test_fsd_prewarm_place.py`（5 项，假连接 + 假 stack）：居中
放行、未放置中止、`--allow-unplaced`、墙钟码 3、两个探针输出落盘。

### 10.2 边界

- 探针保存调用点仍是 `if _pw_out is not None:`：第一轮循环 `_pw_state` 尚未
  绑定，原代码靠 `_pw_out is None` 跳过；抽成方法后参数在调用点求值，必须
  保留这个守卫。
- `_prewarm_outcome` 里的 `strict_sensor` 是**重新计算**的（原代码 1859-1861
  也有一次重复计算），没有把外层 `_strict_sensor` 传进去，避免改变 strict
  判据的读取时机。
- 传送分支里的 `_pw_teleported = True` 是原本就没有读者的死赋值，原样保留。

### 10.3 验证

| 项 | 结果 |
| --- | --- |
| 新增 `tests/test_fsd_prewarm_place.py` | 5 passed |
| drive / pipeline / 契约 9 个文件 | 324 passed |
| 依赖 `fsd_stack` 的 13 个文件 | 296 passed |
| `scripts/m5_offline_validate.py` | `ALL PASS` |
| `scripts/check_t16_regression.py` | 7 组 `PASS` |
| `scripts/m5_debt_meter.py --check` | `OK` |
| `scripts/check_commit_scope.py --last 1` | 单模块（tests 随模块走） |

## 11. `vision/heads/semantic.py`：SemanticHead.run 350 → 28

| 新方法 | 行数 | 职责 |
| --- | --- | --- |
| `_predict_masks` | 55 | 分割模型推理 + 像素级后处理，返回 `(road, line, probs, ok, model)` |
| `_fuse_yellow` | 24 | HSV 黄色先验并入学习掩码，返回 `(line, raw_line, prior)` |
| `_gate_probabilities` | 44 | 平铺 / 分区概率门控 |
| `_fuse_evidence` | 45 | 时序证据融合（仅前主相机） |
| `_detect_markings` | 91 | 世界坐标标线提取（学习掩码 + 经典 CV） |
| `_classify_markings` | 69 | 标线类别判定与路侧伪影剔除 |
| `_finalize_markings` | 29 | 可选最终合并与横向范围裁剪 |

`run` 只剩阶段编排、`out.masks` 落盘与 `semantic_ms["total"]` 收尾。阶段计时
`stage_ms` 仍是同一个 dict 实例，逐层传下去原地写，读端（`out.meta`）看到的
仍是那一份。

### 11.1 边界

- `run` 里原本在分割推理前初始化的 `markings = []` 移到了 `_detect_markings`
  开头；它在原代码中第一次被读取也只在标线段，语义不变。
- `seg` / `prob_maps` 的 `None` 初始化顺序调换了一位（两者都在使用前赋值），
  不影响判据。
- `line_pixels_added`、三个 `out.masks` 赋值留在 `run`，因为它们依赖
  `raw_line` 与最终 `line` 两个阶段的产物，放进任何一个 helper 都会把
  "中间量"变成新的返回值。
- 语句级比对：把 7 个 helper 的 body 顺序拼接后与 HEAD 的 `run` 做归一化
  （`_prob_maps`→`prob_maps`、`_yellow_prior`→`yellow_prior`）AST 语句 diff，
  差异只有 docstring、新增 `return`、上述两处搬移和 `run` 的调用序列。

### 11.2 验证

| 项 | 结果 |
| --- | --- |
| semantic 契约测试（`test_semantic_line_pipeline` + `test_yellow_semantic_head`） | 44 passed |
| vision / marking / lane / prewarm 相关 12 个文件 | 240 passed |
| `scripts/m5_offline_validate.py` | `ALL PASS` |
| `scripts/check_t16_regression.py` | 7 组 `PASS` |
| `scripts/m5_debt_meter.py --check` | `OK`（本文件最长 91 行） |
| `scripts/check_commit_scope.py --last 1` | 单模块 |

## 12. 未完成项（下一阶段）

`run()` 仍有 2497 行，其中驾驶主循环主体约 2200 行。剩下的都是细粒度、
共享约 370 个每 tick 临时变量的语句；继续按"参数进、返回值出"拆会退化成
几十个参数的函数——那不是轻量化，是把复杂度换个地方。

正确做法是一次**状态对象重构**：

1. 定义 `TickState`（dataclass），把跨 tick 持久的量收进去
   （`prev_steer`、`substeps`、`stuck_t`、`climb_t`、`hist` 等）；
2. 每 tick 的临时量留在方法内，不进对象；
3. 按阶段拆成 `_tick_perception` / `_tick_arbiter` / `_tick_lateral` /
   `_tick_longitudinal` / `_tick_telemetry`；
4. 每一步都用 `test_fsd_drive_pipeline.py` 的 36 项 + T16 `drive` 组验收。

这一步风险显著高于已完成的拆分（要改约 2000 行的变量解析），必须有 live
复跑预算，不能只靠离线 fixture。**建议单独立项，不要和功能改动的批次混在一起。**

`drive/` 里留下的 `_unit_dir2` / `resolve_provenance_env` / `_spawn_traffic`
是等债务清理后再搬的小件，不在下表。

其余候选：

| 函数 | 行数 | 备注 |
| --- | --- | --- |
| `autopilot.py::_control_tick` | 1192 | 旧控制环；除 `test_head_trace` 外几乎无直接测试，**需要 live 预算** |

到此为止，**不依赖 live 预算的大函数已经拆完**：`planner.plan`、`fsd_stack.tick`、
`lane.reference.select_lane_reference`、`SemanticHead.run` 都是纯离线可验收的
单元；剩下的两个（`run()` 主循环、`_control_tick`）要么需要状态对象重构，
要么只有 live 场景才能覆盖真实分支。

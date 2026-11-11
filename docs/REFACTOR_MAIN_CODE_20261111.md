# 主代码拆分轻量化记录（2026-11-11）

> 目标：把两个最大的代码单元拆成可读、可测的方法，**不改行为**。
> 全部改动都是"同一语句、同一顺序、同一判据"，只是换了所在函数；
> 唯一的语义变换是 `sys.exc_info()` / `locals().get()` 两处作用域修正，
> 已在提交说明里单独记录。

## 1. 度量前后

| 文件 | 指标 | 拆分前 | 拆分后 | 变化 |
| --- | --- | --- | --- | --- |
| `beamng_autopilot/planner/core.py` | `LocalPlanner.plan` | 646 行 | **225 行** | −421（−65%） |
| | 该文件最长函数 | 646 行 | **237 行**（`_grid_path`，未改） | −409 |
| `beamng_autopilot/fsd_drive.py` | `FSDriveSession.run` | 3433 行 | **2636 行** | −797（−23%） |
| | 该文件最长函数 | 3433 行 | **2636 行** | −797 |
| 全库 | 最长函数（债务棘轮分母） | 3433 行 | **2636 行** | −797（−23%） |
| 全库 | `except_exception` / `silent_except` / `prints` | 331 / 58 / 169 | 331 / 58 / 169 | **不变** |

债务棘轮：`m5_debt_meter.py --check` → `RESULT: OK - 没有新增债务`。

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

## 3. `fsd_drive.py`：run() 3433 → 2636

| 新方法 | 行数 | 职责 | 风险类别 |
| --- | --- | --- | --- |
| `_build_telemetry_row` | 648 | 单条遥测行（266 个键） | 只序列化、不做判定 |
| `_apply_control_substeps` | 150 | tick 间控制子步 | 不规划、不见新证据，只用已缓存场景 |
| `_emit_run_summary` | 90 | 行驶后计数打印 | 只读 `hist` |
| `_finalize_session` | 102 | `finally` 收尾 | 每步独立 try/except 原样保留 |

### 3.1 三处必须说明的语义变换

1. `_finalize_session` 里的 `sys.exc_info()` 改为**调用点快照**后传入。
   在方法内部取到的是方法自己的栈帧，原实现依赖"在 `finally` 里直接调用"
   的作用域，抽出去后必须显式传递。
2. 同处的 `locals().get("watchdog_lost")` / `locals().get("fwd_gear")` 改为
   显式参数（`None` / `False` 默认），否则 `locals()` 指向新方法。
3. `_build_telemetry_row` 用 `ns=locals()` 传入帧，并在方法入口显式绑定
   105 个名字。缺名会在边界处立刻 `KeyError`，而不是像裸 `locals()` 那样
   静默写出缺键的遥测行。

### 3.2 源码契约测试没有被改弱

`tests/test_auto_truth_export.py` 有两条用 `read_text()` 检查源码文本的
测试（`_vis_index` 入口初始化、`close_started_game(_pids_before, ...`）。
这次重构**保留原局部变量名**，因此两条测试原样通过——没有为了过测试去
放宽断言。

## 4. 验证

| 项 | 结果 |
| --- | --- |
| `tests/test_planner*.py` + `test_planning*.py` | 50 passed |
| `tests/test_fsd_drive_pipeline.py` | 31 passed（假连接跑真实驾驶循环） |
| `test_fsd_drive_helpers` / `test_fsd_wall_cap` / `test_shadow_state` / `test_drive_scene_type` / `test_auto_truth_export` / `test_benchmark_manifest` / `test_reference_stability` / `test_lane_geometry_check` | 全过 |
| `scripts/m5_offline_validate.py` | 208 项 `ALL PASS` |
| `scripts/check_t16_regression.py` | 7 组 `PASS` |
| `scripts/m5_debt_meter.py --check` | `OK - 没有新增债务` |
| `scripts/check_commit_scope.py` | 每个提交单模块 |

## 5. 未完成项（下一阶段）

`run()` 的 2636 行里，**驾驶主循环主体**仍是单个 `while`，约 2400 行。
它的 230 条顶层语句共享约 370 个每 tick 临时变量，继续按"参数进、返回值出"
拆会退化成几十个参数的函数——那不是轻量化，是把复杂度换个地方。

正确做法是一次**状态对象重构**：

1. 定义 `TickState`（dataclass），把跨 tick 持久的量收进去
   （`prev_steer`、`substeps`、`stuck_t`、`climb_t`、`hist` 等）；
2. 每 tick 的临时量留在方法内，不进对象；
3. 按阶段拆成 `_tick_perception` / `_tick_arbiter` / `_tick_lateral` /
   `_tick_longitudinal` / `_tick_telemetry`；
4. 每一步都用 `test_fsd_drive_pipeline.py` 的 31 项 + T16 `drive` 组验收。

这一步风险显著高于本次（要改约 2000 行的变量解析），必须有 live 复跑
预算，不能只靠离线 fixture。**建议单独立项，不要和功能改动的批次混在一起。**

同类的下一个目标：`fsd_stack.py::FSDStack.tick`（1378 行）、
`autopilot.py::AutopilotSession._control_tick`（1192 行）、
`planner/core.py::LocalPlanner._grid_path`（237 行，纯算法，风险最低）。

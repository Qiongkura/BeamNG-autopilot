# AGENTS.md

## 项目定位

基于 BeamNG.drive + BeamNGpy 的自动驾驶研究项目。当前路线是先做分层（感知 / 决策 / 控制），再升级端到端模仿学习与图像 RL。

`README.md` 是当前权威说明，改动前先读它，并顺着相关里程碑（M1-M6）理解上下文。

## 开发前提（Tech-first）

1. 优先基于 BeamNG.tech 开发：感知以真传感器（Camera / LiDAR）与 annotation 像素真值为准，学习数据从 Tech 采集。
2. Steam 兼容路径（窗口截屏、Lua 射线、经典 CV 回退、YOLO 2D 反投影）只保底不坏：不为其新增功能、不做优化，统一留给后期下放适配。
3. 涉及真实游戏的改动默认用 Tech 验证（`--runtime tech`）；纯逻辑改动跑离线回归（pytest + `m5_offline_validate.py`）。

## 目录职责

- `beamng_autopilot/`：可复用库。核心模块包括 `config`、`connector`、`perception`、`planner`、`lane`、`control/`、`vision/`。
- `scripts/`：按里程碑拆分的入口脚本、探针与测试。脚本保持薄，业务逻辑尽量放库。
- `tests/`：pytest 纯逻辑回归（不依赖游戏），覆盖 traffic / planner / perception / lane 等库模块。
- `data/`：轨迹等数据；只提交 `data/track_smallgrid.npz` 这个样例。
- `logs/`：运行产物、遥测、训练输出，全部 gitignore，不提交。
- `weights/`、`.yolo/`：模型与 YOLO 配置，属于运行时产物，不提交。

## 铁律（不可违反）

**禁止「导航线/地图线 + 固定偏移」作为横向定位逻辑**。横向参考（车应该处在
车道内的哪个横向位置、压没压线、终点停在哪）只能来自感知 —— 语义分割 / 漆画线
投影 / 可行驶边界等传感器输出（如 `painted_line_lane_center`：标线右侧
`lane_half_m` = 本车道中心）。以下写法一律禁止：

- 用导航路线中心线、地图车道中心线 + 固定偏移（`RIGHT_OFFSET_M`、
  `SNAP_LANE_OFFSET_M`、`route + 2.0m` 等同类常量/表达式）做横向落点、
  转向参考或压线判定；
- 感知不可用时回退到地图/导航线做横向兜底。

感知不可用时的合法降级只有：刹停、保持当前航向直行、落到路面安全点。

旧 M5 规则驾驶（`LocalPlanner` / `m5_autopilot` 的 `right_offset`）是唯一例外，
仅作兼容兜底保留，FSD 栈及其入口（`m5_fsd_drive`、`m5_shadow_drive`）不得使用或
重新引入同类逻辑；新代码不得新增任何"导航线/地图线 + 偏移"常量。横向逻辑是否合规
以此为准：能否用感知指标（如 `line_lat`）回答"车相对感知标线在哪一侧"，而不是
相对导航中线/偏移。

## 驾驶约束（用户硬性要求，优先级高于便利性）

1. **右侧边界的信任顺序：标线 >> 路面边界 = 护墙 = 围栏。**
   有漆线时必须用漆线；没有漆线时才允许用道路外沿（铺装路缘 / 护栏 / 围栏）。
   这一档的每个来源都必须是**真的被感知到**的，不允许用"疑似"或推断值凑。
2. **有铺装路面时，土肩不得算作道路。** 车必须待在铺装面上；路面掩码里的
   非铺装地面要被剔除（见 `vision.segmentation.strip_soil_from_road`）。
3. **只有当路线本身就是土路（没有铺装）时，土才算路面。** 这两种情况由
   "掩码里铺装占比"区分，不要用单一全局规则。
4. **没有标线时要让车保持在道路右侧**（右行）。若这一档的边界来源不可信
   （既无标线、又无护栏/围栏、路面边界也测不准），合法行为是 fail-closed
   停车，**不是**拿一个猜测的边界去开。
5. **strict FSD 绝不倒车、绝不压线。** `ReverseManeuver` 在 strict 下必须
   `enabled=False`；车身已经压线时只允许"收敛回车道"的缓行（见
   `body_lane_cross_recovery`），不允许为了找路倒车或横向漂移。
6. **实车演示必须带导航路线**（`--goal X Y`）。没有路线时地图路缘守卫失效、
   速度被压到 1 m/s，车会沿感知车道漂出去——这不是"掉线"，是配置错误。

## 提交纪律（用户多次强调）

一个提交 = **一个模块的完整改动（含它的测试）**：

- 模块边界：`beamng_autopilot/<子包或顶层模块>`、`scripts/`、`tests/`、`docs/`、
  `AGENTS.md` 各自独立。
- **不要把两个模块混进一个提交**（例如 `safety_monitor.py` + `fsd_drive.py`）；
  需要一起改时，先确认它们是否属于同一个模块，不是就拆开。
- **也不要按文件/微步骤拆成一堆细碎提交**：同一模块的同一次改动写清动机、
  证据与验证结果，一次提交完。
- 一次改动天然跨模块时（例如"加辅助函数 → 判定 → 结论"），拆成有序的多个
  提交，但**每个提交必须自身可编译、`pytest tests/` 可通过**：先提交纯新增
  （辅助函数 + 单测），再提交接线，最后提交行为变更。做不到就说明改动本身
  应该重新设计。
- 推送前自查：`.venv\Scripts\python.exe scripts\check_commit_scope.py`
  （检查 `@{u}..HEAD`，也可 `--last N`）；发现混模块就先重做再推。


## 汇报格式（评审硬性要求，每轮必填）

每一项结论都按这条链写：

> 原假设 → 是否真正激活 → 可复现输入 → 实测结果 → 支持/推翻的结论 → 未知与下一步

并且必须附下面八项，**不能只写"全绿"**：

1. commit / config / run 清单，及无控制权冲突的证据；
2. 测量覆盖率、缺列情况、UNKNOWN 数量；
3. 强制刷新触发与实际新源结果被消费的证据；
4. 几何正反例与最终控制链证据；
5. 路面门真阳性、漏检与误停；
6. 性能分解与 deadline 违反情况；
7. 碰撞、压线、出铺装，以及按原因分类的停车时长；
8. 通过项、失败项、尚未测试项。

完整原文与出处见 `docs/REPORT_FORMAT.md`。本轮最小成功标准不是跑得更远，
而是：能解释数据如何进入控制；能用确定性例子区分"有空隙"和"可安全执行"；
能证明硬约束最终生效；能说清性能瓶颈与横向感知仍缺什么。


## 关键约定

1. 复用优先。已有 `PurePursuit`、`SpeedController`、`LocalPlanner`、`LaneTracker`、`VisionDetector`、`BeamNGConnector`、`ControlBridge` 等组件，先搜索再实现，不要重复造轮子。
2. 新增能力放进 `beamng_autopilot/`，入口脚本放进 `scripts/`。脚本只负责参数解析、组装与运行流程。
3. 常量就近放在模块顶部，或放到 `beamng_autopilot/config.py`。路径统一用 `PROJECT_ROOT`、`DATA_DIR`、`LOGS_DIR`，不硬编码机器绝对路径。
4. 与 BeamNG 的通信集中在 `connector`、`watchdog`、`control` 相关模块，不在业务循环里散落 Lua 字符串。
5. GUI 与 autopilot 的进程间命令走 `ControlBridge`（`logs/autopilot_ctl.json`），实时遥测走 `logs/telemetry/live.json`；不要另起一套文件协议。
6. 不修改运行时生成物：`logs/`、`weights/`、`.yolo/`、`probe_out.txt`、`probe_route.json` 等。
7. Python 3.10，模块开头使用 `from __future__ import annotations`。保持现有命名、注释与换行风格，不顺手格式化无关文件。
8. 工作区已有未提交改动时，把它们当作用户工作：先读再改，不还原、不覆盖无关修改。
11. **测量纪律（2026-09-25 实测）：不要把回归门/其它 CPU 重活与实验并发跑。**
    本机时延测量会被污染两次实测：并发跑 5 分钟回归时同一 checkpoint 的
    `p95` = 158.26 ms（安静时 13.86 ms）；5 seed 实验里两次重复都是 46–149 ms
    （正常 8–14 ms）。要测时延就单独跑，并把重复测量的**较小值**进硬门
    （`rounds` 已按此协议记录 `timing_repeats`）。`road_iou` 这类确定性像素统计
    不受影响，但任何单次 p95 都不能当模型属性。
9. **shell 约定（用户 2026-09-24 指定）：本项目用 PowerShell 7 工作**。`pwsh` 装在本机用户目录
   `C:\Users\Administrator\AppData\Local\Programs\PowerShell\7.6.6\pwsh.exe`（免管理员、zip 版，删目录即卸载；
   已加入用户级 PATH，所以 `pwsh` 可直接解析）。调用方式：多行命令一律写成 `.ps1` 后用
   `pwsh -NoProfile -ExecutionPolicy Bypass -File <脚本>`（避免嵌套引号），单行才用 `-Command`；
   每次调用先设 `[Console]::OutputEncoding = [Text.Encoding]::UTF8`，否则中文输出乱码。
   不再手写 bash 管道做项目工作。**markdown 代码块一律用 ```pwsh 标签**（2026-09-24 已全仓替换，
   只改标签不动命令原文）。
   可复用的 PowerShell 入口放 `scripts\`（例如 `dev_validate.ps1`），**不要**把承重脚本留在
   `.workbuddy-ai/`：那是 gitignore 的临时区，文档指向它等于给出跑不通的命令。
10. **命令范围纪律（2026-09-24 事件后新增）**：不做宽范围递归扫描——`du`/`grep -r` 的根不得是仓库根、
    `logs/` 或用户主目录；需要大小时只量点名的单个目录，或改用 `robocopy /l /nfl /ndl /njh /bytes /e` 枚举。
   长命令被取消或中断后，**立即枚举并结束孤儿子进程**（Windows 下取消只杀外层 shell，`du.exe` 之类会继续跑）。

## 改动流程

1. 先读：README、受影响模块、调用链和相似脚本。
2. 再方案：说明要改哪些文件、复用哪些组件、数据怎么流动、影响哪些现有功能、如何验证。
3. 后实现：保持最小 diff，不夹带无关重构。
4. 验证：纯逻辑改动至少跑 `pytest tests/` 与 `scripts/m5_offline_validate.py`；涉及真实游戏的改动默认用 Tech（`--runtime tech`）验证对应探针或测试，Steam 路径只需确认不回归。
5. 收尾：报告实际改动与验证结果，不假装没跑过的测试通过。
6. 提交按模块拆分：一个模块（beamng_autopilot 子包 / scripts / tests / docs 等）一个提交，禁止攒一堆细碎提交或把所有模块混进一个提交；推送前按此自查。
7. **送审回执（强制）**：每轮收尾必须用一行说明本轮送审状态，`已送审` 或 `未送审` 都要写，并给出结论或原因：
   - 已送审且评审员回了实质意见 → 转述结论；
   - 已送审但评审员回 `NO_ACTION`（"没问题"）→ 写 `已送审，Antigravity 结论：NO_ACTION（<理由>）`；
   - 未送审 → 写清为什么（未触发门槛 / 桥接不可用 / 已显式关闭）。

   原因：`stop-bridge.mjs` 对 `NO_ACTION` 是**静默丢弃**的（`stop-bridge.mjs:250-253`），
   所以"审了没问题"和"根本没审"在用户侧看起来完全一样。用户明确要求
   **只在有实质意见时才显示内容，但每轮必须能看出审过没有**——插件侧保持静默，
   回执由这一条保证。可查证据：插件数据目录下的 `hook.log`（是否有
   `forwarded ok`）与 `state.json` 的 `lastReview.text`。

   实测背景（2026-11-27）：18 次转发里 8 次是 `NO_ACTION`，当天 5 次自动
   转发只有 1 次（手动 `[[review]]` 触发的那次）拿到 1804 字实质意见。
   用户因此质疑"自动插件有什么用"——不是没送审，是送了但看不出。

## 常用验证

- 纯逻辑回归（不需要游戏）：`.venv\Scripts\python.exe -m pytest tests/ -q`
- 深度离线回归（不需要游戏）：`.venv\Scripts\python.exe scripts\m5_offline_validate.py`
- 上面两条的 PowerShell 7 一键版（推荐，跑完给 RESULT）：`pwsh -NoProfile -ExecutionPolicy Bypass -File scripts\dev_validate.ps1`
- 端到端（需要 Tech 游戏）：`.venv\Scripts\python.exe scripts\m5_e2e_test.py --attach --runtime tech`
- 真实驾驶（需要 Tech 游戏）：`.venv\Scripts\python.exe scripts\m5_drive_test.py --runtime tech --speed 6 --run 10`
- GUI 冒烟：`.venv\Scripts\python.exe scripts\m5_gui_smoke.py`
- 分割模型评估矩阵（像素/性能，可多个 checkpoint 同一批输入）：
  `.venv\Scripts\python.exe scripts\m5_seg_eval_matrix.py --model 名字=权重 --runs <冻结集目录> --json <报告>`
- 数据集准入审计（逐通道覆盖 + 泄漏 + 内容重复）：`.venv\Scripts\python.exe scripts\m5_seg_dataset_audit.py --runs <帧目录> --digest-scan`
- checkpoint 逐位比较（续训是否等价）：`.venv\Scripts\python.exe scripts\m5_seg_checkpoint_diff.py --a <A> --b <B> --atol 0`

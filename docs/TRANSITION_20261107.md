# AI 转接文档（2026-11-07）

> 交接对象：接手本项目的下一个 AI。
> 本文档是**唯一权威入口**，读完即可安全动手；引用的事实全部有文件/命令可核对。
> 阅读顺序：§1 纪束 → §2 环境 → §3 现状 → §6 阻塞 → §10 下一步。

---

## 1. 纪束（先读，违反=事故）

来源：`AGENTS.md` + 用户多次强调。**没有例外。**

1. **不降门**：评测门限不因结果调整；不因"接近门槛"而采纳。
2. **不消费最终集**：留出集/最终集不得进入训练或调参。
3. **不新增人工标注**。
4. **不晋级模型**：未过预注册门槛的 checkpoint 不改默认、不发布；部署模型缺失时 fail-closed（感知禁用），**不得静默回退到研究 checkpoint**。
5. **每批实验先预注册**：改协议/改门限/新实验前先写 `docs/T16_*_PREREG_*.md`，冻结后再跑；修订案（A1/A2…）写进原文档。
6. **一个模块一个提交**：`scripts/check_commit_scope.py` 必须过（模块=beamng_autopilot/<子包>、scripts、tests、docs、顶层文件；tests 可随被测模块）。
7. **技术债棘轮**：`scripts/m5_debt_meter.py --check` 必须过（except_exception / silent_except / prints / max_func_lines 不得超基线）；基线更新必须单独提交并注明理由，**不得用 wrapper 绕过计数**（曾被抓：`_log_drive` 用 sys.stdout.write 躲 print 计数，已回退）。
8. **probe/诊断输出绝不进训练池**。
9. **失败/隔离证据保留**：不得删除失败日志、quarantine、UNKNOWN 记录。
10. **感知铁律**：FSD 入口不得用"地图线+偏移"做横向参考（`--allow-legacy-map-lane` 除外，且不算合规运行）。
11. **不动运行时产物**：训练产物、遥测、证据归档不被提交或清理。
12. **报告必须如实**：测试失败就报失败；没跑过模拟器就不说"已复现"；UNKNOWN 不是 PASS。

## 2. 环境与入口

| 项 | 值 |
| --- | --- |
| 仓库 | `I:\projects\beamng-autopilot`，分支 `fix/round3-hardening-20260921`，HEAD `390fe84`，与 origin 同步 |
| Python | `.venv\Scripts\python.exe`（3.10.11；系统 Python 在 `I:\python`，别混用） |
| BeamNG | Tech 0.38.5，home `G:\BeamNG.tech.v0.38.5.0`；RPC 端口 **47000**（2026-11-07 从 64257 迁移，见 §7）；**单实例**（并发=事故） |
| 地图包 | `G:\BeamNG.tech.v0.38.5.0\content\levels\*.zip`（gridmap_v2 / Utah / east / west / italy） |
| shell | 用户要求 **pwsh7**：`pwsh -NoProfile -NonInteractive -Command "..."`；UTF-8 需 `[Console]::OutputEncoding=[Text.Encoding]::UTF8` + `$env:PYTHONIOENCODING='utf-8'` |
| 杀引擎 | `taskkill /PID <pid> /T /F`（GBK 输出，代码里必须 `errors="replace"`）；进程名 `BeamNG.tech.exe` / `BeamNG.tech.x64.exe`（一个会话 7-9 个进程，正常） |
| pytest | 全量 ~10-15 分钟；`-p no:cacheprovider`；**偶发 flaky**（见 §9） |
| git | 一直有 `unable to find all commit-graph files` 警告——无害，但没修过 |

## 3. 项目现状（一句话 + 证据水位）

**一句话**：感知/驾驶链路在 BeamNG 里端到端可跑，GridMap 无标线试车场单场景单次行驶 29.4m；但 **(a) 标线识别的部署默认模型缺失（fail-closed 中），(b) 低照度/雨天 10/12 格不可用，(c) 采集扩池被"右线渲染偏移 0.8m"阻塞在导出真值，(d) 多项采集/评分状态门不足以支撑结论**。

### 3.1 感知（分割+配对）

- 认证池：71 族 / 214 帧 / 4 图（utah 21、east 17、west 31、italy 2），engine_verified。
- 固定 4 折：A=早期 utah、B=后期 utah、C=east+west+italy、W=west。
- 最高水位：`seg_model_v28_ssl{A,B,C,W}`（种子42）+ `v29_ssl2{A,B,C,W}`（种子43）集成，宏平均 **0.539246**（A 0.5048 / B 0.6897 / C 0.4232 / W 0.4312）。
- 集成部署组件已就绪（`EnsembleSegmenter`、D1-D4 过），但**保持显式开关 `--seg-model2`，未默认化**（需 live 审计+用户确认）。
- **部署默认 `logs/m5_seg/seg_model/best.pt` 已灭失**（2026-10-29~11-01 外部删除事件）。现在 `default_model_path()` 返回 None → `Segmenter()` 抛错 → 感知禁用（fail-closed，这是**有意的**）。跑任何要感知的东西必须 `--seg-model logs/m5_seg/seg_model_v28_sslA/best.pt`。
- 训练侧 15 个变量已证伪（lw/epoch/过采样/容量/strip/SSL 轮数/TTA 等），**别再调参**，瓶颈是数据。
- 负结果清单见 `docs/T16_METHODOLOGY_20261104.md` §6。

### 3.2 驾驶（GridMap 试车场）

- 场景：`logs/m5_seg/gridmap_scene.json`（mid 500,500 / dir (0,1) / proving_lane=仅两条橙线、无铺装）。
- 单次行驶 **29.44m / vmax 7.01 / 3 stops / 0 reject=side**（`logs/m5_seg/gridmap_routeref_probe.log`）。仅单场景单次，**不能当稳定能力**。
- 已修的三处驾驶根因（都过了 A/B）：stuck 判定用 `prev_brk`（原始 controller brk 恒 0）；`_climb_clearance_ok` 接受 +inf 净空；`--scenario-json` 用场景 `mid/dir` 生成道路中线 route_ref（否则 strict 侧向门 reject=side）。

### 3.3 条件矩阵（12 格，TOD×天气）

- 旧表 **PASS 2（noon_clear、noon_fog）/ FAIL 10** 已被 §6.4 重核取代：旧产物在新判据下 12/12 UNKNOWN（缺天气读回），且旧 runner 带 goal/1s、多格在放置阶段就失败。
- **2026-11-12 live 重核（预注册静止口径：无 goal、12s、每格 12 tick）**：**PASS 6 / FAIL 6 / UNKNOWN 0**，12/12 TOD 请求与读回一致、12/12 天气读回有效（clear 的 nil 带 `weather_readback_ok=1`）。
  - PASS：dawn_clear、dawn_rain、noon_clear、noon_fog、dusk_clear、night_clear；
  - FAIL：dawn_fog、noon_rain、dusk_rain、dusk_fog、night_rain、night_fog。
  - 证据：`logs/m5_seg/proving_conditions_recheck_v4_20261112/`；结果文档
    `docs/T16_PROVING_GROUND_CONDITIONS_RECHECK_20261112.md`。每格仅 1 轮，**没有方差/稳定率**，不能外推为驾驶能力。
- `cert_line_recall` 的真实含义：**候选横向位置落在 GT ±0.6m 内的 tick 比例**，不是逐像素认证。
- `cert_line_recall` 的真实含义：**候选横向位置落在 GT ±0.6m 内的 tick 比例**，不是逐像素认证。

### 3.4 采集扩池（方向 2，当前主战场）

- 预注册：`docs/T16_PROVING_CAPTURE_PREREG_20261105.md`（门禁冻结：覆盖率≥0.8、投影残差中位≤1px/最大≤2px、漆色≥0.9、环境读回有效）。
- **站点总数是 40**：S1/S2/S3 各 12 格（训练）+ P 站 4 格（留出：noon_clear/noon_rain/dusk_clear/night_clear）。**文档/帮助里写的"36 格"是错的**（已在审查中确认），以 40 为准。
- 已完成 **4/40**：S1 的 dawn_clear(499帧)、dawn_rain(453)、noon_clear(437)、noon_rain(51)。其余 36 格未跑。
- **导出被阻塞**：`m5_proving_export.py` pilot **51/51 帧被拒**——右线渲染位置比构建节点（`probe.built.json`：left 299.1 / right 302.7，宽 0.15m）向外偏约 **0.8m**；左线残差 0.55px、右线中位 10.4px。根因未定（详见 §6.1 与 `docs/T16_PROVING_EXPORT_PILOT_BLOCKER_20261105.md`）。
- **在 A1 对照实验定论前，导出器不得用于训练。**

## 4. 关键文件地图

```
beamng_autopilot/
  fsd_drive.py            # 5700+ 行巨石：FSDriveSession.run ~3400 行（技术债最大项）
                          # 关键点：_counts_as_stuck(675) / _climb_clearance_ok(668) /
                          # _scenario_road_reference(433) / _setup_scenario_and_env(2436) /
                          # drive循环帧保存 _save_probe_frame(419, 调用点在 drive 循环 frames+=1 后)
  lane/pairing.py         # 配对：_best_vision_pair / _resolve_pair_world_geometry /
                          #   BEAMNG_THIN_MERGE(默认关) /
                          #   BEAMNG_PAIR_WIDTH_NEAR(默认关；亦可用
                          #   PairingResearchPolicy.width_near_allow 或
                          #   --pairing-research width_near 显式开启)
  lane/constants.py       # LANE_* 常量（LANE_PAIR_WIDTH_NEAR_M=10）
  lane/reference.py       # _lane_gate_verdict：strict 侧向门（side/corner/heading）
  vision/segmentation.py  # Segmenter/EnsembleSegmenter；default_model_path()=fail-closed；
                          #   BEAMNG_CV_WHITE(默认1)/BEAMNG_CAND_CLAHE/BEAMNG_YELLOW_GATE
  vision/lanes.py         # _mask_to_markings + _component_fill_ok(minAreaRect 斜线修正)
  vision/heads/semantic.py# 逐 tick 感知头（yellow prior 融合、evidence、概率门）
  pinned_weights.json     # 权重清单（无代码消费；joint_default=seg_model/best.pt）
scripts/
  m5_fsd_drive.py         # drive CLI（--scenario-json/--mat-*/--seg-model/--out/--drive-*）
  m5_pairing_probe.py     # 配对探针（场景模式、--save-frames、--drive-seconds、probe.built.json）
  m5_controlled_scenes.py # decal 场景生成器（SCENES/MAP_PROFILES/build_scenario/verify_batch）
  m5_proving_capture.py   # 采集 runner（--run-all 40格、--run-site、capture.json 状态门）
  m5_proving_export.py    # 导出器（实验性，被 §6.1 阻塞）
  m5_proving_conditions.py# 12 格静止条件 runner/评分（--plan/--run/--score）
  m5_debt_meter.py        # 技术债棘轮（scripts/debt_baseline.json）
  check_commit_scope.py   # 单模块提交检查（提交后必跑）
  check_t16_regression.py # T16 回归 7 组（deploy/post_norm/diagnostics/conditions/scene/probe/drive）
  m5_offline_validate.py  # 离线规划/避障回归
  m5_eval_seg.py / m5_train_seg.py  # 评测/训练（--model 必填）
docs/
  ROADMAP_20261104.md     # Phase 0-5 总计划
  T16_HANDOFF_20261104.md # 交接（§6 试车场系列，含 6.1-6.5）
  T16_METHODOLOGY_20261104.md # 方法学金标准
  T16_PROVING_CAPTURE_PREREG_20261105.md  # 扩池预注册（本实验的宪法）
  T16_PROVING_GROUND_CONDITIONS_RESULT_20261105.md  # 12 格结果
  T16_PROVING_EXPORT_PILOT_BLOCKER_20261105.md      # 导出阻塞+A1 修订案
logs/
  m5_seg/proving_capture/<site>/<cell>/   # 采集帧+capture.json+probe.built.json
  m5_seg/proving_sites/                   # 4 个站点 JSON
  m5_seg/proving_pool/                    # 导出（当前 51/51 拒）
  m5_seg/proving_conditions/              # 12 格表
  m5_e2e/shadow_fsd_*.npz                 # 驾驶 shadow episode（rgb/bev/轨迹）
```

## 5. 常用命令

```bash
# 门禁（每次收尾/推送前全跑）
.venv/Scripts/python.exe scripts/m5_debt_meter.py --check
.venv/Scripts/python.exe scripts/check_commit_scope.py            # 或 --last N
.venv/Scripts/python.exe scripts/check_t16_regression.py          # 7 组，~3 分钟
.venv/Scripts/python.exe scripts/m5_offline_validate.py
.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider         # ~10-15 分钟，偶发 flaky

# 试车场驾驶（必须显式 seg-model；proving 三开关）
$env:BEAMNG_CV_WHITE='0'; $env:BEAMNG_LINE_MERGE='0'; $env:BEAMNG_PAIR_WIDTH_NEAR='1'
.venv/Scripts/python.exe scripts/m5_fsd_drive.py --runtime tech --map gridmap_v2 `
  --scenario-json logs/m5_seg/gridmap_scene.json --scenario-line-convention right_lane `
  --scenario-edge-margin 0.6 --mat-white line_yellow_double --mat-yellow line_yellow_double `
  --mat-pave m_road_asphalt_rough_01 --mat-gravel m_dirt_road_gravels `
  --seg-model logs/m5_seg/seg_model_v28_sslA/best.pt --seconds 20 --max-wall-s 150 `
  --out logs/m5_seg/<name>.json

# 采集（扩池）
.venv/Scripts/python.exe scripts/m5_proving_capture.py --build-sites
.venv/Scripts/python.exe scripts/m5_proving_capture.py --run-site --site S1   # 12 格
.venv/Scripts/python.exe scripts/m5_proving_capture.py --run-all              # 40 格

# 条件矩阵
.venv/Scripts/python.exe scripts/m5_proving_conditions.py --plan / --run / --score

# 提交（单模块）
git add <模块文件> [<tests/...>]
.venv/Scripts/python.exe scripts/check_commit_scope.py HEAD~1..HEAD
git push origin HEAD
```

## 6. 当前阻塞清单（按优先级；全部有证据）

### 6.1 [已解除] 右线渲染偏移 ~0.8m，导出真值不可用
- A1 定论（2026-11-07，commit 7a6308c/8fe305d）：右线渲染**固定外偏 -0.85m**、渲染跟随节点；左线对齐（+0.05 ≈ 量化）；只画左线时右走廊 0/1200 命中（无幽灵线）。
- 导出器按结论重写（beb1419）：标签=渲染漆色连通域（世界 δ 归属最近线；厚度 2×p90 折线距离）、built 绑定几何、溯源 SHA-256、stale/quarantine 保留；pilot **1/51 入池**（旧 0/51），门禁零调整。
- 详细证据与产物见 `docs/T16_PROVING_EXPORT_PILOT_BLOCKER_20261105.md`。

### 6.2 [已闭环 1/2/4/5] 导出器/采集状态门不可信（审查确认的缺陷）
审查（2026-11-06）确认的问题，修复前**所有 `status=ok` 都要打折**：
1. ~~capture/probe 不传播子进程失败~~ → attempt 编排按 rc/超时/帧清单/归属判 EVIDENCE_READY（3591c22）；
2. ~~环境门不比较请求 vs 读回时刻、天气无读回~~ → tod 容差比对 + 引擎侧天气读回（3591c22）；
3. ~~重试残留帧计入帧数~~ → attempt 独占目录 + 逐帧 SHA-256 清单核对（3591c22）；
4. ~~INCOMPLETE 格被跳过无法恢复；超时部分输出丢失~~ → 自动重试/`--reclaim`，历史 attempt 全保留（3591c22/ca7fd92）；
5. ~~导出器不读 `probe.built.json`、color 口径、无溯源~~ → 已按 A1 重写（beb1419）。
6. 2026-11-07 深夜补修两处挂死：探针非守护线程卡退出（os._exit）、
   编排侧管道被引擎继承导致 `subprocess.run` 超时后二次 drain 永久挂死
   （输出落 `probe.log` + 超时 `taskkill /T /F` 整树）。S1/dusk_clear
   实跑 EVIDENCE_READY（27/27 帧、无超时、引擎干净）。

### 6.3 [已修 2026-11-11] strict 场景参考线安全边界
- 场景**构建/加载失败**后代码继续运行，且 `_build_route` 仍会从 JSON 生成参考线参与
  strict 侧向门 → 对一条从未加载的路放行（fail-open）。
- 参考线只在初始化生成一次（后10m/前80m），**行驶超出窗口后回退成过自车直线**
  （`local_route` fallback）→ 可能再次 reject=side。
- 修法（本次）：
  1. `_setup_scenario_and_env` 返回场景是否可用，并写入 `_run_record["scenario"]`；
  2. strict + `--scenario-json` 下，场景构建失败或参考线不可用直接抛
     `ScenarioReferenceError`，起步前退出（exit 5，`termination=scenario_reference_unavailable`）；
  3. 参考线前端按 `scene.lines[].nodes` 的实际生成长度裁剪；
  4. 每 tick 检查剩余前向弧长，驶出场景末端即刹停
     （`termination=scenario_reference_exhausted`），不再让 `local_route` 合成直线。
- 已知边界：没有 `scene.lines[].nodes` 的手写最小 JSON 无法从文件推断生成
  长度。已支持可选 `scene.length_m`（`7945131`）：无节点时按声明长度裁剪，
  非法/非正值忽略，有节点仍以节点末端为准；采集 `site_doc` 已声明 50m
  （`abeb61b`）。现有运行时文件 `logs/m5_seg/gridmap_scene.json` 仍无该字段
  （日志产物未动），所以这类老场景在补字段前仍沿用 80m 窗口。
- 验证：`tests/test_fsd_drive_helpers.py` 新增 6 项（裁剪/耗尽/strict 拒绝/失败记录）；
  fsd_drive 相关 115 项、离线 `ALL PASS`、T16 7 组 `PASS`、债务棘轮 `OK`。
  **未做实车复跑**（本次无 live 预算）；离线只证明判据与分支，真实制动距离仍需 live 验证。

### 6.4 [已完成 2026-11-12，live] 条件矩阵可信度重核
- [已完成 2026-11-11，离线] 评分加"请求时刻 vs 读回（容差 60s）"比较；
  不一致 → UNKNOWN（`c3ae332`，`scripts/m5_proving_conditions.py`）。
- [已完成 2026-11-11，离线] 天气加独立读回：`fsd_drive` 环境块在设置后读
  `core_weather.getCurrentWeatherPreset()`，缺失记 None（`410b0e5`）；
  查询失败与 clear 的 nil 用 `weather_readback_ok` 区分（`6ad2073`/
  `5191158`）；评分侧缺读回 → UNKNOWN。
- [已重算] 旧 12 格产物按新判据 **12/12 UNKNOWN**（缺天气读回），旧表
  PASS 2 / FAIL 10 作废为历史结果；旧结果文档已加更正块。
- [已完成 2026-11-12，live] 按预注册静止口径重跑 12 格（无 goal、12s、
  每格 12 tick），写独立目录：
  `logs/m5_seg/proving_conditions_recheck_v4_20261112/`。
  **PASS 6 / FAIL 6 / UNKNOWN 0**；12/12 TOD 请求与读回一致，12/12 天气
  读回有效。结果与判读见
  `docs/T16_PROVING_GROUND_CONDITIONS_RECHECK_20261112.md`。
- 采样修正：探针 `--no-goal` 的 `BooleanOptionalAction` 语义是反的，且
  drive 日志/runner 都不能用管道（否则 BeamNG 继承句柄卡到超时）；修复见
  `4c9be16`、`21c9d07`、`36470d4`。
- **边界**：每格仅 1 轮，无方差/稳定率；静止感知结果不能外推为驾驶能力。
  若要把 6/6 变成稳定结论，需按预注册同配置重复。

### 6.5 [已修 2026-11-06，b268382] 测试隔离
- 全量 pytest 偶发失败：`test_acquire_port_rotates_around_a_busy_port`（端口）、`test_seg_resume::test_resume_equals_uninterrupted_on_the_deterministic_path`（状态残留）；单独跑都过。
- 已修：端口占用改为 `SO_EXCLUSIVEADDRUSE`/关闭 `SO_REUSEADDR` + `listen`；训练子进程
  复制源码树到 tmp（`_isolated_source`），与仓库写入隔离。b268382 连续 3 次全量
  `3595 passed / 0 failed`。

### 6.6 [P2] 其他
- ~~`git commit-graph` 警告未修~~ → 2026-11-11 重建 `.git/objects/info/commit-graphs`
  （旧 chain 指向不存在的 graph），警告消失；
- `logs_paper_archive.tar.gz` 已审计（2026-11-12，只读）：SHA256
  `7ddcdb38…a2a98`，3461 个文件 / 183.5 MB 解压体积，顶层
  `experiments/` 2944、`m5_seg/` 498、`m5_e2e/` 19；无绝对路径/`..`
  条目、无敏感文件名命中。文件仍被 `*.tar.gz` 忽略、未跟踪、未移动。
- `EnsembleSegmenter.last_reset_errors` 无消费方（诊断需主动读；生产路径
  目前不调用 `SemanticHead.reset`，故只有测试直接断言该字段）；
- `fsd_drive.py` 巨石：本次已拆 `drive/` 包 + `_prewarm_and_place`；`run()` 仍需
  `TickState` 状态对象重构，需 live 预算；
- ~~采集格数 40 vs 36 文档错误~~ → `--run-all` 帮助与 `--plan` 均改为 40
  （`--plan` 只列 S1/S2/S3+P，v2 站走 `--run-site`）。

## 7. 环境与代码的坑（踩过一次就别再踩）

- **BeamNG 并发**：上一实例没死透就开下一个 → RPC 挂死。启动前必查进程；超时清理用 `taskkill /T /F`（GBK 输出必须 `errors="replace"`，否则 UnicodeDecodeError）。
- **RPC 端口必须低于 49152**：64257 落进 Hyper-V/WSL/HNS 动态保留段（约 62000-64449，每次开机洗牌），保留期内引擎绑定报 WSAEACCES → tcom 起不来 → 采集全失败（表现为"启动冻结"，实际是控制台在等 GE-Lua> 而日志未刷盘）。现用 47000。
- **探针/子进程输出绝不走管道**：引擎会继承探针的 stdout 句柄，管道模式下父进程超时后二次 drain 等 EOF 会永久挂死；一律 `stdout=文件`，超时按进程树强杀。
- **探针报告落盘后必须 `os._exit(0)`**：beamngpy/相机非守护线程会让解释器卡在退出阶段，编排侧会把成功采集误判超时。
- **pwsh7 输出**：中文需显式 UTF-8（见 §2）；pytest 管道缓冲会让中途看不到输出。
- **heredoc 反斜杠**：Git Bash heredoc 里写 `\n` 会被吞，改 Python 补丁文件或 pwsh。
- **时间**：`set_weather_preset` 是动画，会回写 TOD——固定顺序 weather→sleep(2)→tod，读回留证。
- **pytest 全量**：~10-15 分钟；跑之前想清楚要不要全量（多数时候定向+T16 回归足够）。
- **日志目录被 gitignore**：提交不携带证据；引用结果时给 `logs/...` 路径并确认文件还在（本会话发生过证据目录被删）。

## 8. 模型与数据资产

| 资产 | 路径 | 状态 |
| --- | --- | --- |
| SSL 单模型（fold 专家） | `logs/m5_seg/seg_model_v28_ssl{A,B,C,W}/best.pt` | 在 |
| SSL2（种子43） | `logs/m5_seg/seg_model_v29_ssl2{A,B,C,W}/best.pt` | 在 |
| 部署默认 | `logs/m5_seg/seg_model/best.pt` | **缺失**（fail-closed） |
| 旧部署 | `logs/m5_seg/seg_model_v8_backup/` | 已灭失（别引用） |
| 认证池 | `logs/m5_seg/`（71 族/214 帧，批次哈希在 evidence_archives） | 在 |
| 试车场采集 | `logs/m5_seg/proving_capture/{S1,S2,S3}/*`（12 格/站）+ `P/*`（4 格），27 帧/格 | 在（2026-11-12 重采） |
| 试车场池 | `logs/m5_seg/proving_pool/`（40 格，272 帧；pilot） | 在（2026-11-12 重导出） |

## 9. 测试现状

- 全量：~2100+ 用例，10-15 分钟。两处隔离修复（b268382，§6.5）后连续 3 次全绿（3595 passed）。
- 定向快速：`tests/test_proving_capture.py`、`tests/test_proving_conditions.py`、`tests/test_proving_export.py`、`tests/test_lane_fill_gate.py`、`tests/test_pair_width_near.py`、`tests/test_fsd_drive_helpers.py`。
- T16 回归 7 组是**发布门**；全量 pytest 是背景健康检查。
- 2026-11-11 修回一条被 ccea73f 打红的接线测试：`test_seg_collect_unattended`
  的 happy path 显式 pin 清理门（清理语义仍由 `test_experiments_collection.py` 覆盖）。

## 10. 下一步（建议执行顺序，全部来自已预注册/已审查的结论）

**需 live 预算的阻塞项**

- 第 4 步：**已执行 2026-11-12**——40/40 格采集 `status=ok`、环境读回有效、
  清理字段全 True；40/40 格重导出，272 帧入池（pilot）。见
  `T16_PROVING_CAPTURE_STEP4_RESULT_20261112.md`。
- 残差协议对照（P1，**离线只读，2026-11-12**）：40 格 1080 帧重算像素门
  与米制门。保持当前其他门禁不变，像素门只保留 **102/272** 帧，当前池
  **170/272** 帧不满足像素门（63 帧中位+最大、107 帧仅最大），P holdout
  **0/27**。两种门在 25 m 附近近似等价、近端米制门更宽（5 m 处允许
  5.06/10.12 px）。**默认门禁、阈值、池状态不变**；协议未决前不消费该池。
  见 `T16_RESIDUAL_GATE_AUDIT_20261112.md`。
- P2 离线核实（**只读，2026-11-12**）：40 格 1080 帧核对相机模型、右线
  真值定义、场景/构建几何。相机 CAM-1～7、右线 R-1～R-4、场景
  S-1～S-4/S-3-flat/S-6 全部 40/40 PASS；R-5 按预注册不裁决
  （`not_adjudicated_offline`）。S-5 有 **14/40** 格在 `frame_00024`
  实测 `|dyaw|=2.0507–2.0554°`，超冻结 2.05° 上限，故这 14 格 FAIL，
  整体 **26 PASS / 14 FAIL / 0 UNKNOWN**。池清单 40/40 与当前 attempt
  一致（kept 272、源帧 1080）。不改变右线 UNKNOWN，不改变残差协议或
  默认行为。见 `T16_P2_OFFLINE_VERIFY_RESULT_20261112.md`。
- P2 live S-5（**live，2026-11-12**）：14 个 S-5 FAIL 格中 **13 格
  `COMMAND_CONSISTENT`**，`S1/night_fog` 两次加载/连接失败保持
  UNKNOWN。第 25 站冻结指令 `dyaw=+1.95328°`；13 格实际比指令高
  **0.0817–0.1000°**，实际 `dyaw=2.0350–2.0533°`，站点/横向均在
  容差内。S-5 的 2.05° 上限距指令只有 0.0967°，落稳漂移足以越界；
  **S-5 仍按原预注册记 14 FAIL，不改阈值/不改判据**。见
  `T16_P2_LIVE_S5_RESULT_20261112.md`。
- P2 live 右线对象分离（**live，2026-11-12**）：S1/noon_clear 三臂
  （左+右 / 仅左 / 仅右）各 27 帧。基线右线偏移 **−1.05 m**，
  右线单独仍 **−1.05 m**；基线左线 −0.15 m，左线单独仍 −0.15 m；
  对侧线移除后本侧偏移不变。**“两线相互作用”候选机制不被支持**；
  右线偏移是右线 DecalRoad 自身属性（最近漆边缘口径）。正式组合
  标签因左线 −0.15 超 0.10 阈值记 `LEFT_ONLY_ANOMALY` /
  `RIGHT_ONLY_INTRINSIC` / `INCONCLUSIVE`；左线 −0.15 与半线宽
  同量级，是口径差异。**R-5 全矩阵仍 UNKNOWN**，仅 S1/noon_clear
  获得 live 因果证据；不重导出/不入池。见
  `T16_P2_LIVE_RIGHTLINE_RESULT_20261112.md`。
- P3 离线失败分类（**只读，2026-11-12**）：40 格 1080 帧逐帧重算门禁，
  与 40 份池 manifest 对账 **0 mismatch / 0 UNKNOWN**；kept 272、
  拒帧 808。主因：组件不可用 **714/808（88.4%）**、残差 72、偏移 19、
  覆盖 3；组件子原因：无组件 405、左线跨度不足 160、仅右侧不可用
  147、左线厚度 2。fog **324/324 全拒**（无组件 243、左跨度不足 81），
  rain 80/351 kept，clear 192/405 kept。51.1% 拒帧同时命中 5 类标志，
  下游偏移/走廊/覆盖/残差不能脱离组件可用性单独解释。**未补数据、
  未改门禁/池状态**；fog 数据补全仍需 live 或新预注册。见
  `T16_P3_OFFLINE_FAILURE_RESULT_20261112.md`。
- 残差协议 C 测量（**只读，2026-11-12**）：40 格 1080 帧 41,936 个
  真值点，左线有效 13,125、右线 12,536，0 帧错误。左线到局部漆带
  中心线残差中位 **3.543 px / 0.151 m**（`dmin` 1.047 px），线宽/边缘
  效应约 2.275 px；右线中位 **11.456 px / 0.490 m**，`inside_paint`
  0.88%。C 证明线宽/边缘解释了部分像素残差，但左线中心线仍有约
  0.15 m 偏差；雾天 60.3% 有效点因 PCA 线外推出现 `d_center < dmin`，
  不能把雾天中位数当改善。**C 只测量、不立门**：默认米制门、272 帧
  池、`training_qualified=false` 不变；右线仍 UNKNOWN。C 阈值与
  池重新资格化需另立预注册。见 `T16_RESIDUAL_C_RESULT_20261112.md`。
- P3 live 雨雾同条件重采 pilot（**live，2026-11-12**）：6/6 格各 27 帧、
  环境/清理有效，只读重算。fog S1/S2/S3 **0/81 kept**，81 个拒帧
  全部组件的 `left_span_short`，判 **`FOG_STILL_ZERO`**——同条件重采
  不能补出雾天数据，需改可见性/场景/协议并新预注册。rain **71/81**
  （S1 18、S2 26、S3 27），现有同格 68，判
  **`RAIN_REPRODUCIBLE`**；新帧是诊断 attempt，**未入池**。本轮
  40 格范围仍 272 帧；全池 78 格 780 帧、训练集 737 帧，
  `training_qualified=false`，默认门禁/模型不变。见
  `T16_P3_LIVE_COMPLETION_RESULT_20261112.md`。
- P4 入口评估（**只读，2026-11-12**）：**P4 未进入**。训练集 737 +
  P holdout 24，距 v2 预算 1080 差 343；`training_qualified=false`。
  更根本的是真值链未收口：相机-渲染线位标定已离线执行，但 `fx/gz`
  存在平坦脊、带消失点约束后残差 0.17–0.21 m 中位，右线偏移的物理
  来源仍未识别，R-5 仍 UNKNOWN；左线 +0.16～+0.24 m 口径偏移；残差
  协议未决，按 P1 约束不得消费该池。上次训练 P 折 +2.5pp < +5pp，且
  结论是“需更强迁移信号，不是更多同质数据”。解阻顺序：先完成独立
  物理标定（Stage 1 live 已执行，判 `NOT_IDENTIFIED`；针孔子集把
  `fx` 约束到 ~1%、姿态留出通过，但 `cx/gz` 仍相关，无竖直标靶/
  跨站点留出；Stage 2 已执行，判 `NOT_IDENTIFIED/site_holdout`；
  Stage 2b 已执行，首采遮挡 `UNKNOWN`、重采判
  `NOT_IDENTIFIED/site_holdout`，主因 +2 m 右线近场关联；
  Stage 2c 已执行，测量门删除双峰样本后仍判
  `NOT_IDENTIFIED/site_holdout`），
  再复核真值链，
  再定残差协议，再评估多站点留出/域适应，最后才 P4。不训练/评测/
  晋级。见 `T16_P4_ENTRY_ASSESSMENT_20261112.md` 与
  `T16_CALIBRATION_LIVE_RESULT_20261112.md`。
- 相机-渲染标定诊断（**未预注册、只读，2026-11-12**）：CAM-1～7 只
  证明相机模型自洽，不证明与渲染对齐。现有右线 −1.05 m 是反投影值；
  联合 `(fx,cx)` 或 `ground_z` 可大幅改变量级，且与消失点/朝向约束
  退化。A1 的 `rendered_lat=-0.349+1.211·node_lat` 只用两个横向簇
  拟合两个参数，不能证明 21% 缩放；角色常量模型同样可解释。结论：
  右线偏移的物理来源 **UNKNOWN**，R-5 不变，C 绝对残差不是门级
  证据；需新预注册的标定实验。见
  `T16_CAMERA_RENDER_CALIBRATION_DIAGNOSTIC_20261112.md`。
- 相机-渲染线位标定（**预注册、只读，2026-11-12**）：4 站
  `noon_clear` × 3 帧 × 左右线，留一站验证。按预注册判据
  **`CALIBRATED`**：留出偏移中位 0.0033–0.0110 m、最大
  0.0049–0.0164 m，`fx 382.7–402.8`、`cx 277.14–277.38`、
  `gz +0.180～+0.204 m`，条件数 35–93。但事后敏感性检查显示：
  `fx=300–450` 固定后仅拟合 `cx/gz` 都能把残差压到 ≤0.023 m
  （`fx/gz` 平坦脊）；带消失点约束后最优残差 0.195 m 中位/
  0.331 m 最大。结论：线位可被 2 参数 `(cx,gz)` 吸收，但不能识别
  唯一相机，且与 VP 冲突；R-5 仍 UNKNOWN，纯内参误差与纯右线
  渲染偏移都不被支持。需独立物理标定。见
  `T16_CAMERA_RENDER_CALIBRATION_RESULT_20261112.md`。
- 独立物理标定 Stage 1（**预注册、live，2026-11-12**）：S1/`noon_clear`、
  `front_main`/`front_narrow`/`front_fisheye`、12 姿态 × 2 帧 =
  **72 帧**，`EVIDENCE_READY`；TOD 12:00 读回匹配，engine PID 32816
  已清理，`engine_gone=true`。预注册三视角 7 参数判
  **`NOT_IDENTIFIED`**：鱼眼非针孔（残差到 3.13 m、`fx` 贴边），
  留一视角中位 0.27/0.42/1.14 m，`fx` 在 ±5% 剖面仅 0.83–1.63×
  （判据 ≥2×）。事后针孔子集（非预注册）中位 0.021 m、最大
  0.072 m，`fx_main=312.32`（声明 316.29）、`fx_narrow=635.50`
  （声明 639.08）、`gz=+0.314 m`，姿态留出 0.021–0.034 m；
  ±10% `fx` 剖面翻倍、±20% 3.6–5.0×，脊明显变陡但未达预注册门。
  `cx` 仍 +9/+15 px、无竖直标靶/跨站点留出；R-5 仍 UNKNOWN。
  失败批 `attempt_trnsgg7y`（0 帧）保留。
  见 `T16_CALIBRATION_LIVE_RESULT_20261112.md`。
- 独立物理标定 Stage 2（**预注册、live，2026-11-12/13**）：4 站
  （S1/S2/S3/P）× 12 姿态 × 4 视角 × 2 帧 = **384 帧**，四站均
  `EVIDENCE_READY`、engine 已清理、TOD 12:00 读回匹配；可用 360 个
  线位样本（每站 90，6 个 `cal_roll` 边缘样本/站按预注册规则丢弃）。
  按预注册判 **`NOT_IDENTIFIED/site_holdout`**：全数据中位 0.0715 m/
  最大 2.5778 m；留一站中位 0.0704–0.0720、最大 2.56–2.58；主因是
  `cal_roll` +2 m 右线样本（四站同姿态漂移 0.7→2.1 m，`fx` 顶到
  +25% 上界）。事后三视角（排除 `cal_roll`，非预注册）留一站四折
  通过（中位 0.0151–0.0223、最大 0.0437–0.0950），但留姿态最大
  0.1039–0.1127、前视角 `fx` 剖面 1.16–1.52×，同判据下仍
  `NOT_IDENTIFIED`。R-5 仍 UNKNOWN，P4 不进入。见
  `T16_CALIBRATION_STAGE2_RESULT_20261112.md`。
- 独立物理标定 Stage 2b（**预注册、live，2026-11-13**）：排除未修复
  的 `cal_roll`，新增 `cal_low`（z=0.8 m、pitch −6°、前保险杠外
  fwd 2.6 m）；4 站 × 12 姿态 × 4 视角 × 3 帧 = **576 帧**，门槛
  0.05/0.10/2×/5%/2 px/0.05 m 不变。首采 `cal_low=(0,1.5,0.8)` 被
  车体遮挡（漆像素 0），fail-closed 判 `UNKNOWN/missing_roles:cal_low`；
  按预注册 §3.3 勘误几何后重采，四站均 `EVIDENCE_READY`、384 个
  线位样本。按预注册判 **`NOT_IDENTIFIED/site_holdout`**：全数据
  中位 0.0823 m/最大 3.2841 m；留一站中位 0.0759–0.0879、最大
  3.26–3.29。主因是 +2 m 右线近场双峰关联：`cal_low` p09–p11
  近节点约 −2.3 m、远节点约 +2.7 m，四站一致；`cal_low` 中位
  0.2558 m/最大 3.2841 m，`fx` 剖面 1.15–1.32×。R-5 仍 UNKNOWN，
  P4 不进入。见 `T16_CALIBRATION_STAGE2B_RESULT_20261113.md`。
- 独立物理标定 Stage 2c（**预注册、live，2026-11-13**）：为
  +2 m 近场双峰关联增加可见性/单峰性测量门，判据
  0.05/0.10/2×/5%/2 px/0.05 m 不变。先在 Stage 2b 帧上 replay
  （开发集，诊断）：门只拒绝 12 个 `cal_low` +2 m 右线样本，
  n=372，3 m 级残差消失，但 P 站最大 0.1047 m，判
  `NOT_IDENTIFIED/site_holdout`。再四站新采 576 帧
  （`attempt_7badb6ns`/`ndch4gc7`/`oml262p1`/`kuqmskb4`），
  均 `EVIDENCE_READY`；确认集同样只拒 12 个目标样本，全数据
  中位 0.0225 m/最大 0.1033 m，但 S3 留一站最大 0.1127 m、
  三组姿态最大 0.1015–0.1712 m、`cal_low`/`front_main`/
  `front_narrow` 的 `fx` 剖面 1.23–1.51×，判
  **`NOT_IDENTIFIED/site_holdout`**。门修好了“双峰关联”，没有
  修好“内参仍不识别”；R-5 仍 UNKNOWN，P4 不进入。见
  `T16_CALIBRATION_STAGE2C_RESULT_20261113.md`。
- 独立物理标定 Stage 3（**预注册、S1 可行性已执行，2026-11-13**）：
  为打破地面线 `fx/gz` 平坦脊，新增蓝色竖直目标；场景/采集/拟合
  接线与合成测试完成，S1 96 帧 `EVIDENCE_READY`、
  `target_present=96/96`、TOD 12:00 读回。预注册目标框 IoU 门
  （≥0.55、每视角 ≥6/8 姿态、每站 ≥24 目标帧）失败：0 个接受
  姿态，检出帧 IoU 0.292–0.396。按预注册判
  **`UNKNOWN/target_not_usable`**，未扩四站、未进入拟合；失败点是
  完整 3D bbox 轮廓 vs 蓝色车身掩码的测量定义，不是采集失败。
  R-5 仍 UNKNOWN，P4 不进入。见
  `T16_CALIBRATION_STAGE3_RESULT_20261113.md`。
- 独立物理标定 Stage 3b（**预注册、S1 可行性已执行，2026-11-13**）：
  改用 BeamNG 自带 `modular_01_blue` 静态蓝色靶面，完整 AABB 约
  3.340×2.564×2.722 m，仍用完整 8 角点投影 vs 最大蓝色连通块，
  IoU 门仍 0.55。S1 96 帧（`attempt_72m_i6m1`）`EVIDENCE_READY`、
  96/96 目标帧；8/8 姿态/视角通过，IoU 中位 0.632–0.638，目标门
  **PASS**。但九参数单站拟合因 `front_main`/`front_narrow` 的
  `fx` 贴边判 **`NOT_IDENTIFIED/bound`**（目标边残差中位
  0.1540 m），未扩四站、未产生 `CALIBRATED_STAGE3`。R-5 仍
  UNKNOWN，P4 不进入。见
  `T16_CALIBRATION_STAGE3B_RESULT_20261113.md`。
- 独立物理标定 Stage 3c（**预注册、实现、S1 已执行，2026-11-13**）：
  预测改为**只投影朝向相机的可见面**并光栅化为掩码，残差为可见
  轮廓四段弧的对称 Chamfer 距离；0.55 与 0.05/0.10/2×/5%/2 px/
  0.05 m 不变。全新 S1 `attempt_54jon60x` 为 `EVIDENCE_READY`、
  96/96 `target_present`，但可见面掩码 IoU 仅 `cal_low` 1/8 姿态、
  3 帧通过（0.5537–0.5543），总可用目标帧 3/24，判
  **`UNKNOWN/target_not_usable`**；未进入拟合、未扩四站。诊断显示
  蓝色涂装只覆盖 AABB 可见面约 60%。R-5 仍 UNKNOWN，P4 不进入。
  见 `T16_CALIBRATION_STAGE3C_RESULT_20261113.md`。
- 独立物理标定 Stage 3d（**预注册、实现、S1 已执行，2026-11-13**）：
  观测改为**网格/材质上的蓝色可见面**（`si_metal_roof` 且侧壁
  法向，逐像素深度遮挡），0.55 与 0.05/0.10/2×/5%/2 px/0.05 m
  不变。全新 S1 `attempt_mz5n_pcx`（`target_yaw=-90`）为
  `EVIDENCE_READY`、96/96 `target_present`，但 49 帧 IoU 仅
  0.044–0.108（中位 0.076），47 帧蓝色连通区 `<300 px`，每视角
  0/8、总可用目标帧 0/24，判 **`UNKNOWN/target_not_usable`**；
  未进入拟合、未扩四站。诊断显示网格预测轮廓与渲染端面重合，
  失败点是背光波纹端面上的颜色观测。R-5 仍 UNKNOWN，P4 不进入。
  见 `T16_CALIBRATION_STAGE3D_RESULT_20261113.md`。
- 独立物理标定 Stage 3e（**预注册、S1 已执行，2026-11-13**）：
  保持网格/材质观测与全部门限，只把目标朝向改回受光侧面
  （`target_yaw=0`）。全新 S1 `attempt_2vl46zu7` 为
  `EVIDENCE_READY`、96/96 `target_present`；96/96 帧都有蓝色
  连通区（无 `no_target`），84 帧 IoU 中位 0.517–0.538，但仅
  9 帧/4 姿态过 0.55（`front_main` 3/8、`cal_low` 1/8、其余
  0/8），判 **`UNKNOWN/target_not_usable`**；未进入拟合、未扩
  四站。预测面积系统性是观测的 1.25–1.42 倍，同靶面朝向/阈值
  微调已到边界。R-5 仍 UNKNOWN，P4 不进入。见
  `T16_CALIBRATION_STAGE3E_RESULT_20261113.md`。
- 独立物理标定 Stage 3f（**预注册、S1 已执行，2026-11-13**）：
  换用均匀蓝色立方靶面（`uniform_blue_panel_v1`，自带
  `cube_1m.dae` + `instanceColor`），全新 S1
  `attempt__upryfe4` 为 `EVIDENCE_READY`、声明
  `target_present=96/96`，但 96/96 帧无蓝色像素、渲染帧中看不到
  目标，判 **`UNKNOWN/target_not_usable`**；未拟合、未扩四站。
  失败点在场景对象/资产渲染。R-5 仍 UNKNOWN，P4 不进入。见
  `T16_CALIBRATION_STAGE3F_RESULT_20261113.md`。
- 独立物理标定 Stage 3g（**预注册、smoke 已执行，2026-11-13**）：
  换用自带 `art/shapes/common/s_BAT_test_cube.dae`
  （`uniform_blue_panel_v2`，同尺寸/实例色/朝向），先跑 1 姿态×
  4 视角×1 帧 = 4 帧 smoke（`attempt_r74j5mj1`）。4/4 帧蓝色
  像素为 0，预测框内也看不到立方体，smoke 0/4 通过；按预注册
  判 **`UNKNOWN/target_not_usable`**，不跑 96 帧、不拟合。该批
  不能区分“非单位缩放”“实例色选项”与“资产朝向/剔除”三者。
  R-5 仍 UNKNOWN，P4 不进入。见
  `T16_CALIBRATION_STAGE3G_RESULT_20261113.md`。
- 独立物理标定 Stage 3h（**预注册、smoke 已执行，2026-11-13**）：
  把已知可见的 `modular_01_blue` 只加创建期
  `instanceColor`/`useInstanceRenderData`（单位缩放），4/4 帧
  蓝色像素为 0、对象消失，判
  **`INSTANCE_COLOR_NOT_VISIBLE`/`UNKNOWN`**；说明创建期实例色
  选项会让 TSStatic 不可见。R-5 仍 UNKNOWN，P4 不进入。见
  `T16_CALIBRATION_STAGE3H_RESULT_20261113.md`。
- 独立物理标定 Stage 3i（**预注册、smoke 已执行，2026-11-13**）：
  改为加载后 `obj.useInstanceRenderData=true;
  obj:setField('instanceColor',0,'0 0 1 1')`。`applied=true`、
  返回 `ok`，立方体可见、尺寸/位置正确，但材质
  `m_plaster_worn_01` 无 `instanceDiffuse`，呈深灰色，0/4 帧
  蓝色；判 **`UNKNOWN/target_not_usable`**。R-5 仍 UNKNOWN，
  P4 不进入。见 `T16_CALIBRATION_STAGE3I_RESULT_20261113.md`。
- 独立物理标定 Stage 3j（**预注册、smoke 已执行，2026-11-13**）：
  换用带 `instanceDiffuse` 的 `m_arrow_floating` 2.6 m 球体
  （`attempt_cyid7j1p`），球体可见但 emissive 项使其保持白色，
  0/4 帧蓝色；判 **`UNKNOWN/target_not_usable`**。至此
  “自带资产 + 实例色”路径停止；下一步需授权本地 DAE/材质、
  改用轮廓/差分观测或车辆涂装网格，并另行预注册。R-5 仍
  UNKNOWN，P4 不进入。见
  `T16_CALIBRATION_STAGE3J_RESULT_20261113.md`。
- 独立物理标定 Stage 3k（**预注册、smoke、96 帧、目标门/拟合已执行，
  2026-11-13**）：经用户授权新增本地纯蓝 DAE/材质。首次 smoke
  （`attempt_l4i91kfn`）暴露材质未注册（`NO-MATERIAL`，客户端
  `loadDirRec("art/")` 早于 zip mod 挂载），修正为场景加载前显式
  `loadJsonMaterialsFile` 后，smoke `attempt_6xj9gfn7` 4/4 帧蓝色；
  96 帧 `attempt_qvlrff69` `EVIDENCE_READY`，目标门 **PASS**
  （4 视角各 8/8 姿态、96/96 帧、IoU 中位 0.6517–0.6635）；但九参数
  单站拟合判 **`NOT_IDENTIFIED/view_holdout`**（`cal_low` 留一视角中位
  0.1174 m、最大 3.2809 m；`center` 留一姿态 0.1105/1.2295 m；
  ±5% `fx` 剖面最大 1.079×，无触边）。失败点从目标不可用转为近场/
  参数识别；未扩四站、未产生 `CALIBRATED_STAGE3`。R-5 仍 UNKNOWN，
  P4 不进入。见 `T16_CALIBRATION_STAGE3K_RESULT_20261113.md`。
- 独立物理标定 Stage 3l（**预注册、96 帧、目标门/拟合已执行，
  2026-11-13**）：按 Stage 3k 诊断改 target-primary（目标宽/高/中心 +
  中心直线 `gz`，`cal_low`/±2 m 只验证）。全新
  `attempt_plvrqvwt` 96 帧 `EVIDENCE_READY`，目标门 PASS
  （IoU 中位 0.6539–0.6629）；宽/高残差 8/8 折过 0.05/0.10，
  ±5% `fx` 剖面 2.24–5.97×，三次多起点收敛到同一解，`fx` 相对
  极差 ≤0.47%、`cx` ≤1.42 px、`gz` 0.00979 m。但目标中心 u 残差
  0/8 折中位过 0.05 m、仅 2/8 折最大过 0.10 m（最大 0.4066 m），
  判 **`NOT_IDENTIFIED/target_holdout`**。失败点收窄到中心 u 的
  观测/模型不一致；未删分量、未调权重、未扩四站。R-5 仍 UNKNOWN，
  P4 不进入。见 `T16_CALIBRATION_STAGE3L_RESULT_20261113.md`。
- 独立物理标定 Stage 3m（**预注册、96 帧、目标门/拟合已执行，
  2026-11-13**）：只读诊断发现中心 u 残差满足 `a+b/depth`、四视角
  `b/fx` 一致在 0.333–0.357 m，据此在 10 参数模型加共享
  `cam_dx_off`。全新 `attempt_fpz2zh2p` 96 帧 `EVIDENCE_READY`，
  目标门 PASS（96/96 帧、IoU 0.6271–0.6866）；8/8 折目标中位
  0.0072–0.0219 m、最大 0.0404–0.0716 m，±5% `fx` 剖面
  4.25–12.16×，`cam_dx_off=−0.3163 m`（折间极差 0.0087 m、
  多起点极差 0.0023 m），`fx/cx/gz` 稳定且无贴边。五类判据全过，
  判 **`UNKNOWN/single_site_target_feasibility`**（单站上限，
  不是四站确认）；未产生 `CALIBRATED_STAGE3`。R-5 仍 UNKNOWN，
  P4 不进入。见 `T16_CALIBRATION_STAGE3M_RESULT_20261113.md`。
- 独立物理标定 Stage 3n（**已执行四站 live，2026-11-13**）：
  S1/S2/S3/P 各 96 帧，10 参数联合（每视角 `fx/cx` + 共享
  `gz_off` + 共享 `cam_dx_off`），4 折留一站点、每站独立拟合、
  站间/折间稳定性、联合 `fx` 剖面与多起点。目标门 4/4 站 PASS
  （IoU 0.6263–0.6873），LOSO 中位 0.0130–0.0158 m、最大
  0.0667–0.1162 m；S3 `cal_low` 14 m 宽度 0.1162 m 超 0.10，
  判 **`NOT_IDENTIFIED/site_holdout`**。站间/折间参数稳定、
  ±5% 剖面 3.986–8.050×、多起点与无贴边通过。未产生
  `CALIBRATED_STAGE3`，未删站/分量、未改 0.10；R-5 仍 UNKNOWN，
  P4 不进入。见 `T16_CALIBRATION_STAGE3N_RESULT_20261113.md`。
- 独立物理标定 Stage 3n 诊断 + Stage 3o 预注册（**只读诊断
  已执行、复现预注册已冻结、未 live，2026-11-14**）：诊断确认
  Stage 3n 失败机制是整数 bbox 跨站舍入噪声底（S3 与其他三站
  差 2 px = 0.119 m @18.4 m；0.10 m 门压在噪声底上），几何/
  参数系统跨站一致；50% 连续边缘观测跨站 ≤0.49 px 但与掩膜边
  语义不同，非 drop-in（会引入 pose-5 四站 −0.12 m 系统失败）。
  Stage 3o 冻结四站同协议复现（判据逐字同 3n，全新 4×96 帧；
  连续边缘只作诊断输出），**已执行（2026-11-14）**：失败格与
  Stage 3n 逐格相同（S3 留出折 `cal_low` p2 宽度 0.1194 m，
  逐帧整数宽 S3 57/57/57 vs 其余三站 55/55/55，确定性复现），
  判 `NOT_IDENTIFIED/site_holdout`；其余判据全过。按冻结解释：
  **整数 bbox 跨站舍入噪声底绑定 0.10 m LOSO 最大门（两次独立
  批次证据）**；Stage 3p 必须预注册观测重设计（保持掩膜语义的
  逐行 θ*-matching 亚像素边缘或显式模糊相关偏差模型），先在旧帧
  只读验证再上全新 batch。见 `T16_CALIBRATION_STAGE3N_DIAGNOSTIC_20261114.md`、
  `T16_CALIBRATION_STAGE3O_PREREG_20261114.md` 与
  `T16_CALIBRATION_STAGE3O_RESULT_20261114.md`。
- 独立物理标定 Stage 3p 观测重设计只读验证（**已执行，2026-11-14，
  三候选全部否决**）：在 Stage 3n/3o 768 帧上验证三个候选并在两个
  旧 batch 完整重拟合——θ* 颜色模型（66% 语义一致）重拟合 LOSO
  0.0997–0.1241 m 失败且 `cam_dx_off` 漂移 −0.32/−0.33；掩膜自锚定
  （768/768 语义一致）继承掩膜边界 ~1.7 px 真实跨站阈值闪烁
  （修正 Stage 3n 诊断：失败主因不是舍入而是阈值闪烁）；50% 物理边
  跨站稳定（≤0.5 px）但与网格预测随距离脱钩（pose-5 四站 −0.12 m）。
  **Stage 3p live 预注册当时不冻结**；机理诊断随后确认宽度位移
  可用 `a + b·λ` 解释（斜率跨 batch 一致 −0.041…−0.076 m/px），
  据此冻结 Stage 3p 观测（50% 边 + 按视角 b）并实现
  `mesh_size_lambda`（`ea8d41c`）。**Stage 3p 全新四站 batch 已执行
  并判 `CALIBRATED_STAGE3/four_site_confirmation`**（2026-11-14，
  `attempt___70i8t3`/`attempt_8mb84tz4`/`attempt_1lll_3d8`/
  `attempt_72jskime` 各 96 帧；LOSO 4/4 折 0.0181–0.0207/
  0.0600–0.0839 m；剖面最低 3.319×；无贴边）。**R-5 仍 UNKNOWN**
  （lat_pos 3.64–3.66 m 依旧）、`training_qualified=false`、
  P4 未进入、参数未写入运行时；真值链复核 Stage 4a 已执行（2026-11-14，预注册
  `T16_TRUTH_CHAIN_STAGE4A_PREREG_20261114.md`，全新无靶板四站
  384 帧 + 冻结 Stage 3p 相机，`m5_truth_chain_review.py`）：
  渲染漆线两侧对称外扩（左 +0.1/右 −0.3 m）、跨度比声明宽
  +0.4 m、四站逐站一致；右线中位 0.30 m 超冻结分类上限 →
  **R-5 = `unexplained`** → 下一步 DecalRoad 放置审计；C 残差
  （左 0.21/右 0.49 m）只记录。`training_qualified=false`、
  P4 未进入、参数未写入运行时。见
  `T16_TRUTH_CHAIN_STAGE4A_RESULT_20261114.md`。
  DecalRoad 放置审计 + 残差协议 Stage 4b（2026-11-14）：审计
  确认偏移是每条线 DecalRoad 渲染自身属性（放置=规格精确、
  双线交互被 P2 对象分离否决、A1 主体是相机误差）；协议冻结
  为 **B′（冻结标定相机 + 渲染位置参照，阈值 0.080/0.160/0.80
  不变）**，验证（384 帧）保留率 56.25% 四站一致、失败集中
  ±2 m 横向姿态，标注偏差 p90 +0.24 m 如实记录、未改阈值；
  池资格化（应用协议）需用户确认后另立预注册。见
  `T16_DECAL_PLACEMENT_AUDIT_20261114.md`、
  `T16_RESIDUAL_PROTOCOL_STAGE4B_PREREG_20261114.md`、
  `T16_RESIDUAL_PROTOCOL_STAGE4B_VALIDATION_20261114.md`。
- 第 6 步：**已执行 2026-11-11**——2 seed × 4 折 + P 折完成；P 折 +2.5pp
  < +5pp 门，判据未过，`training_qualified` 保持 false。12 格矩阵未用
  混练模型重跑（晋级门已失败，不补跑）。见
  `T16_PROVING_EXPORT_PILOT_BLOCKER_20261105.md` §43。
- 离线门禁（pytest / T16 / m5_offline_validate）只证明代码不回归，**不能**替代上述
  live/训练证据；没有对应证据的能力仍记 UNKNOWN。

1. ~~**A1 对照采集** → 定右线偏移根因~~（✅ 2026-11-07）。
2. ~~按 A1 结论修 `m5_proving_export.py`~~（✅ beb1419，pilot 1/51 入池）。
3. ~~修采集状态门（§6.2 的 1/2/4）~~（✅ 3591c22/ca7fd92；深夜补修退出/管道挂死）。
4. ~~**[需 live] 重跑已完成的 4 格（旧门产物）+ 跑完剩余 36 格**~~（✅ 2026-11-12，
   40/40 `ok`，272 帧重导出；见 `T16_PROVING_CAPTURE_STEP4_RESULT_20261112.md`）：
   ```
   scripts/m5_proving_capture.py --build-sites   # 先重建 site JSON（含 length_m）
   scripts/m5_proving_capture.py --run-all --reclaim
   ```
   每格先查引擎集合为空，逐格保留环境读回；跑完后导出。
   - 2026-11-07 23:07 首跑：clear 格 5/5 全过（27 帧/格），fog/rain 格 9/9 因 **TOD 被天气动画回写**（读回 14:2x–14:5x）判 INCOMPLETE。`_apply_environment` 的等待/轮询已在 2026-11-07 修复，采集走 kinematic 分支。
   - 现有 `logs/m5_seg/proving_sites/*.json` 是 `length_m` 之前生成的；不先
     `--build-sites` 会继续用 80m 固定参考窗口（§6.3 边界）。
5. ~~strict 场景参考 fail-closed（§6.3）+ 负例测试~~（✅ 2026-11-11，离线门禁全过；未 live 复跑）。
6. ~~**[需 live] 2 seed 混练**（v28_sslA 起步，原池:新池=1:1）→ 重跑 12 格 + 原 4 折 + P 折~~（✅ 2026-11-11 已完成 2 seed × 4 折 + P 折；**负结果**：原域中位 −2.2pp，P 折 +2.5pp < +5pp 门，不晋级；12 格未用混练模型重跑。见 `T16_PROVING_EXPORT_PILOT_BLOCKER_20261105.md` §43）。
7. **第 7 步（暂缓 A，2026-11-12）**：`BEAMNG_PAIR_WIDTH_NEAR` 已提升为
   `PairingResearchPolicy.width_near_allow`，并接入
   `--pairing-research width_near`（默认关、env 兼容）；
   **集成默认化与默认模型归位不执行**——第 6 步未过晋级门、缺 live IoU
   参考、用户未确认。保持 `seg_model/` 缺失与 `--seg-model2` 显式开关。
   决策事实/选项/回滚/重开条件见 `T16_STEP7_DECISION_BRIEF_20261112.md`。

## 11. 与用户的协作约定

- 用户中文交流；要求"如实、有据、不糊弄"；**质疑和反驳是常态，按证据答**。
- 用户偏好 pwsh7；嫌慢就少跑全量、多用定向+门禁。
- 长任务放后台 + 定期 `Get-Content -Tail` 轮询；收尾时停批/杀引擎。
- 用户会随时说"收尾"——把在跑的批停干净、门禁过一遍、文档/提交/推送，然后交短报告。

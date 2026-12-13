# 长期开发方案（2026-12-13）：先造不可作弊的实验机器，再逐级扩大严格 FSD 能力边界

> **文档性质**：长期路线提案，已按外部评审（Antigravity，对话 `760391c9` / `ddd8ac15`）意见修正能力边界与控制描述（见 §2、§5-M8）。
> **v2 自查修订**：修正 M2 评估帧回流训练的泄漏风险（§4-9 / M2）；补终点分级（§2.2）、结论证据层级（§4-10）、Round 2 结果分支处置（§10.1）、探索预算与止损（§10.2）、统计功效说明（§7）、在线实验授权（§6-P2）、回滚演练（M11）、文档生命周期（M13）。
> **v3 代码库核验与扩充修订**：
> 1. 修正 §3.3 / §5-M1 / §7 中部署模型与控制臂 `f56 own / grass / grass_max` 错填（部署实际为 `0.4833 / 0.0800 / 0.1400`，控制臂 `1.0000 / 0.1400 / 0.1800` 较 Round-1 显著改善但**并非与部署持平**），并补全 Round-1 `s42_last` 实测、P_fold 合并 IoU 与口径说明；
> 2. 修正 §9 与 §10 中两处与 `AGENTS.md` / `check_commit_scope.py` 冲突的提交纪律（`scripts/` 与对应 `tests/` 同属一个提交，不拆成两个提交；`check_commit_scope.py` 在提交后、推送前查 commit 范围而非 `git add` 后）；
> 3. 补齐 P0 遗漏的训练器 runner（`scripts/m5_native536_3seed_train.py`）协议参数化与控制臂断言，避免 Round 2 产物误标 Round-1 协议路径；
> 4. 扩充双核感知栈长期协同与汇合门槛（§2.4）、L1/L2 终点分级可审计矩阵（§2.2）、现有评估集结构局限与闭环下游已知阻断（§3.5）、原生 536 独立道路留出集建设（M1/M2）、未标定实验开关治理（M5/M6/M8）、故障注入矩阵（M7）、端到端 tick 时延预算分解（M10）、标准化发布/回滚 SOP（M11）、汇报与送审契约（§9）以及完整 64 位冻结哈希（附录 A）。
> 5. 落库前本地复核：将实车验收门纠正为 **12 项**；区分 Round-1 三份 last 与诊断 best 的 `grass_max` 范围；P0 改为单次 runner 调用串行三种子，避免第二次调用覆盖 seed42 的 `run_summary.json` 记录；明确 `--verify-only` 不替代工作区/并发人工核验；如实披露旧评估集已用于控制臂选择，不能称作未触碰终验集。
> **效力边界**：本方案**不修改任何已冻结的预注册、阈值、历史结果与技术债基线**；文中所有尚未被预注册冻结的数值目标均为**提案**，正式执行前必须走各自的预注册流程，先测基线、再冻目标、后看结果。
> **当前唯一近期主线**：P0（评估器与训练器取证/参数化 → 冻结 Round 2 预注册 → 控制臂三种子闭环评估）。P1–P5 定义方向、进出条件与架构契约，不在未过 P0 前盲目预支远期指标。

---

## 1. 变更管理与评审节奏

1. 本方案的修订走独立 `docs/` 提交（同步更新 `docs/INDEX.md`），重大方向调整先送外部评审再落盘。
2. 每个阶段（P0–P5）的**进入**以退出条件核验为准，不以时间为准；每个阶段的**收手点**必须产出可独立复核的证据目录（`summary.json` / `summary.md` / `run_identity.json` / 日志 / 取证图）。
3. 固定评审节奏：每轮大实验（三种子评估、数据池扩容、口径修订提案、部署申请、多趟实车验收）完成后送 Antigravity 审查，裁定留档；评审期间不并发启动下一轮重实验。
4. 任何"为了过门"的口径改动视为事故：回滚、留档、重新预注册。
5. **与既有计划文档的效力关系**：本方案取代历史阶段方案（`docs/DEVELOPMENT_PLAN.md`、`docs/ROADMAP_20261104.md`、`docs/T16_CROSS_DOMAIN_LANE_DEVELOPMENT_PLAN.md` 的阶段排期口径），其历史实测结论原样留档不删改；若 `docs/HANDOVER_FOR_NEXT_AI.md` 的支线任务排期与本方案主线冲突，**以本方案及 `AGENTS.md` 为准**（见 §2.4）。

---

## 2. 项目定位、能力边界与非目标

### 2.1 三层能力必须分开表述

| 层次 | 是否在做 | 对应资产与终点定义 |
| --- | --- | --- |
| ① 真实道路**图像感知**（真实照片/行车记录仪/手机竖拍 → 路面 + 7 类标线矢量） | 是，第二核（独立排期） | `road_perception/`（CQ-RoadNet）。终点 = 真实照片低虚警、翻车回归集全过、跨域 6 基准可复现、可导出做**离线/桌面推理**；不等于装车 |
| ② 仿真内的**真实物理闭环**（BeamNG.tech 内物理车辆闭环驾驶） | 是，主线 | `beamng_autopilot/` 严格 FSD 栈。交接文档中的"实车在环"指游戏内物理车辆，不是现实中的车 |
| ③ **物理真车部署**（真实世界车辆上路） | 否，从未做过 | 仓内无真实硬件接口、无功能安全（ISO 26262）/预期功能安全（ISO 21448）资产、无真实里程验证。若未来有硬件合作方与安全工程条件，**单独立项**，不在本方案内 |

### 2.2 主线终点（"完美"的可验收定义与分级矩阵）

在 BeamNG.tech 仿真内，感知优先的严格 FSD 栈在**预注册的多地图 × 多时段 × 多天气场景套件**中，以**冻结权重、冻结阈值、三种子复现**的方式做到：零碰撞、零压线、零驶出铺装、零安全门违规、零控制权冲突；全部证据链（数据哈希、源码哈希、评估输入、判据输出、视觉取证）可被第三方独立复算。

**终点分级（避免"完美"不可达而永远结不了项，同时杜绝把"原地卡死"包装成成功）**：

| 场景等级 | 典型场景范围 | 安全底线（零容忍） | 任务验收要求 | "合法降级停车"裁定规则 |
| --- | --- | --- | --- | --- |
| **L1 核心场景** | 标线清晰的铺装道路（如 `east_coast_usa` / `west_coast_usa` 白天晴天、斑驳树影、常规弯道） | `damage=0`、`painted_cross=0`、`body_cross=0`、`max_edge_over_m<=0.10`、`max_body_edge_over_m<=0.10`、`ref_side_flips=0`、`segmentation_loaded=True`、`exclusivity=ok` | 连续 3 趟达到预注册最小行驶距离（如 `>=60 m` 起步，随场景升级）、无接管完成、停滞率与横向/舒适指标落入预注册区间 | 瞬时异常后安全刹停算安全通过但**不算 L1 任务通过**；若核心场景反复停死，按任务 FAIL 归因 |
| **L2 扩展场景** | 夜间、雨/雾/黎明低照度、无标线路段、施工/静态障碍、窄路/急弯、复杂路口 | 同 L1（安全底线不因场景难而降级；任何缺列仍为 `UNKNOWN -> FAIL`） | 完成预设分段里程，**或在真实感知/几何不可行条件下执行可审计的合法降级停车** | **必须同时满足 4 项**才算安全成功：① 触发原因有明确可追溯遥测（如真实无标线/障碍阻断/低置信超时）；② 停在铺装路面安全态且零安全底线违规；③ 不是权重缺失/进程冲突/配置错误所致；④ 排除原地 0 m 起步死锁 |

### 2.3 非目标（近中期）

- 不做物理真车部署；不把 ①② 的成果外推为"真实道路上路能力"。
- 永不使用"地图/导航中线 + 固定横向偏移"作为横向落点、转向基准或压线判定（`AGENTS.md` 铁律；地图 `DecalRoad` 边缘如 `edge_over` / `body_edge_over` 仅作只读真值度量，永不进入控制回路）。
- 不为 Steam 兼容路径（窗口截屏、Lua 射线、经典 CV 回退、YOLO 2D 反投影）新增功能或做优化，仅保底不坏（`AGENTS.md` Tech-first 原则）。
- 不靠放宽阈值、挑种子、事后选择 `best.pt`、小池调参换取"通过"。
- 不绕过 BeamNG 授权（不碰 `tech.key`、不改系统时钟、不 patch 授权检查）；授权失效时只走官方续期，在线工作自动转入离线任务队列。
- 大规模 RL in-the-loop、V2X、LLM 决策列为远期研究，不进主验收。

### 2.4 双核感知栈的长期分工与收敛规则（消除口径冲突）

仓内并存两套学习感知栈：`beamng_autopilot/vision/`（原生 536×403 三分类 `SegUNet (strip)`，服务 BeamNG strict FSD 主线）与 `road_perception/`（`CQRoadNet` 路面 + 7 类标线矢量化，服务真实照片/桌面推理第二核，并提供单向桥接 `road_perception/beamng_bridge.py` 与 `scripts/m5_cq_fsd_drive.py`）。两者按以下规则协同，禁止无序双轨内耗：

1. **资源与主线优先权**：在 P0–P2 主线未收口前，BeamNG 闭环主线唯一演进对象是原生 536 `SegUNet (strip)`；`road_perception/`（P4）独立排期，不抢占 P0–P2 的 GPU 机时、评审队列与闭环验收资源。
2. **代码单向隔离**：`road_perception/` 核心代码严禁 `import beamngpy` 或引用游戏专有逻辑；桥接代码严格收敛在 `road_perception/beamng_bridge.py`。
3. **未来汇合前置门槛**：只有当 `CQRoadNet` 同时满足以下三项条件后，才允许单独立项评估其进入 BeamNG 闭环作为备选或替代感知头：
   - 实拍翻车回归集（夜景高光建筑立面、绿色/彩色非机动车道）虚警治理全部通过，且 6 基准跨域矩阵复跑可复现；
   - 在与原生 536 `SegUNet` 完全相同的冻结评估套件（s51_x236、原生 536 独立道路留出集、P_fold）上完成同口径三种子离线对比，且实时学生模型延迟满足闭环预算；
   - 走独立预注册完成 Tech 在线闭环 A/B，并在 `scripts/m5_acceptance_gate.py` 全部硬门禁上不低于同期主线模型。
4. 在上述门槛满足前，**不执行** `HANDOVER_FOR_NEXT_AI.md` 中"用 `CQRoadSemanticHead` 接管 BeamNG 闭环主驾"的计划，以防两套感知线相互干扰。

---

## 3. 现状基线（2026-12-13，代码基线 `e22eb18`；方案 v2 文档基线 `6ddbb74`）

### 3.1 技术栈、数据池与环境

- **闭环主线栈**：原生 536×403 三分类分割（0=背景 / 1=沥青 / 2=标线）→ 标线提取与车道配对/参考线（`lane/`）→ 占据栅格/候选轨迹规划与速度剖面（`occupancy.py` / `planning/`）→ `SafetyMonitor` 与限幅器 → `PurePursuit` / `SpeedController` / 15 Hz 控制子步 → 最终发送时效门。
- **冻结训练数据池**（`logs/m5_seg/curated_native536_20261211/{train,val}/`）：
  - `train/`：9 目录 2397 帧（`east_coast_usa` 6 目录 1818 帧 + `west_coast_usa` 3 目录 579 帧）；
  - `val/`：7 目录 161 帧（`utah` 2 目录 65 帧 + `west_coast_usa` 阴影 5 目录 96 帧）；
  - 合计 2558 帧，`dataset_id=e70167e92deda9ca82175cabf4047fc5fc11303af553210ad89cf6b5bcc52f68`；训练↔验证同图最小距离 502.4 m、`road_id` 交集 0、图像哈希交集 0；全部 `truth_contract=v1` / `label_source=engine_verified` / `channels.ROAD=measured` / `channels.LINE=measured`。
- **当前部署权重**（只读基线）：`logs/m5_seg/seg_model/best.pt`（`v34_stripW_43`，SHA256 `fb643d5af3d5967e61a623df9265344567ea933fa0b89c1635307dc463d47e22`），训练与评估前后自动核对，当前未变。
- **环境**：Windows 11、RTX 5070 12GB（CUDA 12.8）、Python 3.10 `.venv`、BeamNG.tech 0.38.5.0 / `beamngpy` 1.35.1、Tech 默认端口 47000；Shell 统一使用 PowerShell 7（`pwsh`）。

### 3.2 Round-1 结论与归因（永久留档不变）

- Round-1 三种子（`logs/experiments/native536_3seed/eval_20261212_211442/`）：`evaluation_completed=true` / `promotion_pass=false`（全部三个 `checkpoint_last.pt` C1 PASS、C4 三对差 ≤0.0196 PASS，但 C2 与 C3 FAIL），结论永久留档，不覆盖、不重跑。
- **关键缺陷 `803b29c`**：`scripts/m5_train_seg.py` 缩放增强时 `np.pad(label, (pad,))` 把行 padding 广播到两轴，导致 label 横向撑宽错位，污染了 Round-1 全部三种子训练；已修复并补充几何断言与 150 种子回归测试（`tests/test_seg_aug_geometry.py`）。
- **证据链补齐**：`run_identity.json` 补齐 `prereg_sha256` / `doc_prereg_sha256` / `runner_sha256` / `evaluator_sha256`（`048e4cf`）；只读诊断入口（`scripts/m5_native536_round1_diagnostics.py`：C2 `c1` vs `c12`、`P_fold` noon/night 拆分、标线像素面积）与单种子探索入口（`scripts/m5_native536_round2_explore.py`）已版本化。

### 3.3 单种子探索与 Round-1 实测对照（统一 `class_counts_for` 像素混淆矩阵口径）

均为 `seed=42`、12000 步、40 epoch、102320 LINE slots（train 95880 + val 6440）、`masked=0`、`source_unchanged=true`：

| 模型 | `P_noon` 线 IoU | `P_night` 线 IoU | `P_fold` 合并线 IoU | `holdout` 线 IoU | trip 46–68 mean / min | C1 | C2 | C3 | `f56 own` / `f56 grass` / `grass_max` |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| 部署 `v34_stripW_43`（参考，非候选） | 0.5034 | 0.8826 | 0.5559 | 0.3671 | 0.4703 / 0.3833 | FAIL | 参考 | 参考 | **0.4833 / 0.0800 / 0.1400** |
| Round-1 `s42_last`（受 `803b29c` 污染） | 0.2921 | 0.9125 | 0.3820 | 0.5479 | 0.9036 / 0.9000 | PASS | FAIL（10 帧） | FAIL | 0.9000 / 0.1800 / 0.2000 |
| **控制臂 `whiteaug000`**（seed42） | **0.7221** | **0.8961** | **0.7512** | **0.5348** | **1.0000 / 1.0000** | PASS | 仅 `f15`（57 vs 60，少 3 格） | PASS（12/12） | **1.0000 / 0.1400 / 0.1800** |
| 增强臂 `whiteaug035`（seed42） | 0.7318 | 0.9100 | 0.7616 | 0.5486 | 1.0000 / 1.0000 | PASS | `f13`/`f14`/`f15`（各少 3 格） | PASS（12/12） | 1.0000 / 0.1600 / 0.1800 |

> **口径注记**：
> 1. `holdout` 线 IoU 与 `m5_seg_eval_matrix.py` 报告存在 0.0003–0.0008 微差（部署 `0.3674` vs `0.3671`、`s42_last` `0.5487` vs `0.5479`），因 `class_counts_for` 使用全集全局混淆矩阵（C3 判据官方口径）；
> 2. 控制臂与增强臂的 C3 结论系基于各自 `diagnostics_last_best/diagnostics.json` 对照冻结参考 `class_counts_deployed.json` 按 `criteria_c3()` 复算 12/12 项全通过（`m5_native536_round2_explore.py` 本身不输出 C3 门禁，正式结论仍须等 Round 2 三种子 `--gate`）；
> 3. `f56` 草地外扩实情：控制臂相对 Round-1 三份 last（`f56 grass=0.18`，`grass_max=0.20–0.22`；若含诊断用 best，最高为 `0.24`）有明显收紧（降至 `0.14 / 0.18`），但**仍高于部署**（`0.08 / 0.14`，分别高出 +0.06 / +0.04），不可误称"与部署持平"。
> 4. **外部评审裁定**：Round 2 冻结**控制臂**（`white_line_aug=0.0`）；修复 `803b29c` 后，Round-1 其余 9 个 C2 失败帧在控制臂上已全部清零，仅剩 `f15`（`c1=57`、`c12=57` 均少 3 格）；视觉核验确认 `f15` 属部署模型把白线外土肩/草边误判为沥青造成的假回归，控制臂实际正确切齐铺装路缘；不跑 `line-weight 1.5`；C1–C4 阈值与 `checkpoint_last.pt` 唯一主候选口径一字不动。

### 3.4 工程健康度快照（实测）

- **离线门禁**：最近全量门禁 `5212 passed / 1 skipped`（`gate_20261213_002936.log`）；`m5_offline_validate.py` 全绿。
- **技术债棘轮**（`scripts/m5_debt_meter.py --check`）：PASS，173 个库文件，当前实测 `except_exception 328`（较基线 331 减少 3）、`silent_except 55`（较基线 58 减少 3）、`prints 169`、最长函数 `2517` 行。
- **文档索引**（`scripts/m5_docs_index.py --check`）：PASS，当前纳管 **563 篇**（预注册↔结果已配对 236 篇，无正文入口 51 篇）。
- **已落地基础护栏**：fail-closed（无部署模型拒绝静默退经典 CV）、横向遥测契约（`LATERAL_FIELD_CONTRACT.md`）、12 项实车硬门禁（`scripts/m5_acceptance_gate.py`）、`run_identity` 证据链、teleport 跨代感知作废（`5e34975` / `bdd1623`）、进程独占守卫（`psutil`）。
- **已知轻量卫生债**：仓内遗留 2 个临时脚本（`scripts/_tmp_ground_diag.py`、`scripts/_tmp_lane_diag.py`）；`beamng_autopilot/pinned_weights.json` 停留在 `2026-09-14` 且未登记 SHA256；`docs/T16_STAGE37_LIVE_20261202.md` 单文件已膨胀至 7810 行。

### 3.5 已知结构局限与闭环下游阻断（必须正视，不可被离线分数掩盖）

1. **现有评估集的代表性局限**：
   - `holdout_west_clean`（30 帧）**全部是 192×144 低分辨率**，且与 `train_west` 共享 `m5auto_a0..a4` 场景模板、无 `road_id/station_m` 空间隔离（只是"采集批次留出"，不是独立道路或原生 536 泛化证据）；
   - `P_fold` 仅 **13 帧**（`noon_clear` 10 + `night_clear` 3），样本极小且无雨/雾/黎明；
   - 当前 2397 帧训练池仅含 `east`（1818）与 `west`（579）较暗沥青，**不含 `utah`、`italy` 或亮色浅灰混凝土路**（`utah` 仅 65 帧在 val 且存在引擎漏标黄线）。
2. **已定位但尚未在闭环收口的 4 条下游瓶颈**（见 `docs/T16_STAGE37_LIVE_20261202.md` §7–§8.85）：
   - **纯沥青投影挖空耦合**：`beamng_autopilot/fsd_stack.py`（L1602）与 `vision/segmentation.py::_argmax_masks`（L1076）投影到 `grid.drivable` 时只取 `pred == 1`（纯沥青，不含 `pred == 2` 漆线）。标线召回提升后，清晰漆线可能在 BEV 可行驶层里挖空、影响 `lane_drivable.frac` 与 `no_drivable_path`（P0 不动冻结口径，P1/P2 必须离线回放量化）；
   - **真模型粗掩码锯齿丢候选**：部署 `v34_stripW_43` 实车前哨（s39 r1）虽将 `max_edge_over_m` 降至 **0.0**，但粗掩码在世界系投影产生边缘抖动（`jagged_right_m` 中位数 0.827 > 门限 0.45），导致 `collect_drops` 在配对前丢掉 38 个候选、`two_sided` 仅 32/71、`ref_side_flips=12` 触发硬门禁 FAIL；
   - **单边推断触发转向权限钳位**：s38/s39 中单边推断帧占比高（50/72），导致 `REF_STABILITY_LIMITED_STEER=0.15` 频繁钳住回正转向；根因在双侧配对率与候选收集，严禁靠盲目调大钳位值遮掩；
   - **异步链路与规划耗时抖动**：s57 async 2×2 实测显示 `async_on` 下 `tick_ms.plan` 从 ~10 ms 涨至 21–45 ms、`frame_ms` 与 `tick_ms.total` 存在墙钟差额，且路径短于制动距离时触发 `refused_short_stop`；同时仓内仍有 7 个未标定实验开关默认关闭（见 §5-M8）。

---

## 4. 总体方法论与工程原则

1. **先机器后能力**：数据、训练、评估、证据全部哈希化、版本化、不可事后修改，能力扩张才可信。
2. **测量先行**：任何新目标先测基线再冻结数值；禁止拍脑袋指标。
3. **预注册驱动**：训练、扩池、场景验收、口径修订全部先预注册；结果无论好坏原样留档。
4. **三种子 + 唯一主候选**：`checkpoint_last.pt` 为唯一晋级候选；`best.pt` 仅作诊断；种子对差异（C4）用未舍入原值计算。
5. **fail-closed**：感知不可用 → 刹停/保持当前航向直行/落到路面安全点；`INCOMPLETE` 与 `UNKNOWN` 永不装作 `PASS`；缺失帧、缺列、NaN、参考文件变化一律中断或判 `FAIL`。
6. **安静机器**：延迟测量、训练、评估不并发 `pytest` 或游戏等重负载；延迟取双遍较小 p50/p95。
7. **实验隔离**：探索臂与正式臂目录物理隔离；无效实验归档并注明原因；训练中改源码自动判 `invalid`；中断续训要求前后源码与数据集哈希完全一致。
8. **评审即流程**：大实验收手即送审，裁定留档后再开下一轮；每轮按 `AGENTS.md` 六步链与送审回执规范交付。
9. **评估集卫生**：冻结评估帧（`s51_x236` trip、`P_fold`、`holdout_west_clean`、未来原生 536 独立道路留出集）**及其时间/空间近邻帧永不进入训练数据，也不得针对具体帧做人工修补或逐帧调参**；主动学习只从为训练目的新采集的帧挖掘，严禁从评估集挖"失败帧"。**如实披露选择偏差**：Round-2 两臂探索已使用上述旧集作对照并据此选定控制臂，因此这些旧集属于"协议选择集"，不是从未触碰的独立终验集；Round 2 仍按原冻结判据评估，但不得宣称独立终验。P1 另建原生 536 独立道路留出集与里程碑确认集（用前预注册），承担后续独立确认。
10. **结论适用范围**：离线像素指标通过 ≠ 离线回放通过 ≠ 在线闭环能力；所有结论必须标注证据层级（`L0 像素指标` / `L1 离线回放` / `L2 在线闭环`），禁止跨层级外推。

---

## 5. 分模块详细方案

### M1 感知分割（主线核心）

- **现状**：原生 536×403 三分类 `SegUNet (strip)`；RTX 5070 实测推理延迟 p50 ~16.4 ms / p95 ~17.2 ms；修复 `803b29c` 后，控制臂单 seed 在 `P_noon`（0.5034→0.7221）、`P_night`（0.8826→0.8961）、`holdout`（0.3671→0.5348）与 tree-shade trip 46–68（0.4703→1.0000）全面反超部署；`f56 grass / grass_max` 较 Round-1 改善至 `0.14 / 0.18`，但仍高于部署 `0.08 / 0.14`。
- **近期（P0–P1）目标**：
  - P0 完成无污染三种子基线并锁定 `f56 grass / grass_max` 三种子分布；
  - P1 建成**原生 536×403 独立道路留出集**（解决当前 192×144 30 帧 + 13 帧 P_fold 样本过小与分辨率失配问题）；
  - 针对性补齐亮色浅灰/混凝土路、土肩/草边硬负例与 `utah`/`italy` 干净样本，使旧集零回归、草地外扩收敛受控。
- **远期（P2+）目标**：雨/雾/黎明/低照度条件集指标不塌（容差先测基线再预注册）；输出帧间掩码稳定性与校准置信度供安全门消费。
- **路线**：Round 2 三种子基线 → 建原生 536 独立道路留出集 → 主动学习扩池（只采训练池中"模型失败但肉眼可判"帧，每批 20–40 帧，逐批哈希入 manifest）→ 条件集分项报告 → 时序/不确定性研究。
- **红线**：164 帧小池调参永久封禁；不改 `_qualification_mask`；新条件集先预注册再看结果。

### M2 数据与标注治理

- **现状**：采集 → 审计（`m5_seg_dataset_audit.py`）→ 冻结 → 逐文件 SHA 清单全流程可信；`paint_source=engine_verified`。
- **目标**：多地图多条件版本化数据池（按需从 2558 帧向万帧级演进），每帧可溯源（采集脚本版本、机位、地图、时段、天气、`road_id`、位姿）；人工抽检标注一致率目标提案 ≥98%（冻结前实测基线）；train/val/holdout 零空间与哈希泄漏由工具强制。
- **路线**：
  - 数据集严格版本化（扩池 = 新 `dataset_id`，旧池永不可变）；
  - **P1 头号资产**：独立采集并冻结 **Native-536 Held-out Road Benchmark**（与全部训练集零 `road_id` / 场景模板重叠、同图空间隔离 ≥500 m，覆盖亮色混凝土、白/黄双线、斑驳树影、夜间与恶劣天气）；
  - **C2 取证图只用于归因与口径修订，永不回流训练池**（评估帧及其近邻帧永不入训练，见 §4-9）；
  - 负例池（灌木机位、土肩/草边误判、引擎漏标路段如 `utah` 漏标黄线）单独登记与隔离；
  - 外部数据源入库前必走许可与来源合规审计（沿用 BDD100K/RLMD/Comma10K 许可审计先例）。
- **红线**：坏机位/静止死锁数据永不进正样本；冻结池一个字节不改。

### M3 训练工程与实验治理

- **现状**：串行三种子 runner（`scripts/m5_native536_3seed_train.py`）、逐文件输入清单核验、训练期源码哈希比对、checkpoint 严格验收、探索/正式目录物理隔离。
- **目标**：一条命令 + 一个哈希完整复现任意一次正式训练；无效实验自动归档（如 `native536_3seed_invalid/`、`native536_round2_explore_invalid/`）；探索产物物理隔离，绝不混入晋级矩阵。
- **路线**：
  - **P0 必补**：为 `m5_native536_3seed_train.py` 增加 `--prereg-doc` 参数（消除 `run_summary.json` 中硬编码 Round-1 协议名的隐患）；正式三种子 argv 显式加入 `--white-line-aug 0.0`，`run_seeds()` 验收时要求 `white_line_aug == 0.0` 与 `bn_anchor_orig_requested == False`。`verify_checkpoint()` / `inspect_seed_output()` 应以参数接收预期增强值，**不得全局写死 0.0 而误伤 `m5_native536_round2_explore.py --aug 0.35` 的产物复验**；扩展 `GAME_EXES` 同时拦截 `BeamNG.drive.exe` / `BeamNG.drive.x64.exe`。P0 期间**不改动 `scripts/m5_train_seg.py`** 以锁定 `trainer_sha256`；
  - **Round 2 冻结超参**：控制臂 `white_line_aug=0.0`、`line-weight 2.0`、`--aug-dappled-shadow`、`--aug-scale 0.15`、`--bn-anchor-orig` 关闭、init `logs/m5_seg/ssl_strip_W_43.pt`、40 epoch × 300 步 = 12000 步、seed `42 / 1337 / 2026`；
  - **P1/P3 演进**：在 `m5_train_seg.py` 的 `train_args` 中补录 `aug_scale`（当前仅存于 argv）；确立断点续训强约束（续训前强制校验 `source_sha256` 与 `dataset_id` 一致，禁止改源码后续训）。
- **红线**：训练中不改源码；不并发重活；不 `git stash`。

### M4 评估、门禁与外部评审

- **现状**：离线 C1–C4 冻结判据、双遍 `m5_seg_eval_matrix.py`、部署三参考（lane/class/bands）逐位复算、quiet 检查、`INCOMPLETE` 语义；在线 12 项硬门禁（`scripts/m5_acceptance_gate.py`）。
- **目标**：构建**三层递进验证漏斗**（`L0 像素/trip 门禁` → `L1 离线回放夹具` → `L2 在线 12 项硬门禁`）；失败自动产出视觉取证；评估器参数化跨 Round 复用；历史回归只增不改。
- **路线**：
  - **P0 任务 1**：改造 `scripts/m5_native536_3seed_eval.py`——对三份 `checkpoint_last.pt` 主候选增加只读 C2 失败帧取证（`c2_fail_overlays/<model>_f<idx>.png` 四联图：原图 / 部署掩码 / 候选掩码 / `dep=1 & cand=0` 差异，缺失格 fwd/lat 坐标写入 summary）；C2 的 `idx` 沿用 lane_ahead **0-based 行号**，读取 `frame_d{idx+1:05d}.npz`（如 `f15 -> frame_d00016.npz`），不得复用 band 的 1-based 编号；增加 `--base-dir` 与 `--prereg-doc` 参数（消除 `BASE`、`PREREG_DOC` 及 L607/L629 硬编码字面量）；扩展 `check_quiet_environment()` 覆盖 `m5_native536_round2_explore.py`、`train_road_perception.py`、`eval_cross_domain.py` 与 `beamng.drive`；
  - 沉淀"假回归口径修订提案模板"（修 C2 必须三种子全套视觉证据 + 独立预注册立项）；
  - P1/P2 将 `s51_x236` 与 1685 帧离线配对回放（`scripts/eval_beamng_lane_pairing.py`）接入标准晋级前诊断报告。
- **红线**：Round-1 结果永留原样；`INCOMPLETE` / `UNKNOWN` 语义不可削弱；P0 不改 C1–C4 任何判定逻辑。

### M5 车道配对 / 参考线 / 占据栅格

- **现状**：纯感知横向基准、双侧配对几何约束、参考稳定性门、土肩剥离、失效 fail-closed；但 s39 真模型实车暴露两项关键上游耦合：粗掩码锯齿丢候选（`collect_drops` 38 处、`jagged_right_m` 中位数 0.827、`ref_side_flips=12`）与 `fsd_stack.py:1602` 纯沥青 `pred==1` 投影挖空风险。
- **目标**：白线地图双侧 `two_sided / paired` 连续性与 `in-lane` 达预注册目标，`ref_side_flips == 0`；无线/路口等难例有明确可复现的"降级即停"行为与回归测试。
- **路线**：
  1. Round 2 感知达标后，先在离线回放上复测 `two_sided` / `paired` / `collect_drops` 基线，确认粗掩码在 `_mask_to_markings` 中心线拟合阶段的抖动根因（从掩码骨架/中心线平滑入手，而非放宽锯齿门）；
  2. 离线回放对比 `grid.drivable` 投影采用 `road`（`pred==1`）vs `road | line`（`pred==1|2`）对 `lane_drivable.frac`、`no_drivable_path` 与 `edge_over` 的影响，有充分证据后再走独立预注册决定是否变更；
  3. 把 `out.meta["line_candidates"]` 接入逐帧遥测，使每次候选丢弃可审计；难例固化为离线回放测试集，几何改动必须附离线前后对照。
- **红线**：不放宽 `LANE_BOUNDARY_MAX_JAGGEDNESS`（0.45）、`REF_STABILITY_LIMITED_STEER`（0.15）、`ref_side_flips` 门；不加 `heading-road-bearing` 回拉；绝不引入地图横向偏移。

### M6 规划与候选轨迹

- **现状**：占据栅格投影、轨迹扇候选、真曲率速度剖面、滞回、仲裁；s57 实测暴露 `async_on` 下 `tick_ms.plan` 从 ~10 ms 升至 21–45 ms 与 `refused_short_stop`。
- **目标**：弯道候选与安全门零冲突；预注册静态障碍场景能稳停、满足几何净空时能安全绕行（绕行仍以感知为唯一横向依据）；每帧候选否决原因与 `refused_short_stop` 归因完整落盘、可离线确定性回放。
- **路线**：`s51_x236` trip + s39/s57 典型片段做成规划离线回归夹具 → 排查并压降 `tick_ms.plan` 波动 → 注册窄路/急弯/坡道/静态障碍场景 → 动态障碍列为后期（需感知时序与稳定追踪前置）。
- **红线**：单次里程不算验收；`offroad_false_ratio` 不当 FP 门；不把未标定的 `BEAMNG_LONG_PLAN` 打包默认开启。

### M7 安全监控与 fail-closed 体系（含故障注入矩阵）

- **现状**：`SafetyMonitor` + `ReverseGuard` + `PathHold` + `obstacle_risk` + 最终发送时效门 + 遥测契约 + 进程独占守卫；已有大量单测，但尚未汇总为全覆盖故障注入矩阵。
- **目标**：以下故障注入矩阵逐项有自动化离线测试（并在 P2 抽样做 Tech 闭环验证），证明任意故障下"车可靠停住或合法降级，绝不盲走"；任意一次运行可审计权重/代码/地图三要素。

| # | 故障模式 | 注入点 | 预期 fail-closed 行为 | 当前覆盖与待补缺口 |
| --- | --- | --- | --- | --- |
| F1 | 部署权重缺失 / 损坏 | `Segmenter` 初始化 | strict+sensor 直接 `SegmentationModelError`（exit 6），拒绝静默退经典 CV | 已覆盖（s38 后补齐）；保持回归 |
| F2 | 单帧推理异常 / 输出 NaN | `SemanticHead` | 输出 `road=zeros` + `road_mask_valid=False`，不产标签、不造假可行驶层 | 已有基础测试；补 NaN/Inf 概率图注入 |
| F3 | 连续丢线超 `MAX_AGE_S` | `line_evidence` | `expired=True` → 参考失效 → `PathHold` 限时后安全刹停 | 已有单测；补端到端多帧序列回归 |
| F4 | 参考线整车宽翻面（>1.2 m） | `limit_reference_slew` | 不单帧瞬移，保持或按有界步长（≤0.4 m/tick）释放并清 `fresh_obs` | 已覆盖（s37 后补齐）；保持回归 |
| F5 | 栅格为空 / `no_drivable_path` | `OccupancyGrid` / `SafetyMonitor` | 宽限窗口重校验不通过即硬停，禁止借规则/地图线越权 | 已有单测；补接触带障碍叠压测试 |
| F6 | 传感器/规划陈旧超时 | 最终发送门（send gate） | 过期控制按硬停契约收尾，记录发送年龄下界 | 已覆盖（T18/10-11 修复）；补边界抖动测试 |
| F7 | `teleport` 后异步旧代结果回写 | `LatestJobRunner` / `FSDStack` | 按 `generation` 作废并丢弃旧帧，不产生幻影墙或跨地点参考 | 已覆盖（`5e34975` / `bdd1623`） |
| F8 | 并发多控车进程冲突 | `exclusivity` 守卫 | 启动拒止或 `m5_acceptance_gate.py` 判 FAIL（`psutil` 缺失同样 FAIL） | 已覆盖；补异常进程枚举失败回归 |
| F9 | 低速溜坡 / 撞后反弹倒行 | `ReverseGuard` | strict 下 `ReverseManeuver.enabled=False`，负前向速度立即制动 | 已有单测；补陡坡起步边界测试 |

- **路线**：整理现有 fail-closed 单测映射到 F1–F9 矩阵，补齐所有缺口用例，并形成单命令故障注入回归套件；安全门行为写入运行手册。
- **红线**：`BODY_COV_MIN_OBS_FRAC`（0.3）不降；安全门只能加不能减。

### M8 控制（Pure Pursuit / 速度）与未标定实验开关治理

- **现状**：`PurePursuit` + 曲率前馈 + `SpeedController` + `ReverseGuard` + 15 Hz 控制子步（`FSD_CONTROL_SUBSTEP_HZ`）。**澄清**：`drive_in_lane(True)` 修的是 `scripts/m5_collect_seg.py` 中 BeamNG 自带 AI 的**采图行车视角**（从源头消除骑中线数据），与本项目 FSD 控制器无关；控制器横向基准始终来自感知。
- **目标**：感知与配对达标后，横向误差 p95、曲率变化率、`steer_jerk`、纵向 jerk 有实测基线、预注册目标与回归；低速与弯道不画龙不震荡。
- **未标定实验开关治理**（仓库内现有 7 个默认关闭开关：`BEAMNG_STEER_BLEND`、`BEAMNG_LONG_PLAN`、`BEAMNG_DRIVE_MODES`、`BEAMNG_SEG_PROB_GATE`、`BEAMNG_SEG_ZONES`、`BEAMNG_ASYNC_HEADS`、`BEAMNG_LATERAL_RL`）：
  - 全部维持默认关闭，**严禁在未标定状态下打包同时开启**；
  - 若某开关进入候选评估，必须单变量先过离线回放，再走预注册同路线 Tech A/B，证明在零安全回归下带来明确收益，经评审签认才可讨论默认化。
- **红线**：不为凑横向指标改感知口径或加地图兜底。

### M9 闭环场景库与总验收

- **现状**：`s51_x236` 69 帧离线 trip 冻结基准；`scripts/m5_acceptance_gate.py` 12 项实车硬门禁（`damage_total`、`road_off`、`body_cross`、`painted_cross`、`ref_side_flips`、`distance_m`、`segmentation_loaded`、`max_edge_over_m`、`max_body_edge_over_m`、`termination`、`exit_code`、`exclusivity`）；`s57_async2v2_prereg.json` 冻结对照协议。
- **目标**：建立版本化场景注册表（多地图 × 时段 × 天气 × L1/L2 等级），每条场景显式声明：合法机位校验（可行驶像素/植被/亮度门）、`--goal X Y` 合法路网导航目标（`AGENTS.md` 硬约束）、最小行驶距离、允许的 L2 合法降级条件；总验收 = 冻结权重在全注册表内连续多趟 + 三种子复现通过 `m5_acceptance_gate.py`。
- **路线**：先扩离线可回放场景（便宜、确定、高覆盖），再在用户明确授权与 BeamNG 授权有效前提下扩在线 Tech 闭环；每趟在线验收严格串行、单实例、进程清理确认。
- **红线**：`logs/experiments/shadow_fix/s57_async2v2_prereg.json`（trips/顺序/2.0 Hz/阈值/模型）永不动；不加第三降权臂；不拿无 `--goal` 的错配运行当失败或成功证据。

### M10 性能与延迟（端到端 tick 预算分解）

- **现状**：离线模型推理采用 `m5_seg_eval_matrix.py` 双遍取 min p50/p95 + quiet 检查（当前部署与 Round-1 模型在 RTX 5070 上均为 p50 ~16.4 ms / p95 ~17.2 ms）；闭环 `2.0 Hz`（500 ms 周期）+ 15 Hz 控制子步下，实测瓶颈往往**不在模型单帧推理**，而在 `range` 聚类（历史曾达 259 ms）、`tick_ms.plan`（s57 async 下 21–45 ms）及 `frame_ms` 与 `tick_ms.total` 之间的墙钟差额。
- **目标**：建立端到端 tick 分解基线与预算表（按环节记账：图像抓取 / 预处理 / 分割推理 / 掩码后处理 / BEV 投影 / LiDAR 取点与聚类 / 配对与规划 / 控车 I/O），所有延迟与 deadline 违反纳入晋级评估与 `REPORT_FORMAT.md` 必报项。
- **路线**：先用安静机器 profile 拿到各环节 p50/p95 基线再冻目标 → 优化按风险从低到高排序：① 定位并消除 `frame_ms - tick_ms.total` 隐性等待与死计算 → ② 稳住 `tick_ms.plan` 与异步 range 队列 → ③ 必要时再评估分割模型导出（ONNX/TorchScript，须附逐像素数值等价测试）。
- **红线**：延迟实验不与 `pytest`/训练并发；不为降延迟改评估或安全门语义。

### M11 部署治理与发布（标准化 SOP）

- **现状**：部署权重路径 `logs/m5_seg/seg_model/best.pt` SHA 锁死、评估前后自动核对；但 `beamng_autopilot/pinned_weights.json` 停留在 `2026-09-14` 且未登记 SHA256，尚未建立标准化发布与回滚演练记录。
- **目标**：把部署变成可审计、零歧义的显式人为动作，做到可一键回滚且回滚动作经过实测验证。
- **标准化发布与回滚 SOP**（每次晋级必须逐项打勾，缺一不可）：
  1. **准入凭证齐备**：三种子 `--gate` 全绿（`evaluation_completed=true` & `promotion_pass=true`）+ Antigravity 外部评审放行 + 人类 LINE 拼图最终签认；
  2. **离线留痕备份**：将当前线上 `logs/m5_seg/seg_model/best.pt` 复制归档至带旧 SHA 前缀的只读备份位（严禁直接覆盖未备份的上一版）；
  3. **测试目录回滚演练**：在隔离测试目录中先演练一次"切换新权重 → 核验新 SHA → 回滚旧权重 → 核验旧 SHA 逐位一致"，留存演练日志；
  4. **显式替换与台账同步**：经用户明确授权后替换部署权重，同步更新 `beamng_autopilot/pinned_weights.json`（登记路径、完整 SHA256、来源 `dataset_id`、预注册文档与生效日期）并提交独立变更说明；
  5. **敏感资产红线**：仓库及日志永不出现 `tech.key` / `*.key` / 凭证原文。
- **红线**：无全绿 + 人工签认绝不部署；本方案任何阶段不自动部署。

### M12 CQ-RoadNet 真实道路图像感知线（第二核，独立并行）

- **现状**：独立 CV 包 `road_perception/`（7 类标线矢量化、通道资格损失、跨域训练、`scripts/road_perception_studio.py` Web 工作台、ONNX/TorchScript 导出、16 项单测通过）；`docs/HANDOVER_FOR_NEXT_AI.md` 诚实记录了夜景骑行实拍彩色非机动车道满屏虚警（建筑发光百叶窗/树冠/天空误检标线）等翻车案例。
- **目标**：真实夜景、强眩光与彩色非机动车道虚警显著下降（以固化翻车图回归集为硬尺）；跨域 6 基准矩阵（`scripts/eval_cross_domain.py`）可复跑；与 BeamNG 栈保持单向桥接且受 §2.4 汇合门槛约束。
- **路线（独立排期，不抢 P0–P2 主线机时）**：
  1. 固化用户实拍翻车图与同批正常实拍图为冻结回归集（含真值/负例标注与视觉拼图）；
  2. 治理虚警三板斧：改进路面包络门控（兼容绿/红彩色铺装）+ 局部高频纹理方差抑制（拦截周期性发光建筑立面）+ 视平线/仰角物理截断（拦截高空悬浮线段）；
  3. 补充彩色铺装、夜间街景硬负例微调，并推进黄虚线/导向箭头类平衡与全量集训练；
  4. 复跑 6 基准矩阵并归档对比报告。
- **红线**：`road_perception/` 核心包永不 `import beamngpy`；历史论文图表与记分卡不篡改。

### M13 代码质量、测试与文档治理

- **现状**：5212 测试、offline validate、技术债棘轮（`except_exception 328 / silent_except 55 / prints 169 / 最长函数 2517 行`）、文档索引（563 篇 / 无引用 51 篇）全绿。
- **目标**：安全关键模块（`safety_monitor` / `lane/pairing` / `planning/lateral_ref` / `occupancy`）分支覆盖率与故障注入全达标；新接手者或新 AI 会话能在 **30 分钟内**按文档独立复现最近一次冻结评估与全套离线门禁。
- **路线**：
  - 定期清理临时脚本（当前待评估归档/清理 `scripts/_tmp_ground_diag.py`、`scripts/_tmp_lane_diag.py`）；
  - 技术债棘轮保持只降不升；P0 不修改基线，后续若在独立模块提交中实测减少债务，可按流程用 `m5_debt_meter.py --write` 收紧计数基线（当前已有 -3/-3 改善余量），不得为容纳新增债务而上调；
  - **文档生命周期治理**：563 篇文档实行只增不删 + 归档标示制——被取代的阶段文档在页眉标注 `superseded by <新文档>` 并保留原文与历史数字；`T16_STAGE37_LIVE_20261202.md`（7810 行）封存不再追加，后续阶段一律新立独立文档；定期清理 51 篇无正文入口文档的补链或归档说明；
  - 编写/维护一页纸"30 分钟复现剧本"（环境核验 → 离线门禁 → 只读复算最近一次冻结评估 → 核对 SHA），并在 P3 做实测计时验收。
- **红线**：技术债判定标准永不放宽；计数基线只允许在实测改善后收紧，P0 不修改基线；不手改 `docs/INDEX.md`（一律走 `m5_docs_index.py --write`）。

### M14 学习栈（BC / 残差 RL / E2E，远期）

- **现状**：历史离线 DQN 速度、`rl/lateral_runtime.py`（`BEAMNG_LATERAL_RL=1`，默认关）、`E2ENet` 时序骨架与影子录制管线均已落仓。
- **目标**：规则 + 严格感知主栈在多地图注册表全绿后，才在严格安全门内做横向残差微调；E2E 仅作对照研究，不进主驾。
- **前置条件**：P0–P3 全部达标（场景库 + 故障注入矩阵 + 三种子协议 + 延迟预算就绪）；先跑纯记录不控车的影子模式。
- **红线**：感知与配对未达标前不碰；学习策略一律过 `validate_learned_path` 与安全监控仲裁，同样禁止地图横向兜底。

### M15 研究产出（远期，可选）

- 仓内已有 CQ-RoadNet 论文草稿（`docs/paper/paper_cq_roadnet.md`）与消融资产；长期可整理"通道资格学习 + 严格预注册三种子闭环评估方法学"。
- 前提：所有数字必须直接溯源至冻结评估目录与哈希凭证；历史论文图表与补充材料不篡改。

---

## 6. 阶段路线图与依赖关系

```text
[P0: Round 2 闭环] ──► [P1: 原生536留出集 + 感知鲁棒扩池] ──► [P2: 多地图场景库 + Tech闭环验收] ──► [P5: 学习栈/研究(远期)]
         │                            │                                      │
         └────────────────────────────┴────► [P3: 工程硬化 / 故障注入 / 端到端时延 (持续并行)]

[P4: CQ-RoadNet 真实图像线 (独立排期，达标前不抢主线机时、不切入主驾)] ──(仅过 §2.4 三门槛后可立项汇合评估)──┘
```

| 阶段 | 核心目标 | 进入条件 | 退出条件（收手点） | 关键门禁与交付物 | 量级估计 |
| --- | --- | --- | --- | --- | --- |
| **P0 Round 2 闭环** | 无污染三种子基线 | 评审裁定已拿到（控制臂、不改阈值） | 评估器 + 训练器升级落盘 → Round 2 预注册冻结 → 三种子串行 + `--gate` 落盘送审；全绿走人工 LINE 签认；仅 f15 类假回归则凭三种子视觉证据独立立项议 C2 | `m5_native536_3seed_train.py`、`m5_native536_3seed_eval.py --gate`、`dev_validate.ps1`、`c2_fail_overlays/` | 天级（串行数小时/种子） |
| **P1 感知鲁棒性扩展** | 建原生 536 独立道路留出集 + 条件扩池 | P0 完成且三种子基线可信 | 原生 536 独立道路留出集冻结；新条件集预注册三种子评估通过，旧集零回归，`f56 grass / grass_max` 受控 | 新 `dataset_id` + 留出集审计报告 + 三种子评估矩阵 + 离线配对回放报告 | 2–4 周 |
| **P2 场景库与闭环验收** | 多地图注册表 + 消除 s39/s57 下游阻断 + 连续验收 | P1 感知稳定 + **用户明确授权在线闭环实验** + Tech 授权有效 | 注册表内 L1/L2 场景三种子复现通过 `m5_acceptance_gate.py` 全部硬门禁；部署另行授权走 M11 SOP | 场景注册表 + `m5_acceptance_gate.py` 全绿报告 + `REPORT_FORMAT.md` 八项完整交付 | 3–6 周 |
| **P3 工程硬化** | 端到端时延预算、F1–F9 故障注入全绿、30 分钟复现 | 与 P1/P2 部分并行 | 延迟分解入门禁；F1–F9 故障注入全绿；`pinned_weights.json` / 回滚演练落地；30 分钟复现计时兑现 | 故障注入套件 + tick 时延分解表 + 复现剧本 + 清理 `_tmp_` 脚本 | 持续 |
| **P4 CQ-RoadNet 真实图像线**（并行） | 夜景/彩路虚警治理 + 跨域 6 基准复跑 | 独立排期（不占主线 GPU） | 翻车回归集全过 + 6 基准矩阵可复现报告（不自动切入 BeamNG 主驾） | 翻车回归集 + `eval_cross_domain.py` 矩阵报告 | 独立 |
| **P5 学习栈与研究产出**（远期） | 残差 RL 影子模式、论文材料整理 | P0–P3 全部达标 | 影子评估报告 / 可溯源投稿材料，不进主驾验收 | 影子对比报告 / 论文 LaTeX 与哈希索引 | 远期 |

依赖原则：P1 不预支 P2 的场景承诺；P4 不消耗 P0–P2 主线机时；P5 不提前启动。

---

## 7. 指标体系与目标设定规则

| 指标 | 证据层级 | 当前基线（实测） | 目标设定方式 | 所属门禁 |
| --- | --- | --- | --- | --- |
| C1 trip 46–68 + 38/40 沥青 share | L0 离线 | 部署 FAIL（mean 0.4703 / min 0.3833）；控制臂单 seed PASS（1.0000 / 1.0000） | 阈值冻结 `>=0.6`，三种子全过 | Round 2 `--gate` |
| C2 43 帧格数 / 相对部署跌落 | L0 离线 | 控制臂单 seed 仅 f15（57 vs 60，土肩假回归；Round-1 其余 9 帧已清零） | `>=36` 格 / 跌落 `<3` 格冻结不动；假回归凭三种子取证另立项 | Round 2 `--gate` |
| C3 `holdout` / `P_fold` 12 项指标 | L0 离线 | 控制臂单 seed 复算 12/12 PASS（`P_fold` 线 IoU 0.7512 vs 部署 0.5559） | 相对部署 `>= -0.03` / 背景误判沥青 `<= +0.02` 冻结 | Round 2 `--gate` |
| C4 种子对 46–68 均值差 | L0 离线 | Round-1 最大差 0.0196；Round 2 待实测 | `<= 0.1` 未舍入原值冻结 | Round 2 `--gate` |
| `P_noon` / `P_night` / `holdout` 标线 IoU | L0 离线 | 控制臂单 seed `0.7221 / 0.8961 / 0.5348`（部署 `0.5034 / 0.8826 / 0.3671`） | Round 2 三种子实测为新基线，P1 预注册再冻提升目标 | P1 预注册 |
| 原生 536 独立道路留出集 mIoU / 线 IoU | L0 离线 | 尚未建立 | P1 建集后先测基线再冻目标 | P1 预注册 |
| `f56 grass` / `grass_max`（44–68） | L0 诊断 | 部署 `0.08 / 0.14`；Round-1 三份 last `0.18 / 0.20–0.22`（含 best 最高 `0.24`）；控制臂单 seed `0.14 / 0.18` | Round 2 三种子建立基线，控制不继续外扩并逐步向部署收敛（不伪称已持平） | 诊断监控 / P1 预注册 |
| 模型推理延迟 p50 / p95 | L0 性能 | RTX 5070 双遍实测 p50 ~16.4 ms / p95 ~17.2 ms | 安静机器双遍取 min，回归监控入门禁 | 晋级评估 / P3 |
| 闭环端到端 `tick_ms` 分解与 deadline | L2 闭环 | s57 实测 `plan` 10–45 ms、`range` 历史高点 259 ms，完整基线待补 | P2/P3 先测安静机器各环节基线再冻预算 | P2 / P3 |
| 离线回放 `two_sided` / `paired` / `collect_drops` | L1 回放 | s39 实车基线 `two_sided` 32/71、`collect_drops` 38、`ref_side_flips=12` | Round 2 达标后先跑离线回放建基线，再冻 P2 目标 | P1 → P2 过渡门 |
| 实车 12 项硬门禁（`m5_acceptance_gate.py`） | L2 闭环 | s39 r1 仅 `ref_side_flips=12` 未过，其余安全项（含 `max_edge_over_m=0.0`）通过 | 注册表内连续 3 趟全绿（L1 全任务过，L2 含合法降级停车） | P2 在线验收 |
| 横向误差 p95 / `steer_jerk` / 纵向 jerk | L2 闭环 | 未系统标定基线 | P2 在配对稳定后先测基线再冻目标 | P2 |
| 故障注入覆盖率（F1–F9） | L1/L2 安全 | 部分已测（见 M7 矩阵） | 9/9 离线全覆盖 + 关键项在线抽验 | P3 |
| 真实图像虚警（第二核 CQ-RoadNet） | L0 独立域 | 夜景彩路翻车案例留档 | 翻车回归集全过 + 6 基准矩阵可复现 | P4 |

**统计功效与目标纪律**：
- 表内"目标设定方式"优先于任何拍脑袋数值；未测基线的指标一律不许写死数字。
- 三种子是工程复现判据而非统计显著性保证，只能排除明显不稳定或大效应、不能证明小差异；涉及关键结论（跨条件鲁棒性、口径修订、默认开关切换）时，应在对应预注册中增加种子数/重复趟数或报告置信区间，不得拿三种子宣称统计显著。

---

## 8. 风险登记册

| # | 风险 | 严重度 | 应对与硬护栏 |
| --- | --- | --- | --- |
| 1 | `f15` 式口径假回归（部署参考自身误判土肩/草边） | 高 | P0 任务 1 落地自动四联图取证与缺失格坐标；口径修订必须独立预注册 + 三种子全套视觉证据 |
| 2 | 小数据过拟合（当前训练池仅 2558 帧、缺亮色/多图） | 高 | P1 主动学习扩池 + 版本化 `dataset_id`；164 帧小池调参永久封禁 |
| 3 | 评估污染（训练中改源码、并发重负载、目录复用、协议名错写） | 高 | 哈希/quiet/目录独占/runner `--prereg-doc` 校验加严；`invalid` 自动归档 |
| 4 | 范围蔓延（真实域线、RL、论文抢占主线） | 中 | P0–P2 未达标前，支线不得消耗主线 GPU 与评审带宽（见 §2.4） |
| 5 | 授权/合规（BeamNG.tech 授权到期） | 中 | 在线工作即停，只走官方续期；自动转离线任务队列，永不碰 `tech.key` |
| 6 | 指标游戏化（为过门改阈值/挑种子/事后选 `best.pt`） | 高 | 视为事故：回滚 + 留档 + 重新预注册 |
| 7 | 单 GPU 资源争抢（训练/评估/测试/游戏互踩） | 高 | 串行纪律 + 扩展 `check_quiet_environment` + 进程守卫（覆盖 Tech 与 Steam） |
| 8 | 编号/口径类静默 bug（0/1 基帧号、share 网格化、缺列写 0） | 高 | 冻结参考逐位复算 + 单测锁定 + `LATERAL_FIELD_CONTRACT.md` 契约强校验 |
| 9 | 关键人员/AI 交接断档与文档膨胀（563 篇 + 7810 行单文件） | 中 | 文档归档标示制 + 证据索引 + 30 分钟复现剧本 + 封存超大历史文档 |
| 10 | 远期目标文案化（打磨方案代替干活） | 中 | P1–P5 只维护进出条件与契约；方案修订不得阻塞 P0 执行 |
| 11 | **评估集代表性不足与 43 帧隐性过拟合**（30 帧 192×144 + 13 帧 P_fold） | 高 | P1 首要建设原生 536 独立道路留出集与里程碑确认集，评估帧及其近邻永不入训练 |
| 12 | **离线过门但闭环失效的上下游脱节**（纯沥青挖空、粗掩码锯齿、单边钳位） | 高 | 建立 `L0→L1→L2` 三层漏斗；Round 2 后立即跑离线配对回放，量化 `pred==1` vs `1|2` 与锯齿根因 |
| 13 | **双核感知路线冲突**（`HANDOVER_FOR_NEXT_AI.md` 与原生 536 主线口径打架） | 中 | §2.4 显式裁定主线优先权与汇合三门槛，未达门槛不接管主驾 |
| 14 | **长时串行训练中断/硬件异常污染产物** | 中 | 单 seed 完毕即严格验产物；续训强制核对源码与数据集哈希，不符一律作废重跑 |

---

## 9. 工程纪律、汇报契约与常用命令

### 9.1 提交、索引与环境纪律（严格对齐 `AGENTS.md`）

- **按模块提交**：一个提交 = **一个模块的完整改动（含它对应的 `tests/`）**；`docs/` 改动走独立 `docs/` 提交，不与代码混提。禁止把同一模块的 `scripts/` 与 `tests/` 硬拆成两笔提交，也禁止把两个不同模块混进一笔提交。
- **提交范围自查时机**：`scripts/check_commit_scope.py` 检查的是**已提交的 commit 历史**（默认 `@{u}..HEAD`，或 `--last N`），不检查 `git add` 暂存区——因此必须在**提交后、推送前**运行；发现跨模块立即整理重做再推。
- **禁止操作**：严禁对仓库根、`logs/`、`.venv/` 或用户主目录做宽范围递归扫描（改用 `git ls-files` 或点名子目录 `-Depth 0/1`）；严禁 `git stash`；严禁修改冻结预注册与历史结果；严禁打印或提交 `tech.key`。
- **训练/评估前四检**：① BeamNG 游戏进程（Tech 与 Steam）全部关闭；② 部署权重 SHA 未变；③ 无 `pytest`/其他训练并发；④ 工作区干净（训练期间严禁改源码）。

### 9.2 汇报格式与送审回执（评审硬性要求）

- 依据 `AGENTS.md` 与 `docs/REPORT_FORMAT.md`，每轮实测/大改动结论必须按六步链书写：
  `原假设 → 是否真正激活 → 可复现输入 → 实测结果 → 支持/推翻的结论 → 未知与下一步`
- 闭环/系统级汇报必须附齐八项（不得只写"全绿"）：① commit/config/run 清单与无控制权冲突证据；② 测量覆盖率、缺列与 UNKNOWN 数量；③ 强制刷新触发与新源消费证据；④ 几何正反例与最终控制链证据；⑤ 路面门真阳性/漏检/误停；⑥ 性能分解与 deadline 违反；⑦ 碰撞/压线/出铺装及按原因分类的真停车时长（读 `stop_s`，勿误读 `active_s`）；⑧ 通过项、失败项、尚未测试项。
- **横向字段防误读**：严格遵守 `docs/LATERAL_FIELD_CONTRACT.md`——`road_off=0` 无法区分"在界内"与"未发布边界"，必须同时核对 `lat_left`/`lat_right` 与地图真值 `edge_over`/`body_edge_over`；缺列一律报 `UNKNOWN`，不得写 0。
- **送审回执**：每轮收尾必须单行明确写清 `已送审`（附实质意见或 `NO_ACTION` 及理由）或 `未送审`（附原因）。

### 9.3 常用命令（PowerShell 7 / `pwsh`）

```pwsh
# 1. 全量离线门禁（pytest + offline_validate + debt + docs_index；须在安静机器上运行）
pwsh -NoProfile -ExecutionPolicy Bypass -File scripts\dev_validate.ps1

# 2. 更新并校验文档索引（新增/修改 docs 后执行，禁止手改 docs/INDEX.md）
.\.venv\Scripts\python.exe scripts\m5_docs_index.py --write
.\.venv\Scripts\python.exe scripts\m5_docs_index.py --check

# 3. 技术债棘轮校验（只许减少不许增加）
.\.venv\Scripts\python.exe scripts\m5_debt_meter.py --check

# 4. 提交后、推送前模块边界自查
.\.venv\Scripts\python.exe scripts\check_commit_scope.py --last 3

# 5. 在线实车运行 12 项硬门禁自动裁定
.\.venv\Scripts\python.exe scripts\m5_acceptance_gate.py logs/experiments/<run>.json --min-distance-m 60
```

---

## 10. 立即执行清单（P0，当前唯一优先主线）

1. **工具链取证与参数化升级**（`scripts/` 与对应 `tests/` **合为一个模块提交**，不动 `scripts/m5_train_seg.py` 以保持 `trainer_sha256` 稳定）：
   - **评估器 `scripts/m5_native536_3seed_eval.py`**：
     - 新增只读 C2 失败帧取证：输出 `c2_fail_overlays/<model>_f<idx>.png` 四联图（原图 / 部署掩码 / 候选掩码 / `dep=1 & cand=0` 差异），并将缺失格 fwd/lat 坐标写入 `summary.json`；
     - 新增 `--base-dir` 与 `--prereg-doc` 参数，贯通 `models()`、`source_identity()`、`check_training_summary()`、`evaluate()`（消除 L607/L629 硬编码 Round-1 路径）与 `main()`，默认值保持向后兼容 Round-1；
     - 扩展 `check_quiet_environment()` 覆盖 `m5_native536_round2_explore.py`、`train_road_perception.py`、`eval_cross_domain.py` 与 `beamng.drive`；
     - **零改动 C1–C4 判定逻辑**。
   - **训练器 runner `scripts/m5_native536_3seed_train.py`**：
     - 新增 `--prereg-doc` 参数，写入 `run_summary.json` 的 `protocol` 字段（避免 Round 2 产物误标 Round-1 协议名）；
     - 正式三种子 argv 显式加入 `--white-line-aug 0.0`，正式验收要求 `white_line_aug == 0.0` 与 `bn_anchor_orig_requested == False`；预期增强值由调用方传入通用产物检查函数，避免误伤 0.35 探索臂复验；
     - 扩展 `GAME_EXES` 同时拦截 Steam `BeamNG.drive.exe` / `BeamNG.drive.x64.exe`。
   - 补齐对应单测，跑 `dev_validate.ps1` 全绿；提交后跑 `check_commit_scope.py --last 1` 验证 PASS。
2. **冻结 Round 2 预注册**（独立 `docs/` 提交，同步更新 `docs/INDEX.md`）：
   - 新建 `docs/T16_NATIVE536_ROUND2_3SEED_PREREG_20261213.md`——声明取代受 `803b29c` 污染的 Round-1（Round-1 结论永久留档不变）；如实披露控制臂已根据旧评估集上的单 seed 两臂对照选定，旧集属于协议选择集而非未触碰独立终验集；
   - 锁定同一冻结输入池与三份清单完整 SHA；控制臂 `white_line_aug=0.0`、`line-weight 2.0`、`--aug-dappled-shadow`、`--aug-scale 0.15`、`--bn-anchor-orig` 关闭、init `ssl_strip_W_43.pt`；40 epoch / 12000 步；seed `42 / 1337 / 2026`；
   - 输出目录 `logs/experiments/native536_round2_3seed/`；`checkpoint_last.pt` 唯一主候选；C1–C4 一字不动；补充 `f56 grass` 与 `grass_max` 只读监控；声明不授权部署，晋级需全绿 + Antigravity 复核 + 人类 LINE 签认。
3. **执行 Round 2 三种子串行训练与冻结 `--gate` 评估（硬收手点）**：
   - 先用 `git status --porcelain` 确认工作区为空并确认无 `pytest`/训练等并发重活，再跑 `--verify-only` 核验游戏关闭、部署 SHA 未变、数据清单与 `dataset_id` 一致；`--verify-only` 本身不宣称替代前两项检查；
   - **用同一次 runner 调用**串行跑 `seed 42 → 1337 → 2026`。runner 每个 seed 结束后立即核验 `steps_done=12000` / `LINE=102320` / `masked=0` / `source_unchanged=True` / `white_line_aug=0.0` / `errors=[]`，任一项失败即停止，只有 seed42 合格才会续跑后续种子；不得分两次调用写同一 `run_summary.json`，避免第二次调用清空 seed42 记录；
   - 全部训练结束后先人工复核 `run_summary.json` 含 `seed42/seed1337/seed2026` 三条完整记录，再在安静环境下运行 `--gate` 评估，产出 `summary.json` / `summary.md` / `run_identity.json` / `c2_fail_overlays/` 后**立即停止并送审**。

```pwsh
# P0 任务 3 参考执行序列（任务 1–2 完成后执行）
# 必须先确认以下命令无输出，且无 pytest/训练等并发重活
git status --porcelain

.\.venv\Scripts\python.exe scripts\m5_native536_3seed_train.py --verify-only

# 单次调用串行三种子；runner 逐 seed 验收，seed42 不合格会立即停止
.\.venv\Scripts\python.exe scripts\m5_native536_3seed_train.py `
  --out-base logs\experiments\native536_round2_3seed `
  --prereg-doc docs\T16_NATIVE536_ROUND2_3SEED_PREREG_20261213.md `
  --seeds 42,1337,2026

# 先复核 run_summary.json 三条 seed 记录完整，再在安静环境下评估（产出即停并送审）
.\.venv\Scripts\python.exe scripts\m5_native536_3seed_eval.py `
  --base-dir logs\experiments\native536_round2_3seed `
  --prereg-doc docs\T16_NATIVE536_ROUND2_3SEED_PREREG_20261213.md `
  --gate
```

### 10.1 Round 2 结果分支处置（预先约定，避免事后随意决策）

| 结果 | 唯一合法处置 |
| --- | --- |
| `evaluation_completed=false`（`INCOMPLETE`，exit 2） | 只修测量/环境/输入问题，**不得解释任何模型结论**；修复后整轮重评 |
| 训练 `invalid`（源码变动/输入变化/产物核验失败） | 归档至 `native536_round2_3seed_invalid/` 并注明原因，修复后重跑该 seed，不作任何结论 |
| 三种子全绿（`promotion_pass=true`，exit 0） | 送 Antigravity 复核 → 人类 LINE 拼图最终签认 → **走 M11 发布 SOP**，仍不自动部署 |
| 仅 `f15` 类土肩假回归未过旧 C2（其余 C1/C3/C4 全绿） | 凭三种子全套 `c2_fail_overlays/` 与坐标证据**独立立项**预注册议 C2 口径；本轮保持 `promotion_pass=false`，不改阈值、不宣布通过 |
| 其他 C2 真实回退，或 C2 与 C1/C3/C4 混合失败 | 保持 `promotion_pass=false`，不得套用 f15 假回归分支；回到 M1/M2 归因并按 §10.2 探索预算处理 |
| C1 / C3 真实失败 | 回到 M1/M2（感知/数据），按 §10.2 探索预算开新探索轮 |
| C4 失败（种子间不一致 `|diff| > 0.1`） | 查训练稳定性与数据分布；**禁止挑种子重跑、禁止事后选 `best.pt`** |

### 10.2 探索预算与止损（防止无限微调）

- 每轮探索 **≤2 臂、单臂 = 单 seed**；探索臂永不直接晋级、目录物理隔离。
- 同一缺陷方向**连续两轮探索无实质进展**（预注册主指标无改善）→ 立即停止该方向微调，回到数据/架构层评审，必要时换方法而不是继续调参。
- 任何新探索启动前必须写清"原假设、唯一自变量、收手条件"，否则不开训。

---

## 附录 A 关键冻结引用（完整 SHA256）

- **部署权重**（`logs/m5_seg/seg_model/best.pt`，`v34_stripW_43`）：
  `fb643d5af3d5967e61a623df9265344567ea933fa0b89c1635307dc463d47e22`
- **冻结数据池**（`logs/m5_seg/curated_native536_20261211/{train,val}/`，2397 + 161 = 2558 帧）：
  - `dataset_id`：`e70167e92deda9ca82175cabf4047fc5fc11303af553210ad89cf6b5bcc52f68`
  - `train_sha256`：`c95a144ec5adec9d710d65c63e789a2fc736a7876ded61820d5c7eb2efce1ca5`
  - `val_sha256`：`7ffaaed19cb3234160edefba99a3c45fa471014533ae47f92ebeed6e1dc170e8`
  - `combined_sha256`：`d7507cc9765b8016c349809dd2e1581adb03814c12d6cea5d2a6482f1b3aff46`
- **冻结评估参考文件**：
  - `logs/experiments/shadow_fix/clean_retrain_prereg.json`：`24ee6584f8cdcf06e8af75a3e16e4210fdf2220d56f7ae0d4224256f2fecd6eb`
  - `logs/experiments/shadow_fix/lane_ahead_deployed_repro.json`：`d26f0a3bdb57795db87ccaba20172cb4039d6ac4651122c762ff5a5ba349bca6`
  - `logs/experiments/native536_retrain/eval/class_counts_deployed.json`：`49f61609533da019197e563df1790540954549037048fe9246e5d2a96ed38a32`
  - `logs/experiments/native536_retrain/eval/bands_series_deployed.json`：`0c043cec09805a0cfe2b9b66e814d0dfcd3ed2df9544209bd8c4265103b56abe`
  - `logs/experiments/shadow_fix/audit_runs_holdout_west.json`：`1fde9b1274e02c344dde8318ae564d07156b380982ace3a81595511265dfe9b1`
- **历史与探索证据目录**（只读留档）：
  - Round-1 正式评估：`logs/experiments/native536_3seed/eval_20261212_211442/`（含 `external_review_antigravity.md`）、`diagnostics_20261212_220249/`、`run_summary.json`
  - Round-2 单种子探索：`logs/experiments/native536_round2_explore/seed42_whiteaug000/` 与 `seed42_whiteaug035/`（含 `summary.json` / `summary.md` / `diagnostics_last_best/`）
  - 无效实验归档：`logs/experiments/native536_3seed_invalid/`、`logs/experiments/native536_round2_explore_invalid/`

## 附录 B 相关权威文档与效力层级

- `AGENTS.md`（铁律、Tech-first、提交纪律、汇报格式与送审回执——**最高效力**）
- `docs/REPORT_FORMAT.md`（评审六步链与八项必附证据完整原文）
- `docs/LATERAL_FIELD_CONTRACT.md`（横向字段坐标系、符号与 `UNKNOWN` 契约）
- `docs/T16_NATIVE536_3SEED_TRAINING_PREREG_20261212.md`（Round-1 冻结预注册，永久留档）
- `docs/T16_NATIVE536_ROUND2_3SEED_PREREG_20261213.md`（P0 任务 2 待新建与冻结）
- `docs/T16_SEG_DEPLOY_AUDIT_20261201.md`（部署权重缺失与静默退经典 CV 审计先例）
- `docs/T16_STAGE37_LIVE_20261202.md`（s37–s57 实车闭环取证与下游阻断档案，历史封存）
- `docs/HANDOVER_FOR_NEXT_AI.md`（双核架构与 CQ-RoadNet 翻车案例及交接；排期与本方案冲突时以本方案为准）
- `docs/DEVELOPMENT_PLAN.md`、`docs/ROADMAP_20261104.md`、`docs/T16_CROSS_DOMAIN_LANE_DEVELOPMENT_PLAN.md`（历史阶段规划，仅作上下文与历史数字留档，现行口径以本方案与最新预注册为准）
- `docs/INDEX.md`（脚本生成的全仓 563 篇文档索引）

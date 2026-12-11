# 原生 536×403 训练集采集预注册 · 修订 1（2026-12-11）

> 状态：**已预注册，未执行**。本修订只改采集协议与审计门，**不放宽**原预注册
> `docs/T16_NATIVE536_COLLECTION_PREREG_20261211.md` 的任何配额、切分或判据；
> 冲突处以本文件为准，未提及处原文继续有效。
> 触发：2026-12-11 目检发现采集车长期骑双黄线（用户截图两幅）。根因是
> `m5_collect_seg.py` 只开 `span` 模式，没有设置 `drive_in_lane`，AI 沿路网
> 中心线行驶。修复提交 `6974a48`（右车道、预热、最小位移门）与 `819cfe8`
> （逐帧 `road_id` 供泄漏审计）。

## A1. 事故批次与隔离

以下批次**已移出** `logs/m5_seg/` 主目录，永久不得进入训练/验证/任何分层
（包括“中心线视角分层”）：

| 批次 | 原路径 | 隔离路径 | 原因 |
|---|---|---|---|
| west A | `logs/m5_seg/run_native536_west_a_20261211` | `logs/m5_seg/_quarantine_centerline_20261211/` | 骑中线，900 帧 |
| west B | `logs/m5_seg/run_native536_west_b_20261211` | 同上 | 骑中线，900 帧 |
| smoke 1–4 | `logs/m5_seg/run_native536_smoke*_20261211` | `logs/m5_seg/_quarantine_smoke_20261211/` | 协议验证帧，含原地 20 帧 |

隔离批次不计入 ≥1000，不进入验证，不用于调参；`west_coast_usa` 按 A2 重采。
隔离目录保留原 `meta.json` 以证明问题，不删除、不修改。

## A2. 右车道采集协议（先定死，再放量）

统一命令（本次执行每条运行都带 `--launch --map`：采集器 `close()` 会结束
由它启动的 Tech 会话；只有外部脚本保持会话时才用 attach 复用）：

```
.venv\Scripts\python.exe scripts\m5_collect_seg.py --runtime tech ^
  --map west_coast_usa --launch ^
  --segments 6 --frames-per-seg 180 --max-attempt-factor 4 ^
  --stall-attempts 90 --rate 4.0 --speed 8.0 ^
  --warmup-s 4.0 --min-dist-m 8.0 --probe-tries 10 ^
  --seed 20261212 --run native536_pool_west_b
```

验证图命令另加 `--probe-allow-no-line --frames-per-seg 80`（见下）。

- **右车道**：采集器必须调用 `vehicle.ai.drive_in_lane(True)`；`meta.json`
  的 `drive_in_lane` 必须为 `true`。为 `false` 或缺失的运行整批作废并隔离，
  不进入审计后的池子（当前 beamngpy 1.35.1 提供该接口）。
- **每段预热**：`--warmup-s 4.0`（≥2.5–3.0 s 且 8 m/s 下 ≥15 m 的审阅下限；
  本协议取 4 s 留余量）。预热在每段 teleport 之后、第 0 帧之前执行；
  `meta.warmups[seg].m` 记录实际位移。
- **节点探针**：`--probe-tries 10`。随机路网节点包含停车场/土路（smoke5
  实测 5 帧仅 1 帧可用），因此每段预热后先 poll 一帧，要求
  `road_pixels/(W*H) >= 0.06`，且**左半幅**（x < 0.48W）标线像素 `>=30`、
  左半幅标线中位 x 落在 `0.06W–0.44W`；右侧白边线/箭头不参与中位计算。
  失败则换随机点重试（同段最多 10 次），全部失败则跳过该段。探针帧不落盘；
  `meta.segment_probes` 逐次记录 `road_frac/line_px/line_px_all/line_x/ok`。
  探针只用于起点准入，不改任何落盘阈值。
- **无标线兜底（仅验证图）**：`--probe-allow-no-line` 允许
  `line_px_all == 0` 且 `road_frac >= 0.25` 的铺装路作为段起点（italy
  有无标线路段）；训练图不开此开关。启用该兜底的运行必须逐帧拼图目检，
  无标线帧仍受原 §2 的 20% 上限约束。
- **最小位移门**：`--min-dist-m 8.0`；不足 8 m 的尝试不落盘，计入
  `meta.min_dist_skips`。默认值 0 保持旧调用行为。
- **段长**：`--frames-per-seg` 是每段**落盘帧数上限**；循环按
  `saved < frames-per-seg` 计数，`--max-attempt-factor 4` 给出最大尝试次数
  `frames-per-seg × 4`（防卡死）。训练用 180、验证用 80；`--segments 6`
  （训练，west_a 为修订前 3 段短运行）/`2`（验证）不变。
  `--stall-attempts 90`：连续 90 次尝试没有落盘即结束该段（west_a 实测
  卡死段会烧掉 17 min；90 次约 2 min）。`meta.segment_attempts` 记录每段
  `saved/attempts`，原始帧数按落盘实际值报告。
- **地图身份**：会话读取；`meta.map_name == bng.scenario.get_current().level`，
  `map_name_source` 必须为会话来源。`--map` 在 attach 模式只做期望校验。
- **道路 provenance**：`meta.segment_road_ids` 与逐帧 `frames[i].road_id`
  来自构建路网的原始 road key（`RoadNetwork.node_roads`，提交 `5cacd2d`），
  审计时两侧统一归一化后再比较。

若某段预热后位移 <5 m，该段大概率卡死；允许运行自然结束，按 A3 的有效帧
规则处理，**不**在现场改预热/位移/探针参数。探针全部失败的段直接跳过，
在 `meta.segment_probes` 留证，不计入有效帧，也不为它单独补采。

## A3. 产出下限与补采（不改阈值）

- 训练：`west_a` 保留为修订前 3 段短运行（原始 291 / 保留 115）；其余
  `west_b`、`east_a`、`east_b`、`east_c` 每次 6 段×180 落盘上限
  = 约 870–1080 原始帧。5 次运行合计位姿去重后 ≥1000；单次运行保留帧
  目标 ≥150，`west_a` 的 115 作为已采样本保留，不重复采集。
- 验证：4 次运行（italy a/b、utah a/b）×2 段×80 落盘上限 = 640 原始帧；
  合计保留 150–200 帧，覆盖两图，sunny/shadow 各 ≥60（按原 §3 分类器与
  配额）。
- 单次运行若 `pose_bad + corridor_bad > 50%` 或保留帧 <20%，整批隔离并在
  同地图补采一次；补采沿用 A2 参数，不改阈值、不挑帧。
- 任一 split 仍凑不满：停止并报告，**不**移动 §3 阈值、不换判据、不把
  隔离批次或旧 270 帧混入。

## A4. 审计门（采集后、训练前，全部通过才可提交审阅）

1. **形状断言**：逐帧 `colour (403,536,3)`、`label (403,536)`、
   `annotation_raw (806,1076,3)`；`bad=0`，输出留档。
2. **数据审计**：`scripts/m5_seg_dataset_audit.py --runs ... --digest-scan`，
   无泄漏组、通道覆盖达标、路面真值质量达标。
3. **三条坏路规则 + 右车道位姿**：用每条运行 `meta.json` 的实时 palette 调
   `road_truth_quality`；位姿门沿用已批准口径：前向底带 `front_road_share
   >= 0.50`、本车道 5–10 m ±1.25 m 走廊 `corridor_road_share >= 0.95`。
   标线位姿用**左半幅**（x < 0.48W）下 45% 区域硬门：
   `left_px >= 30`、中位 x ∈ `0.06W–0.44W`、标线覆盖的下半幅行比例
   `rows >= 0.25`；右侧白线/箭头不参与中位。该连续性门用于剔除路口
   箭头/斑马线/横跨帧。训练运行要求标线位姿通过；验证运行仅在
   `--probe-allow-no-line` 且全幅无任何标线（`all_px == 0`）时允许
   无标线帧，且仍需逐帧拼图目检。
4. **泄漏审计**（脚本：`logs/experiments/shadow_fix/audit_native536_pool.py`，
   只读；随审计 JSON 留档）：
   - 同图坐标池（本次解析出的真实 ego，不是场景锚点）：
     `west_coast_usa` 21 点/21 条路、`east_coast_usa` 26 点/18 条路、
     `utah` 11 点/9 条路、`italy` 2 点/2 条路；`s51_x236` 记录趟 69 点。
     P fold 为 `gridmap_v2` 合成 P 场地（`probe.json.map="gridmap_v2"`），
     与四张采集图不同图，坐标不参与比较，仅参与图像哈希比对。
   - 排除：同图距冻结帧 <80 m；距记录趟 <100 m；east 测试框 <150 m；
     `road_id` 命中同图冻结道路集合；`colour` 精确哈希命中任一冻结池
     （B_shadow / holdout_west_clean / P_fold / recorded trip）。
   - 每帧必须 `drive_in_lane is True`、`map_name_source` 为会话来源、
     路面像素 `>=21600`（536×403 的 10%）；任一不满足的运行整批不入选。
   - 报告漏斗：原始 → 形状 → 真值/位姿/走廊 → 泄漏/哈希 → 池内精确/成对
     → 0.5 m/2° 位姿去重；按地图/类别/道路统计保留数。`no_line` 只统计
     `line_pixels == 0`，与“有线但中位 x 越窗”分开报。
   - 已知限制：B_shadow 的 6 个 recover 目录旧场景文件没有 `ego_pos`，
     其坐标无法解析；这些目录仍由图像哈希与 reclaim `road_id` 覆盖。
5. **拼图目检**：每条运行抽 ≥12 帧拼图，检查双黄线稳定在画面中线左侧、
   本车道前向路面完整、无路口横跨/大块路面空洞；发现骑线即停止并报告，
   不把问题帧“挑掉”后继续。
6. **配额**：原 §3 的段级 sunny/shadow 配额与 no-line 20% 上限不变。

审计 JSON、形状断言输出、拼图路径、`git rev-parse HEAD` 一并留档。

## A5. 本修订仍不授权

- 不启动训练、不跑 3 seed、不替换部署权重（哈希仍为
  `fb643d5af3d5967e61a623df9265344567ea933fa0b89c1635307dc463d47e22`）。
- 不改 `s57_async2v2_prereg.json`、s57 三条判据、趟次/顺序/2.0 Hz/阈值/模型。
- 不修改 `beamng_autopilot/`、`scripts/m5_train_seg.py`、训练器边角修复，
  直到本采集与审计通过并另获批准。
- 不把隔离的中心线批次、smoke 批次或旧 270 帧以任何形式混入。
- 不碰 `tech.key`，不回拨时钟，不绕许可。

## A6. provenance

- 修复提交：`6974a48`（右车道/预热/位移门）、`819cfe8`（逐帧 road_id）、
  `72a2278`（起步探针；smoke5 停车场/土路实证后加入）、`ea0a433`
  （段长按落盘计数；探针只看左半幅；验证图无标线兜底）。
- 协议验证：`run_native536_pool_smoke6_20261211`（west，2 段×20 次尝试，
  8 帧落盘、7 帧通过旧审计；段 0 第 1/2 次探针失败后第 3 次通过，段 1
  首次通过；拼图确认双黄线稳定在画面中线左侧、本车道完整）。
- 修订后验证：`run_native536_pool_smoke7_20261211`（west，2 段×10 落盘
  上限，20 帧；段 0 三次探针后通过、段 1 首次通过；左半幅线 x=0.142/
  0.140；路口连续性门把 20 帧筛到 6 帧，说明路口帧确实会被剔除，长段
  采集需按 A3 保留数而不是落盘数计数）。
- 门禁：`ea0a433` 全门禁 pytest 5143 passed / offline_validate PASS /
  debt PASS / docs_index PASS。
- 首个放量运行：`run_native536_pool_west_a`（3 段，原始 291 帧，审计
  115 保留：sunny 69 / shadow 27 / mixed 19，24 条道路；`holdout_bad=21`、
  `road_overlap=5`、`line_pose_bad=114` 均被排除；0 形状错误、0 泄漏入池）。
  该运行暴露卡死段：段 2 的 720 次尝试 0 落盘，故新增 `--stall-attempts 90`
  与 `acafac1`（全门禁 pytest 5144 passed）。
- 第二个放量运行：`run_native536_pool_west_b`（6 段，原始 707 帧；段 5
  探针通过后 90 次无落盘，由 `--stall-attempts` 结束）。审计 395 保留：
  sunny 273 / shadow 40 / mixed 82；与 `west_a` 合并、0.5 m/2° 位姿去重
  3 帧后 507：sunny 340 / shadow 67 / mixed 100，90 条道路。拼图
  `montage_12.png` 目检 12 帧均为右车道、双黄线在画面中线左侧。
- 训练 5 趟完成（`west_a/b`、`east_a/b/c`，原始 291/707/590/875/861
  = 3324 帧）：审计保留 1932，位姿去重后 **1909**；sunny 1025 /
  shadow 286 / mixed 598；144 条道路；0 形状错误、0 哈希/成对重复、
  0 无标线入池。逐运行保留：west_a 115、west_b 395、east_a 465、
  east_b 549、east_c 408。`east_c` 用 seed 20261220（原表未占用）。
- 段级配额**未达标**：23 个有保留帧的段中 sunny 9、shadow 1、mixed 13；
  要求 ≥4 个 shadow 段。按冻结的 40% 段阈值，最接近的是 east_b 段 5
  （32/86=37%）与 east_c 段 0（24/72=33%），均不四舍五入。帧级
  sunny/shadow 各 ≥250 已满足（1025/286）。按 A3 末条：停止并报告，
  不放宽阈值、不挑段、不把 mixed 段改判 shadow。
- 启动 `east_a` 前发现残留目录 `run_native536_pool_east_a`（300 帧，
  时间戳 17:16–17:19，无 `meta.json`，无法验证 `drive_in_lane` 与地图
  来源），已移至
  `logs/m5_seg/_quarantine_incomplete_20261211/run_native536_pool_east_a_no_meta_1716`；
  不计入任何池，`east_a` 按 A2 重跑。
- 验证采集（2×80，`--probe-allow-no-line`）与 A3 补采：
  - `italy_a` 116 原始 / 111 保留（no_line 105，1 条路）；`italy_b`
    134 / 75（no_line 60，5 条路）。意大利合计 186 保留，其中 165
    无标线（88.7%），shadow 0。
  - `utah_a` 首采 57 帧（50 帧长隧道），左线位姿仅 4 帧保留
    （7.0% < 20%）→ 隔离；seed 20261222 补采 63 → 25（全部有线、
    sunny，1 条路）。
  - `utah_b` 首采两段预热位移 0，0 帧 → 隔离；seed 20261221 补采
    60 → 17（全部无标线、sunny，1 条路）。
  - 验证合计 228 保留（位姿去重 0），182 无标线（79.8%），
    sunny 222 / mixed 6 / shadow 0，7 条路。按冻结的 20% 无标线上限
    只剩 46 个有线帧；验证要求 150–200 帧且 shadow ≥60 →
    **不达标，按 A3 末条停止并报告**，未放宽上限、未改判无标线。
- A4.2 数据集审计**阻断**：对训练 5 趟执行
  `scripts/m5_seg_dataset_audit.py --runs ... --digest-scan` 得到
  `verdict: REFUSED`，3324 帧全部 `credential ROAD=unknown`。原因：
  `folder_road_credential` 把 run 根目录的采集 `meta.json` 当作凭证文件
  （`has_credential=True`），但其中没有 `channels.ROAD`
  （也没有 `truth_provenance.labels.channel_valid_area`），于是按
  “凭证存在但状态未知”整批拒绝。`scripts/m5_train_seg.py` 的
  `_road_admission` 使用同一判据，照现状训练会以同一原因跳过全部帧。
  另 paint 通道 `paint_ok=0`（engine annotation's paint class exists）。
  未改训练器、未补写/伪造 `annotation.json`、未重命名 `meta.json`；
  凭证口径待审阅决定。
- 隔离清单：`logs/m5_seg/_quarantine_incomplete_20261211/`
  （east_a 无 meta 300 帧）、`logs/m5_seg/_quarantine_failed_20261211/`
  （utah_b 空跑、utah_a 隧道 4/57）。
- 审计工具：`logs/experiments/shadow_fix/audit_native536_pool.py`（未跟踪，
  随审计结果归档；复用 `curate_native536_shadow.py` 的 `road_truth_quality`、
  `corridor_road_share`、`shadow_of` 与 `shadow_leak_audit.py` 的哈希口径）。
- 审计池解析口径：旧 export `session meta -> export_report.batch ->
  batch/scene_report.json -> scenes[scene].ego_pos`；B_shadow 白名单场景
  用同一 `_scene_ego` 路径。固定池大小在审计 JSON 的
  `holdout_positions` / `holdout_roads` 字段中逐次复核。

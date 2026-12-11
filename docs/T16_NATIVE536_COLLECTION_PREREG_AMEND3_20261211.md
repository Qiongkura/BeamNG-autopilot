# 原生 536×403 训练集采集预注册 · 修订 3（2026-12-11）

> 状态：**已执行，训练池与验证集已冻结，最终准入 PASS（见 C5）**。
> 承接修订 2
> （`docs/T16_NATIVE536_COLLECTION_PREREG_AMEND2_20261211.md`）。
> 触发：AMEND2 B2 两趟定向补采（6 段×60）后 shadow 段仍 1/4；审计证实
> 根因是段长与林荫物理长度错配（前 25 帧 shadow 48%/56%，整段被 ~480 m
> 开出林荫带后稀释到 30%/37%）与选区重叠（137 帧位姿重复）。审阅
> （Antigravity `ddd8ac15-0841-4618-add2-c2eca298677f`）批准**有限短段
> 补采**，**不改 40%/20%/≥60/≥1000/500 m 任何判据**。

## C1. 冻结（本修订只授权以下内容）

- 训练短段补采**最多 2 趟**，每趟：
  - `--segments 6 --frames-per-seg 25`（≈200 m，匹配真实树冠长度；
    其余沿用 A2/B2：`--probe-tries 10`、`--stall-attempts 90`、
    `--warmup-s 4.0`、`--min-dist-m 8.0`、`--rate 4.0 --speed 8.0`；
    **不开** `--probe-allow-no-line`；`--max-attempt-factor 4`）。
  - 1 趟 `west_coast_usa`：区域中心 **(-114, 1632)**、半径 120 m
    （既有保留帧 0 帧覆盖，距 west 冻结 holdout 623 m）；仅当该区域
    路网无节点时，允许改用评审给出的 **(-751, 434)**、半径 120 m。
  - 1 趟 `east_coast_usa`：区域中心 **(200, 197)**、半径 100 m
    （既有保留帧 shadow 11/16，road 30080，距 east holdout 545 m、
    记录趟 811 m、test box 797 m；**避开**已产生重复的 (-64,-287)
    与 (-43,-242) 旧区）。
  - 运行名 `native536_pool_west_shadow_c` / `native536_pool_east_shadow_c`
    （seed 20261225 / 20261226）。
- **硬止损**：这 2 趟完成后与既有 7 趟合并审计；若 shadow 段 ≥4，
  立即冻结最终训练池（固定全部训练帧坐标与 `road_id` 清单）；若仍 <4，
  **立即停采训练池并回传**，不得第 3 次补采，不得改 40% 段判据或滑窗
  改判。sunny 段/帧、≥1000、0 泄漏、拼图无骑线继续按原判据检查。
- **B3 同图隔离树影验证折**：等训练池冻结后再选区；段长改为
  `--segments 4~6 --frames-per-seg 25~30`（不冲出林荫区、不误闯训练
  500 m 禁区）；与最终训练池的比较仍须同图最小距离 ≥500 m 且
  `road_id` 交集为空。
- 跨图有线折、验证总量 150–200、sunny ≥60、shadow ≥60、no_line ≤20%、
  清洗导出与 ROAD/LINE 凭证签发口径（AMEND2 B4/B5）全部不变。

## C2. 本修订仍不授权

- 不改 `s57_async2v2_prereg.json`、s57 三条判据、趟次/顺序/2.0 Hz/
  阈值/模型。
- 不修改 `beamng_autopilot/`、`scripts/m5_train_seg.py`。
- 不移动 40% 段阈值、20% 无标线上限、≥60 验证配额、≥1000 训练下限、
  500 m 跨 split 距离；不挑段/挑帧；不混入隔离批次或旧 270 帧。
- 不训练、不跑 3 seed、不替换部署权重（哈希仍为
  `fb643d5af3d5967e61a623df9265344567ea933fa0b89c1635307dc463d47e22`）。
- 不碰 `tech.key`、不回拨时钟、不绕许可。

## C3. 执行结果（2026-12-11，训练池已冻结）

- `native536_pool_west_shadow_c`（(-114,1632) r120，6×25）：原始 138 /
  保留 78（sunny 47 / shadow 21 / mixed 9，8 条新道路）；段 1
  （12/23=52%）与段 2（9/21=43%）为 shadow 段，0 位姿重复。
- `native536_pool_east_shadow_c`（(200,197) r100，6×25）：原始 141 /
  保留 115（sunny 14 / shadow 49 / mixed 33，road 30080）；段 0/1/2/3/5
  为 shadow 段（最高 13/19=68%），19 帧位姿重复。
- 合并 9 趟：原始 4226，池审计保留 2578，0.5 m/2° 位姿去重后
  **2410** 帧（sunny 1199 / shadow 435 / mixed 776，154 条道路；
  0 哈希/成对重复、0 无标线入池）。
- 段级：46 段中 **sunny 14 / shadow 8** / mixed 24，两项均 ≥4；
  硬止损未触发。训练池坐标与 `road_id` 清单冻结在
  `logs/experiments/shadow_fix/native536_train_manifest_frozen.json`
  （含 2578 个保留帧的 file/pos/road_id/map_key/cls，作为跨 split
  500 m 排斥集；位姿去重后的 2410 帧以审计 JSON 的 `total_final` 为准）。
- 审计 JSON：`logs/experiments/shadow_fix/native536_pool_audit_train9_final.json`
  （逐运行漏斗、段级来源、0 泄漏计数）。

## C4. provenance

- 审阅：Antigravity `ddd8ac15-0841-4618-add2-c2eca298677f`
  （2026-12-11，批准最多 2 趟短段补采与硬止损）。
- 依据：`logs/experiments/shadow_fix/native536_pool_audit_train7.json`
  （7 趟 2248 final，34 段 sunny 11 / shadow 1 / mixed 22；137 位姿重复）。
- 起始 HEAD：`af8a8dc`（AMEND2 ROAD/LINE 判据冻结；代码门禁仍为
  `acafac1` 的 pytest 5144 passed / offline / debt / docs PASS）。

## C5. 验证采集与最终准入结果（2026-12-12，已到收手点）

### C5.1 补充验证趟次

- `native536_pool_val_shadow_west_d`（区域 (110,865) r70，6×30，seed
  20261232）：原始 91 帧；跨 split 保留 8（sunny 5 / shadow 3），
  `road_overlap=20`、跨 split `dist_bad=42` 的帧被剔除。
- `native536_pool_val_shadow_west_e`（区域 (150,798) r70，6×30，seed
  20261233）：原始 123 帧；跨 split 保留 64，位姿去重后 55（sunny 28 /
  shadow 26 / mixed 1）。
- A–E 五趟验证树影帧按 0.5 m/2° 跨趟位姿去重后 **84 个唯一 shadow 帧**；
  最近训练帧 502.4 m，同图 `road_id` 交集 0，图像哈希交集 0。
- 每趟均通过 `drive_in_lane=True`、会话地图来源、形状断言、路面规则与
  左半幅探针；未改段长、阈值或探针参数。

### C5.2 清洗导出与凭证

- 输出 `logs/m5_seg/curated_native536_20261211/{train,val}/<run>/`；
  逐帧复制 colour/label/annotation/annotation_raw，形状断言 `bad=0`。
- **训练 2397 帧**：冻结 2410 帧中 13 帧未过冻结 LINE 外观判据
  （`paint_like` 0.42–0.59 或 luma/sat 对比不足），按 B4 剔除并记录；
  其余 2397（sunny 1199 / shadow 427 / mixed 771；154 条道路；46 段
  sunny 15 / shadow 8 / mixed 23；east 1818 / west 579）。
- **验证 161 帧**：sunny 77 / shadow 84 / no_line 0；地图 Utah 65 /
  west 96；7 个运行。组成：
  - Utah 有线 70 帧中 5 帧 LINE<30 px（无有效线监督，按冻结探针的
    30 px 下限）不导出 → 65；
  - Italy 三目录按 B4 不签发：`italy_a`/`italy_b` 有效线帧分别为 1 与 9
    （均 <12，不足分层目检下限），`italy_line_a` 自动外观通过率
    21/28=75%（<95%）；Italy 不进入验证；
  - 补 12 帧 west 隔离晴天帧作为 sunny 层（12/12 目检）。
- **跨 split 硬检**：验证帧到训练帧最小距离 **502.4 m**；同图
  `road_id` 交集 **0**；图像哈希交集 **0**。
- **LINE 分层目检**：9 个“地图×光照”层各抽 12 帧（west val sunny
  12/12；run D 全部 3 帧另做单独拼图），LINE 绿色叠加与真实漆线一致，
  全部通过。记录 `reviewer`/`reviewed_at`/帧表/覆盖率于各目录
  `annotation.json` 与
  `logs/experiments/shadow_fix/line_review_20261211/review_record.json`。
  **审阅者为 ZCode 代理的视觉拼图目检，不是人工复核**；晋升前仍需
  人工签认。
- 16 个导出目录的 `annotation.json` 均为 `truth_contract="v1"`、
  `label_source="engine_verified"`、六块 provenance、
  `channels.ROAD/LINE="measured"`、`report.verified=true`；全部通过
  `truth_verified` 与 `folder_road_credential=measured`。

### C5.3 最终准入审计（收手点）

```
.venv\Scripts\python.exe scripts\m5_seg_dataset_audit.py \
  --runs logs\m5_seg\curated_native536_20261211\train\* \
         logs\m5_seg\curated_native536_20261211\val\* \
  --dev-group utah/collect_20261211_214151 \
  --dev-group utah/collect_20261211_230442 \
  --dev-group west_coast_usa/collect_20261211_224909 \
  --dev-group west_coast_usa/collect_20261211_231050 \
  --dev-group west_coast_usa/collect_20261211_232232 \
  --dev-group west_coast_usa/collect_20261211_233710 \
  --dev-group west_coast_usa/collect_20261211_234822 \
  --digest-scan
```

- **`verdict: PASS`**：records 2558 / rejected 0；train 2397、dev 161；
  `road_ok=paint_ok=trainable` 全部通过，`masked_line_px=0`；
  `bad_road_frames=0`、`group_overlap=0`、`content_overlap=0`；
  `--digest-scan` 2558 帧全部唯一、0 重复组。
- `sky_rule_unchecked=2558` 仅因数据集审计入口不带调色板；导出验证已对
  每帧用运行 `meta.json` 的实时 palette 检查 `bad==[]` 且
  `sky_checked=True`。
- 审计 JSON：`logs/experiments/shadow_fix/native536_dataset_audit_curated.json`；
  汇总：`native536_curated_final_summary.json`；导出报告：
  `native536_curated_export_stats.json`。

### C5.4 与预注册的偏差（未改任何判据）

- 验证折原定 italy+utah；Italy 在冻结 LINE 外观判据下没有可签发的
  ≥12 帧目录，按 B4 不签发、不进入验证。验证仍覆盖 ≥2 图
  （utah + west），150–200、sunny≥60、shadow≥60、no_line≤20% 全部满足。
- 为补足唯一 shadow 帧，验证树影侧增加 D/E 两趟；未改段长、阈值、
  探针或判据，A–E 合并跨趟位姿去重后 shadow 仍 ≥60。
- 训练 2410→2397 是 B4 LINE 逐帧剔除，不是重新挑帧；冻结清单
  `native536_train_manifest_frozen.json` 仍是 2578 kept 的上界。
- 未训练、未替换部署权重（哈希仍为
  `fb643d5af3d5967e61a623df9265344567ea933fa0b89c1635307dc463d47e22`）、
  未改 `s57_async2v2_prereg.json`/阈值/模型。
- 后续 3 种子训练预注册：
  `docs/T16_NATIVE536_3SEED_TRAINING_PREREG_20261212.md`。


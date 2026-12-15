# 原生 536×403 C2 独立真值审计预注册（2026-12-15）

> 状态：**只读真值构建与历史模型基线测量开始前冻结**。本文只授权在隔离
> 输出目录 `logs/experiments/native536_c2_truth_audit/audit_<timestamp>/`
> 中生成 C2 43 帧的确定性引擎真值 `T_i`、overlay、历史模型只读基线表与
> 17 份旧 C2 失败帧核验表；**不授权修改任何判据/阈值/评估器，不追溯改判
> Round-1/Round-2，不挑 seed，不训练，不部署，不实车**。旧冻结评估器
> `scripts/m5_native536_3seed_eval.py`（SHA256 `da526668…168f09`）与
> Round-1/Round-2 冻结结果一个字节都不改。
>
> 依据：`docs/T16_NATIVE536_C2_TRUTH_REFERENCE_PROPOSAL_20261215.md`（已按
> Antigravity 2026-12-15 审阅意见修订的提案草稿，会话
> `ddd8ac15-0841-4618-add2-c2eca298677f`）；Round-2 正式评估
> `logs/experiments/native536_round2_3seed/eval_20261215_155243/`；Round-2
> 只读诊断 `logs/experiments/native536_round2_diagnostics/diagnostics_20261215_164308/`。

## 1. 目的与范围

1. 回答：现行 C2 的 17 份失败记录中，候选相对 deployed 缺失的格子到底在
   引擎真值铺装内（真缺失）还是铺装外（deployed 把土肩/草坡误报为沥青）。
2. 只用**历史模型**（deployed 与冻结的 Round-2 三份 `checkpoint_last.pt`）
   做只读基线测量；不训练新模型，不评价探索 checkpoint，不生成任何新候选。
3. 产出未来新 C2 口径的**事实基线**与阈值讨论材料；任何数值阈值、通过门
   或未来评估器实现都必须另行独立预注册并经审阅批准，不在本轮决定。
4. 旧 C2 结果只读列照常打印并与冻结评估交叉校验；Round-2
   `promotion_pass=false` 永久保持，本审计不改判任何历史结论。

## 2. 冻结输入与身份

- C2 帧：`C2_FRAMES = range(46) \ {3, 38, 40}` 共 43 帧，文件
  `logs/experiments/s51_x236_frames/frame_d{index+1:05d}.npz`（每帧含
  `frame` 403×536×3 uint8、`pos`、`heading`、`cam`、`t`）。
  - 43 帧文件清单 identity SHA256：
    `8327aac36622b5de6a846cb649e16d8444c516971c96f1ceb36c044044ed0795`
    （口径同 `round2_diagnostics.file_identity`：逐文件 SHA256 排序后
    `path\tsha\n` 再 SHA256）。
  - 完整 69 帧 identity SHA256：
    `e29c0ff71c92db3df4d9707d1900df52aceba192af3d7e9fb7624e6af5618e31`
    （与 Round-2 诊断 `run_identity.json` 一致）。
- 地图：`east_coast_usa`（来自 `logs/stage16/s51_x236_frames.session.json`
  的 `config.map` 与运行会话；任何地图身份不符 fail-closed）。
- 历史模型（只读，SHA256 必须与冻结值一致）：
  - `deployed` `logs/m5_seg/seg_model/best.pt`：
    `fb643d5af3d5967e61a623df9265344567ea933fa0b89c1635307dc463d47e22`；
  - `s42_last` `logs/experiments/native536_round2_3seed/seed42/checkpoint_last.pt`：
    `8112a1b08fb18c17ced94b6f80f86abc42035c655ad68dd7bfc7f0b6eaf35125`；
  - `s1337_last` `logs/experiments/native536_round2_3seed/seed1337/checkpoint_last.pt`：
    `222444ec428cb2bbca03b58db09f9449e38a1c922f91e958bce531e698ae20fd`；
  - `s2026_last` `logs/experiments/native536_round2_3seed/seed2026/checkpoint_last.pt`：
    `020d02258769ae86a866f071faf1e06b73d402e9f0f493de33e26faed5f7be2e`。
- 旧冻结评估摘要（只读交叉校验）：`logs/experiments/native536_round2_3seed/eval_20261215_155243/summary.json`
  SHA256 `8a733f91ef5ce7f45b480d8731a7011033ca4ca2ff24b772609eed2dc2970cc6`；
  其中旧 C2 `criteria["2"]["bad"]` 冻结期望：deployed `{}`；s42_last
  `{6:53/56, 13:52/55, 14:52/55, 15:56/60}`；s1337_last
  `{6:53/56, 8:49/52, 11:53/56, 12:53/56, 13:51/55, 14:51/55, 15:57/60}`；
  s2026_last `{6:53/56, 8:49/52, 11:53/56, 12:53/56, 13:51/55, 15:57/60}`
  （格式 `frame: candidate_cells/deployed_cells`，共 17 份）。
- 引擎路面几何快照：由新增只读提取脚本 `scripts/m5_extract_road_geometry.py`
  在运行中的 BeamNG.tech `east_coast_usa` 场景调用
  `scenario.get_road_network(include_edges=True, drivable_only=True)`
  一次性导出全部可行驶 `DecalRoad` 的 `left/middle/right` 行，保存到
  `logs/experiments/native536_c2_truth/road_geometry_east_coast_usa.json`；
  `run_identity.json` 必须记录该 JSON 的 SHA256、游戏版本/会话地图、
  提取脚本 SHA 与时间。快照生成后不得手改；任何变化 fail-closed。若游戏
  因授权/环境无法启动，提取失败即停止并如实报告，不绕过授权、不碰
  `tech.key`、不改时钟。
- 本轮新脚本（实现文件，SHA 记录在 `run_identity.json`）：
  - 提取：`scripts/m5_extract_road_geometry.py`；
  - 审计：`scripts/m5_native536_c2_truth_audit.py`（只读，不连游戏，
    不写模型/评估目录）；
  - 对应纯单测：`tests/test_extract_road_geometry.py`、
    `tests/test_native536_c2_truth_audit.py`。
- 未修改的依赖：`beamng_autopilot/occupancy.py`、`beamng_autopilot/vision/segmentation.py`、
  `scripts/m5_native536_3seed_eval.py`、`scripts/m5_native536_round1_diagnostics.py`、
  `scripts/m5_native536_round2_diagnostics.py`。

## 3. 确定性引擎真值 `T_i`（冻结算法）

1. **几何快照解析**：仅使用快照中 `edges` 每行的 `middle/left/right` 的
   xy 坐标（z 不参与 BEV 平面判定）。非有限或缺失 `left/right` 的行不参与
   四边形构造并在 `truth_manifest.json` 记录跳过数量；若快照无有效路面
   四边形或地图身份不是 `east_coast_usa`，审计 fail-closed。
2. **网格与带**：对每个 C2 帧使用保存的 `pos`、`heading`、`cam`，构造与
   冻结评估一致的 `OccupancyGrid(n_rows=60, n_cols=60, res=0.5,
   origin=tuple(pos[:2]), heading=heading)`；固定 60 格带
   `B = {fwd ∈ [5,10) m, |lat| <= 1.5 m}`（必须恰为 60 格，否则 fail-closed）。
3. **铺装四边形**：对每条 `DecalRoad` 的相邻边行 `a,b`，取四个角点
   `[left_a, left_b, right_b, right_a]` 的 xy 构成路面四边形；少于 3 个
   互异点或零面积的四边形跳过并计数。该定义与 `drivable_only=True` 的
   引擎可行驶 DecalRoad 几何一致，不读任何模型输出。
4. **格子判定**：对 60×60 网格每个格子中心按 `OccupancyGrid` 同一
   origin/heading 变换到世界 xy（`ex = dx cos + dy sin`,
   `ey = -dx sin + dy cos`；反向 `wx = ox + ex cos - ey sin`,
   `wy = oy + ex sin + ey cos`），若中心落在任一铺装四边形内或边界上
   （inclusive，容差 1e-9）则该格属于 `T_grid`；`T_i = T_grid & B`。
   这与候选投影使用同一 BEV 网格与位姿/地面平面约定。
5. **UNKNOWN fail-closed**：逐帧要求 `1 <= |T_i| <= 60`；任何一帧为空、
   超界、缺帧、非有限位数或位姿异常都视为 UNKNOWN 并终止审计，不静默
   猜测、不手工标注、不放宽几何。真值算法必须可重复：同一快照重复计算
   两次得到完全一致的 `T_grid`/`T_i`（脚本内断言），否则 fail-closed。
6. **逐帧记录**：`frame`、`|T_i|`、格子坐标清单/掩码 SHA256、贡献的
   `road_id` 集合（若已有多条）、真值 overlay 路径与 SHA256；输出到
   `truth_manifest.json` 并计算总 hash。

## 4. 历史模型只读基线与诊断公式（冻结）

对每个历史模型（deployed、s42_last、s1337_last、s2026_last），对每帧
`i ∈ C2_FRAMES`：

1. 推理：`probs = seg.probability_maps_small(frame)`，
   `pred = probs.argmax(axis=0)`。
2. 两套候选掩码：
   - `C_i^{road}`：`strip_soil_from_road(pred == 1, frame)` 经
     `project_road_mask_to_grid(grid, mask, cam, pos, heading, step=4,
     ground_z=float(pos[2]) - 0.17)` 投影后的 60×60 drivable>0 格集合；
   - `C_i^{paved}`：`strip_soil_from_road((pred == 1) | (pred == 2), frame)`
     经同一投影后的格集合（与 Round-1 诊断 `c12` 同口径）。
3. 带内集合（60 格）与指标：
   - `road_cells = |C_i^{road} ∩ B|`、`paved_cells = |C_i^{paved} ∩ B|`、
     `truth_cells = |T_i|`；
   - `paved_coverage = |C_i^{paved} ∩ T_i| / |T_i|`（主真值覆盖率），
     并只读报告 `road_coverage`；
   - `paved_outside = |C_i^{paved} \ T_i|`（主铺装外扩张），并只读报告
     `road_outside`；
   - `truth_missing = |T_i \ C_i^{paved}|` 及格子坐标；`paved_precision`
     vs truth 作为辅助只读列；
   - 旧口径只读：`c1_cells = road_cells`、`deployed_c1_cells`、
     `old_drop = deployed_c1_cells - road_cells`；旧 C2 阈值不变
     （绝对 ≥36；相对 deployed 按冻结实现 `cells <= ref_cells - 3` 即失败），
     但本轮只用于交叉校验与只读展示。
4. **旧结果一致性校验**：用重算的 `road_cells` 复现旧 C2 verdict
   （43 帧、绝对 ≥36、逐帧相对 deployed 跌落 ≤2 格），必须与上面冻结
   Round-2 期望集合/格数逐帧一致（deployed 0 失败、s42 4、s1337 7、
   s2026 6，共 17）；任何差异 fail-closed。这证明基线投影没有漂移。
5. **17 份旧 C2 失败核验表**：对每份失败记录，取同帧旧缺失格集合
   `M = (D_i^{road} \ C_i^{road}) ∩ B`（`D_i` 为 deployed）；逐格输出
   `frame/row/col/fwd/lat/in_truth`（`in_truth = cell ∈ T_i`），并汇总
   `missing_cells`、`missing_in_truth`、`missing_outside_truth`。该表只
   陈述事实，不改变旧 verdict；若与冻结 evidence 的缺失格坐标不一致，
   fail-closed。
6. **带外草肩联报**：对四个模型同时计算冻结评估器的 `bands_for(seg)`
   （44–68 帧 + f56 的 `own/right_half/grass`），按既有定义汇总
   `own_median`、`right_half_median`、`grass_max`、`f56 own/right/grass`；
   deployed 必须通过冻结 bands 参考校验；与各模型 `paved_outside`
   （逐帧总和/最大值）并排列出。无新阈值、无 pass/fail 晋级判定。
7. 指标全部有限且整数格数用 `ev.cell_count` 同口径校验；非有限/越界
   fail-closed。

## 5. 输出产物与 provenance

- 输出目录：`logs/experiments/native536_c2_truth_audit/audit_<YYYYMMDD_HHMMSS>/`
  （每次新建，已存在则拒绝；不覆盖旧目录）。
- 必需文件：
  - `run_identity.json`：`diagnostic_only=true`、`promotion_eligible=false`、
    `no_criterion_changes=true`、argv、时间、脚本 SHA、旧 eval 摘要 SHA、
    43 帧 identity SHA、完整 69 帧 identity SHA、4 个模型 SHA、geometry
    快照路径/SHA/游戏版本/地图；
  - `truth_manifest.json`：逐帧 `T_i`、格子集合哈希、`road_id`、overlay SHA；
  - `summary.json`：每模型逐帧指标（含 `paved_coverage/outside/missing`、
    `road_coverage/outside`、旧 `road_cells`/`old_drop`）、旧 C2 一致性
    复现结果、17 份失败核验表、f56/grass 联报表、聚合（均值/最小/最大
    与逐帧总和）、scope/limitation 字段；
  - `summary.md`：人类可读表（truth 统计、历史模型基线、17 帧核验、
    f56 联报、旧 C2 交叉校验、边界声明）；
  - `truth_overlays/frame_dXXXXX.png`：43 帧真值投影 overlay（原图上的
    引擎铺装边界投影 + BEV 60×60 网格真值 `T_i`/60 格带框），每张 SHA；
  - `c2_fail_truth_overlays/<model>_f{frame}.png`：17 份旧失败帧真值核验
    overlay（标注真值内外与缺失格），每张 SHA。
- 脚本不得写模型、检查点、评估结果、训练池或 `logs/m5_seg/`；truth 与
  overlay 仅供只读审计，不进入训练数据。运行前后复核 deployed SHA 仍为
  `fb643d5a…d47e22` 且 Round-2 评估目录未改。
- 失败/缺数据时保留日志、不生成看似完整的 summary；重跑只能修复测量
  实现 bug 并披露，不得因结果不好改算法或阈值。

## 6. 结果解读与后续门

- 本轮只产出**基线事实**：每帧 `|T_i|`、四个历史模型的 `paved_coverage`
  /`paved_outside`/`truth_missing`、17 份旧失败帧真值内外计数、旧 C2
  复现一致性与 f56 联报；不给出“新 C2 通过/失败”晋级 verdict。
- 新 C2 的覆盖率/外扩/UNKNOWN 数值阈值与新评估器实现必须在**未来独立
  预注册**中冻结，并经 Antigravity/人工审阅批准后再用于未来轮次；
  Round-1/Round-2 结论永不重写。
- 交付后收手送审；不自动改评估器、不启动 Round-4 训练、不部署。

## 7. provenance

- 提案：`docs/T16_NATIVE536_C2_TRUTH_REFERENCE_PROPOSAL_20261215.md`。
- 长期方案：`docs/LONG_TERM_DEVELOPMENT_PLAN_20261213.md` §3.5 / §4 M4 /
  §10.1–§10.2。
- Round-2 冻结评估：
  `logs/experiments/native536_round2_3seed/eval_20261215_155243/summary.json`
  （SHA256 `8a733f91…2970cc6`）。
- Round-2 只读诊断：`logs/experiments/native536_round2_diagnostics/diagnostics_20261215_164308/`。
- 冻结不变：`scripts/m5_native536_3seed_eval.py` SHA256
  `da52666864631d82531cd4cf54fbb829a7c44840f99a7c479ec3633b7c168f09`；
  deployed 权重 SHA256 `fb643d5a…d47e22`。
- Antigravity 审阅（2026-12-15，会话 `ddd8ac15-0841-4618-add2-c2eca298677f`）
  指示先做本 C2 真值审计工具与 43 帧基线，再进入 P1 排斥登记与 pilot 预注册。
- 本文件在运行任何真值生成/历史模型基线前冻结；执行后新增结果文档另记
  实际产物路径、脚本 SHA 与全部数值，不回写本预注册。

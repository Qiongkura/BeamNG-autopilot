# T16 原生 536×403 P1 Scaleup 结果（2026-12-17）

> 状态：**9 个正式采集进程 / 12 格、642 源帧已完成；按冻结 AMEND1
> 导出 Asset A 310 帧、Asset B 289 帧。Asset A 独立审计 PASS、8 层
> 拼图只读目检一致，作为锁定 eval-only 候选；Asset B 因
> `jungle_49495` 违反 no-line 路线契约，状态
> `STOP-LOSS TRIGGERED (§9.5/§9.6, NOT FOR TRAINING)`，不并入训练、
> 跳过联合审计、拒绝 AMEND2、不补采/不改代码/不改标签。** 本结果停在
> 审阅点，不授权训练（含 Asset B）、Round-4、部署或实车/在线驾驶；
> 代理只读目检不构成人工 LINE 签认（`human_line_signoff=false`）。
> 原始采集目录与两个 curated 目录保持只读/字节不动。

## 1. 冻结输入、AMEND1 与首次拒绝证据

- 原预注册：`docs/T16_NATIVE536_P1_SCALEUP_PREREG_20261216.md`
  SHA256 `f47c28d372c81fad52edacaf599f5e4d73e66a5edbed428c1a329ebee44853e5`
  （提交 `b1afe60`），原字节未改。
- 预注册修订 1（导出前冻结）：
  `docs/T16_NATIVE536_P1_SCALEUP_PREREG_AMEND1_20261217.md`
  SHA256 `b9789be7ea7659f58087e0c7751350b35c2fbfc9a78ee8101a7390412d5984c2`
  （提交 `1bda72e`）。只登记 `road_truth_quality`（rtq）逐帧过滤语义、
  `sky_checked` 硬阻断、单 cell eligible `rtq` 坏帧率 `<=5%` 硬护栏、
  原配额硬核验与导出器新 SHA；`ROAD_CHECKER_FRAC=0.40` 等阈值未放宽，
  未改原始采集目录/标签/registry/plan/旧预注册。
- 冻结 registry v5：`logs/experiments/native536_p1/exclusion_registry_v5.json`
  SHA256 `1b910da2a2df5f1e0df2b69b2fa3091cbbd0325b12e718cf3ba079b15e738403`；
  reserved targets v5 SHA256
  `2f8f7c82e8e6245769a67ea2d229cbf6e5dd4090bed0de05c7d62564847d9ba8`。
- 冻结采集器：`scripts/m5_native536_p1_scaleup_collect.py`
  SHA256 `99b7497a816643579c3d0146d04095eaaafea892acd8cd1e24bde64091c21521`
  （提交 `be70d19`）。
- 原冻结导出器 `scripts/m5_native536_p1_scaleup_export.py`
  SHA256 `7ccf663f20c60d0c496ed06f1bfeeff2c0e0dd8ef3ae34b2acce38650e9510ce`
  （提交 `86c4955`）首次 Asset A 导出在写目录前 fail-closed 拒绝；拒绝日志
  `logs/experiments/native536_p1/scaleup_20261216/logs/export_asset_a.log`
  SHA256 `262722d1c062117807f16b90d568e494241329d1499785cfb4643ed44de15787`。
- 首次拒绝后的只读取证扫描
  `logs/experiments/native536_p1/scaleup_20261216/logs/export_blocker_scan_20261217.json`
  SHA256 `65b6397f51b99a5a7a3e433345594f4c6a5a222825b19f34fb6f8c564b33d191`：
  642 源帧 / 600 collector eligible / 42 ineligible；4 个 rtq 坏源帧中
  3 个为 ineligible（A industrial `frame_00019` `checker_frac=0.425653`；
  B jungle `frame_00018/19` `empty`），1 个为 eligible（B jungle
  `frame_00017` `checker_frac=0.775679`，该 cell eligible 坏帧率
  `1/82=1.2195%`）。修订后导出器：
  `scripts/m5_native536_p1_scaleup_export.py`
  SHA256 `dc505ef1b92d29aa9cac9f56e61388ae53f705880317a35db2fdd801568a78ca`
  （提交 `fe34abc`，`tests/test_p1_scaleup_export.py` 同提交，15 tests
  passed）。
- 9 份冻结 plan（`logs/experiments/native536_p1/scaleup_20261216/plans/`，
  字节未改）：
  - `asset_a_industrial_30346_s8.json`
    `17383bb546238ede75cbcae63ccef51da32bf3b3e552b0ca6a1e61a24f670454`
  - `asset_a_hirochi_23155_s8.json`
    `0b5e655005250c2a614f63db85b772f638713e8afeef5d30596f6d23267a5845`
  - `asset_a_small_27782_s8.json`
    `2ff610b26362d65afba8a3bcd15f220a70bc82221b24b86349709a65bfb07ddc`
  - `asset_a_italy_44989_s8.json`
    `2d8db527bc09ec05a75281f99ac8a43fabe2417d59b33f3ebad70a47604d9f1c`
  - `asset_a_italy_45079_s3.json`
    `ca007ea794d4379bcd1b8d8d1b0e989e50ca91ff2d5958f2ad01751ee8e8dfc0`
  - `asset_a_jungle_49482_s3.json`
    `9246d572ed6d6d3e37feff4ba5a4b280dd8e48ecd78911197720c81a01957748`
  - `asset_b_italy_45157_s8.json`
    `0064ea9b35fd72194fbfe2908597ffafc43f6f2d954129af1f969779fa0f767b`
  - `asset_b_italy_45057_s3.json`
    `fb7ab9983ea47e2c552592a27445a4d3e94c1bc766730541d844df35c7ec6d65`
  - `asset_b_jungle_49495_s8.json`
    `630d747da8f7ac1e5300a28bdae85b6f62b5a0eabf8294318cd99cf9931819ed`

## 2. 9 个正式采集进程与逐格采集结果

严格按 A1→A6→B1→B3 串行、每进程独立目录；全部 12 格
`status=collected`、`frames_saved==requested`、`env.valid=true` 且环境
回读匹配、`headlights_verified=true`、`pose_probe` 通过。合计保存
**642** 源帧。

| 进程 / run_dir | 采集格（cells） | 请求=保存帧 | warmup m |
| --- | --- | ---: | ---: |
| A1 `asset_a/industrial` | `A_lowlight_dawn_night__industrial` 40 | 40 | 27.28 |
| A2 `asset_a/hirochi` | day 70 / rain 20 / fog 20 | 110 | 38.63 / 45.05 / 45.02 |
| A3 `asset_a/small_island` | `A_right_dirt_shoulder__small` 30 | 30 | 45.68 |
| A4 `asset_a/italy_44989` | `A_lowlight_dawn_night_italy_44989__italy` 30 | 30 | 34.35 |
| A5 `asset_a/italy_45079` | `A_right_dirt_shoulder_italy_45079__italy` 40 | 40 | 21.56 |
| A6 `asset_a/jungle_49482` | `A_dappled_tree_shadow__jungle` 65 | 65 | 19.66 |
| B1 `asset_b/italy_45157` | `B_dark_lowlight_train__italy` 110 | 110 | 27.87 |
| B2 `asset_b/italy_45057` | fwd 55 / rev 52 | 107 | 19.17 / 21.24 |
| B3 `asset_b/jungle_49495` | `B_dark_lowlight_jungle_49495__jungle` 110 | 110 | 39.94 |

- 9 个正式进程日志位于
  `logs/experiments/native536_p1/scaleup_20261216/logs/A1_industrial.log`
  … `B3_jungle_49495.log`；各日志均以 `wrote ... frames=... cells=...`
  成功行结束，12 个 cell 状态均 `collected`。
- 偏差记录（仅记录，不补救）：A2 首次启动预检因游戏仍停留在
  `industrial`、会话 map 与请求 `hirochi_raceway` 不符而在写帧前抛出
  `PilotError`；失败日志归档于
  `logs/experiments/native536_p1/scaleup_20261216/_preflight_fail_a2_hirochi/A2_hirochi.log`
  SHA256 `0746029350d23bb666f77e6b3b624bb7c6415e032d32b02a468b804644595ad`，
  对应空 meta SHA256
  `8d4fb6c4e936efdc713909367679553e6d6ec1e6575fe4fe8e31f1bd7ae08c8b`。
  未改 plan/registry/阈值；按官方 BeamNG.tech 流程干净重启游戏后正式 A2
  及后续进程完整成功，归档保留只读。正式 642 源帧不含失败尝试。

## 3. 按 AMEND1 清洁导出、配额与客观检查

修订后正式导出命令见 AMEND1 §A4（带 `--mark-read-only
--enforce-prereg-quotas`），先 A 后 B。导出报告/日志：

- Asset A 日志
  `.../scaleup_20261216/logs/export_asset_a_amend1.log`
  SHA256 `9ab16b9f5dd61e946216bb7c733308787627655057f2de101608ee13b59d1ff5`；
  报告 `logs/m5_seg/curated_p1_asset_a_20261216/export_report.json`
  SHA256 `66037590bb16ebe3ebda76151b083502791527c69364f60f043283d2010e70b1`；
  `asset=A, cells=8, routes=6, source_frames_saved=315,
  eligible_frames_before_rtq_filter=310, eligible_rtq_dropped=0,
  ineligible_frames_with_rtq_bad=1, eligible_frames_exported=310,
  dropped_frames=5`。
- Asset B 日志
  `.../scaleup_20261216/logs/export_asset_b_amend1.log`
  SHA256 `70aa4e13ec6b7ad574b5c435535cf73cac1f37311ca5a4e4aed972b1dc5da1d4`；
  报告 `logs/m5_seg/curated_p1_asset_b_20261216/export_report.json`
  SHA256 `47c097f4aa276ccdc21b9b29bdab8e4454856dfb5f29da6b77a879da28d9ce0e`；
  `asset=B, cells=4, routes=3, source_frames_saved=327,
  eligible_frames_before_rtq_filter=290, eligible_rtq_dropped=1,
  ineligible_frames_with_rtq_bad=2, eligible_frames_exported=289,
  dropped_frames=38`。

逐 cell 导出计数（`dropped_by_reason` 对同一 ineligible 帧可同时记录
collector 原因与 `road_truth_quality:<bad>`，故原因计数和可大于 dropped
帧数，例如 A industrial 的 `frame_00019`）：

| asset / cell | saved | collector eligible | eligible rtq dropped | exported | dropped | dropped_by_reason |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A `A_lowlight_dawn_night__industrial` | 40 | 38 | 0 | 38 | 2 | `route_road_id_mismatch:2`, `road_truth_quality:checker:1`（同帧重叠） |
| A `A_day_clear_concrete__hirochi` | 70 | 67 | 0 | 67 | 3 | `centerline_straddle:1`, `route_road_id_mismatch:2` |
| A `L2_noon_rain__hirochi` | 20 | 20 | 0 | 20 | 0 | — |
| A `L2_dawn_fog__hirochi` | 20 | 20 | 0 | 20 | 0 | — |
| A `A_right_dirt_shoulder__small` | 30 | 30 | 0 | 30 | 0 | — |
| A `A_lowlight_dawn_night_italy_44989__italy` | 30 | 30 | 0 | 30 | 0 | — |
| A `A_right_dirt_shoulder_italy_45079__italy` | 40 | 40 | 0 | 40 | 0 | — |
| A `A_dappled_tree_shadow__jungle` | 65 | 65 | 0 | 65 | 0 | — |
| B `B_dark_lowlight_train__italy` | 110 | 101 | 0 | 101 | 9 | `line_contrast_below_2:5`, `route_road_id_mismatch:4` |
| B `B_right_dirt_shoulder_italy_45057__fwd` | 55 | 55 | 0 | 55 | 0 | — |
| B `B_right_dirt_shoulder_italy_45057__rev` | 52 | 52 | 0 | 52 | 0 | — |
| B `B_dark_lowlight_jungle_49495__jungle` | 110 | 82 | 1 | 81 | 29 | `centerline_straddle:17`, `line_contrast_below_2:9`, `line_luma_p50_below_18:7`, `road_luma_p50_below_20:4`, `road_px_below_21600:3`, `road_truth_quality:empty:2`, `road_truth_quality:checker:1`, `road_near_black_frac_above_0.5:1` |

导出前 `--enforce-prereg-quotas` 全部通过（`prereg_quotas.enforced=true,
ok=true`）：

- Asset A：`lowlight_dawn_night=68>=60`、`day_clear_bright_concrete=67>=60`、
  `right_dirt_shoulder_negative=70>=60`、`dappled_tree_shadow=65>=60`、
  blocking total 270 在 `240..320`、routes 6 `>=6`、maps 5 `>=4`；
  L2 非阻塞诊断 rain 20 / fog 20 实报记录；总导出 310。
- Asset B：dark `182` 在 `180..220` 且 `dark_maps=[italy,
  jungle_rock_island]` 两图均有导出；shoulder `107` 在 `100..140`；
  total 289 在 `280..360`；routes 3 `>=3`、maps 2 `>=2`。
  `jungle_49495` 独立 cell 无原预注册数值下限；eligible rtq drop
  `1/82=1.2195% <=5%` 护栏通过。
- 两份报告均 `schema=native536-p1-scaleup-export-v1`、
  `all_checks_passed=true`、`human_line_signoff=false`；每 cell
  `rtq_filter.guard_ok=true`、`truth_verified=true`、folder road
  credential `status=measured`；全部导出帧 rtq `bad=[]` 且
  `sky_checked=true`；`leakage` 全 cell `ok=true`（content/file/label
  hash 碰撞 0、同图 road_id overlap 0、`matches_reserved_target=true`）；
  Italy 有同图排斥位置 cell 逐帧最小距离
  `1055.574 m`（B45157）、`688.379 m`（B45057 fwd）、`692.700 m`
  （B45057 rev）、`673.644 m`（A44989）、`947.364 m`（A45079），均
  `>=500 m`；其余无同图排斥集 cell 按空集 vacuous `distance_ok=true`。
- 零骑线/`straddle_evidence`：A 最大
  `max_center_straddle_frac=0.094612`（day），rain `0.010524`、fog
  `0.009939`，其余 A cell 0.0，全部 `frames_above_0_25=0`；B 的
  `italy_45157` max `0.091912`、`45057` fwd/rev 0.0、
  `frames_above_0_25=0`；但 B `jungle_49495` 报告
  `max_center_straddle_frac=1.0, frames_above_0_25=5`，触发止损（见 §5）。
- 路线 LINE 标注事实（label/palette，非人工签认）：A day
  `any_line=67/67, right_lower=67/67`，rain 20/20、fog 20/20，其余
  A cell 全 0；B `italy_45157` `any_line=101/101, right_lower=18/101`
  （总 line px 208651、right_lower 5790），`italy_45057` fwd/rev 全 0；
  B `jungle_49495` `any_line=28/81, right_lower=18/81`（总 line px
  11197、max 665）。对应可见右白边线是否标成 LINE=2 以 §4/§6 只读目检
  记录为准。

## 4. Asset A 独立审计、拼图与只读目检

- 审计命令：
  `.venv/Scripts/python.exe scripts/m5_seg_dataset_audit.py --runs
  logs/m5_seg/curated_p1_asset_a_20261216/run_* --digest-scan --out
  logs/experiments/native536_p1/scaleup_20261216/audit_asset_a.json`；
  输出 SHA256 `72f5bbe53bf32d168fd71bc11142717e5c0b47d3a12f9672d189f82645fd5f23`。
- 审计结果：终端 `verdict: PASS`；JSON `verdict={ok:true, failures:[]}`、
  `dataset_id=69b58bd4b821627d5aa525047cad9c82f6ad71fa50fddb9dd1e9d30a009ccc64`、
  `n_records=310`、`n_rejected=0`、reject_reasons 空、
  `n_by_split.train=310`、group_overlap 0、content_overlap 0、
  exposure_overlap 0（`checked=false`）、conflicts 0、alias_groups 0、
  `consumed_sets_in_final=[]`；coverage train 310 / road_valid 310 /
  paint_valid 310 / paint_usable 310 / trainable 310、
  `line_masked_px=0`、`paint_valid_frac=paint_usable_frac=1.0`；
  `road_truth.n_frames=310, bad_frames=0, by_reason={}, bad=[]`；
  digest-scan `310 frames, 310 unique, n_duplicate_groups=0`。
  审计 JSON 记录 `road_truth.sky_unchecked=310`（审计器不从其输入重算
  天空规则），但导出报告逐帧确认全部 310 帧 `sky_checked=true`；无
  bad road truth/空集合/重复/泄漏。8 个 run 的 credential 校验提示
  `engine_verified`（verified）优先于调用方 `engine_annotation`，均使用
  并通过 credential。
- 只读目检记录：
  `logs/experiments/native536_p1/scaleup_20261216/review/visual_review.json`
  SHA256 `5dd021e8b758f8bbefc5f67d19cfd3806e96a64db691ff3463fbe6840de3c162`；
  `schema=native536-p1-scaleup-visual-review-v1`、
  `reviewer=project_agent_read_only`、
  `reviewed_at=2026-12-17T03:36:23+00:00`、`human_line_signoff=false`。
  拼图清单 `.../review/mosaics_manifest.json` SHA256
  `a18afd5e694ab36941611f8eed4672892bf0c60571c9cc47c9bdd3d2341c8e0b`。
- Asset A 8 层全部按 RGB + 标签 overlay 生成并目检（每层最多 12 帧等距）：

| 路线/层 | `right_white_edge_line_line2`（只读目检 + 报告） | 可见中线 / 右肩背景 / 异常 |
| --- | --- | --- |
| `asset_a_lowlight_industrial` | 不可见=false；报告 0/40 line | 无中线；暗铺装工业路边；无标线/无 bright 标记；无异常 |
| `asset_a_day_hirochi` | 可见=true；报告 67/67 right_lower | 左侧双黄实线标 LINE=2；右白实边线标 LINE=2；右侧路缘/干植被；无异常 |
| `asset_a_l2_rain_hirochi` | 可见=true；报告 20/20 | 双黄中线 + 右白边线可见；LINE=2 致密完整（line_px 3639..4951，total 87244；SOLID_LINE 20/20）；无异常 |
| `asset_a_l2_fog_hirochi` | 可见=true（雾中淡）；报告 20/20 | 双黄中线 + 右白边线可见（雾中淡）；LINE=2 致密完整（line_px 3612..4954，total 86571；SOLID_LINE 20/20）；无异常 |
| `asset_a_shoulder_small_island` | 不可见=false；报告 0/30 | 无中线；两侧土/砾石肩 + 干灌木；无异常 |
| `asset_a_lowlight_italy_44989` | 不可见=false；报告 0/30 | 无中线；金属护栏 + 岩壁/夜海；无异常 |
| `asset_a_shoulder_italy_45079` | 不可见=false；报告 0/40 | 无中线；右侧窄土砾肩 + 护栏/海岸；无异常 |
| `asset_a_dappled_jungle_49482` | 不可见=false；报告 0/65 | 无中线；密集热带植被/树影覆盖路面；无异常 |

Asset A 结论：未观察到 §9.6 标注/渲染矛盾、half-road ROAD=0 截断、
wrong-way 或骑线；8 层名实相符，保持**锁定 eval-only holdout 候选**
（Round-4 最终确认前禁止任何探索性评估/调参/模型选择/训练用途）。

## 5. Asset B 早停与止损证据（NOT FOR TRAINING）

**裁定状态：`STOP-LOSS TRIGGERED (§9.5/§9.6, NOT FOR TRAINING)`。**
`B_dark_lowlight_jungle_49495` 锁定契约为 `drive_in_lane=false`（无标线
路线），但实际路线成为带双黄/黄色中线的道路；预筛只覆盖前段无标线样本
（源 0–28），未覆盖后续出现中线的长路段。以下四组硬证据冻结于只读
原始采集目录/导出报告及拼图：

1. **路线 LINE 契约违反**：110 源帧中 **52** 帧 `LINE=2`（源 max 790 px）；
   81 导出帧中 **28** 帧 `LINE=2`（合计 **11197 px**，max **665 px**），
   与 `drive_in_lane=false` 路线契约直接矛盾。源 meta SHA256
   `dd4002705d75e032573b7dd3bffdc2c2a43130744ac7174ce34b45536be359e2`。
2. **源 17 帧 + 导出 5 帧真实骑线**：collector 因 `centerline_straddle`
   丢弃 17 个源帧（ineligible）；导出帧仍存在 5 个
   `center_straddle_frac>0.25`：`src57` L=286 S=1.000、`src60` L=265
   S=1.000、`src65` L=40 S=1.000、`src88` L=231 S=0.891775、`src96`
   L=10 S=1.000。5 帧源 `line_px<300` 使冻结 collector straddle 门未
   触发，但导出报告 `straddle_evidence.frames_above_0_25=5` 与拼图均显示
   真实骑线。
3. **16 帧逆行/中线在车辆右侧**：源 `src30,31,43,44,45,66-76` 共 16 帧
   左侧线像素 0、`line_lower_x_median` `0.608–0.847`（若把阈值放到
   `>0.58` 则为 17 帧，含 `src29` `0.593`），车辆处于对向/左侧车道；
   拼图示例 `src30,31,69,72`（x median 0.676/0.629/0.847/0.757）可见
   黄色中线在车辆右侧并以红色 LINE=2 标出。
4. **half-road ROAD=0 截断**：拼图示例 `src10,20,72`（overlay）显示
   ROAD=1 绿色掩码漏掉可见前景/左半路面（ROAD=0）并覆盖右侧植被/暗区，
   `src57,60,65,69,88,96` 亦有右半掩码/前景路面未标现象。

处理与边界：

- **不并入训练**；**跳过** `audit_asset_b_plus_existing.json`（未运行/未
  生成；不得与既有冻结训练池联合审计或合并）。
- **拒绝 AMEND2**：不二次修订 `straddle_evidence` 口径，不改代码/阈值/
  标签/报告，不补采、不换路/起点、不重跑，不删除/改写原始采集目录
  `.../scaleup_20261216/asset_b/jungle_49495/` 或 curated Asset B 目录
  `logs/m5_seg/curated_p1_asset_b_20261216/`；只读证据与拼图保持原样。
- 拼图 `asset_b_stop_loss_jungle_49495` 明确标题
  `Asset B STOP-LOSS evidence jungle_49495 (NOT FOR TRAINING)`，源帧
  清单 `[10,20,30,31,57,60,65,69,72,88,96]`，RGB SHA256
  `be31ae75965ec1f8759e25d0439578c6eee844b1851200bccdf3c144284cb020`、
  overlay SHA256
  `7dfc0b801869075bd9d7f3cbbff4985dfd44dd2910009045cf76bff4c51cb1ef`。
- Asset B 其余 3 个 cell 客观计数干净但**不改变 Asset B 整体止损**：
  - `B_dark_lowlight_train__italy`：110 saved / 101 eligible / 0 rtq drop /
    101 exported / 9 dropped（`line_contrast_below_2:5`,
    `route_road_id_mismatch:4`）；`any_line=101/101, right_lower=18/101`，
    line px total 208651，`max_center_straddle_frac=0.091912`、
    `frames_above_0_25=0`，min distance 1055.574 m，leakage ok，
    truth_verified=true。
  - `B_right_dirt_shoulder_italy_45057__fwd`：55/55/0 -> 55 exported、
    0 dropped、`any_line=0`、straddle 0.0、min distance 688.379 m、
    leakage ok。
  - `B_right_dirt_shoulder_italy_45057__rev`：52/52/0 -> 52 exported、
    0 dropped、`any_line=0`、straddle 0.0、min distance 692.700 m、
    leakage ok。
  三者拼图目检无异常，但 Asset B 作为整体仍标记
  `STOP-LOSS TRIGGERED (§9.5/§9.6, NOT FOR TRAINING)`，不得用于训练。
- 待未来轮次修复的两个预筛/导出器缺口（**仅记录，本轮不改代码**）：
  1. 预筛 8 步全行程门不能保证长路线 `drive_in_lane=false` 契约；需
     对整段路线/逐帧 `line_px_lower==0` 硬核验，预筛须覆盖长路线后续段。
  2. `centerline_straddle` 在 `line_px<300` 时被跳过，且导出器
     `straddle_evidence` 统计未与该门语义对齐；缺少 wrong-way /
     中线位于车辆右侧的硬门。未来需统一语义并加入 no-line 路线硬阻断。

## 6. 拼图 SHA256 与源帧清单

清单 SHA256 见 §4；以下帧清单均为导出帧 `source_frame_index` 等距
最多 12 帧（止损证据拼图为明确指定的源帧）。

| 拼图层 | 源帧清单 | RGB SHA256 | overlay SHA256 |
| --- | --- | --- | --- |
| `asset_a_lowlight_industrial` | 0,3,7,10,13,17,21,26,29,32,36,39 | `bf7a838c78fcb30d6b417d82c8d08900fa40f821fa60917c73b1edbcec0b31ff` | `0f8fb5f64eb9d49466916d178f4d45203ebcc5bf7b59efd9ddcd5536a00af167` |
| `asset_a_day_hirochi` | 0,6,12,18,24,30,36,43,49,57,63,69 | `70e2fb5d82474a46e5f525ea30a07019b52a4423e0fc4e7e0e4b2af1b29ceec7` | `d21fcb48a9b20539425f1888f0c8ed394e2ad45e13da61b62ee508b45a0ecd18` |
| `asset_a_l2_rain_hirochi` | 0,2,3,5,7,9,10,12,14,16,17,19 | `56353ec0b1c87d7ba38515fccd11f6c28c310abb52a7cf90c10e7ee372a4d11e` | `ae776ec02cb7a5e79ca9d5f097518441566e1c595a4127751867bf8b17c7d487` |
| `asset_a_l2_fog_hirochi` | 0,2,3,5,7,9,10,12,14,16,17,19 | `4f37e8f6683ecd4418759d7ad02a4011bbb8aac52a62546d995c521722b1bf31` | `e1fd88023c68a8a3dae19fd8e3e944f2b37737ff42e028bb557016346f9b7a14` |
| `asset_a_shoulder_small_island` | 0,3,5,8,11,13,16,18,21,24,26,29 | `a63ddb78351eecf3c3263eaa407efea4b7f7bd029f14f82087290cdbe2e29655` | `0eecfe9fcd911d06496e9ae0be9d41e0e972fff797a5615402a69eecf0124d71` |
| `asset_a_lowlight_italy_44989` | 0,3,5,8,11,13,16,18,21,24,26,29 | `59092805c9539fd2fc6aa5c45ed7a52df8b639e2a0eace8be3e4d0e4fac4fe32` | `56d3f8663d639d2a5477f366a727ab9b2a698db38d5862db51f0f3ab796e2487` |
| `asset_a_shoulder_italy_45079` | 0,4,7,11,14,18,21,25,28,32,35,39 | `712b9fa42d9ecb2437a67b62c889c39247823cb5ca69a0f5783e7576f679b99c` | `4f94e9ae09a0db560a0b7bda627af792c92167c732821f3e63599274dee0f2de` |
| `asset_a_dappled_jungle_49482` | 0,6,12,17,23,29,35,41,47,52,58,64 | `98b519a1211b26091bd7614aaf20de0b1321399cdec7b3cf2ad47ba9d54f417e` | `cd7ad957a2f537d022774658073f7eaf64668ec967bd6ed155ef3d78333b0755` |
| `asset_b_dark_italy_45157` | 0,9,18,27,36,47,61,70,82,91,100,109 | `9fe5a841ed78211f9da58bc04bc2363d78aa25e554cbbb54b7418a5b7ccde134` | `a2c1d667acc5f9fdc49b069491863276d9141fab6d79d2bc4b9a1cbb4436ffbd` |
| `asset_b_shoulder_italy_45057_fwd` | 0,5,10,15,20,25,29,34,39,44,49,54 | `2d828ad64afb9dc4e2d3eef092eab2cc68d0e788b37320525122a1c8c25b389e` | `b09a29b63a731401cf0fa16ca421b8843390092c9f322fc6c371dd3901062e53` |
| `asset_b_shoulder_italy_45057_rev` | 0,5,9,14,19,23,28,32,37,42,46,51 | `646da5f3e736e82d0f266c91d5840be090016b69e620ba726c69d62d279a8dbb` | `7e76c99db941888ffb9eae16f1a51727555bb225179a9b03411caff07222b6dc` |
| `asset_b_stop_loss_jungle_49495` | 10,20,30,31,57,60,65,69,72,88,96（源帧证据） | `be31ae75965ec1f8759e25d0439578c6eee844b1851200bccdf3c144284cb020` | `7dfc0b801869075bd9d7f3cbbff4985dfd44dd2910009045cf76bff4c51cb1ef` |

Asset B 目检补充：`asset_b_dark_italy_45157` 单条白色实中线（位于车辆
左侧）可见并在 101/101 帧标 LINE=2；右侧混凝土护墙内侧连续右白边线在
采样的 12 帧及全部路线中清晰可见，但落在 `ROAD=1`/`BG=0` 内未被标成
`LINE=2`（与 Pilot-1 Italy 海岸路 LINE 标注勘误一致），仅局部岔口/曲线
18/101 帧出现 `right_lower` LINE=2（SOLID_LINE right_lower 5790 px）。
`45057` fwd/rev 无标线、无红色 LINE 叠加，右侧草/土肩、石墙/海景背景
与分层一致；均无异常。Asset A 目检全 8 层无异常（见 §4）。

## 7. 验证与收手

- 导出器修订 `fe34abc` 后全量验证已 green：`5357 passed, 1 skipped,
  21 warnings in 1655.95s`（pytest 日志
  `logs/experiments/gate_20261217_102132.log`）；`dev_validate.ps1`：
  offline_validate ALL PASS、债务棘轮 OK（173 files，无新增债务）、
  docs index OK（584 docs/unreferenced 52/paired 250）、
  `RESULT: pytest=PASS offline_validate=PASS debt=PASS docs_index=PASS`。
- 本结果文档与 `docs/INDEX.md`（仅由 `scripts/m5_docs_index.py --write`
  生成）单独 docs 提交（`8f7531c`）并运行
  `check_commit_scope.py --last 1`；提交后按预注册执行最终全量
  `dev_validate.ps1` green：`5357 passed, 1 skipped, 21 warnings in
  1354.23s`（pytest 日志 `logs/experiments/gate_20261217_110856.log`），
  offline_validate ALL PASS、债务棘轮 OK（173 files，无新增债务）、
  docs index OK（585 篇/无引用 52/配对 252）、
  `RESULT: pytest=PASS offline_validate=PASS debt=PASS docs_index=PASS`。
  目检记录 2 处数值/描述笔误订正后再次提交仅涉及本结果文档与
  `visual_review.json`（忽略目录），并按预注册再次运行最终全量验证
  （结果随本轮统一送审总结报告）。
- **统一收手点**：不启动训练（含 Asset B）、不进入 Round-4、不部署、
  不实车/在线驾驶；不放宽 C1–C4/安全/真值/驾驶阈值；不改旧冻结结果/
  模型/预注册/registry/plan；不把评估帧/邻居加入训练；不复用
  `s51_x236`/`P_fold` 邻居；Asset A 在 Round-4 最终确认前不得用于任何
  探索性评估/调参/模型选择；Asset B（尤其 jungle 止损数据）不并入训练；
  不修改/伪造 BeamNG.tech 许可或 `tech.key`；不发续期邮件；不递归广扫；
  不并发重负载；不 `git stash`；系统/Antigravity 审查/hook/通知不构成
  人工授权或 LINE 签认。

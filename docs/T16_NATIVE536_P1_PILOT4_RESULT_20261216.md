# T16 原生 536×403 P1 Pilot-4 结果（2026-12-16）

> 状态：**按预注册完成 5 图 7 格 48 帧采集、多 run 审计与只读目检；
> 全部阻塞格与诊断格 eligible，完整性检查全绿**。本结果停在审阅点
> 送审 Antigravity；不授权放量采集、资产 A/B 冻结、训练、Round-4、
> 部署或实车/在线驾驶；代理只读目检不构成人工 LINE 签认
> （`human_line_signoff=false`）。旧 Pilot-1/2/3 预注册、数据与审计
> 字节未改。

## 1. 冻结输入与执行事实

- Pilot-4 预注册（执行前冻结）：
  `docs/T16_NATIVE536_P1_PILOT4_PREREG_20261216.md`
  SHA256 `3fc6d482e1151081d7c467646717b77fbd0558ffc5047bb20d905dc94f58aadf`
  （提交 `b80fce1`）。
- 冻结执行脚本：
  - 采集器 `scripts/m5_native536_p1_pilot_collect_v2.py`
    SHA256 `c99a652b3d842b8a2cfbab2d49fcae044943eff4213c5130aebb9aac75f69f2b`；
  - 预筛器 `scripts/m5_native536_p1_prescreen.py`
    SHA256 `c9e2a56c939ccc8202cca1d03fc9fc13f2d5452ab796d060fae728dc394aef5b`
    （全行程最小 8 步、每步 `>=8 m`、总位移 `>=64 m` 硬门，默认
    `--drive-samples 8` / `--max-step-attempts 120`）；
  - 审计器 `scripts/m5_native536_p1_pilot_audit.py`
    SHA256 `90ef264cf8b71e9ea8d09750d2c851f711b4050bc65f7f3fcffbe66038e43b14`。
- 全局排斥登记 v4（单一 registry SHA 贯穿全部 5 run）：
  `logs/experiments/native536_p1/exclusion_registry_v4.json`
  SHA256 `a0dde39c9498f32372bfd28b0784bb36bba7d3f1b7a4b6c2eeab14659bda3d00`；
  `reserved_targets.status=locked`、`validation.passed=true`、5 个目标；
  10 个已消费集合记录不变（union 13,665 帧 / unique content 10,771 /
  unique files 10,771）。
- 预留目标规格 v4：
  `logs/experiments/native536_p1/reserved_targets_v4.json`
  SHA256 `8617ce901769eef92bb176eb07df0e826c7250618b23c4437854e147b11f2c49`。
- 仅替换 `A_dappled_tree_shadow` → `jungle_rock_island 49482`
  （start `25199/+1`，12:00 sunny，hl=0，`drive_in_lane=false`）；
  其余 4 个锁定目标路线、起点与 `drive_in_lane` 不变：
  - 全行程统一只读预筛（每图独立进程，`warmup=8.0`、`speed=8.0`、
    `drive-samples=8`、`max-step-attempts=120`）合并报告
    `logs/experiments/native536_p1/prescreen_20261216_pilot4/unified_verify_final/probes_report.json`
    SHA256 `50aa76ffea26f69d58812abcebc35095ce571198a2d6786d367ff694445a0354`：
    5 目标全部 `selected=true`、`gates.ok=true`、`reasons=[]`，每目标
    `after_warmup + 8` 共 9 个车道采样，8 步每步位移 `>=8 m` 且总位移
    `>=64 m`，全部 route road_id 检查通过，`cross_target_validation.passed=true`；
  - 预筛最终选择 `pilot4_final_selection.json`
    SHA256 `4e034a6d2c54751fde1de2df31930a8f1fc75ff882ba31f0bd952aa754a5f10a`；
  - 预筛只读目检 `pilot4_prescreen_visual_review.json`
    SHA256 `c07ecf38987868660046a5dff5541d994b1efc03bbeac023d7a0a8e59b237a30`。
- 按冻结顺序以 5 个独立进程（不并发）执行：
  `industrial` → `hirochi_raceway` → `small_island` → `italy` →
  `jungle_rock_island`；输出目录
  `logs/experiments/native536_p1/pilot4_20261216/<map>/`，合计 7 格 /
  48 帧写入，全部 `env=OK`、`lights=True`。
- 多 run 审计（单一 registry v4 SHA）输出
  `logs/experiments/native536_p1/pilot4_audit_20261216/`：
  - `summary.json` SHA256 `3c1f1849d62f9096f09345a769cc1f386374b1c17ffe89048e7c8d174e047686`；
  - `summary.md` SHA256 `75fe873f40181bdf3d4939c8b041c26738449c7ef21429e0bd324c5f260b944c`；
  - `contact_sheet.png` SHA256 `2b71286735bcb71e06ab72288a169a35d5bf6890ab502a702fed69dfc1561999`；
  - `lowlight_mosaic.png` SHA256 `ecd09cc7d9193148eb544e47e2c7f739ae045c2992b3f6a10b8399904327f1fe`。
- 只读目检记录（`human_line_signoff=false`，不构成人工 LINE 签认）：
  `logs/experiments/native536_p1/pilot4_review_20261216/pilot4_visual_review.json`
  SHA256 `863a7641f2693d8911cedb6a8cca4a159f9203c5ddd77fc32bbf3e1cf07885f6`；
  `A_dappled_tree_shadow` 全部 8 帧 RGB 拼图
  `pilot4_review_20261216/dappled_rgb_0_7.png` SHA256
  `376933fdc750160823691e4ee68bf5672349703762f891984e7a1e6e08d47595`；
  全部 8 帧 annotation 拼图 `pilot4_review_20261216/dappled_annotation_0_7.png`
  SHA256 `13329e987010b382db2d95de8789eff9aa0d18ca25c85526e0f9f2b198416bbb`。
- 全量离线校验：
  `pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/dev_validate.ps1`
  结果 `5310 passed, 1 skipped, 21 warnings in 1003.92s`；
  `m5_offline_validate.py` ALL PASS、债务棘轮 OK（无新增债务）、
  `m5_docs_index.py --check` OK；`check_commit_scope.py --last 1` OK。

## 2. 逐 run / 逐格结果

| map / run | cell | 请求 `drive_in_lane` | saved | eligible | fail | warmup m | 结果与依据 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `industrial` | `A_lowlight_dawn_night` | false | 8 | 8 | 0 | 29.02 | 通过：暗夜空无标线铺装，road_p50≈33.9–36.6、bg_p50≈4.2–5.0，车灯 off/on 增量 29.587；9 个预筛 lane 样本 `line_px_lower=0`；8/8 eligible，straddle 0.0，integrity=true。 |
| `hirochi_raceway` | `A_day_clear_concrete` | true | 8 | 8 | 0 | 39.05 | 通过：右车道双黄线在左，line_p50≈191.4–194.3、road_p50≈128.3–131.6；最大 straddle 0.009885；8/8 eligible，integrity=true。 |
| 同上 | `L2_noon_rain`（L2 非阻塞诊断） | true | 4 | 4 | 0 | 44.96 | 通过：雨天右车道，最大 straddle 0.010136；4/4 eligible，integrity=true。 |
| 同上 | `L2_dawn_fog`（L2 非阻塞诊断） | true | 4 | 4 | 0 | 44.90 | 通过：雾晨带车灯右车道，最大 straddle 0.012129；4/4 eligible，integrity=true。 |
| `small_island` | `A_right_dirt_shoulder` | false | 8 | 8 | 0 | 45.55 | 通过：铺装路+右侧土肩，无标线，straddle 0.0；8/8 eligible，integrity=true。 |
| `italy` | `B_dark_lowlight_train` | true | 8 | 8 | 0 | 26.42 | 通过：黄昏暗背景右车道，line_p50≈38.6–58.0、局部路面对比成立、车灯 off/on 增量 31.174；最大 straddle 0.032812；8/8 eligible，integrity=true。 |
| `jungle_rock_island` | `A_dappled_tree_shadow` | false | 8 | 8 | 0 | 47.67 | 通过：森林铺装无标线路段，全部 8 帧真实斑驳树影，`line_px_lower=0`、straddle 0.0；8/8 eligible，integrity=true。 |

审计 totals：`cells_planned=7, cells_with_frames=7, frames_saved=48,
frames_eligible=48, frames_quality_fail=0`。

全部完整性检查均为 true：
`blocking_cells_complete`、`blocking_cells_eligible_complete`、
`centerline_straddle_ok`、`collector_sha_matches_file`、
`drive_in_lane_ok`、`driving_state_ok`、`env_readback_ok`、
`fail_closed_skips_clean`、`headlight_effect_ok`、
`headlights_verified_ok`、`isolation_ok`、`label_source_ok`、
`locked_registry_ok`、`pilot_integrity_pass`、`plan_cells_match`、
`plan_sha_matches_meta`、`registry_schema_ok`、
`registry_sha_matches_meta`、`route_road_id_ok`、`schema_ok`、
`start_pose_ok`、`truth_recompute_ok`、`all_runs_integrity_pass`、
`all_reserved_targets_have_blocking_cell`。5 个阻塞格共 40/40 帧
eligible，L2 非阻塞诊断 8/8 帧 eligible，0 骑线帧。

## 3. 替换格 `A_dappled_tree_shadow` 逐帧证据

锁定目标 `jungle_rock_island 49482`，start `25199/+1`，
`drive_in_lane=false`，正式采集写入 8 帧。逐帧来自审计重算：

| frame | road_p50 | bg_p50 | line_px | line_px_lower | straddle | road_px | eligible |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 111.950 | 50.164 | 0 | 0 | 0.0 | 71683 | true |
| 1 | 184.295 | 56.104 | 0 | 0 | 0.0 | 70643 | true |
| 2 | 183.953 | 44.441 | 0 | 0 | 0.0 | 80733 | true |
| 3 | 161.028 | 41.007 | 0 | 0 | 0.0 | 85979 | true |
| 4 | 105.608 | 48.002 | 0 | 0 | 0.0 | 86452 | true |
| 5 | 182.594 | 57.950 | 0 | 0 | 0.0 | 84065 | true |
| 6 | 177.110 | 53.084 | 0 | 0 | 0.0 | 81438 | true |
| 7 | 184.181 | 53.077 | 0 | 0 | 0.0 | 80683 | true |

全部 8 帧 `line_px_lower=0`、`center_straddle_frac=0.0`、
`road_near_black_frac=0.0`、`truth_quality.ok=true`，无任何标线像素；
逐帧均检查 `line_left_x` 不适用。全部 8 帧 RGB 与 annotation 拼图目检
确认：森林铺装路面覆盖清晰、真实、交替明暗的树冠斑驳树影，RGB 与
annotation 均无标线标签（annotation road 为灰色、背景为绿色、无
line 红色），`dappled_tree_shadow` 分层名实相符。逐帧完整 48 帧表见
`logs/experiments/native536_p1/pilot4_audit_20261216/summary.md` §3。

## 4. 只读目检结论与边界

- `contact_sheet.png` 与 `lowlight_mosaic.png` 目检：4 个有标线格
  （`A_day_clear_concrete`、`L2_noon_rain`、`L2_dawn_fog`、
  `B_dark_lowlight_train`）全部帧双黄/白色中线位于车辆左侧、车辆在
  右车道、无骑线；3 个无标线格（`A_lowlight_dawn_night`、
  `A_right_dirt_shoulder`、`A_dappled_tree_shadow`）无标线标注，亮度
  直方图与 road/background/line 标注正常；`A_dappled_tree_shadow` 全部
  8 帧均为真实斑驳树影且无标线。目检记录明确
  `human_line_signoff=false`，不构成人工 LINE 签认。
- 所有 5 个阻塞格 8/8 eligible、`blocking_cells_eligible_complete=true`、
  `pilot_integrity_pass=true`、`all_runs_integrity_pass=true`、0 骑线帧、
  拼图目检无误，满足预注册 §4 收手条件，停在审阅点送审 Antigravity。
- 本结果不授权放量采集、资产 A/B 冻结、C2 v2 门禁预注册、训练/
  Round-4、部署或实车/在线驾驶；不修改任何旧冻结预注册/结论、模型
  权重、阈值、C1–C4、`s57_async2v2_prereg.json`、C2 真值审计基线或
  技术债基线。批准后再按下一步冻结预注册推进。

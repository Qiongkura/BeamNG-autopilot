# T16 原生 536×403 P1 Pilot-3 结果（2026-12-16，fail-closed 止损归档）

> 状态：**按预注册 fail-closed 止损归档，未通过；`pilot3_20261216/` 与
> `pilot3_audit_20261216/` 原样封存**。不补采、不换起点/参数、不重跑掩盖、
> 不挑帧、不放宽阈值；不授权放量采集、资产 A/B 冻结、训练、Round-4、
> 部署或实车/在线驾驶；代理目检不构成人工 LINE 签认。旧 Pilot-1/2/3
> 预注册与数据/审计字节未改。

## 1. 冻结输入与执行事实

- Pilot-3 预注册（已提交 `5d1d16d`，执行前冻结）：
  `docs/T16_NATIVE536_P1_PILOT3_PREREG_20261216.md`
  SHA256 `06361afc10fa164f096f1e1a099f9a17d0fa62df9e2228cdfae28c147e623191`。
- 冻结执行脚本：
  - 采集器 `scripts/m5_native536_p1_pilot_collect_v2.py`
    SHA256 `c99a652b3d842b8a2cfbab2d49fcae044943eff4213c5130aebb9aac75f69f2b`；
  - 预筛器 `scripts/m5_native536_p1_prescreen.py`
    SHA256 `b863753e45f2827289691af2e38ba4e725ed6af2df8bb3bb89f0815c8d328a00`；
  - 审计器 `scripts/m5_native536_p1_pilot_audit.py`
    SHA256 `90ef264cf8b71e9ea8d09750d2c851f711b4050bc65f7f3fcffbe66038e43b14`。
- 全局排斥登记 v3：
  `logs/experiments/native536_p1/exclusion_registry_v3.json`
  SHA256 `21ddd84997a59f35a85df1d96d977d243f1c8fe5965aada55558594eef43bbee`；
  5 个锁定目标见预注册 §1.2，其中 `B_dark_lowlight_train` 按预注册由
  `italy 45157`（start 18061/+1，17:35 sunny_evening hl=2，
  `drive_in_lane=true`）替换失败路线 `jungle_rock_island 49500`；三个
  无标线铺装目标沿用 `industrial 30346`、`small_island 27782`、
  `jungle_rock_island 49514`（`drive_in_lane=false`）。
- 按冻结顺序以 5 个独立进程（不并发）执行：
  `industrial` → `hirochi_raceway` → `small_island` → `italy` →
  `jungle_rock_island`；输出目录
  `logs/experiments/native536_p1/pilot3_20261216/<map>/`，合计 7 格 /
  48 帧写入，全部 `env=OK`、`lights=True`。
- 多 run 审计（单一 registry v3 SHA）输出
  `logs/experiments/native536_p1/pilot3_audit_20261216/`：
  - `summary.json` SHA256 `dddd7ed22d5c5c3c3e14f721a4a2fe16d0dce250e48996ece05c12f4cb99857c`；
  - `summary.md` SHA256 `b868a1dea0f6043e484b115cc6f8f88e11564a1deef97323168fc0fb4f5bc0a3`；
  - `contact_sheet.png` SHA256 `51f9f238a22ef1326676857052eb5d571b46ae293de68a6475af5f0a1773f1f6`；
  - `lowlight_mosaic.png` SHA256 `754562a34c958f314d04c34d9f1f99bb92bf0c353bbceb59a1dd889d42c5a071`。
- 只读目检记录（`human_line_signoff=false`，不构成人工 LINE 签认）：
  `logs/experiments/native536_p1/pilot3_review_20261216/pilot3_visual_review.json`
  SHA256 `b864d8fb08103dd7234aef25b6d86144781f73e21f3ace5885685ed420837173`；
  `jungle_rock_island 49514` 第 3–7 帧 RGB+annotation 诊断拼图
  `pilot3_review_20261216/jungle_dappled_frames_3_7.png`。
- 全量离线校验：首次 `dev_validate.ps1` 5308 passed / 1 failed（既有
  无关计时测试 `test_building_two_hundred_rows_stays_under_a_millisecond`
  报 17.7 ms > 5 ms，未改测试或阈值）；该文件单独重跑 19 passed 后，
  第二次全量重跑 `5309 passed, 1 skipped`，offline_validate / debt /
  docs_index 均 PASS；`scripts/check_commit_scope.py --last 1` OK。

## 2. 逐 run / 逐格结果

| map / run | cell | 请求 `drive_in_lane` | saved | eligible | fail | 结果与依据 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `industrial` | `A_lowlight_dawn_night` | false | 8 | 8 | 0 | 通过：暗夜空无标线铺装，road_p50≈34.9–36.6、bg_p50≈4.2–5.0、车灯增量与 readback 验证通过；8/8 eligible，integrity=true。 |
| `hirochi_raceway` | `A_day_clear_concrete` | true | 8 | 8 | 0 | 通过：右车道双黄线在左，line_p50≈191.8–194.2、road_p50≈128–132；straddle 最大 0.009695；8/8 eligible。 |
| 同上 | `L2_noon_rain`（L2 非阻塞诊断） | true | 4 | 4 | 0 | 通过：雨天右车道，straddle 最大 0.010852；4/4 eligible。 |
| 同上 | `L2_dawn_fog`（L2 非阻塞诊断） | true | 4 | 4 | 0 | 通过：雾晨右车道，straddle 最大 0.009856；4/4 eligible。 |
| `small_island` | `A_right_dirt_shoulder` | false | 8 | 8 | 0 | 通过：铺装路+右侧土肩，无标线，straddle 0.0；8/8 eligible。 |
| `italy` | `B_dark_lowlight_train` | true | 8 | 8 | 0 | 通过：黄昏暗背景右车道，line_p50≈38.6–49.3、局部对比度成立、车灯增量 30.802；straddle 最大 0.027027；8/8 eligible。 |
| `jungle_rock_island` | `A_dappled_tree_shadow` | false | 8 | 5 | 3 | **失败（止损）**：第 4 帧起出现真实黄色虚线中线，3 帧 `truth_quality` 失败（centerline_straddle），`drive_in_lane_ok=false`、`centerline_straddle_ok=false`，integrity=false。 |

审计 totals：`cells=7, cells_with_frames=7, saved=48, eligible=45,
quality_fail=3`。逐 run 完整性：`industrial`、`hirochi_raceway`、
`small_island`、`italy` 均 `pilot_integrity_pass=true`；
`jungle_rock_island` 为 false。

全部通过项：`schema_ok`、`registry_schema_ok`、`locked_registry_ok`、
`registry_sha_matches_meta`、`plan_sha_matches_meta`、
`collector_sha_matches_file`、`label_source_ok`、`plan_cells_match`、
`fail_closed_skips_clean`、`env_readback_ok`、`headlights_verified_ok`、
`driving_state_ok`、`start_pose_ok`、`headlight_effect_ok`、
`route_road_id_ok`、`isolation_ok`、`truth_recompute_ok`、
`blocking_cells_complete`、`all_reserved_targets_have_blocking_cell`。

失败项：`blocking_cells_eligible_complete=false`、
`centerline_straddle_ok=false`、`drive_in_lane_ok=false`、
`pilot_integrity_pass=false`、`all_runs_integrity_pass=false`。

## 3. 失败格详细证据：`A_dappled_tree_shadow`

锁定目标为 `jungle_rock_island 49514`，start `3371/+1`，静帧预筛显示
`line_px=0`、`road_frac=0.355751`、`road_luma_p50=146.577`、
`bg_luma_p50=50.965`，计划按预注册冻结 `drive_in_lane=false`。

正式采集 8 帧全部写入，逐帧关键指标（来自审计重算）：

| frame | road_p50 | line_px | line_px_lower | line_lower_x_median | straddle | line_p50 | eligible | 原因 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 0 | 105.38 | 0 | 0 | — | 0.0 | — | true | — |
| 1 | 157.181 | 0 | 0 | — | 0.0 | — | true | — |
| 2 | 111.19 | 0 | 0 | — | 0.0 | — | true | — |
| 3 | 162.16 | 0 | 0 | — | 0.0 | — | true | — |
| 4 | 173.85 | 333 | 333 | 0.514925 | 1.0 | 196.661 | false | `centerline_straddle` |
| 5 | 168.306 | 247 | 247 | 0.477612 | 1.0 | 195.276 | true* | line_px<300 未触发起始质量门；但 lane pose 契约要求 `line_px_lower==0`，故该格 `drive_in_lane_ok=false` |
| 6 | 89.625 | 428 | 428 | 0.449627 | 0.852804 | 105.846 | false | `centerline_straddle` |
| 7 | 141.708 | 398 | 398 | 0.41791 | 0.434673 | 109.226 | false | `line_contrast_below_2`, `centerline_straddle` |

根因：该路线起点附近（预筛单帧与正式帧 0–3，约前 40 m）没有标线，但
继续行驶后路面在第 4 帧起出现黄色虚线/褪色中线；第 4–7 帧 RGB 与引擎
annotation 中均清晰存在标线像素（诊断拼图已留档），非渲染/标注故障。
由于计划按起点预筛结果冻结为 `drive_in_lane=false`，车辆沿路中直行压线，
触发逐帧中心骑线硬门与无标线格的 lane pose 契约失败。这暴露了预筛只
覆盖起点短距、未覆盖完整 Pilot 行程（warmup + 8 帧 × 8 m）的覆盖漏洞。

目检结论（只读代理目检）：`contact_sheet.png` 与 `lowlight_mosaic.png`
中其余 4 个阻塞格 + 2 个 L2 诊断格全部高质量达标；所有有标线帧位于
右车道、无骑线（straddle 最大 0.027027），低光帧线/路亮度、直方图与
标注正常；仅 `A_dappled_tree_shadow` 第 4–7 帧确认压黄色虚线中线。
未做人工 LINE 签认。

## 4. 止损处置与后续

- 按预注册 §5 与冻结阈值立即止损：`pilot3_20261216/`、
  `pilot3_audit_20261216/`、预筛/目检证据原样保留；未补采、未更换
  `A_dappled_tree_shadow` 起点/路线、未重调参数、未重跑掩盖、未挑帧、
  未放宽任何阈值或改动旧产物。
- 已停在审阅点并送审 Antigravity。审查意见：接受 Pilot-3 按预注册
  fail-closed 止损归档；不将旧 run 跨 registry SHA 混拼；下一步先将
  预筛行驶验证扩展到覆盖完整 Pilot 行程（warmup 后至少连续 8 步、
  每步 `>=8 m`，总计 `>=64 m`；`drive_in_lane=false` 全部 8 步
  `line_px_lower==0`；`drive_in_lane=true` 全部 8 步
  `route_road_id_ok=true`、`centerline_straddle<=0.25` 且 `line_left_x`
  在合法右车道范围），再只读预筛替换 `A_dappled_tree_shadow`（优先
  `east_coast_usa` / `west_coast_usa` / `italy` 中满足零 `road_id` 重叠、
  `>=500 m` 排斥、无重叠 `DecalRoad` 的有标线真实斑驳树影铺装路；
  无则退选经全程 8 步验证 `line_px_lower==0` 且真有斑驳树影的无标线
  铺装路），生成 `exclusion_registry_v4.json` 与独立 Pilot-4 预注册后
  完整重跑 5 图 48 帧并审计；若预筛在全部官方地图均找不到合规树影
  路段，则在跑 Pilot-4 前停手附统计与预览图送审。
- 本结果只记录 Pilot-3 stop-loss 事实，不构成动态闭环/实车能力声明，
  不改变任何旧冻结预注册/结论、模型权重、部署权重、C1–C4 或训练/
  放量授权边界。

# T16 Native536 P1 Scaleup Option A 只读预筛结果（2026-12-17）

> 状态：**按用户选择的 Option A，复用干净 Asset B 208 帧，并仅补一条
> 非 Italy 低光暗背景路线；在 v6 registry 上完成全部可扫描非 Italy 地图
> 的只读几何筛选、8 条合格候选的 v2 三段预筛与拼图后，0 条候选通过全部
> 硬门。按 fail-closed 停在新预注册冻结前送审；未锁定 reserved target、
> 未写新预注册、未采集/训练/Round-4/部署。** 代理只读目检不构成人工 LINE
> 签认（`human_line_signoff=false`）。旧冻结脚本、v5 registry、Asset A/B
> 原始/curated 数据及所有旧预注册保持只读、字节未改。

## 1. 冻结输入与版本化护栏脚本

- 旧冻结 registry v5（只读未改）：
  `logs/experiments/native536_p1/exclusion_registry_v5.json`
  SHA256 `1b910da2a2df5f1e0df2b69b2fa3091cbbd0325b12e718cf3ba079b15e738403`。
- 新 registry v6（只读预筛用，非新预注册）：
  `logs/experiments/native536_p1/exclusion_registry_v6.json`
  SHA256 `4f35f211d7163f33217cd7db99ea0d6c6d5c5c0090ba2179553ea048e0908fd0`
  （sidecar 同 SHA）。由
  `scripts/m5_native536_p1_scaleup_registry_v2.py`
  SHA256 `a5b2b3bca734f5c5c3bc92c9ebce949b74ba2a7071591e3f5845dcf6a9e8863e`
  （提交 `44d4744`）构建；包含 v5 全部 10 集合（13,665 帧原样保留）+
  5 个 scaleup 消费集合：`scaleup_asset_a_sources` 315、
  `scaleup_asset_b_sources` 327、`scaleup_asset_a_curated_locked` 310、
  `scaleup_asset_b_clean_reused` 208、
  `scaleup_asset_b_stopped_jungle` 81；union 14,906 条记录 /
  11,413 unique content/hash；`reserved_targets.status=not_configured`、
  `validation.passed=false`（故意不锁定，等待审阅/新预注册冻结）。
- Option A 复用清单（已写入 v6 `scaleup_reuse`）：
  - `B_dark_lowlight_train__italy`（`italy/45157`）101 帧；
  - `B_right_dirt_shoulder_italy_45057_fwd` 55 帧；
  - `B_right_dirt_shoulder_italy_45057_rev` 52 帧；
  - 合计干净复用 **208** 帧；
  - `B_dark_lowlight_jungle_49495` 81 帧以 `STOP_LOSS_NOT_FOR_TRAINING`
    独立登记，`not_for_training=true`、`used_in_reuse=false`，未并入复用。

新增护栏全部落在版本化新脚本，旧冻结脚本未改：

| 模块 | 提交 | SHA256 |
| --- | --- | --- |
| `scripts/m5_native536_p1_guardrails_v2.py` | `02280fc` | `2f06a3c4717e832d155c4929e5f801de440b3c2a68751f670f274b41ba8fce7c` |
| `scripts/m5_native536_p1_scaleup_collect_v2.py` | `cb36c01` | `17841f6e309fb5d819b3749880536cf6ef3c9ac243b7fd87e653726b23189b60` |
| `scripts/m5_native536_p1_scaleup_export_v2.py` | `4dba79b` | `6ac8d331b27f0a9a983596cbb327f09900c410ea0608910883fa00bda3511e9a` |
| `scripts/m5_native536_p1_scaleup_prescreen_v2.py` | `2d81444` + `af02bef` | `60702b3fa65112b63c2b801b8002089a0019d81fd1bab9cadc57a93e8825e374` |
| `scripts/m5_native536_p1_scaleup_registry_v2.py` | `44d4744` | `a5b2b3bca734f5c5c3bc92c9ebce949b74ba2a7071591e3f5845dcf6a9e8863e` |

护栏落实内容：

- `drive_in_lane=false`：采集/导出/预筛逐帧硬门 `line_px_lower == 0`；
  预筛对每条路采样 `start` / `mid` / `end` 三段（默认 15% / 50% / 80%
  路线长度，显式起点可锚定 start 并将 mid/end 前推），每段独立 teleport、
  warmup、至少 8 步且每步 >=8 m 的持续行驶与采样。
- 任意 `line_px_lower > 0`（不再限定 `line_px_total >= 300`）都计算并报告
  `center_straddle_frac`，超过 `0.25` 触发 `centerline_straddle` 硬门；
  导出报告写入 `straddle_evidence`。
- 单中线对向逆行硬门：`line_px_lower > 0` 且 `line_px_left == 0` 且
  `line_lower_x_median > 0.58` 触发
  `wrong_way_centerline_right_of_vehicle`；导出报告写入
  `wrong_way_evidence`。
- 半幅 `ROAD=0` 截断诊断：前景中心窗口（y>=0.72h、x∈[0.20w,0.80w]）
  `foreground_center_road_frac < 0.60` 记 `suspect_road0_truncation`；
  采集记录诊断、导出重算并丢弃（且单 cell eligible 丢弃率 `<=5%` 上限
  fail-closed），预筛将其作为逐帧硬门
  `road0_truncation_suspect` 并输出 `road0_gate`。
- 导出器 v2 的配额检查改为显式 `quota_spec` schema
  `native536-p1-curated-quota-spec-v1`，缺省/未知字段 fail-closed，
  不内置未经审阅的新配额数字。

修复记录：首次实机 v2 探测（`johnson_39913_low` r1）暴露
`NameError: name 'time' is not defined`；已在提交 `af02bef` 补入
`import time` 与回归断言，重跑 r2 成功完成。该失败尝试无预览/无帧写出，
只保留错误报告作为归档；所有最终证据均来自修复后的 `*_s8` 运行。

## 2. v6 只读几何扫描（全部非 Italy 地图）

扫描器复用冻结 `scripts/m5_native536_p1_scaleup_scan.py`（只读、不写帧），
输出目录 `logs/experiments/native536_p1/scaleup_scan_v6_20261217/`：

| 地图 | 总路数 | 几何合格 | 合格 road_id | 扫描报告 SHA256 |
| --- | ---: | ---: | --- | --- |
| industrial | 334 | 1 | `30384` | `232e0821ba76e0ff03512d8fd55ec2d8a227e6d0c996ba958a47678493084bb2` |
| small_island | 76 | 1 | `27773` | `a9625ea7b0a016b988d96703289a361453cdd86df80cf31a7b47b942dc747fbe` |
| jungle_rock_island | 209 | 1 | `49504` | `32a6224e0b04f0c348313e8ff83758473044abac6977cb3929c29eb98e2cc6cb` |
| johnson_valley | 533 | 5 | `39904`, `39897`, `39899`, `39828`, `39913` | `2d5eedffd82ffc47e47ef83651fd564da1aba9b2c3d93f7101d120a6d29c704d` |
| hirochi_raceway | 61 | 0 | — | `11668d032d52748fd3366349a648fb69225f0f57a7b015b0e57397c6af7e12ca` |
| east_coast_usa | 409 | 0 | — | `411145559a7fc037b86cd409f829f5fcb603a9c24c0b3a82c25be69a9fc1f431` |
| utah | 192 | 0 | — | `ef8421d49395337d1282b8db914c70db3ca194d70c3ef5065ef67d45408f34c8` |
| west_coast_usa | 1470 | 0 | — | `1e44034c34d81c4a1408030e6e1610f1d5b053b872a955a897cfbb67e7a22405` |

- `glow_city` 在既有只读扫描中返回 `PrescreenError: roadnet not ready:
  map has no DecalRoad data`，无可用道路几何，不构成候选。
- `gridmap_v2` 按冻结策略 `map_gridmap_v2_excluded` 排除。
- 合计非 Italy 几何合格道路 **8** 条，全部进入 v2 三段预筛（无漏项）。
- 扫描仅检查几何/隔离/DecalRoad 重叠/材料提示；所有候选都还需经过
  第 3 节 v2 硬门。

## 3. v2 三段只读预筛结果（8/8 候选均失败）

统一使用修复后的 `scripts/m5_native536_p1_scaleup_prescreen_v2.py`：
registry v6、`schema=native536-p1-prescreen-probes-v2`、`--runtime tech`、
`--warmup-s 8.0 --speed 8.0 --step-ticks 10 --max-step-attempts 180
--drive-samples 8`。每个候选的低光环境为 `19:30 / sunny_evening /
headlights=2 / quality_mode=lowlight`（jungle 按既有低光口径 `19:00 /
sunny_evening / headlights=2 / lowlight`）。预筛全部只读，没有写入数据集
帧；每张 preview/mosaic 仅为只读预筛图。

> 说明：此前用 `--speed 3.0 --max-step-attempts 120` 的初次运行在 7 步
> 触及尝试上限，故不以该次 `displacements_below_8m_count_below_8` 作为
> 候选否定依据；下表全部采用 `--speed 8.0 --max-step-attempts 180`
> 的 `*_s8` 结果，8 个候选均实际跑满 8 步（除中途不可移动的段落外），
> 失败原因均为独立硬门。

汇总 JSON：
`logs/experiments/native536_p1/scaleup_prescreen_v6_20261217/prescreen_summary.json`
SHA256 `08602f016847d8654ba6e94f1a64b7c9ccb15eb218ec11049ca650217283aaab`
（`probes_expected_non_italy_geometry_ok=8`、`probes_run=8`、
`probes_passed=0`、`candidate_selected=false`、
`blocked_before_new_preregistration_freeze=true`）。

| 候选（map / road_id / probe_id） | 三段结果与关键指标 | 触发硬门（节选） | 报告 SHA256 |
| --- | --- | --- | --- |
| industrial / `30384` / `v6_ind_30384_low1930` | start/mid/end `road_frac=0.0/0.0/0.001824`、`road_px=0/0/394`、`road0_suspect=9/9`（min fg 0.0）；start/end 8 步通过但路面不存在可标注区域；mid route 漂移且 gear R | `annotation_road_frac_below_0.15`, `truth_quality:road_px_below_21600`, `road0_truncation_suspect`, `lane:*road_frac*` | `2db7bd7d4f90451979d22fdf7573105dcea8d5cfd5f97daa035fd25074cfc1fd` |
| small_island / `27773` / `v6_small_27773_low1930` | start/mid/end 均 8 步；mid 段通过；start 与 end `route_road_id_mismatch`；end `road0_suspect=1/9`、`min fg=0.251592`、末采样 `no_line_road_frac<0.25`；`bg=26.17/7.99/7.69`、`luma=50.89/35.0/29.19` | `drive:route_road_id_mismatch`, `road0_truncation_suspect`, `lane:sample_8:no_line_road_frac_below_0.25` | `9ce8183be96bb8abee1143771ea2ea6c5e8501847804d55541860cebb6dc6e3f` |
| jungle_rock_island / `49504` / `v6_jungle_49504_low1900` | start 段通过；mid `line_px=458/lower=458/left=458` 且 lane 触发 `lines_present_on_lane_off_route`/straddle；end `line_px=1525/lower=1525/left=0`、`straddle=0.913443`、`road0_suspect=1/9`（min fg 0.549059），`bg=0.0/2.54/0.0`、`luma=40.19/30.47/29.07` | `line_lower_present_on_lane_off_route`, `centerline_straddle`, `no_line_road_frac_below_0.25`, `road0_truncation_suspect`, `wrong_way_centerline_right_of_vehicle`（采样） | `9e544dcfbf554e827cc988fb333dc0b8d5b26c55d7c4a5f14a407797a5eeba68` |
| johnson_valley / `39913` / `v6_jv_39913_low1930` | 三段各 8 步；bg 5.57–8.50、luma 26.89–27.77、road_frac 0.430–0.432、road0 全 0/9；start 出现 `line_px=622/lower=622/left=0/lower_x=0.899254` 触发逆行与 lane off-route；三段均 `route_road_id_mismatch`（驶入 `39900/39901`） | `truth_quality:wrong_way_centerline_right_of_vehicle`, `line_lower_present_on_lane_off_route`, `drive:route_road_id_mismatch` | `ec46a01d8164d5902ba1aa368a639bec591cc3cd716c620169219fe3c4dbf77a` |
| johnson_valley / `39899` / `v6_jv_39899_low1930` | start 8 步但 gear R+route mismatch、left line<30；mid/end 车辆 warmup 0.06/0.01 m、gear N，`straddle=0.620342/0.933068`（`line_px=1025/1509`），中段/末段 `line_left` 不足；bg≈26.3–26.6 | `truth_quality:centerline_straddle`, `driving_state:gear_not_in_drive`, `left_line_px_below_30`, `left_line_not_in_right_lane_band` | `11759a4752cde300b5df5747f362051746f67c0668d387845008701536c0e408` |
| johnson_valley / `39904` / `v6_jv_39904_low1930` | start 8 步 gear R、line_left=0；mid/end gear N 无位移；end `road_luma_p50=19.772<20`；bg 6.65–6.87、road0 全 0/9；left line 样本不足 | `left_line_px_below_30`, `left_line_not_in_right_lane_band`, `road_luma_p50_below_20`, `gear_not_in_drive` | `62c5e5649629d91226723a04d141e008595058462238446380cf734a35a384d4`（3 路合并报告） |
| johnson_valley / `39897` / `v6_jv_39897_low1930` | start gear R、left line=0；mid gear N 无位移；end `line_px=59/lower=56/left=55` 但多数样本 left<30/band 不合格；bg 24.57–26.39、road0 正常 | `left_line_px_below_30`, `left_line_not_in_right_lane_band`, `gear_not_in_drive` | 同上（`johnson_other3_low_s8`） |
| johnson_valley / `39828` / `v6_jv_39828_low1930` | start `line_px=1166/lower=1162/left=20/left_x=0.069963`、`lower_x=0.669776`，lane 出现逆行；gear R、start route mismatch；mid/end gear N 无位移；end `wrong_way_centerline_right_of_vehicle` | `left_line_px_below_30`, `wrong_way_centerline_right_of_vehicle`, `gear_not_in_drive` | 同上（`johnson_other3_low_s8`） |

最终 6 份预筛报告均 `schema=native536-p1-prescreen-v2`、registry SHA 匹配
v6、`cross_target_validation.passed=true`；8 个候选 `gates.ok=false`，
无候选可进入 `finalize_selection`，因此未写 reserved targets v3，也未创建
新预注册冻结。

## 4. 拼图与代理只读目检

每个候选均生成只读预览拼图（`mosaic_*.png`），SHA256 如下：

| 地图 / 候选 | mosaic 路径 | SHA256 |
| --- | --- | --- |
| industrial `30384` | `logs/experiments/native536_p1/scaleup_prescreen_v6_20261217/industrial_30384_low_s8/mosaic_industrial.png` | `f55117ccb33770279fea8e5282cee41647a2c5bb4a42879d95beaf21f8833d0a` |
| small_island `27773` | `logs/experiments/native536_p1/scaleup_prescreen_v6_20261217/small_27773_low_s8/mosaic_small_island.png` | `95adac2708b34f8c6c852649c97af265885b7f29bdab82aa2400162eff1b98dc` |
| jungle `49504` | `logs/experiments/native536_p1/scaleup_prescreen_v6_20261217/jungle_49504_low_s8/mosaic_jungle_rock_island.png` | `dd1343d1161b80feb7e24353ff36aee020c90e7aea5db1e7e673ecbc9124cc95` |
| johnson `39913` | `logs/experiments/native536_p1/scaleup_prescreen_v6_20261217/johnson_39913_low_s8/mosaic_johnson_valley.png` | `b9dd8404025cabd1edd70e56e9b8937a708fd1d999b293c863eb79f160a23053` |
| johnson `39899` | `logs/experiments/native536_p1/scaleup_prescreen_v6_20261217/johnson_39899_low_s8/mosaic_johnson_valley.png` | `e5704acdf3417bb7ec2ca1ac708c590fe3f2de81fceeed1ebfc3543c86a9f899` |
| johnson `39904/39897/39828` | `logs/experiments/native536_p1/scaleup_prescreen_v6_20261217/johnson_other3_low_s8/mosaic_johnson_valley.png` | `664b67e2987ca5f22b10a13313e4fc1423e49e23c052a70828be837ad94da56e` |

只读目检摘要（仅代理记录，**`human_line_signoff=false`**）：
`logs/experiments/native536_p1/scaleup_prescreen_v6_20261217/visual_review_summary.json`
SHA256 `a7ec94f5f2b84bb963875a01b4bc6cad60f65515a928b2e255d9391b25394a35`。
观察与硬门一致：industrial 为夜间码头混凝土（无 ROAD 标注）；small_island
为狭窄海岸路（末段截断/路线漂移）；jungle 49504 夜间林道（中/末段线标注与
ROAD 截断）；Johnson 39913 夜间沙漠路口/宽路（路线 ID 漂移、右缘线误标）；
Johnson 39899/39904/39897/39828 为偶数/虚黄线沙漠双向路（中线/边线标注与
左侧线姿态不满足，且 AI 在中后段出现 N/R 挡不动）。无任何候选满足 v2
三段硬门或可作为锁定路线提交。

## 5. 决定与停止点

- **结果：Option A 的非 Italy 低光路线补充在 v6 + guardrails-v2 下无合格
  候选（8 条几何合格路全部被硬门拒绝）。**
- 按 fail-closed：`reserved_targets` 保持 `status=not_configured`，
  未写新预注册、未修改 v5/旧预注册/旧模型/旧数据、未采集、未训练、
  未 Round-4、未部署或实车/在线驾驶。
- 当前停在**新预注册冻结前送审**：请用户 / Antigravity 审阅 v6 证据、
  8 条候选失败原因与拼图后决定下一步（例如是否另行授权整套重采 Asset B、
  或给出其他满足现有冻结护栏/不降低安全门槛的路线方向）；代理不自行
  放宽阈值、不自行替换路线、不自行进入采集或冻结新预注册。

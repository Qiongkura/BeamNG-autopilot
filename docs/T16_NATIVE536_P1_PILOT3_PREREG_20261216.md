# T16 原生 536×403 P1 Pilot-3 预注册（2026-12-16）

> 状态：**Pilot-3 执行前冻结，只授权小批试采验证有标线路线右车道契约、
> 防骑线硬门与低光局部线对比度口径**。不授权放量采集、不授权资产 A/B
> 冻结、不授权训练或 Round-4、不授权部署/实车/在线驾驶；不修改任何旧
> 冻结预注册、旧 Pilot 数据/审计字节、模型权重、阈值或部署权重
> `fb643d5a…d47e22`。采集后不放宽本文阈值；任何阻塞格不达标按预注册
> §5 fail-closed 止损，不补采、不换路、不重调参数、不重跑掩盖、不挑帧
> 充数。

## 1. 依据与冻结输入

Pilot-3 承接 Antigravity 对 Pilot-2 止损归档的审查结论（保留
`pilot2_20261216_v3/` 与 `pilot2_audit_20261216_v3/` 原字节，不补跑
修订审计）。该审查发现：Pilot-2 有标线路段在 `drive_in_lane=False`
下退回骑中心线/对向车道（hirochi 16/16 帧、B_dark f3–f7），且采集器未
写入 `headlights_verified`、审计 `eligible_audited` 误用采集 meta 质量、
缺少逐帧中心骑线硬门、低光全局对比度口径误伤合法右车道帧。相关模块
已按模块提交修复并补回归测试；本预注册冻结 Pilot-3 使用的新路线、
逐格 `drive_in_lane`、防骑线硬门与低光局部对比度口径。

冻结输入：

- P1 提案修订（未改动）：`docs/T16_NATIVE536_P1_HOLDOUT_PROPOSAL_20261215.md`
  SHA256 `e769d9abd8e35c68709d84f61817d29eef633604f4884491c2ad27755bca4325`。
- Pilot-1/Pilot-2 预注册、结果文档与日志产物（未改动，仅作历史依据）：
  `docs/T16_NATIVE536_P1_PILOT_PREREG_20261215.md`、
  `docs/T16_NATIVE536_P1_PILOT_RESULT_20261215.md`、
  `docs/T16_NATIVE536_P1_PILOT2_PREREG_20261216.md`、
  `docs/T16_NATIVE536_P1_PILOT2_PREREG_AMEND1_20261216.md`、
  `docs/T16_NATIVE536_P1_PILOT2_PREREG_AMEND2_20261216.md`、
  `docs/T16_NATIVE536_P1_PILOT2_RESULT_20261216.md`；
  `logs/experiments/native536_p1/pilot_20261215/`、
  `pilot_audit_20261215/`、`pilot2_20261216_v3/`、
  `pilot2_audit_20261216_v3/` 保持原字节。
- 采集器（Pilot-3 冻结执行）：
  `scripts/m5_native536_p1_pilot_collect_v2.py`
  SHA256 `c99a652b3d842b8a2cfbab2d49fcae044943eff4213c5130aebb9aac75f69f2b`
  （写入 `headlights_verified`；显式逐格 `drive_in_lane`；`_pose_probe`
  与逐帧中心骑线硬门；低光局部邻域线对比度；引擎注释标签像素口径
  不变）。
- 预筛器（Pilot-3 冻结执行）：
  `scripts/m5_native536_p1_prescreen.py`
  SHA256 `b863753e45f2827289691af2e38ba4e725ed6af2df8bb3bb89f0815c8d328a00`。
- 审计器（Pilot-3 冻结执行）：
  `scripts/m5_native536_p1_pilot_audit.py`
  SHA256 `90ef264cf8b71e9ea8d09750d2c851f711b4050bc65f7f3fcffbe66038e43b14`
  （`headlights_verified` 交叉核对 fail-closed；`eligible_audited` 基于
  重算质量；逐帧骑线重算与 `drive_in_lane` 契约校验；通用多 run
  summary 渲染）。
- 全局排斥登记 v3（新增锁定起点与预筛证据 SHA；10 个已消费集合
  13,665 帧记录不变，unique content/files 10,771）：
  `logs/experiments/native536_p1/exclusion_registry_v3.json`
  SHA256 `21ddd84997a59f35a85df1d96d977d243f1c8fe5965aada55558594eef43bbee`
  （sidecar 同目录 `exclusion_registry_v3.sha256`；
  `reserved_targets.status=locked`、`validation.passed=true`、5 个目标）。
- 登记构建脚本：
  `scripts/m5_native536_p1_exclusion_registry.py`
  SHA256 `dd083be3ea609d3159791808cbf4cf89ce44231ae7399c34d8cc4d1e75cd2841`。
- 预留目标规格 v3：
  `logs/experiments/native536_p1/reserved_targets_v3.json`
  SHA256 `ef3218df63a8722a1c8c8e1f7f4340706a0190cd107859a48a942c0dfc2476f3`
  （schema `native536-p1-reserved-targets-v2`，5 目标）。
- Pilot-3 统一只读预筛证据：
  - 最终选择报告：
    `logs/experiments/native536_p1/prescreen_20261216_pilot3/pilot3_final_selection.json`
    SHA256 `3d9b71501ad1d191914fd2d69c0b4d1bc01dcdf6ec95e6c45a79ee54c1b61e13`。
  - 合并前统一 probe-spec：
    `logs/experiments/native536_p1/prescreen_20261216_pilot3/pilot3_unified_probe_spec.json`
    SHA256 `107c48a056e8ca809c7521325b59dbd7bc09c6635af8e10af8bd1d4f05748b76`。
  - 合并验证报告（5 目标全部硬门通过，跨目标校验 `passed=true`）：
    `logs/experiments/native536_p1/prescreen_20261216_pilot3/pilot3_unified_verify/probes_report.json`
    SHA256 `b4bbfaffffe7497b6a8df42365b997a2d9dafea3720706e7de0ade424c99c164`。
    逐图独立进程原始报告：
    - industrial：`pilot3_unified_parts/industrial/probes_report.json` SHA256 `6dba49d2fcc3f2b205caa3c4df8a51f1f2312bcdc71de42ab203a29e97b3ba19`；
    - hirochi_raceway：`pilot3_unified_parts/hirochi_raceway/probes_report.json` SHA256 `2548791ac2bb64e6b799e6708be7215f0c98ec8b0aa850e7b9c78a24a2a99211`；
    - small_island：`pilot3_unified_parts/small_island/probes_report.json` SHA256 `3ce99a8c3e8cbe947fdf8f26029841b7c8114752baa38b8427826e523074bbd0`；
    - italy：`pilot3_unified_parts/italy/probes_report.json` SHA256 `2b9952862f718387d23f10624e13e0273791ca336fcdca4a04a46d7d5e578a5a`；
    - jungle_rock_island：`pilot3_unified_parts/jungle_rock_island/probes_report.json` SHA256 `6f63467c3966183e65c7fe30419c9013a3de841f8727341899cded0c3a277b50`。
  - 只读目检 JSON（**仅代理只读目检，不构成人工 LINE 签认**）：
    `logs/experiments/native536_p1/prescreen_20261216_pilot3/pilot3_visual_review.json`
    SHA256 `e4aa9136958c410ad2da119979fc5698c04806ed598550201f42a04176b9a67e`。
  - 辅助只读 L2 雨/雾诊断口径检查（`drive_in_lane=true`，两格全部硬门
    通过，不替代正式采集）：
    `logs/experiments/native536_p1/prescreen_20261216_pilot3/pilot3_l2_diag_probe_out/probes_report.json`
    SHA256 `3bc870c8ae0bd17a3fff2fd2dddab05fdd0fbd5f0e32ca288bc0f7f7af890dd6`。

### 1.1 只读复筛结论与路线变更

1. **`hirochi_raceway 23155`（`A_day_clear_concrete`）**：在
   `drive_in_lane=true` 下 4 图顺序复测通过：5 个车道采样（after_warmup
   + 4 步）标线稳定在左半幅 `line_left_x_median=0.126866–0.182836`，
   中心骑线占比 `0.0–0.006429`（阈值 `<=0.25`），车辆在右车道；粉笔
   黄双线在预览图位于车左侧，未压线。保留原锁定起点 `1113 / +1`。
2. **`jungle_rock_island 49500`（`B_dark_lowlight_train`）**：在
   `drive_in_lane=true` 下两次独立只读探测均失败且可复现：start
   `14623/-1`、19:00 sunny_evening hl=2 下亮灯行驶读回 `gear=R`，
   warmup 仅反向移动 19.87–20.28 m，`displacements=[]`，`route_road_id`
   从起始 49500 跳为 49417，标线 `line_px=0`、进度 0 个 ≥8 m 采样。
   判定该图/路段在强制右车道契约下无可用合法车道数据，按审阅指示
   从支持 `drive_in_lane=true` 的官方地图替换。
3. **替换 `B_dark_lowlight_train` → `italy 45157`（start `18061/+1`，
   17:35 sunny_evening，hl=2，`drive_in_lane=true`）**：
   - 排除合规：`exclusion_registry_v3` `reserved_targets.status=locked`、
     `validation.passed=true`；与全部 10 个已消费集合零 `road_id` 重叠；
     同图排斥位置最小距离 `517.741 m >= 500 m`；无重叠 `DecalRoad`；
     官方地图 `italy`、非 `gridmap_v2`；铺装双向带线路段
     （`lanesLeft=1, lanesRight=1, oneWay=0, drivability=1.0`）；折线长
     `2706.718 m`。
   - 预筛硬门（`p3_italy_45157`）：`status=probed`、`gates.ok=true`、
     `reasons=[]`；`drive_result.ok=true`（warmup 26.03 m，4 步位移
     9.00/8.99/8.95/8.93 m，gear D、驻车释放、route_road_id 一致）；
     5 个车道采样 `line_px_left=1982–2070`、`left_x=0.169776–0.195896`、
     `center_straddle_frac=0.0–0.01665`；`road_frac=0.304688`、
     `road_luma_p50=44.103`、`bg_luma_p50=28.348`、`bg_p90=147.046`
     （<200 无眩光 advisory）、`line_px=2066`、`line_luma_p50=37.69`
     （>=18）、`line_local_road_luma_p50=16.989`、局部对比度
     `20.701`（>=2.0）、off/on 车灯路面亮度差 `30.802`（>=2.0）；
     `headlights_verified=true`；`drive_in_lane=true` 提供右车道
     线姿态硬门与逐帧骑线硬门。
   - 目检：暗色黄昏海岸山路，车灯照亮路面，白色实线中线稳定在车辆
     左侧，车辆位于右车道，背景亮度与分层 `dark_background_lowlight_training`
     匹配；该路线在低光模式下正是因局部邻域口径才通过（`line_luma_p50`
     37.69 < 全局 `road_luma_p50 + 2.0`，但 >= 局部铺装邻域
     `16.989 + 2.0`）。
4. **三个无标线铺装目标沿用原路线**：`industrial 30346`（`A_lowlight_dawn_night`，
   `drive_in_lane=false`）、`small_island 27782`（`A_right_dirt_shoulder`，
   `drive_in_lane=false`）、`jungle_rock_island 49514`（`A_dappled_tree_shadow`，
   `drive_in_lane=false`）；统一预筛均再次通过全部硬门、5 个车道采样无
   标线（`line_px=0`）且 `road_frac>=0.25`，目检分层匹配。

### 1.2 锁定目标表（来自 `exclusion_registry_v3.json`，不得临时换路）

| target id | asset | 分层 | map | road_id | 锁定 start (node/dir) | 折线长 m | center | 最长半径 m | `drive_in_lane` | 同图排斥最小距离 m |
| --- | --- | --- | --- | ---: | --- | ---: | --- | ---: | --- | ---: |
| `A_day_clear_concrete` | A | `day_clear_bright_concrete` | hirochi_raceway | 23155 | 1113 / +1 | 814.93 | (-226.17, -94.853) | 331.565 | **true** | vacuous（官方新图无排斥集） |
| `A_dappled_tree_shadow` | A | `dappled_tree_shadow` | jungle_rock_island | 49514 | 3371 / +1 | 2041.92 | (173.038, 626.081) | 929.088 | false | vacuous |
| `A_lowlight_dawn_night` | A | `lowlight_dawn_night` | industrial | 30346 | 6547 / +1 | 872.956 | (376.972, -88.284) | 419.582 | false | vacuous |
| `A_right_dirt_shoulder` | A | `right_dirt_shoulder_negative` | small_island | 27782 | 353 / +1 | 1304.603 | (-281.692, -3.867) | 486.336 | false | vacuous |
| `B_dark_lowlight_train` | B | `dark_background_lowlight_training` | italy | 45157 | 18061 / +1 | 2706.718 | (-1173.336, -1159.372) | 834.193 | **true** | 517.741 |

所有目标在各自快照中 `road_id_overlap=false`、`overlapping_decalroads=[]`；
`B_dark` 的 `no_same_map_exclusions=false`，按同图排斥位置距离校验通过
（>=500 m）；其余官方新图无同图排斥集元数据，按空集 vacuous 规则处理。
同图目标之间无重复 `road_id` 与距离冲突（每个目标分布在不同地图）。

预筛冻结证据摘要（统一 probe-spec，全部 `selected=true`、全部硬门通过）：

| target id | TOD / weather / hl | `drive_in_lane` | road_frac | road_luma_p50 | bg_luma_p50 | bg_luma_p90 | line_px | line_luma_p50 | local_road_p50 / contrast | warmup m | 4 步位移 m | 车灯增量 | 最大 straddle |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: |
| `A_lowlight_dawn_night` | 19:30 / sunny_evening / 2 | false | 0.359565 | 35.587 | 4.286 | 10.720 | 0 | — | — | 28.09 | 9.09, 9.10, 9.00, 9.11 | 29.587 | 0.0 |
| `A_day_clear_concrete` | 12:00 / sunny / 0 | true | 0.385333 | 131.327 | 165.760 | 188.343 | 3523 | 192.999 | 131.327 / 61.672（day global） | 34.70 | 8.15, 8.71, 8.89, 9.02 | — | 0.006429 |
| `A_right_dirt_shoulder` | 12:00 / sunny / 0 | false | 0.320706 | 158.740 | 166.646 | 190.115 | 0 | — | — | 46.19 | 8.18, 9.13, 9.23, 8.09 | — | 0.0 |
| `B_dark_lowlight_train` | 17:35 / sunny_evening / 2 | true | 0.304688 | 44.103 | 28.348 | 147.046 | 2066 | 37.690 | 16.989 / 20.701 | 26.03 | 9.00, 8.99, 8.95, 8.93 | 30.802 | 0.016650 |
| `A_dappled_tree_shadow` | 12:00 / sunny / 0 | false | 0.355751 | 146.577 | 50.965 | 141.305 | 0 | — | — | 47.04 | 8.05, 9.21, 9.10, 9.07 | — | 0.0 |

目检要点（详见 visual review JSON，仅为代理只读目检）：`A_day` 明亮
沥青双向路，双黄线在左侧、车在右车道；`B_dark` 黄昏暗背景海岸山路，
白色实线中线在左侧、车在右车道、车灯照明及局部线对比可见；
`A_lowlight` 暗夜空背景下无标线铺装路；`A_right` 铺装路+明显右侧
土草肩且右肩非 ROAD；`A_dappled` 树冠斑驳树影覆盖铺装路。

## 2. Pilot-3 计划（5 个逐图 run，合计 7 格 / 48 帧）

采集器强制一个进程/一个 run 只处理同一张地图；按以下固定地图顺序
逐图独立进程执行（严格顺序，不并发）：`industrial` →
`hirochi_raceway` → `small_island` → `italy` → `jungle_rock_island`。
每份 plan 的 registry SHA 均指向 `exclusion_registry_v3.json`
（`21ddd849…bbee`）。

| 顺序 | run / map | plan 路径 | SHA256 | cell | asset | registry target id | road_id | TOD | weather_preset | 车灯 | 帧数 | 质量模式 | `drive_in_lane` | 阻塞性 |
| ---: | --- | --- | --- | --- | --- | --- | ---: | --- | --- | ---: | ---: | --- | --- | --- |
| 1 | `industrial` | `logs/experiments/native536_p1/pilot3_plan_industrial.json` | `e94bc518…7152c` | `A_lowlight_dawn_night` | A | `A_lowlight_dawn_night` | 30346 | 19:30 | `sunny_evening` | 2 | 8 | lowlight | false | 阻塞报告 |
| 2 | `hirochi_raceway` | `logs/experiments/native536_p1/pilot3_plan_hirochi_raceway.json` | `de47c68d…5d90a` | `A_day_clear_concrete` | A | `A_day_clear_concrete` | 23155 | 12:00 | `sunny` | 0 | 8 | day | true | 阻塞报告 |
| 2 | 同上 | 同上 | 同上 | `L2_noon_rain` | L2 | `A_day_clear_concrete` | 23155 | 12:00 | `rainy` | 0 | 4 | diagnostic | true | 非阻塞诊断 |
| 2 | 同上 | 同上 | 同上 | `L2_dawn_fog` | L2 | `A_day_clear_concrete` | 23155 | 06:30 | `foggy_morning` | 1 | 4 | diagnostic | true | 非阻塞诊断 |
| 3 | `small_island` | `logs/experiments/native536_p1/pilot3_plan_small_island.json` | `c562df64…2f89` | `A_right_dirt_shoulder` | A | `A_right_dirt_shoulder` | 27782 | 12:00 | `sunny` | 0 | 8 | day | false | 阻塞报告 |
| 4 | `italy` | `logs/experiments/native536_p1/pilot3_plan_italy.json` | `a3547d2c…ab5aaf` | `B_dark_lowlight_train` | B | `B_dark_lowlight_train` | 45157 | 17:35 | `sunny_evening` | 2 | 8 | lowlight | true | 阻塞报告 |
| 5 | `jungle_rock_island` | `logs/experiments/native536_p1/pilot3_plan_jungle_rock_island.json` | `535377d5…31eaf` | `A_dappled_tree_shadow` | A | `A_dappled_tree_shadow` | 49514 | 12:00 | `sunny` | 0 | 8 | day | false | 阻塞报告 |

完整 plan SHA256：

- `pilot3_plan_industrial.json`：
  `e94bc518ec14bf3a9df97fb99c6d6fc8212da601fc5ff768681cdbab7cb2152c`
- `pilot3_plan_hirochi_raceway.json`：
  `de47c68dd5c376254ba148d0765437b0ba3edb1b1e271a1945f9097d9145d90a`
- `pilot3_plan_small_island.json`：
  `c562df64172674c1b47a1088831690ef598c8527be23493e8097287f39ae2f89`
- `pilot3_plan_italy.json`：
  `a3547d2c9272b058b9f7ac8e9131998d986235bfa27a16a1e45eaa2c70ab5aaf`
- `pilot3_plan_jungle_rock_island.json`：
  `535377d568a2e844d023ac0c47910c12be8b80727e35604010628a8c39931eaf`

执行命令固定为每图一次独立进程（严格按上表顺序）：

```text
.venv/Scripts/python.exe scripts/m5_native536_p1_pilot_collect_v2.py
  --registry logs/experiments/native536_p1/exclusion_registry_v3.json
  --registry-sha256 21ddd84997a59f35a85df1d96d977d243f1c8fe5965aada55558594eef43bbee
  --plan <对应 per-map plan> --out-dir
  logs/experiments/native536_p1/pilot3_20261216/<map>
  --launch --runtime tech --warmup-s 8.0 --speed 8.0 --rate 4.0
  --min-dist-m 8.0
```

- 采集输出目录：
  `logs/experiments/native536_p1/pilot3_20261216/<map>/`；**目录已存在
  即拒绝运行**；不得覆盖 `pilot_20261215/`、`pilot2_*` 或旧预注册。
  每格独立子目录、逐帧 npz + `meta.json`（含 registry/plan/script SHA、
  环境读回、灯光读回、`headlights_verified`、每帧亮度/真值质量、锁定
  起点、warmup 位移与驱动状态读回、低光 off/on 车灯证据）。
- 采集器硬上限不变：≤8 格/run、每格 ≤8 帧、总帧数 ≤64；计划外路线、
  地图不匹配或超限即拒绝。
- 任一路线不可用/检查失败时如实记录状态并报告，不换用未登记道路或
  放宽隔离/质量门。

## 3. 冻结的环境、灯光、驱动与防骑线契约（不放宽）

### 3.1 环境与车灯

1. 每格先应用并等待 `weather_preset` 动画落定，再设置 `tod`；必须读取
   引擎侧天气预设读回与 `get_tod().timeStr`（与请求差 ≤3 秒）。任一读回
   失败/缺失 → 该格 `env_invalid`，不写帧（L2 非阻塞诊断记跳过，不伪造）。
2. `headlights>=1` 格（`A_lowlight_dawn_night`、`B_dark_lowlight_train`、
   `L2_dawn_fog`）必须 `set_lights(headlights>=1)` 并由 Electrics 读回
   `lowbeam/lights/headlights/highbeam` 任一 ≥1 确认；失败或无法确认
   → **fail-closed**，该格不写低光/雾帧（L2 记跳过）。白天格设置
   `headlights=0` 并记录读回。
3. 采集器必须将 `headlights_verified` 结果布尔值写入每个 cell meta，
   并与 `lights_readback_driving` 一致；审计器按
   `collector.headlights_verified(lights_readback_driving, hl_req)` 重算
   交叉核对，字段缺失或不一致均 fail-closed。
4. 相机沿用原生 536×403 `front_main` 标定（1076×806 采集后原生半分辨率
   保存，`prepare_annotation_sample`，引擎 Tech annotation）；不用窗口
   截屏或经典 CV 替代。每帧记录 `road_id_live`，与锁定 `road_id` 不一致
   即 `route_road_id_ok=false`、`eligible=false`。
5. 低光静态取证：teleport 前后与 `set_lights` 后重新施加刹车/驻车制动，
   采集 off/on 两帧并保存 `evidence/<cell>/headlight_{off,on}.npz`；要求
   `road_luma_p50` 增量 `>=2.0`（`HEADLIGHT_MIN_ROAD_LUMA_DELTA`），审计器
   将重算取证 npz 的像素、亮度与 SHA，任何篡改/不一致 fail-closed。

### 3.2 冻结真值质量与防骑线阈值（执行前冻结，事后不放宽）

对保存在 536×403 的 RGB 与 engine annotation 标签逐帧计算（luma =
`0.299R+0.587G+0.114B`；road=`label==1`，line=`label==2`，bg=`label==0`）：

- `road_px >= 21600`（536×403 的 10%）；
- `road_luma_p50 >= 20.0`；
- `road_near_black_frac(luma<8) <= 0.50`；
- 若 `line_px >= 300`：
  - `line_luma_p50 >= 18.0`；
  - **day**：`line_luma_p50 >= road_luma_p50 + 2.0`（沿用原全局口径）；
  - **lowlight**：与标线周围局部铺装邻域比对——以 `label==2` 的标线像素
    为中心做半径 `LINE_LOCAL_ROAD_RADIUS_PX=20 px` 欧氏距离膨胀，减去
    line 像素并与 `label==1` 求交；要求局部邻域存在
    （`line_local_road_px > 0`，否则 `line_local_road_missing`）且
    `line_luma_p50 >= line_local_road_luma_p50 + 2.0`；
  - **anti-straddle（所有质量模式）**：在下半幅 `y >= 0.55H` 计算
    中心骑线带 `0.42 <= x/W <= 0.58` 内标线像素占下半幅标线像素的
    比例 `center_straddle_frac`；若 `center_straddle_frac > 0.25`
    （或字段缺失）→ `centerline_straddle`；
- `quality_mode=lowlight` 额外要求：`bg_luma_p50 <= 120.0` 且
  `headlights_verified == true`，且 off/on 车灯实测增量 `>=2.0`；
- `quality_mode=diagnostic`（L2 非阻塞）应用 road/black/line 对比度与
  anti-straddle 门，不应用低光 bg/车灯门；尚未验证车灯读回失败仍按
  driving_state fail-closed；
- 任一不满足 → 该帧 `truth_quality.ok=false`、列出原因、`eligible=false`；
  失败帧可留在 pilot 目录作证据，但不得计入资产 A/B 可用帧或正样本。
  每格若全帧不达标，如实报告该格不可得，不补采、不硬凑。

### 3.3 驱动、车道模式与起步守卫（不放宽）

1. `drive_in_lane` 为 plan 显式布尔字段，按格/目标强制：**有标线双向路段
   必须 `drive_in_lane=true`**（`A_day_clear_concrete` 与
   `B_dark_lowlight_train`，以及绑定到 `A_day` 路线的 L2 诊断格）；仅
   无标线铺装路段（`A_lowlight_dawn_night`、`A_right_dirt_shoulder`、
   `A_dappled_tree_shadow`）允许 `drive_in_lane=false`。AI 配置顺序固定
   为先 `drive_in_lane(desired)`，再 `set_speed` 与 `set_mode("span")`；
   缺少控件或设置失败即 fail-closed。
2. 起步必须使用锁定 `start_node_index` / `start_direction`（来自
   `exclusion_registry_v3.json` 与预筛报告）；采集 meta 起点与锁定不一致
   → 审计 `start_pose_ok=false`。
3. 先停 AI、关闭 `drive_in_lane` 并施加刹车/驻车制动，再 teleport；配置
   AI 完成后才释放刹车开始 warmup；warmup 固定 `--warmup-s 8.0`，要求
   `warmup_moved_m >= 5.0`，且驾驶中读回 `parkingbrake <= 0.5`、档位不在
   `("", "N", "P", "R")`；否则 `driving_state_issues` 非空、该格状态
   fail-closed（`ai_stalled`/`headlights_unverified` 等），不写“静止帧 0”
   充数。
4. 有标线格 `_pose_probe` 与车道采样逐样本校验（lane pose hard gate）：
   - `drive_in_lane=true`：下半幅左半幅标线像素 `line_px_left >= 30`，
     左标线中位 `line_left_x_median` 位于 `[0.06, 0.44)`，且
     `center_straddle_frac <= 0.25`；
   - `drive_in_lane=false`：下半幅标线 `line_px_lower == 0`，且
     `road_frac >= 0.25`；
   - 起步后 warmup + 连续 ≥2 个 ≥8 m 步进采样全部通过；任一失败即
     `pose_probe_failed` 或 lane gate 失败，不写帧。
5. 任何 `driving_state_issues` 非空、`parkingbrake_release` 命令失败、
   `warmup_moved_m < 5.0`、车灯驾驶中读回不验证 → 审计
   `driving_state_ok=false` / `pilot_integrity_pass=false`。

## 4. 审计交付与验收口径

Pilot-3 采集完成后，在隔离目录生成只读多 run 审计报告（JSON + Markdown）
与拼图：

```text
.venv/Scripts/python.exe scripts/m5_native536_p1_pilot_audit.py
  --pilot-dir logs/experiments/native536_p1/pilot3_20261216/industrial
  --plan logs/experiments/native536_p1/pilot3_plan_industrial.json
  --pilot-dir logs/experiments/native536_p1/pilot3_20261216/hirochi_raceway
  --plan logs/experiments/native536_p1/pilot3_plan_hirochi_raceway.json
  --pilot-dir logs/experiments/native536_p1/pilot3_20261216/small_island
  --plan logs/experiments/native536_p1/pilot3_plan_small_island.json
  --pilot-dir logs/experiments/native536_p1/pilot3_20261216/italy
  --plan logs/experiments/native536_p1/pilot3_plan_italy.json
  --pilot-dir logs/experiments/native536_p1/pilot3_20261216/jungle_rock_island
  --plan logs/experiments/native536_p1/pilot3_plan_jungle_rock_island.json
  --registry logs/experiments/native536_p1/exclusion_registry_v3.json
  --out-dir logs/experiments/native536_p1/pilot3_audit_20261216/
```

输出 `summary.json`、`summary.md`、跨 run 汇总 `contact_sheet.png` /
`lowlight_mosaic.png` 与 `runs/<run_id>/` 逐 run 审计。

审计复核项：

- schema/registry/plan/collector/script SHA；
- 逐帧隔离（文件/图像哈希与登记 union 零交集、同图 road_id 零交集、
  同图位置距离 ≥500 m 或官方新图空排斥集 vacuous 规则、属于 locked 目标）；
- 逐帧重算亮度与 `truth_quality` 与 meta 一致；`eligible_audited` 必须基于
  重算 `truth_quality_recomputed.ok` 与 `route_road_id_ok` 与 `isolation.ok`；
- 逐帧重算 `center_straddle_frac` 并校验 `centerline_straddle_ok`；逐格
  校验 plan/meta `drive_in_lane` 一致、probe 和逐帧 lane pose 契约；
- 环境/灯光读回、`headlights_verified` meta 与重算交叉核对、锁定起点、
  warmup 位移、驾驶档位/驻车制动、低光 off/on 证据重算与 SHA；
- `blocking_cells_complete`、`blocking_cells_eligible_complete`；
  多 run 合并要求 `all_runs_integrity_pass=true` 且 5 个锁定目标均有阻塞
  cell（`all_reserved_targets_have_blocking_cell=true`）。

验收口径：

1. 5 个阻塞 cell 全部 8/8 帧保存且 `eligible=true`
   （`blocking_cells_complete=true`、`blocking_cells_eligible_complete=true`、
   `driving_state_ok=true`、`headlight_effect_ok=true`、
   `centerline_straddle_ok=true`、`drive_in_lane_ok=true`）；
2. 多 run `pilot_integrity_pass=true`、`all_runs_integrity_pass=true`、
   `all_reserved_targets_have_blocking_cell=true`、0 骑线帧；
3. L2 雨/雾两格为**非阻塞诊断**，按实际帧数/质量如实报告（可为 0，不得
   伪造）；其 `drive_in_lane=true` 与右车道防骑线仍须满足上述契约；
4. 目检 `contact_sheet.png` 与 `lowlight_mosaic.png`，确认全部有标线帧
   均在右车道、无骑线、直方图/亮度与标注无异常；
5. 满足以上条件即停在审阅点，自动送审 Antigravity（批准后再进入资产
   A/B 放量冻结预注册与 C2 v2 门禁预注册）。

## 5. 止损与边界声明

- 止损：任何泄漏/哈希碰撞、环境或车灯读回缺失仍写正样本、路线错配、
  超上限、改动冻结产物、锁定起点不一致、warmup/挡位/驻车异常、
  `drive_in_lane` 契约失败、`center_straddle_frac > 0.25`、无法确认许可/
  游戏状态、或工作区不干净时立即停止采集并如实报告。
- 采集后如有任何 blocking cell 未达 8/8、任一阻塞帧不合格或审计完整性
  检查失败：保留完整输出作为失败证据送审，不补采、不换参数、不重跑
  掩盖、不挑 seed、不放宽阈值；在 Antigravity 审阅前不启动放量采集、
  不冻结数据集、不启动 Round-4、不改部署。
- 正常收手：全部 5 个阻塞格 8/8 eligible、`blocking_cells_eligible_complete=true`、
  `pilot_integrity_pass=true`、0 骑线帧、拼图目检无误 → 停在审阅点送审。
- 异常早停：若预筛中支持 `drive_in_lane=true` 的地图找不到满足 ≥500 m
  隔离的明亮混凝土或暗背景有线路段，则未跑 Pilot-3 前停手并附只读预筛
  表与拼图送审裁决（本次预筛已找到 `hirochi_raceway 23155` 与
  `italy 45157`，均通过全部硬门，不触发异常早停）。
- 本 Pilot-3 只验证替换资产 A/B 路线与右车道防骑线、低光局部对比度、
  环境灯光控制、起步驱动状态与标注质量，不构成动态闭环能力或实车能力
  声明，不改变 Round-1/Round-2/Round-3 任何结论、C1–C4、
  `s57_async2v2_prereg.json`、C2 真值审计基线或技术债基线；不授权训练/
  Round-4/放量/部署/资产冻结。所有新产物写入忽略目录
  `logs/experiments/native536_p1/`，旧冻结产物字节不改。

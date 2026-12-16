# T16 原生 536×403 P1 Pilot-4 预注册（2026-12-16）

> 状态：**Pilot-4 执行前冻结；只授权小批试采验证替换后的
> `A_dappled_tree_shadow` 路线、全行程 8 步预筛硬门、逐格
> `drive_in_lane` 契约、右车道防骑线与低光局部线对比度口径**。
> 不授权放量采集、资产 A/B 冻结、训练/Round-4、部署或实车/在线
> 驾驶；不修改任何旧冻结预注册、旧 Pilot-1/2/3 数据与审计字节、
> 模型权重、阈值或部署权重。采集后不放宽本文阈值；任何阻塞格不
> 达标按 §5 fail-closed 止损，不补采、不换路、不重调参数、不重跑
> 掩盖、不挑帧充数。代理只读目检不构成人工 LINE 签认。

## 1. 依据与冻结输入

Pilot-4 承接 Antigravity 对 Pilot-3 fail-closed 止损归档的审查结论：
保留 `pilot3_20261216/` 与 `pilot3_audit_20261216/` 原字节，不补采、
不换起点、不放宽阈值；先将只读预筛行驶验证扩展到覆盖完整 Pilot 行程
（warmup 后至少连续 8 步、每步位移 >=8 m、总位移 >=64 m；
`drive_in_lane=false` 全部 8 步 `line_px_lower==0`；`drive_in_lane=true`
全部 8 步 `route_road_id_ok=true`、`center_straddle_frac<=0.25` 且
`line_left_x` 在合法右车道范围），再仅替换 `A_dappled_tree_shadow`
生成 locked & validated 的 `exclusion_registry_v4.json` 与独立
Pilot-4 预注册，最后以**单一 v4 registry SHA**整套重跑 5 图 7 格
48 帧并审计。**禁止跨 registry SHA 混拼旧 run。**

冻结输入：

- Pilot-3 结果与止损记录（只读依据，原字节不动）：
  `docs/T16_NATIVE536_P1_PILOT3_RESULT_20261216.md`
  SHA256 `7fd4f0a86aede61c79c158cacf7562bba16032dfafece06f2ec81320f671da52`
  （提交 `a2c17fb`）；Pilot-3 预注册
  `docs/T16_NATIVE536_P1_PILOT3_PREREG_20261216.md`
  SHA256 `06361afc10fa164f096f1e1a099f9a17d0fa62df9e2228cdfae28c147e623191`
  （提交 `5d1d16d`）。
- 采集器（Pilot-4 冻结执行，未改动）：
  `scripts/m5_native536_p1_pilot_collect_v2.py`
  SHA256 `c99a652b3d842b8a2cfbab2d49fcae044943eff4213c5130aebb9aac75f69f2b`
  （写入 `headlights_verified`；显式逐格 `drive_in_lane`；`_pose_probe`
  与逐帧中心骑线硬门；低光局部邻域线对比度；引擎注释标签像素口径
  不变）。
- 预筛器（Pilot-4 冻结执行，新增全行程覆盖硬门）：
  `scripts/m5_native536_p1_prescreen.py`
  SHA256 `c9e2a56c939ccc8202cca1d03fc9fc13f2d5452ab796d060fae728dc394aef5b`
  （`MIN_STEP_COUNT=8`、每步位移 `>=8 m`、`MIN_TOTAL_STEP_DIST_M=64 m`；
  `evaluate_drive_gate` 拒绝不足 8 步或任一步 `<8 m`；
  `evaluate_probe_gates` 对不足 8 个 `step_*` 样本记录
  `lane:full_route_samples_below_8` 并强制 lane gate 失败；
  `finalize_selection` 拒绝不足 8 步/任一步 `<8 m` 或 lane 样本不完整
  的 probe；CLI 默认 `--drive-samples 8`、`--max-step-attempts 120`）。
- 审计器（Pilot-4 冻结执行，未改动）：
  `scripts/m5_native536_p1_pilot_audit.py`
  SHA256 `90ef264cf8b71e9ea8d09750d2c851f711b4050bc65f7f3fcffbe66038e43b14`
  （`headlights_verified` 交叉核对 fail-closed；`eligible_audited` 基于
  重算质量；逐帧骑线重算与 `drive_in_lane` 契约校验；通用多 run
  summary 渲染）。
- 全局排斥登记 v4（仅替换 `A_dappled_tree_shadow`，其余 4 目标与全部
  10 个已消费集合 13,665 帧记录不变，unique content/files 10,771）：
  `logs/experiments/native536_p1/exclusion_registry_v4.json`
  SHA256 `a0dde39c9498f32372bfd28b0784bb36bba7d3f1b7a4b6c2eeab14659bda3d00`
  （sidecar `exclusion_registry_v4.sha256` SHA256
  `d1ab7c4329cdaab541057ec4d4fef5d2312e735aefd6164918c87cf20844e12c`；
  `reserved_targets.status=locked`、`validation.passed=true`、5 个目标；
  registry schema `native536-p1-exclusion-registry-v2`）。
- 登记构建脚本（未改动）：
  `scripts/m5_native536_p1_exclusion_registry.py`
  SHA256 `dd083be3ea609d3159791808cbf4cf89ce44231ae7399c34d8cc4d1e75cd2841`。
- 预留目标规格 v4：
  `logs/experiments/native536_p1/reserved_targets_v4.json`
  SHA256 `8617ce901769eef92bb176eb07df0e826c7250618b23c4437854e147b11f2c49`
  （schema `native536-p1-reserved-targets-v2`，5 目标）。
- Pilot-4 统一只读预筛证据（5 图各一独立新进程，`warmup=8.0`、
  `speed=8.0`、`drive-samples=8`、`max-step-attempts=120`；每 probe
  成功采集 `after_warmup` + 8 个 `step_*` 共 9 个车道采样，8 步位移
  均 `>=8 m`、总位移均 `>=64 m`，全部 `gates.ok=true`、
  `reasons=[]`、全部 route road_id 检查通过）：
  - 最终选择报告：
    `logs/experiments/native536_p1/prescreen_20261216_pilot4/pilot4_final_selection.json`
    SHA256 `4e034a6d2c54751fde1de2df31930a8f1fc75ff882ba31f0bd952aa754a5f10a`。
  - 合并前统一 probe-spec：
    `logs/experiments/native536_p1/prescreen_20261216_pilot4/unified_probe_spec_final.json`
    SHA256 `9b1ff307dddb69f2d7719fdb30845df1ef4dfad6d7c72ae1020b9fa996750b6d`。
  - 合并验证报告（5 目标全部硬门通过，`cross_target_validation.passed=true`）：
    `logs/experiments/native536_p1/prescreen_20261216_pilot4/unified_verify_final/probes_report.json`
    SHA256 `50aa76ffea26f69d58812abcebc35095ce571198a2d6786d367ff694445a0354`。
    逐图独立进程原始报告：
    - industrial：`unified_parts_final/industrial/probes_report.json`
      SHA256 `3772ff43626131e7cb1f7d8a9f34d903670b0182490db10335d7583295fea09e`；
    - hirochi_raceway：`unified_parts_final/hirochi_raceway/probes_report.json`
      SHA256 `cf964c09ccd46a8b4f0298f4f34b0df7e8284c32475fa75dc95f7c0e86eab04e`；
    - small_island：`unified_parts_final/small_island/probes_report.json`
      SHA256 `c37e06cfe77fa44f0a63a3d9d291319895518cfdb5d57a377545725c5b077567`；
    - italy：`unified_parts_final/italy/probes_report.json`
      SHA256 `59601a1946b7634fdc508fce3d44b3969ca7f0d6553df036375385ebf5d8690c`；
    - jungle_rock_island：`unified_parts_final/jungle_rock_island/probes_report.json`
      SHA256 `60874587de26dc572b6b73a4bd35f834be676226db470aa675970acadcec2a08`。
    路径均相对
    `logs/experiments/native536_p1/prescreen_20261216_pilot4/`。
  - 只读目检 JSON（**仅代理只读目检，不构成人工 LINE 签认**）：
    `logs/experiments/native536_p1/prescreen_20261216_pilot4/pilot4_prescreen_visual_review.json`
    SHA256 `c07ecf38987868660046a5dff5541d994b1efc03bbeac023d7a0a8e59b237a30`。
  - 隔离/几何只读扫描证据（说明替换候选来源，非训练数据）：
    - `scan_east_geometry/scan_east_roads.json`
      SHA256 `625e95a4b52eee27eafe4a0ed10210cabe78db5d893c5c4cb39d6b27fc5c63db`：
      `east_coast_usa` 满足既有排斥 `>=500 m` 且无零 `road_id` 重叠的
      候选为 0；
    - `scan_west_geometry/scan_west_roads.json`
      SHA256 `ddd652aff9c7c9931f9e651c4810002c66ecb2c48eae0800b160ead808cdd2b2`：
      `west_coast_usa` 合规候选为 0；
    - `scan_jungle_geometry/scan_jungle_roads.json`
      SHA256 `03c83c23772009df11d92a14769284a90c2a279b24defda34267ab295e8e1f27`：
      `jungle_rock_island` 14 条几何合规候选；
    - `scan_small_geometry/scan_small_roads.json`
      SHA256 `18a11dcfb7bda5f3a844dff6c12903b2ba43d5d3623ba294a96e1c764c4aab0a`：
      `small_island` 8 条几何合规候选。

### 1.1 只读复筛结论与 `A_dappled_tree_shadow` 替换

1. **优先有标线真实树影铺装路复查**：
   - `east_coast_usa` 与 `west_coast_usa` 在既有 10 个消费集合、零
     `road_id` 重叠、`>=500 m` 排斥与无重叠 `DecalRoad` 条件下无任何
     合规路段（几何扫描合规候选 0；长路均在既有排斥/距离门失败）。
   - `italy` 有 14 条几何合规候选，但既有日间预览/预筛证据中质量达标
     的铺装路段均无可见明显斑驳树影（有树影的 45189/45203 为土路/偏
     离铺装、`road_frac` 仅 `2.3e-5`/`0.0947` 未达 `>=0.25`；
     44935/45210/45057 及 45157 为晴天/黄昏无明显树影，且 45157 已被
     `B_dark_lowlight_train` 锁定）。故按审查指示退选经 8 步全程验证
     `line_px_lower==0` 且真有明显斑驳树影的无标线铺装路。
2. **退选无标线铺装真实树影路段**：
   - 只读日间扫描与多轮全行程预筛候选包括 `jungle_rock_island`
     49482/49489/49493/49500/49502/49521。`49489` 在最佳树影中点
     起点 20648 全行程因邻近路口（road 49348 节点侵入路线）出现
     `route_road_id_mismatch`（attempts 43–44），其余起点 20287 无
     明显树影、20787 仅弱树影、20187 偏离道路/`gear=R`，均拒收；
     `49493` 第 2–8 步出现标线，拒收；49514 为 Pilot-3 失败路线，
     不沿用；49482 在 8 s warmup 下 8 步全程 `line_px_lower==0`、
     `route_road_id_ok` 全部通过且预览呈现覆盖整段铺装路的清晰真实
     树冠斑驳明暗树影，选为替换路线。
3. **替换 `A_dappled_tree_shadow` → `jungle_rock_island 49482`
   （start `25199/+1`，12:00 sunny，hl=0，`drive_in_lane=false`）**：
   - 排除合规：`exclusion_registry_v4.json` `reserved_targets.status=locked`、
     `validation.passed=true`；与全部 10 个已消费集合零 `road_id` 重叠；
     `overlapping_decalroads=[]`；`jungle_rock_island` 官方新图无同图
     排斥集元数据，按空集 vacuous 规则 `no_same_map_exclusions=true`；
     铺装无标线路段，折线长 `622.641 m`、中心 `(-523.139, -634.398)`、
     包围半径 `256.783 m`。
   - 全行程预筛硬门（`p4_jungle_49482`）：9 个车道采样全部
     `line_px_lower=0`、`line_px_left=0`、`center_straddle_frac=0.0`，
     8 步位移 `[8.73, 8.74, 9.00, 8.25, 8.22, 8.23, 8.24, 8.24] m`
     （总 `67.65 m`，每步 `>=8 m`），warmup `50.25 m`，`gear=D`、
     驻车释放、9 个 route_id 检查全部 `49482`；`road_frac=0.356269`、
     `road_luma_p50=108.06`、`bg_luma_p50=46.848`、`bg_luma_p90=90.767`。
   - 目检：预览图
     `unified_parts_final/jungle_rock_island/previews/jungle_rock_island/p4_jungle_49482.png`
     SHA256 `8ece5843e518f93cb743c255e0b4b18df3383610c9dd07d378f4840d3ef36add`
     确认森林铺装路面上存在明显、真实、交替明暗的树冠斑驳树影，无
     标线，分层名实相符。
4. **其余 4 个目标保留原锁定路线并再次通过全行程 8 步统一预筛**：
   `industrial 30346`、`hirochi_raceway 23155`、`small_island 27782`、
   `italy 45157`；逐目标起点、方向、`drive_in_lane` 与预筛表见 §1.2。

### 1.2 锁定目标表（来自 `exclusion_registry_v4.json`，不得临时换路）

| target id | asset | 分层 | map | road_id | 锁定 start (node/dir) | 折线长 m | center | 包围半径 m | `drive_in_lane` | 同图排斥最小距离 m |
| --- | --- | --- | --- | ---: | --- | ---: | --- | ---: | --- | ---: |
| `A_day_clear_concrete` | A | `day_clear_bright_concrete` | hirochi_raceway | 23155 | 1113 / +1 | 814.93 | (-226.170, -94.853) | 331.565 | **true** | vacuous（官方新图无排斥集） |
| `A_dappled_tree_shadow` | A | `dappled_tree_shadow` | jungle_rock_island | 49482 | 25199 / +1 | 622.641 | (-523.139, -634.398) | 256.783 | false | vacuous |
| `A_lowlight_dawn_night` | A | `lowlight_dawn_night` | industrial | 30346 | 6547 / +1 | 872.956 | (376.972, -88.284) | 419.582 | false | vacuous |
| `A_right_dirt_shoulder` | A | `right_dirt_shoulder_negative` | small_island | 27782 | 353 / +1 | 1304.603 | (-281.692, -3.867) | 486.336 | false | vacuous |
| `B_dark_lowlight_train` | B | `dark_background_lowlight_training` | italy | 45157 | 18061 / +1 | 2706.718 | (-1173.336, -1159.372) | 834.193 | **true** | 517.741 |

所有目标在各自快照中 `road_id_overlap=false`、
`overlapping_decalroads=[]`；`B_dark` `no_same_map_exclusions=false`，
按同图排斥位置距离校验通过（`>=500 m`）；其余官方新图无同图排斥集
元数据，按空集 vacuous 规则处理。5 个目标分布于 5 张不同地图，无
重复 `road_id` 与同图目标距离冲突。

预筛冻结证据摘要（`unified_verify_final/probes_report.json`，全部
`selected=true`、全部硬门 `ok=true`、`reasons=[]`；每目标 9 个车道
采样，8 步每步位移均 `>=8 m`；`drive_in_lane=false` 目标 9/9 样本
`line_px_lower==0`；`drive_in_lane=true` 目标全部采样在合法右车道）：

| target id | TOD / weather / hl | `drive_in_lane` | road_frac | road_luma_p50 | bg_luma_p50 | bg_luma_p90 | line_px | line_luma_p50 / 局部对比 | warmup m | 8 步位移 m | 车灯增量 | 最大 straddle | `line_left_x` 范围 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | --- |
| `A_lowlight_dawn_night` | 19:30 / sunny_evening / 2 | false | 0.359991 | 35.886 | 4.286 | 10.720 | 0 | — | 30.16 | 8.64, 8.41, 8.42, 8.42, 8.54, 8.53, 8.40, 8.53 | 29.587 | 0.0 | — |
| `A_day_clear_concrete` | 12:00 / sunny / 0 | true | 0.382421 | 131.327 | 164.983 | 188.229 | 3914 | 193.078 / 61.751（day global） | 35.05 | 8.36, 8.15, 8.22, 8.34, 8.41, 8.51, 8.56, 8.61 | — | 0.010040 | 0.126866–0.158582 |
| `A_right_dirt_shoulder` | 12:00 / sunny / 0 | false | 0.320701 | 158.740 | 166.646 | 190.115 | 0 | — | 46.22 | 8.65, 8.55, 8.42, 8.54, 8.41, 8.37, 8.35, 8.46 | — | 0.0 | — |
| `B_dark_lowlight_train` | 17:35 / sunny_evening / 2 | true | 0.304854 | 45.103 | 25.359 | 146.573 | 2126 | 37.576 / 20.473（local 17.103） | 27.64 | 8.44, 8.30, 8.39, 8.26, 8.25, 8.26, 8.29, 8.31 | 31.000 | 0.031883 | 0.169776–0.252799 |
| `A_dappled_tree_shadow` | 12:00 / sunny / 0 | false | 0.356269 | 108.060 | 46.848 | 90.767 | 0 | — | 50.25 | 8.73, 8.74, 9.00, 8.25, 8.22, 8.23, 8.24, 8.24 | — | 0.0 | — |

目检要点（详见 visual review JSON，仅为代理只读目检）：
`A_day` 明亮沥青/混凝土双向路双黄线在左侧、车在右车道；
`B_dark` 黄昏暗背景海岸山路，白色实线中线在左侧、车在右车道、
车灯照明及局部线对比可见；`A_lowlight` 暗夜空背景下无标线铺装路；
`A_right` 铺装路+明显右侧土草肩且右肩非 ROAD；
`A_dappled` 森林铺装无标线路面覆盖清晰真实斑驳树影。

## 2. Pilot-4 计划（5 个逐图 run，合计 7 格 / 48 帧）

采集器强制一个进程/一个 run 只处理同一张地图；按以下固定地图顺序
逐图独立进程执行（严格顺序，不并发）：`industrial` →
`hirochi_raceway` → `small_island` → `italy` → `jungle_rock_island`。
每份 plan 的 registry SHA 均指向 `exclusion_registry_v4.json`
（`a0dde39c…da3d00`）。

| 顺序 | run / map | plan 路径 | SHA256 | cell | asset | registry target id | road_id | TOD | weather_preset | 车灯 | 帧数 | 质量模式 | `drive_in_lane` | 阻塞性 |
| ---: | --- | --- | --- | --- | --- | --- | ---: | --- | --- | ---: | ---: | --- | --- | --- |
| 1 | `industrial` | `logs/experiments/native536_p1/pilot4_plan_industrial.json` | `2baae60d…7dbea` | `A_lowlight_dawn_night` | A | `A_lowlight_dawn_night` | 30346 | 19:30 | `sunny_evening` | 2 | 8 | lowlight | false | 阻塞报告 |
| 2 | `hirochi_raceway` | `logs/experiments/native536_p1/pilot4_plan_hirochi_raceway.json` | `af9f0ed5…48048c` | `A_day_clear_concrete` | A | `A_day_clear_concrete` | 23155 | 12:00 | `sunny` | 0 | 8 | day | true | 阻塞报告 |
| 2 | 同上 | 同上 | 同上 | `L2_noon_rain` | L2 | `A_day_clear_concrete` | 23155 | 12:00 | `rainy` | 0 | 4 | diagnostic | true | 非阻塞诊断 |
| 2 | 同上 | 同上 | 同上 | `L2_dawn_fog` | L2 | `A_day_clear_concrete` | 23155 | 06:30 | `foggy_morning` | 1 | 4 | diagnostic | true | 非阻塞诊断 |
| 3 | `small_island` | `logs/experiments/native536_p1/pilot4_plan_small_island.json` | `45a4867e…74e2a6b` | `A_right_dirt_shoulder` | A | `A_right_dirt_shoulder` | 27782 | 12:00 | `sunny` | 0 | 8 | day | false | 阻塞报告 |
| 4 | `italy` | `logs/experiments/native536_p1/pilot4_plan_italy.json` | `3ebd79de…875cab8` | `B_dark_lowlight_train` | B | `B_dark_lowlight_train` | 45157 | 17:35 | `sunny_evening` | 2 | 8 | lowlight | true | 阻塞报告 |
| 5 | `jungle_rock_island` | `logs/experiments/native536_p1/pilot4_plan_jungle_rock_island.json` | `dd6bc37b…eceded78d` | `A_dappled_tree_shadow` | A | `A_dappled_tree_shadow` | 49482 | 12:00 | `sunny` | 0 | 8 | day | false | 阻塞报告 |

完整 plan SHA256：

- `pilot4_plan_industrial.json`：
  `2baae60d2b1ff70d4822daab52c36905c93ec94c4da9ab246bfc64716387dbea`
- `pilot4_plan_hirochi_raceway.json`：
  `af9f0ed55f6184b13c1a3e0de86b18599b71ec4a3dfcef6d101dbe62a94c048c`
- `pilot4_plan_small_island.json`：
  `45a4867e134b16ff5668dfe2c0562dec1022e836a0901764fba4fdc2374e2a6b`
- `pilot4_plan_italy.json`：
  `3ebd79de5f17a6819a04341f5c7f0b148ba15d36cac5e879b6e975cc0875cab8`
- `pilot4_plan_jungle_rock_island.json`：
  `dd6bc37b09c8a57a58aeb4375dc4d3da7d6dbcffc618fd6bf17e1e4eceded78d`

执行命令固定为每图一次独立进程（严格按上表顺序）：

```text
.venv/Scripts/python.exe scripts/m5_native536_p1_pilot_collect_v2.py
  --registry logs/experiments/native536_p1/exclusion_registry_v4.json
  --registry-sha256 a0dde39c9498f32372bfd28b0784bb36bba7d3f1b7a4b6c2eeab14659bda3d00
  --plan <对应 per-map plan> --out-dir
  logs/experiments/native536_p1/pilot4_20261216/<map>
  --launch --runtime tech --warmup-s 8.0 --speed 8.0 --rate 4.0
  --min-dist-m 8.0
```

- 采集输出目录：
  `logs/experiments/native536_p1/pilot4_20261216/<map>/`；**目录已存在
  即拒绝运行**；不得覆盖 `pilot3_20261216/`、`pilot*_audit_*` 或任何
  旧预注册/旧数据。每格独立子目录、逐帧 npz + `meta.json`（含
  registry/plan/script SHA、环境读回、灯光读回、`headlights_verified`、
  每帧亮度/真值质量、锁定起点、warmup 位移与驱动状态读回、低光
  off/on 车灯证据）。
- 采集器硬上限不变：`<=8` 格/run、每格 `<=8` 帧、总帧数 `<=64`；
  计划外路线、地图不匹配或超限即拒绝。
- 任一路线不可用/检查失败时如实记录状态并报告，不换用未登记道路或
  放宽隔离/质量门。

## 3. 冻结的环境、灯光、驱动与防骑线契约（不放宽）

### 3.1 环境与车灯

1. 每格先应用并等待 `weather_preset` 动画落定，再设置 `tod`；必须
   读取引擎侧天气预设读回与 `get_tod().timeStr`（与请求差 `<=3 s`）。
   任一读回失败/缺失 -> 该格 `env_invalid`，不写帧（L2 非阻塞诊断记
   跳过，不伪造）。
2. `headlights>=1` 格（`A_lowlight_dawn_night`、`B_dark_lowlight_train`、
   `L2_dawn_fog`）必须 `set_lights(headlights>=1)` 并由 Electrics 读回
   `lowbeam/lights/headlights/highbeam` 任一 `>=1` 确认；失败或无法确认
   -> **fail-closed**，该格不写低光/雾帧（L2 记跳过）。白天格设置
   `headlights=0` 并记录读回。
3. 采集器必须将 `headlights_verified` 结果布尔值写入每个 cell meta，
   并与 `lights_readback_driving` 一致；审计器按
   `collector.headlights_verified(lights_readback_driving, hl_req)`
   重算交叉核对，字段缺失或不一致均 fail-closed。
4. 相机沿用原生 536×403 `front_main` 标定（1076×806 采集后原生半
   分辨率保存，`prepare_annotation_sample`，引擎 Tech annotation）；
   不用窗口截屏或经典 CV 替代。每帧记录 `road_id_live`，与锁定
   `road_id` 不一致即 `route_road_id_ok=false`、`eligible=false`。
5. 低光静态取证：teleport 前后与 `set_lights` 后重新施加刹车/驻车
   制动，采集 off/on 两帧并保存 `evidence/<cell>/headlight_{off,on}.npz`；
   要求 `road_luma_p50` 增量 `>=2.0`（`HEADLIGHT_MIN_ROAD_LUMA_DELTA`），
   审计器重算取证 npz 的像素、亮度与 SHA，任何篡改/不一致 fail-closed。

### 3.2 冻结真值质量与防骑线阈值（执行前冻结，事后不放宽）

对保存在 536×403 的 RGB 与 engine annotation 标签逐帧计算（luma =
`0.299R+0.587G+0.114B`；road=`label==1`，line=`label==2`，bg=`label==0`）：

- `road_px >= 21600`（536×403 的 10%）；
- `road_luma_p50 >= 20.0`；
- `road_near_black_frac(luma<8) <= 0.50`；
- 若 `line_px >= 300`：
  - `line_luma_p50 >= 18.0`；
  - **day**：`line_luma_p50 >= road_luma_p50 + 2.0`（沿用原全局口径）；
  - **lowlight**：与标线周围局部铺装邻域比对——以 `label==2` 标线
    像素为中心做半径 `LINE_LOCAL_ROAD_RADIUS_PX=20 px` 欧氏距离膨胀，
    减去 line 像素并与 `label==1` 求交；要求局部邻域存在
    （`line_local_road_px > 0`，否则 `line_local_road_missing`）且
    `line_luma_p50 >= line_local_road_luma_p50 + 2.0`；
  - **anti-straddle（所有质量模式）**：在下半幅 `y >= 0.55H` 计算
    中心骑线带 `0.42 <= x/W <= 0.58` 内标线像素占下半幅标线像素的
    比例 `center_straddle_frac`；若 `center_straddle_frac > 0.25`
    （或字段缺失）-> `centerline_straddle`；
- `quality_mode=lowlight` 额外要求：`bg_luma_p50 <= 120.0` 且
  `headlights_verified == true`，且 off/on 车灯实测增量 `>=2.0`；
- `quality_mode=diagnostic`（L2 非阻塞）应用 road/black/line 对比度与
  anti-straddle 门，不应用低光 bg/车灯门；尚未验证车灯读回失败仍按
  driving_state fail-closed；
- 任一不满足 -> 该帧 `truth_quality.ok=false`、列出原因、
  `eligible=false`；失败帧可留在 pilot 目录作证据，但不得计入资产
  A/B 可用帧或正样本。每格若全帧不达标，如实报告该格不可得，不补采、
  不硬凑。

### 3.3 驱动、车道模式与起步守卫（不放宽）

1. `drive_in_lane` 为 plan 显式布尔字段，按格/目标强制：**有标线
   双向路段必须 `drive_in_lane=true`**（`A_day_clear_concrete`、
   `B_dark_lowlight_train` 及绑定到 `A_day` 路线的 L2 诊断格）；仅
   无标线铺装路段（`A_lowlight_dawn_night`、`A_right_dirt_shoulder`、
   `A_dappled_tree_shadow`）允许 `drive_in_lane=false`。AI 配置顺序
   固定为先 `drive_in_lane(desired)`，再 `set_speed` 与
   `set_mode("span")`；缺少控件或设置失败即 fail-closed。
2. 起步必须使用锁定 `start_node_index` / `start_direction`（来自
   `exclusion_registry_v4.json` 与预筛报告）；采集 meta 起点与锁定
   不一致 -> 审计 `start_pose_ok=false`。
3. 先停 AI、关闭 `drive_in_lane` 并施加刹车/驻车制动，再 teleport；
   配置 AI 完成后才释放刹车开始 warmup；warmup 固定
   `--warmup-s 8.0`，要求 `warmup_moved_m >= 5.0`，且驾驶中读回
   `parkingbrake <= 0.5`、档位不在 `("", "N", "P", "R")`；否则
   `driving_state_issues` 非空、该格状态 fail-closed
   （`ai_stalled`/`headlights_unverified` 等），不写“静止帧 0”充数。
4. 有标线格 `_pose_probe` 与车道采样逐样本校验（lane pose hard gate）：
   - `drive_in_lane=true`：下半幅左半幅标线像素 `line_px_left >= 30`，
     左标线中位 `line_left_x_median` 位于 `[0.06, 0.44)`，且
     `center_straddle_frac <= 0.25`；
   - `drive_in_lane=false`：下半幅标线 `line_px_lower == 0`，且
     `road_frac >= 0.25`；
   - 起步后 warmup + 连续 `>=2` 个 `>=8 m` 步进采样全部通过；任一
     失败即 `pose_probe_failed` 或 lane gate 失败，不写帧。
5. 任何 `driving_state_issues` 非空、`parkingbrake_release` 命令失败、
   `warmup_moved_m < 5.0`、车灯驾驶中读回不验证 ->
   `driving_state_ok=false` / `pilot_integrity_pass=false`。

## 4. 审计交付与验收口径

Pilot-4 采集完成后，在隔离目录生成只读多 run 审计报告（JSON +
Markdown）与拼图（单一 `exclusion_registry_v4.json` 贯穿全部 5 个
run，禁止跨 registry SHA 混拼）：

```text
.venv/Scripts/python.exe scripts/m5_native536_p1_pilot_audit.py
  --pilot-dir logs/experiments/native536_p1/pilot4_20261216/industrial
  --plan logs/experiments/native536_p1/pilot4_plan_industrial.json
  --pilot-dir logs/experiments/native536_p1/pilot4_20261216/hirochi_raceway
  --plan logs/experiments/native536_p1/pilot4_plan_hirochi_raceway.json
  --pilot-dir logs/experiments/native536_p1/pilot4_20261216/small_island
  --plan logs/experiments/native536_p1/pilot4_plan_small_island.json
  --pilot-dir logs/experiments/native536_p1/pilot4_20261216/italy
  --plan logs/experiments/native536_p1/pilot4_plan_italy.json
  --pilot-dir logs/experiments/native536_p1/pilot4_20261216/jungle_rock_island
  --plan logs/experiments/native536_p1/pilot4_plan_jungle_rock_island.json
  --registry logs/experiments/native536_p1/exclusion_registry_v4.json
  --out-dir logs/experiments/native536_p1/pilot4_audit_20261216/
```

输出 `summary.json`、`summary.md`、跨 run 汇总 `contact_sheet.png` /
`lowlight_mosaic.png` 与 `runs/<run_id>/` 逐 run 审计。

审计复核项：

- schema/registry/plan/collector/script SHA；
- 逐帧隔离（文件/图像哈希与登记 union 零交集、同图 road_id 零交集、
  同图位置距离 `>=500 m` 或官方新图空排斥集 vacuous 规则、属于
  locked 目标）；
- 逐帧重算亮度与 `truth_quality` 与 meta 一致；`eligible_audited`
  必须基于重算 `truth_quality_recomputed.ok` 与 `route_road_id_ok`
  与 `isolation.ok`；
- 逐帧重算 `center_straddle_frac` 并校验 `centerline_straddle_ok`；
  逐格校验 plan/meta `drive_in_lane` 一致、probe 和逐帧 lane pose 契约；
- 环境/灯光读回、`headlights_verified` meta 与重算交叉核对、锁定
  起点、warmup 位移、驾驶档位/驻车制动、低光 off/on 证据重算与 SHA；
- `blocking_cells_complete`、`blocking_cells_eligible_complete`；
  多 run 合并要求 `all_runs_integrity_pass=true` 且 5 个锁定目标均有
  阻塞 cell（`all_reserved_targets_have_blocking_cell=true`）。

验收口径：

1. 5 个阻塞 cell 全部 8/8 帧保存且 `eligible=true`
   （`blocking_cells_complete=true`、
   `blocking_cells_eligible_complete=true`、`driving_state_ok=true`、
   `headlight_effect_ok=true`、`centerline_straddle_ok=true`、
   `drive_in_lane_ok=true`）；
2. 多 run `pilot_integrity_pass=true`、
   `all_runs_integrity_pass=true`、
   `all_reserved_targets_have_blocking_cell=true`、0 骑线帧；
3. L2 雨/雾两格为**非阻塞诊断**，按实际帧数/质量如实报告（可为 0，
   不得伪造）；其 `drive_in_lane=true` 与右车道防骑线仍须满足上述
   契约；
4. 目检 `contact_sheet.png`、`lowlight_mosaic.png` 与替换后的
   `A_dappled_tree_shadow` 帧，确认全部有标线帧均在右车道、无骑线、
   直方图/亮度与标注无异常，`A_dappled` 名实相符（真实斑驳树影、
   无标线、全部 8 帧 `line_px_lower==0`）；代理只读目检记录写入
   `logs/experiments/native536_p1/pilot4_review_20261216/pilot4_visual_review.json`
   （明确 `human_line_signoff=false`）；
5. 满足以上条件即停在审阅点，自动送审 Antigravity（批准后再进入
   资产 A/B 放量冻结预注册与 C2 v2 门禁预注册）。

## 5. 止损与边界声明

- 止损：任何泄漏/哈希碰撞、环境或车灯读回缺失仍写正样本、路线错配、
  超上限、改动冻结产物、锁定起点不一致、warmup/挡位/驻车异常、
  `drive_in_lane` 契约失败、`center_straddle_frac > 0.25`、无法确认
  许可/游戏状态、或工作区不干净时立即停止采集并如实报告。
- 采集后如有任何 blocking cell 未达 8/8、任一阻塞帧不合格或审计完整
  性检查失败：保留完整输出作为失败证据送审，不补采、不换参数、不
  重跑掩盖、不挑 seed、不放宽阈值；在 Antigravity 审阅前不启动放量
  采集、不冻结数据集、不启动 Round-4、不改部署。
- 正常收手：全部 5 个阻塞格 8/8 eligible、
  `blocking_cells_eligible_complete=true`、`pilot_integrity_pass=true`、
  `all_runs_integrity_pass=true`、0 骑线帧、拼图目检无误 -> 停在审阅
  点送审。
- 异常早停：若 8 步全程预筛在全部官方地图均找不到同时满足
  `>=500 m` 隔离与真实树影的铺装路段，则在跑 Pilot-4 前停手并附
  统计与预览图送审裁决（本次已完成替换预筛，选定
  `jungle_rock_island 49482`，不触发该早停）。
- 本 Pilot-4 只验证替换资产 A/B 路线、全行程预筛门、右车道防骑线、
  低光局部对比度、环境灯光控制、起步驱动状态与标注质量，不构成
  动态闭环能力或实车能力声明，不改变 Round-1/Round-2/Round-3 任何
  结论、C1–C4、`s57_async2v2_prereg.json`、C2 真值审计基线或技术债
  基线；不授权训练/Round-4/放量/部署/资产冻结。所有新产物写入忽略
  目录 `logs/experiments/native536_p1/`，旧冻结产物字节不改。

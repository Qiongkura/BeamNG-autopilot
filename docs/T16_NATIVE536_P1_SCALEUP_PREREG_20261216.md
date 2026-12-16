# T16 原生 536×403 P1 Scaleup 预注册（2026-12-16）

> 状态：**正式放量采集前冻结；仅授权 Asset A / Asset B 的受控规模采集、
> 清洁导出、双数据集审计、分层拼图与代理只读目检**。不授权训练（含 Asset B
> 训练扩展）、Round-4、部署、实车/在线驾驶；不修改任何旧冻结预注册、Pilot
> 数据/审计、模型权重、阈值或旧预注册 `s57_async2v2_prereg.json`。
> Asset A 仅作未来 Round-4 最终确认用锁存评估集，冻结后在 Round-4 最终确认
> 前不得用于任何探索性评估、调参、模型选择或验证；Asset B 仅作经统一审查
> 授权后的训练扩展，不作评估/最终留出集。
> 正式采集后不放宽本文阈值/配额，不补采、不换路、不重跑掩盖、不挑帧充数、
> 不临时改计划或 registry；任何阻塞项失败按 §9 fail-closed 停止并送审。
> 代理只读目检不构成人工 LINE 签认（所有目检记录 `human_line_signoff=false`）。

## 1. 依据与冻结输入

本预注册承接 Antigravity 对 Block 2 的指示：在冻结的
`exclusion_registry_v5.json` 与 9 个锁定目标上，使用新的版本化、带全部
Pilot-4 护栏的 scaleup 采集器与清洁导出器，完成 Asset A（评估锁存，6 条
独立路线/5 图，4 个阻塞分层每层 >=60 帧，另 L2 雨/雾非阻塞诊断各 20–30
帧）与 Asset B（训练扩展，暗背景低光跨 >=2 图约 180–220 帧 + 右土草肩
约 100–140 帧，总约 280–360 帧），并完成双数据集审计、跨集合/排斥泄漏
检查、零骑线帧确认、分层拼图与代理只读目检；随后提交结果文档与送审，
在 Round-4/训练/部署/实车前停下。

冻结输入（相对仓库根）：

- 旧冻结 Pilot-4 预注册与结果（只读依据，原字节不动）：
  - `docs/T16_NATIVE536_P1_PILOT4_PREREG_20261216.md`
    SHA256 `3fc6d482e1151081d7c467646717b77fbd0558ffc5047bb20d905dc94f58aadf`；
  - `docs/T16_NATIVE536_P1_PILOT4_RESULT_20261216.md`
    SHA256 `d02c83e226ddb206983a75855235bc4be061c04c93fd711d1ea4d8180a89b961`；
  - `docs/T16_NATIVE536_P1_PILOT_RESULT_20261215.md`
    SHA256 `b82a89f5c4c7526b09c53b83712496da1908a6ce8d46a886bc4c1edacfb960d6`
    （含 LINE 标注勘误：`italy` 海岸路仅中线为 `LINE=2`，右侧白边线
    落在 `ROAD=1` 内；本次导出报告必须逐路线显式记录该行为）。
- 采集器（scaleup 冻结执行，版本化新脚本；未修改冻结 Pilot 脚本
  `scripts/m5_native536_p1_pilot_collect_v2.py` SHA256
  `c99a652b3d842b8a2cfbab2d49fcae044943eff4213c5130aebb9aac75f69f2b`）：
  - `scripts/m5_native536_p1_scaleup_collect.py`
    SHA256 `99b7497a816643579c3d0146d04095eaaafea892acd8cd1e24bde64091c21521`
    （提交 `be70d19`）。继承全部 Pilot-4 护栏并仅提升批次上限：
    `MAX_CELLS=32`、`MAX_FRAMES_PER_CELL=120`、`MAX_TOTAL_FRAMES=400`；
    支持多段/多起点顺序采集；plan 对锁定 registry target 做 fail-closed
    校验（registry SHA、map/road_id、`drive_in_lane` 与预筛契约一致、阻塞
    格 tod/weather/headlights/quality_mode 一致、非阻塞诊断仅可变化环境
    但 `drive_in_lane` 必须一致、起点 override 必须在目标路上）。
  - 复用的冻结预筛器：`scripts/m5_native536_p1_prescreen.py`
    SHA256 `c9e2a56c939ccc8202cca1d03fc9fc13f2d5452ab796d060fae728dc394aef5b`。
  - 冻结 Registry 构建器：`scripts/m5_native536_p1_exclusion_registry.py`
    SHA256 `dd083be3ea609d3159791808cbf4cf89ce44231ae7399c34d8cc4d1e75cd2841`。
- 清洁导出器（本次冻结执行）：
  - `scripts/m5_native536_p1_scaleup_export.py`
    SHA256 `7ccf663f20c60d0c496ed06f1bfeeff2c0e0dd8ef3ae34b2acce38650e9510ce`
    （提交 `86c4955`）。读取 collector meta，校验 registry/plan/collector
    SHA、cell 状态/环境/车灯/warmup/pose_probe/驾驶状态、逐帧 npz
    对齐标签（palette 解析后与 label 完全一致）、重新计算冻结
    `brightness_metrics`/`evaluate_truth_quality`/`road_truth_quality`，
    仅导出 `eligible=true` 且重算一致的帧；任何矛盾、registry SHA 不符、
    cell 未采满、零 eligible、泄漏或凭证失败均 fail-closed 且不写出目录。
- 冻结排斥登记 v5（10 个已消费集合 13,665 帧记录，unique content/files
  10,771；`reserved_targets.status=locked`、`validation.passed=true`，
  9 个目标）：
  - `logs/experiments/native536_p1/exclusion_registry_v5.json`
    SHA256 `1b910da2a2df5f1e0df2b69b2fa3091cbbd0325b12e718cf3ba079b15e738403`；
  - sidecar `logs/experiments/native536_p1/exclusion_registry_v5.sha256`
    SHA256 `afb46a2b4e80a4d880b78689e3b84c1e19ef27ecb46f6b95bfca55efbf991d01`；
  - 预留目标规格 v5 `logs/experiments/native536_p1/reserved_targets_v5.json`
    SHA256 `2f8f7c82e8e6245769a67ea2d229cbf6e5dd4090bed0de05c7d62564847d9ba8`；
  - 几何扫描平铺 roadnet（构建输入，非数据）：`logs/experiments/native536_p1/scaleup_roadnet_flat/roadnet_<map>.json`。
- 正式新增 4 目标只读预筛证据（**仅 `prescreen_20261216_scaleup_new4_final2/`，
  每图独立进程；4 目标全部全行程 8 步硬门 `gates.ok=true`、`reasons=[]`**）：
  - 统一 probe-spec：`logs/experiments/native536_p1/prescreen_20261216_scaleup_new4_final2/unified_probe_spec.json`
    SHA256 `9f10839e2f6f004ed71a8b48c9565e9391acbccf8ae4d3ba80dfa2f02bc5ddf2`；
  - 合并验证报告：`.../new4_final2/merged_verify/probes_report.json`
    SHA256 `fc922cec53b87a3fc97ebeccaaaa56728b490b6982b276485b3062f80d10489a`
    （`cross_target_validation.passed=true`、`failures=[]`、min distance
    500 m、4 目标齐备）；
  - 最终选择：`.../new4_final2/new4_final_selection.json`
    SHA256 `f4ff0040eecb97e06ea2fcc98d68b37a4a816eeb345def51e61f08571258ef9e`；
  - 新 4 目标预留规格：`.../new4_final2/reserved_targets_new4.json`
    SHA256 `112b62168671e3bcd6d19cbb0087dd78bd8268c1587a169da18d85a2ca80f8c7`；
  - 只读目检 JSON（仅代理只读目检，**`human_line_signoff=false`**）：
    `.../new4_final2/scaleup_prescreen_visual_review.json`
    SHA256 `1150f579892f4e6709c0fc653217dbdbb6a8faa42cc3523621972e8a0b7339ee`；
  - 逐图原始报告：
    - italy `.../unified_parts/italy/probes_report.json`
      SHA256 `cde6d74a191e19580bd77c4f72dae18a9074827244c5cbd8795bca48868e8a0f`；
    - jungle_rock_island `.../unified_parts/jungle_rock_island/probes_report.json`
      SHA256 `2dce981e4e0dd8348ce4b3ab01d5bf4c1f10c29269d6517066895213fd348399`。
  - 新增 4 目标预览 SHA256：
    - Italy 44989 `s5_italy_44989.png`
      `dcc4aa956ee77f5bf9da7b832c9603df7b02ed57bf9b0989b9a4a1b48695f337`；
    - Italy 45079 `s5_italy_45079.png`
      `1ae37bc57846f77bce7da4c28252c5bc0052c4bba323fc494aed3fb14e8a7f2f`；
    - Italy 45057 `s5_italy_45057.png`
      `2719d5054d1b60555af05c25023f232afde0302ecf275d0312884add08fe2bd9`；
    - Jungle 49495 `s5_jungle_49495.png`
      `16e9bbc1398c72116c234c5ac2d1072859d64f615021710fa9e4dec369d3833b`。
  - 预筛硬性事实：
    - Italy 44989：start `16445/-1`，19:30 `sunny_evening`，hl=2，
      lowlight，`drive_in_lane=false`；9 个车道采样 `line_px_lower=0`，
      位移 `[9.28,9.20,9.18,9.16,8.92,8.81,8.96,9.04]`（warmup
      32.96 m），`road_frac=0.377389`、`road_luma_p50=35.701`、
      `bg_luma_p50=3.0/p90=11.185`、车灯增量 25.701。
    - Italy 45079：start `15343/+1`，12:00 `sunny`，hl=0，day，
      `drive_in_lane=false`；9 采样 `line_px_lower=0`，位移约
      9.89–12.93 m（warmup 51.15 m），`road_frac=0.312252`、
      `road_luma_p50=169.9`、`right_band_bg_frac=0.532991`、
      `right_band_bg_rgb_mean=[125.6,123.0,99.3]`。
    - Italy 45057：**锁定 start `22916/+1`**，12:00 `sunny`，hl=0，
      day，`drive_in_lane=false`；9 采样 `line_px_lower=0`，位移
      `[8.38,8.17,8.25,9.10,9.19,8.20,9.07,8.50]`（warmup 34.76 m），
      `road_frac=0.334136`、`right_band_bg_frac=0.424967`。
    - Jungle 49495：start `6522/+1`，19:00 `sunny_evening`，hl=2，
      lowlight，`drive_in_lane=false`；9 采样 `line_px_lower=0`，位移
      `[10.36,10.47,10.43,8.09,8.77,8.86,8.65,9.04]`（warmup 44.2 m），
      `road_frac=0.392777`、`road_luma_p50=30.957`、`bg_luma_p50=0.0/
      p90=6.987`、车灯增量 40.957。
    - 既有 5 目标的冻结全行程预筛证据沿用 Pilot-4
      `prescreen_20261216_pilot4/` 原件（未改动）；本次不重跑/不替换既有
      5 路线。历史探索性失败尝试（含既有工业路 9 目标重检的瞬时采样失败、
      45057 其他起点、49495 中间瞬时失败）仅留在忽略目录，不作为正式
      证据，也不据此改路/改参数。
  - 说明：`role` 仅为“预筛证据存在且代理只读目检与分层名实相符”，
    不构成人工签认。

### 1.1 锁定目标表（来自 v5 registry；采集期不得替换/改起点）

| target id | asset | 分层 | map | road_id | 锁定 start (node/dir) | 折线长 m | center | 同图排斥最小距离 m | `drive_in_lane` |
| --- | --- | --- | --- | ---: | --- | ---: | --- | ---: | --- |
| `A_dappled_tree_shadow` | A | `dappled_tree_shadow` | jungle_rock_island | 49482 | 25199 / +1 | 622.641 | (-523.139, -634.398) | vacuous | false |
| `A_day_clear_concrete` | A | `day_clear_bright_concrete` | hirochi_raceway | 23155 | 1113 / +1 | 814.930 | (-226.170, -94.853) | vacuous | **true** |
| `A_lowlight_dawn_night` | A | `lowlight_dawn_night` | industrial | 30346 | 6547 / +1 | 872.956 | (376.972, -88.284) | vacuous | false |
| `A_right_dirt_shoulder` | A | `right_dirt_shoulder_negative` | small_island | 27782 | 353 / +1 | 1304.603 | (-281.692, -3.867) | vacuous | false |
| `A_lowlight_dawn_night_italy_44989` | A | `lowlight_dawn_night` | italy | 44989 | 16445 / -1 | 625.488 | (304.754, 1703.948) | 647.986 | false |
| `A_right_dirt_shoulder_italy_45079` | A | `right_dirt_shoulder_negative` | italy | 45079 | 15343 / +1 | 540.473 | (1602.903, 1601.408) | 683.776 | false |
| `B_dark_lowlight_train` | B | `dark_background_lowlight_training` | italy | 45157 | 18061 / +1 | 2706.718 | (-1173.336, -1159.372) | 517.741 | **true** |
| `B_dark_lowlight_jungle_49495` | B | `dark_background_lowlight_training` | jungle_rock_island | 49495 | 6522 / +1 | 1920.369 | (309.042, 299.402) | vacuous | false |
| `B_right_dirt_shoulder_italy_45057` | B | `right_dirt_shoulder_negative` | italy | 45057 | **22916 / +1** | 647.768 | (1317.550, 571.334) | 622.456 | false |

- Asset A 共 6 条独立路线、5 张图（industrial、hirochi_raceway、
  small_island、jungle_rock_island、italy×2），满足 `>=6` 路线/`>=4` 图；
  既有 4 条路线保留不变，新增 italy 44989（lowlight）与 italy 45079
  （right shoulder）作为 major strata 第二路线。
- Asset B 共 3 条独立路线、2 张图：暗背景低光在 italy 45157 与 jungle
  49495 覆盖 2 图；右土草肩在 italy 45057（1 图，满足指示的 `>=1–2` 图）。
  全部 9 目标在 v5 registry 中与 10 个已消费集合零 `road_id` 重叠、
  `overlapping_decalroads=[]`、同图位置距离 `>=500 m`（新目标 622.456–
  683.776 m；B45157 517.741 m；无同图排斥集元数据的新图按空集 vacuous），
  且 reserved targets 相互隔离通过（`validation.passed=true`）。
  Antigravity 的早停条件（Asset B 暗背景不足 2 图、右肩覆盖失败）在预筛
  阶段未触发；正式采集若失败仍按 §9 停止。

## 2. 计划冻结与配额（采集前已生成并校验）

全部 9 份冻结 plan 均嵌入 `exclusion_registry_v5.json` 路径与 SHA
`1b910da2…e738403`，已用 scaleup collector 的 `validate_plan_scaleup`
对 v5 registry 全部校验通过；路径相对
`logs/experiments/native536_p1/scaleup_20261216/plans/`：

| 顺序 | plan 文件 | SHA256 | asset | map | cells / 帧数 | 合计 |
| ---: | --- | --- | --- | --- | --- | ---: |
| A1 | `asset_a_industrial_30346_s8.json` | `17383bb546238ede75cbcae63ccef51da32bf3b3e552b0ca6a1e61a24f670454` | A | industrial | `A_lowlight_dawn_night__industrial` 40 | 40 |
| A2 | `asset_a_hirochi_23155_s8.json` | `0b5e655005250c2a614f63db85b772f638713e8afeef5d30596f6d23267a5845` | A | hirochi_raceway | `A_day_clear_concrete__hirochi` 70；`L2_noon_rain__hirochi` 20（非阻塞诊断）；`L2_dawn_fog__hirochi` 20（非阻塞诊断） | 110 |
| A3 | `asset_a_small_27782_s8.json` | `2ff610b26362d65afba8a3bcd15f220a70bc82221b24b86349709a65bfb07ddc` | A | small_island | `A_right_dirt_shoulder__small` 30 | 30 |
| A4 | `asset_a_italy_44989_s8.json` | `2d8db527bc09ec05a75281f99ac8a43fabe2417d59b33f3ebad70a47604d9f1c` | A | italy | `A_lowlight_dawn_night_italy_44989__italy` 30 | 30 |
| A5 | `asset_a_italy_45079_s3.json` | `ca007ea794d4379bcd1b8d8d1b0e989e50ca91ff2d5958f2ad01751ee8e8dfc0` | A | italy | `A_right_dirt_shoulder_italy_45079__italy` 40 | 40 |
| A6 | `asset_a_jungle_49482_s3.json` | `9246d572ed6d6d3e37feff4ba5a4b280dd8e48ecd78911197720c81a01957748` | A | jungle_rock_island | `A_dappled_tree_shadow__jungle` 65 | 65 |
| B1 | `asset_b_italy_45157_s8.json` | `0064ea9b35fd72194fbfe2908597ffafc43f6f2d954129af1f969779fa0f767b` | B | italy | `B_dark_lowlight_train__italy` 110 | 110 |
| B2 | `asset_b_italy_45057_s3.json` | `fb7ab9983ea47e2c552592a27445a4d3e94c1bc766730541d844df35c7ec6d65` | B | italy | `B_right_dirt_shoulder_italy_45057__fwd` 55（起点 override 22925/+1）；`...__rev` 52（22955/-1） | 107 |
| B3 | `asset_b_jungle_49495_s8.json` | `630d747da8f7ac1e5300a28bdae85b6f62b5a0eabf8294318cd99cf9931819ed` | B | jungle_rock_island | `B_dark_lowlight_jungle_49495__jungle` 110 | 110 |

配额口径（以导出后 `eligible=true` 并复核通过的帧数为准）：

- **Asset A 阻塞分层**（每层 >=60 帧）：`lowlight_dawn_night`（请求 40+30=70）、
  `day_clear_bright_concrete`（请求 70）、`right_dirt_shoulder_negative`
  （请求 30+40=70）、`dappled_tree_shadow`（请求 65）。阻塞分层请求合计
  275（目标范围 240–320）。
- **Asset A L2 诊断（非阻塞）**：`diagnostic_rain` 请求 20、
  `diagnostic_fog` 请求 20（各目标 20–30 帧）；报告实际可导出数量，
  不因诊断数量不足触发补采/换路；但 cell 必须采满、导出/审计/凭证/泄漏
  检查必须通过。
- **Asset B 暗背景低光训练**：请求 Italy 45157 110 + Jungle 49495 110 =
  220 帧；导出后要求合计 >=180 帧且 **two maps**（italy 与
  jungle_rock_island）均至少有导出帧（目标范围 180–220 帧）。
- **Asset B 右土草肩训练**：请求 Italy 45057 fwd 55 + rev 52 = 107 帧；
  导出后要求 >=100 帧（目标范围 100–140 帧）。
- Asset B 合计请求 327 帧（目标范围 280–360 帧），导出后合计下限
  180+100=280 帧。任何阻塞配额/覆盖下限未达按 §9 停止，不补采、不换路、
  不重跑、不挑选帧充数；导出仅按冻结资格门导出全部 eligible 帧，不因
  达标后截断。

## 3. 采集执行契约（严格顺序、独立进程）

- 每个进程只处理一张地图、一份冻结 plan、一个独立新输出目录；**严格按
  A1→A2→A3→A4→A5→A6→B1→B2→B3 顺序串行执行，禁止并发游戏实例**。
  输出目录相对仓库根：
  `logs/experiments/native536_p1/scaleup_20261216/asset_a/<A1..A6 名>` 与
  `.../asset_b/<B1..B3 名>`，与冻结的
  `logs/experiments/native536_p1/pilot4_20261216/` 物理隔离；collector
  拒绝覆盖已存在输出目录。
- 统一命令模板（在仓库根执行；每个进程保存独立日志到
  `logs/experiments/native536_p1/scaleup_20261216/logs/<run>.log`）：

```
.venv/Scripts/python.exe scripts/m5_native536_p1_scaleup_collect.py \
  --registry logs/experiments/native536_p1/exclusion_registry_v5.json \
  --registry-sha256 1b910da2a2df5f1e0df2b69b2fa3091cbbd0325b12e718cf3ba079b15e738403 \
  --plan logs/experiments/native536_p1/scaleup_20261216/plans/<plan>.json \
  --out-dir logs/experiments/native536_p1/scaleup_20261216/<asset_a|asset_b>/<run_dir> \
  --runtime tech --warmup-s 8.0 --speed <8.0|3.0> --rate 4.0 \
  --min-dist-m 0.5 --min-heading-deg 2.0
```

- 逐进程参数（速度按冻结 plan/预筛覆盖选择；warmup=8.0、rate=4.0 全部
  相同，位姿去重 `0.5 m / 2°` 全部相同）：

| 顺序 | run_dir | map | plan | `--speed` | 输出目录（相对 asset 根） |
| ---: | --- | --- | --- | ---: | --- |
| A1 | `industrial` | industrial | `asset_a_industrial_30346_s8.json` | 8.0 | `asset_a/industrial` |
| A2 | `hirochi` | hirochi_raceway | `asset_a_hirochi_23155_s8.json` | 8.0 | `asset_a/hirochi` |
| A3 | `small_island` | small_island | `asset_a_small_27782_s8.json` | 8.0 | `asset_a/small_island` |
| A4 | `italy_44989` | italy | `asset_a_italy_44989_s8.json` | 8.0 | `asset_a/italy_44989` |
| A5 | `italy_45079` | italy | `asset_a_italy_45079_s3.json` | 3.0 | `asset_a/italy_45079` |
| A6 | `jungle_49482` | jungle_rock_island | `asset_a_jungle_49482_s3.json` | 3.0 | `asset_a/jungle_49482` |
| B1 | `italy_45157` | italy | `asset_b_italy_45157_s8.json` | 8.0 | `asset_b/italy_45157` |
| B2 | `italy_45057` | italy | `asset_b_italy_45057_s3.json` | 3.0 | `asset_b/italy_45057` |
| B3 | `jungle_49495` | jungle_rock_island | `asset_b_jungle_49495_s8.json` | 8.0 | `asset_b/jungle_49495` |

- **冻结护栏（全部由 scaleup collector 继承执行，不得绕过/放宽）**：
  锁定 registry SHA + reserved target 校验；全行程预筛起点/`drive_in_lane`
  契约；逐 cell 环境（TOD/weather 回读一致）；低光关/开大灯证据
  （`evidence/<cell>/headlight_off/on.npz`）与 `headlights_verified`；
  驻车制动释放与 warmup 位移门（`>=5 m`，实际 `warmup_s=8.0`）；
  驱动状态/挡位/大灯回读；`_pose_probe`；逐帧 `route_road_id_ok`；
  冻结 truth-quality（`road_px>=21600`、`road_luma_p50>=20`、近黑比例、
  低光局部线对比度、`center_straddle_frac<=0.25`、低光 `bg_luma_p50` 与
  车灯验证）；无标线路 `line_px_lower==0` 且 `road_frac>=0.25` 的
  pose/驾驶契约。collector 保存所有非重复采样帧并仅在 meta 标记
  `eligible`；导出时只保留 eligible 并记录 dropped 原因。
- **位姿去重规则（scaleup 冻结 `0.5 m / 2°`）**：逐 cell 顺序采集内，
  仅当新候选与上一保留帧 `delta_pos < 0.5 m` **且**绝对最短航向差
  `< 2°` 时跳过（二者同时满足才算重复）；参数
  `--min-dist-m 0.5 --min-heading-deg 2.0`。跨 cell 不做事后合并/挑选：
  A2 的 day/rain/fog 三 cell 按 Pilot-4 先例共享锁定起点但环境/质量模式
  不同；B2 fwd/rev 为同路段相反方向不同起点 override。跨集合/重复内容
  由 §6 digest 审计与导出文件/图像/标签哈希检查确认零重复。
- 记录并保存每个进程 stdout/stderr 日志；collector 返回码为 0 不代表
  所有 cell 成功，必须解析 meta 的 cell `status=="collected"`、
  `frames_saved==requested.frames`、环境/车灯/warmup/pose_probe 等字段，
  任一失败按 §9 停止。

## 4. 清洁导出契约与 LINE 标注行为记录

导出器：`scripts/m5_native536_p1_scaleup_export.py`
（SHA256 `7ccf663f20c60d0c496ed06f1bfeeff2c0e0dd8ef3ae34b2acce38650e9510ce`）。
正式导出命令（先 A 后 B；输出目录为新目录，不覆盖；带 `--mark-read-only`）：

```
.venv/Scripts/python.exe scripts/m5_native536_p1_scaleup_export.py \
  --asset A --mark-read-only \
  --registry logs/experiments/native536_p1/exclusion_registry_v5.json \
  --registry-sha256 1b910da2a2df5f1e0df2b69b2fa3091cbbd0325b12e718cf3ba079b15e738403 \
  --out-dir logs/m5_seg/curated_p1_asset_a_20261216 \
  --collection logs/experiments/native536_p1/scaleup_20261216/asset_a/industrial \
  --collection logs/experiments/native536_p1/scaleup_20261216/asset_a/hirochi \
  --collection logs/experiments/native536_p1/scaleup_20261216/asset_a/small_island \
  --collection logs/experiments/native536_p1/scaleup_20261216/asset_a/italy_44989 \
  --collection logs/experiments/native536_p1/scaleup_20261216/asset_a/italy_45079 \
  --collection logs/experiments/native536_p1/scaleup_20261216/asset_a/jungle_49482

.venv/Scripts/python.exe scripts/m5_native536_p1_scaleup_export.py \
  --asset B --mark-read-only \
  --registry logs/experiments/native536_p1/exclusion_registry_v5.json \
  --registry-sha256 1b910da2a2df5f1e0df2b69b2fa3091cbbd0325b12e718cf3ba079b15e738403 \
  --out-dir logs/m5_seg/curated_p1_asset_b_20261216 \
  --collection logs/experiments/native536_p1/scaleup_20261216/asset_b/italy_45157 \
  --collection logs/experiments/native536_p1/scaleup_20261216/asset_b/italy_45057 \
  --collection logs/experiments/native536_p1/scaleup_20261216/asset_b/jungle_49495
```

- 导出目录：`logs/m5_seg/curated_p1_asset_a_20261216/`（eval-only）与
  `logs/m5_seg/curated_p1_asset_b_20261216/`（training expansion），各自
  内含每个 collector cell 一个独立只读 run 目录
  `run_<slug(cell)>/frame_000xx.npz` + `meta.json` + `annotation.json`，
  并在根写出不可变 `export_report.json`（导出报告）；导出后文件按
  `--mark-read-only` 置 OS 只读。导出目录与
  `logs/m5_seg/curated_native536_20261211/`、`pilot4_20261216/` 物理隔离，
  不改动任何旧文件/字节。
- Asset A 预期 run 目录名：`run_a_lowlight_dawn_night_industrial`、
  `run_a_day_clear_concrete_hirochi`、`run_l2_noon_rain_hirochi`、
  `run_l2_dawn_fog_hirochi`、`run_a_right_dirt_shoulder_small`、
  `run_a_lowlight_dawn_night_italy_44989_italy`、
  `run_a_right_dirt_shoulder_italy_45079_italy`、
  `run_a_dappled_tree_shadow_jungle`。Asset B 预期：
  `run_b_dark_lowlight_train_italy`、`run_b_right_dirt_shoulder_italy_45057_fwd`、
  `run_b_right_dirt_shoulder_italy_45057_rev`、
  `run_b_dark_lowlight_jungle_49495_jungle`。
- 每 run `annotation.json` 凭证契约：
  - `label_source="engine_verified"`、`truth_contract="v1"`；
  - 六块 `truth_provenance`（generator / asset / run / camera / labels /
    report）：`generator.sha`、`labels.label_sha`、`labels.source_image_sha`
    非空，`report.verified=true`、`report.verifier_version` 非空，
    `labels.channel_valid_area={ROAD:measured, LINE:measured,
    SHOULDER:unknown, ROLE:unknown}`；
  - 顶层 `channels` 同样 `ROAD/LINE=measured`、`SHOULDER/ROLE=unknown`，
    `unknown_reason` 明确记录；
  - 通过 `beamng_autopilot.experiments.credentials.truth_verified` 且
    `folder_road_credential.status=="measured"`；
  - `asset_role/allowed_use/forbidden_uses` 显式写入：Asset A
    `asset_role=asset_a_eval_only_holdout`、`label_usage=evaluation_only`、
    禁止训练/验证/选择/消费前探索评估；Asset B
    `asset_role=asset_b_training_expansion`、
    `label_usage=training_expansion_only`、禁止作为评估/最终留出；
    `human_line_signoff=false`、`visual_review_required=true`。
- 每 run `meta.json` 供 DatasetManifest 分组与位姿使用：
  `schema="native536-p1-scaleup-curated-meta-v1"`、`map_name`（真实
  `session.get_current().level` 采集值）、`map_name_source`、
  `requested_map`、`source_id="p1_scaleup_20261216_<target_id>"`
  （同 target 多 cell 同组，不同 target 不同组）、`asset_role`/`label_usage`、
  `annotation`/palette、逐帧 `path/pos/heading/t_wall/source_frame_index/
  source_file_sha256`，以及采集器/plan/registry/provenance 摘要。
- 导出只复制 `eligible=true` 且重算一致的帧为连续新编号
  `frame_000xx.npz`（保留 `source_frame_index` 与源路径），并记录所有
  dropped 帧及原因；只导出全部 eligible 帧，不做达标后截断或挑选。
  导出前 fail-closed 校验：registry/plan/collector SHA、cell 状态/环境/
  车灯/warmup/pose_probe/驾驶状态、npz label 与 palette 解析 annotation
  完全一致、亮度/真值质量/路面真值规则重算一致、`route_road_id_ok`
  一致、无不可解析/越界路径；导出目录若已存在直接拒绝。
- **逐路线 LINE 标注行为（显式记录）**：导出报告 `routes[target_id].
  line_annotation_behavior` 与每 run `annotation.json.
  line_annotation_behavior`/`route_line_annotation_behavior` 记录：
  - `frames_total`、`frames_with_any_line`、`frames_without_line`、
    `frames_with_lower_line`、`frames_with_left_lower_line`、
    `frames_with_right_lower_line`、`right_lower_line2_detected`；
  - `line_px_full/lower/left_lower/center_lower/right_lower` 各 min/
    median/mean/max/total；`mean_line_lower_x_hist10`；
  - `annotation_line_class_px`：按 live palette 的 line 类名（如
    `SOLID_LINE`/`DASHED_LINE`/`ZEBRA_CROSSING`）统计对齐 annotation 的
    全幅/下半幅/左/中/右像素；`definition` 冻结阈值
    （lower_y_frac=0.55、left_cutoff_x=0.48、center_band=[0.42,0.58]、
    right_cutoff_x=0.58、line class=2）。
  - 该字段是客观 label/palette 事实；**可见右白边线是否被标成 `LINE=2`**
    由 §7 目检 JSON/结果文档按路线记录视觉判定（带预览/拼图 SHA 与
    `human_line_signoff=false`），不得用 `right_lower_line2_detected`
    冒充人工签认；若视觉显示这与 label/契约矛盾按 §9 停止。
- 导出报告写出 `export_report.json`（schema
  `native536-p1-scaleup-export-v1`）：输入 collection/plan/collector SHA、
  每 cell 源/导出/丢弃计数与原因、逐帧源/新索引、`straddle_evidence`
  （`max_center_straddle_frac`、`frames_above_0_25`、冻结门说明）、
  leakage 结果、每路线/每 cell LINE 行为、credential 校验结果；
  `all_checks_passed=true`、`human_line_signoff=false`。任何
  `ExportError`/非零退出均停止送审，不以部分导出继续。

## 5. 跨集合/排斥泄漏与零骑线核验

导出器在写出前按 v5 registry 的 10 个已消费集合记录索引做逐帧检查（写入
`export_report.json.leakage`）：

1. 图像内容 `image_sha`、npz 文件 `file_sha256`、标签 `label_sha` 与 union
   无交集；
2. 同 map `road_id` 无交集（新图无同图排斥记录时按空集 vacuous 记录）；
3. 同 map 有排斥位置记录时，每帧 `pos` 到最近排斥位置欧氏距离
   `>=500 m`；图有排斥元数据但无位置记录时 fail-closed；无同图排斥记录时
   vacuous `distance_ok=true`；本批 Italy 新目标预期最小距离
   >=517.741 m（沿路逐帧校验）；
4. 每帧所属 cell 的 map/road_id 必须匹配锁定 registry target。

任一帧泄漏/不匹配即 `ExportError`，不写 curated 目录。审计 JSON 与结果文档
同时记录每 cell `frames_checked`、`min_distance_to_exclusions_m`、
`road_id_overlap`、`no_same_map_exclusions`、`ok`。
零骑线：collector/导出器逐帧重算冻结 `center_straddle_frac<=0.25`
（`line_px>=300` 时）；导出报告每 cell `straddle_evidence.frames_above_0_25`
必须为 0；结果文档记录全部导出的最大 straddle 与失败数 0。

## 6. 数据集审计、分层拼图与代理只读目检

- 审计脚本：`scripts/m5_seg_dataset_audit.py`
  SHA256 `d04fe04f56fb043ac21c0c8b8a1d954ccb0e575f5fdbabf0f188096e16224269`。
- **Asset B + 既有冻结池联合审计**（显式传入全部 run 目录；既有 val 7
  组按冻结划分指定 `--dev-group`，其余既有 train 与 Asset B 默认 train）：

```
.venv/Scripts/python.exe scripts/m5_seg_dataset_audit.py \
  --runs logs/m5_seg/curated_p1_asset_b_20261216/run_* \
         logs/m5_seg/curated_native536_20261211/train/run_* \
         logs/m5_seg/curated_native536_20261211/val/run_* \
  --dev-group utah/collect_20261211_214151 \
  --dev-group utah/collect_20261211_230442 \
  --dev-group west_coast_usa/collect_20261211_224909 \
  --dev-group west_coast_usa/collect_20261211_231050 \
  --dev-group west_coast_usa/collect_20261211_232232 \
  --dev-group west_coast_usa/collect_20261211_233710 \
  --dev-group west_coast_usa/collect_20261211_234822 \
  --digest-scan \
  --out logs/experiments/native536_p1/scaleup_20261216/audit_asset_b_plus_existing.json
```

- **Asset A 独立审计**：

```
.venv/Scripts/python.exe scripts/m5_seg_dataset_audit.py \
  --runs logs/m5_seg/curated_p1_asset_a_20261216/run_* \
  --digest-scan \
  --out logs/experiments/native536_p1/scaleup_20261216/audit_asset_a.json
```

- 两次审计均必须满足：`verdict: PASS`；`records` 等于导出总帧数、
  `rejected=0`、`bad_road_frames=0`、`group_overlap=0`、
  `content_overlap=0`、`exposure_overlap=0`、`consumed_sets_in_final=[]`、
  digest-scan `n_duplicate_groups=0`（全部唯一）、无 road_truth 失败。
  联合审计总记录数预期为 2558 + Asset B 导出帧数；分 split train/dev
  仅为审计分组（不改变 Asset B training expansion 与 Asset A eval-only
  的用途边界，不构成训练/Round-4 授权）。任何非 PASS/非零退出/重复组/
  泄漏按 §9 停止。
- **分层拼图**：对 Asset A 与 Asset B 导出帧生成只读拼图（RGB + 标签
  overlay，按 asset×stratum×map 分层；每层按帧索引均匀等距最多取 12 帧，
  不足全取；文件放 `logs/experiments/native536_p1/scaleup_20261216/review/
  mosaics/`，记录每张拼图 SHA256 与所用源帧清单）。至少覆盖：
  Asset A lowlight（industrial、italy44989）、day（hirochi）、
  shoulder（small_island、italy45079）、dappled（jungle49482）、
  L2 rain/fog（hirochi）；Asset B dark（italy45157、jungle49495）、
  shoulder（italy45057 fwd/rev 合并）。对拼图做代理只读目检：确认分层
  名实相符（暗背景低光、右土草肩/背景为0、树影、明亮铺装等）、无跨层
  混入（如土路误标 ROAD=1）、右白边线/中线 LINE 标注行为与 §4 记录一致、
  无骑线/异常拼接；逐路线写 `visual_review.json`（schema
  `native536-p1-scaleup-visual-review-v1`，含每张拼图 SHA256、
  reviewer=`project_agent_read_only`、`reviewed_at`、每路线
  `right_white_edge_line_line2` 判定/可见中线/右肩背景/异常、
  **`human_line_signoff=false`**），并写入结果文档。代理目检不替代人工
  LINE 签认。

## 7. 结果文档与送审

- 结果文档：`docs/T16_NATIVE536_P1_SCALEUP_RESULT_20261216.md`（或按
  完成日期命名，但须明确为本次 scaleup 结果），记录：冻结输入/plan/
  registry SHA、9 个进程执行与退出状态、每 cell 源/eligible/dropped 数量、
  Asset A/B 分层配额与覆盖核对、导出 manifest/annotation 路径与 SHA、
  每路线 LINE 标注行为及目检 `right_white_edge_line_line2`、双审计
  verdict/PASS 数值、泄漏/距离/road_id/哈希检查、零骑线证据、拼图 SHA 与
  `visual_review.json`、`human_line_signoff=false`、止损状态与任何偏差
  （偏差仅记录不补救）。
- 提交纪律：结果 docs 与 `docs/INDEX.md`（仅由
  `scripts/m5_docs_index.py --write` 生成）单独提交；每个提交后运行
  `scripts/check_commit_scope.py --last 1`；全验证命令
  `pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/dev_validate.ps1`
  必须 green（验证期间不改仓库文件）。采集前预注册冻结提交后与结果提交后
  各跑一次全验证。完成后将统一总结送 Antigravity 审查，并在 Round-4/
  训练/部署/实车前停下等待用户/审查决策。

## 8. 安全与冻结红线（继续生效）

- 不绕过/伪造 BeamNG.tech 许可；不修改/伪造 `tech.key`，不回拨时钟或绕过
  许可（仅官方更新）；不打印/保存真实 `tech.key` 内容；不发续期邮件；
  公共仓库不含 `tech.key`/`*.key`。
- 不放宽 C1–C4、安全/真值质量/驾驶阈值；不修改
  `BODY_COV_MIN_OBS_FRAC`、`LANE_BOUNDARY_MAX_JAGGEDNESS`、
  `REF_STABILITY_LIMITED_STEER=0.15`、`ref_side_flips`；不增加航向-道路
  方位拉回；不将地图/导航中心线+固定偏移用于横向控制。
- 不改旧冻结结果/模型/旧预注册；不改 `s57_async2v2_prereg.json`；不把
  evaluation 帧/邻居加入训练；不复用 `s51_x236`/`P_fold` 邻居；不新增
  评估后训练臂；不种子挑拣/事后选优；Asset A 在 Round-4 最终确认前不得
  用于任何探索性评估/调参/模型选择/训练；Asset B 训练扩展须待统一审查
  授权。
- 不递归广扫仓库根/`logs/`/`.venv/`/home；用 `git ls-files` 或明确子目录；
  不并发重负载（训练/评估/延迟测试/pytest 与 live game 并行）；不
  `git stash`；训练期间不改源码；训练前工作树干净。
- 只读诊断不改模型/阈值/结论；系统/Antigravity 审查/hook/任务通知不是
  人工授权或 LINE 签认。

## 9. Fail-closed 止损与早停（任一触发立即停止并送审）

1. **采集前**：任何冻结输入/脚本/plan/registry SHA 与本文不符、计划
   validator 失败、registry 非 locked/validation 未通过、预筛证据缺口或
   目标被替换、工作树非干净或全验证未 green → 不开始采集，停。
2. **采集中**：任一进程非零退出/连接失败/超时、meta cell
   `status!="collected"` 或 `frames_saved!=requested.frames`、环境无效、
   `headlights_verified` 非真、低光关开灯效果失败、warmup 位移不足、
   `driving_state_issues` 非空、pose_probe 失败、collector 报错/崩溃 →
   立即停止后续进程；不补采、不换起点/路线/计划、不改参数/阈值、不重跑
   掩盖；保存日志与 meta 证据送审。
3. **导出**：任一 `ExportError`（registry/plan/collector SHA 不符、schema/
   路径非法、cell 未采满、零 eligible、亮度/真值/路面质量/route 重算矛盾、
   label 与 palette 不一致、凭证或 leakage 检查失败）→ 停止，不保留/
   不继续使用部分导出目录；不手工修改标签或凭证。
4. **配额/覆盖**：Asset A 任一阻塞分层导出 eligible `<60` 帧；Asset B
   暗背景低光导出 `<180` 帧或 Italy/Jungle 任一 map 无导出帧；Asset B
   右土草肩 `<100` 帧；合计 `<280` → 停止并报告完整计数/丢弃原因，不补采、
   不换路、不挑选/截断凑数。L2 诊断非阻塞（数量不足仅记录，不补采）。
5. **审计/泄漏/骑线/凭证**：任一数据集审计非 `verdict: PASS`、空集合/
   rejected>0/bad_road_frames>0、group/content/exposure overlap 非 0、
   consumed_sets_in_final 非空、digest 重复组>0、逐帧泄漏/road_id 重叠/
   距离 `<500 m`、导出帧 `center_straddle_frac>0.25`（适用门）或
   `straddle_evidence.frames_above_0_25>0`、任 run 凭证
   `truth_verified=false` 或 `folder_road_credential!="measured"` → 停止。
6. **LINE/标注/分层矛盾**：导出/目检发现标注与契约或渲染事实矛盾
   （例如无标线路出现 LINE=2、`drive_in_lane=true` 路线左侧中线缺失或在
   合法右车道外、土路/非铺装被标成 ROAD=1、右白边线 LINE 标注行为与
   记录/渲染明显矛盾、分层名实不符）→ 立即停止，保存原字节与拼图/预览
   SHA，送 Antigravity/用户决定；不就地改标签、不换路线、不调整预筛或
   阈值。
7. **边界**：即使全部通过也停在统一审查点，送审后等待明确授权才可进入
   Round-4、任何训练（含 Asset B）、部署或实车/在线驾驶。

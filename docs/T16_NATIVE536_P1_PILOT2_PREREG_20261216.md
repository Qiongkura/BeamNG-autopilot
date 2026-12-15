# T16 原生 536×403 P1 Pilot-2 预注册（2026-12-16）

> 状态：**Pilot-2 执行前冻结，只授权小批试采验证替换路线与环境/灯光/
> 标注可得性**。不授权放量采集、不授权资产 A/B 冻结、不授权训练或
> Round-4、不授权部署/实车/在线驾驶；不修改任何旧冻结预注册、
> `pilot_20261215/` 字节内容、模型权重、阈值、评估结论或部署权重
> `fb643d5a…d47e22`。采集后不放宽本文阈值；任何阻塞格不达标如实报告，
> 不换路、不补采凑帧、不把失败帧计入可用帧。

## 1. 依据与冻结输入

本预注册只替换 Pilot-1 中失效的路线选择，沿用同一 P1 提案目标语义与
全部真值质量阈值：

- P1 提案修订（未改动）：`docs/T16_NATIVE536_P1_HOLDOUT_PROPOSAL_20261215.md`
  SHA256 `e769d9abd8e35c68709d84f61817d29eef633604f4884491c2ad27755bca4325`。
- Pilot-1 预注册与结果（未改动，仅作历史依据）：
  `docs/T16_NATIVE536_P1_PILOT_PREREG_20261215.md`、
  `docs/T16_NATIVE536_P1_PILOT_RESULT_20261215.md`；
  `logs/experiments/native536_p1/pilot_20261215/` 与
  `pilot_audit_20261215/` 保持原字节。
- 跨图只读预筛最终选择报告（5 目标全部 5 项硬门通过、跨目标校验通过、
  目检记录在案）：
  `logs/experiments/native536_p1/prescreen_20261215/final_selection_v1.json`
  SHA256 `946e40ba0a09d645908317f19de768401c577f98e62878300a1b52db17409e82`。
  - 合并前逐图原始报告：
    `prescreen_20261215/final_verify_v1/probes_report.json`
    SHA256 `e129043c6bb80a1383b979c1a08c4c586d45f0a7dd604201f92f3b387cd1bddb`。
  - 预筛脚本：`scripts/m5_native536_p1_prescreen.py`
    SHA256 `d2259f422fe3071cb75d0ba1ea7c3579b91cff1c88d72c3657eabe56222c9332`。
  - 目检 JSON（**仅代理只读目检，不构成人工 LINE 签认**）：
    `logs/experiments/native536_p1/prescreen_20261215/final_visual_review_v1.json`
    SHA256 `21373606ead86ee71f946e77239eaa17f7a4d87955d909b9296fad262920f835`。
- 全局排斥登记 v2（新增锁定起点与预筛 SHA；10 个已消费集合 13,665 帧
  记录不变）：
  `logs/experiments/native536_p1/exclusion_registry_v2.json`
  SHA256 `59f901c4c3dd36418eeca69ece5b18dab7facdbbace3514751658e40a93e59fa`
  （sidecar 同目录 `.sha256`）；`reserved_targets.status=locked`、
  `validation.passed=true`、5 个目标。
- 登记构建脚本：`scripts/m5_native536_p1_exclusion_registry.py`
  SHA256 `dd083be3ea609d3159791808cbf4cf89ce44231ae7399c34d8cc4d1e75cd2841`。
- 预留目标规格 v2：`logs/experiments/native536_p1/reserved_targets_v2.json`
  SHA256 `69c622975f312a8b3773c32279db13061941dc0c780f10a2f114d9204ed7abaa`。
- Pilot-2 采集器：`scripts/m5_native536_p1_pilot_collect_v2.py`
  SHA256 `c11f9d876c7ce3ec9d783111d442d7a5bae03033cbb763e36d1c741e8469c930`
  （独立 v2 脚本；不改 Pilot-1 采集器或评估器）。
- Pilot-2 审计器：`scripts/m5_native536_p1_pilot_audit.py`
  SHA256 `f04b0e5238426a98a12d7e77d44c26b613b62c3b7b84e9a7eaa93eb75da62d82`
  （支持 v2 采集 meta 与多 run 合并审计；`collector_sha_matches_file`
  要求采集期间脚本不变）。

### 1.1 锁定路线（来自 `exclusion_registry_v2.json`，不得临时换路）

所有目标属官方新地图（无同图排斥集元数据，`no_same_map_exclusions=true`，
同图排斥距离按空集 vacuous 处理）；`road_id` 与全部 10 个已消费集合零重叠，
所有候选 `DecalRoad` 重叠检查通过（≥10% 节点 <5 m 即拒收），同图目标
之间距离 ≥500 m（jungle 49514 与 49500 为 715.6 m），目标列表由
`reserved_targets_v2.json` 锁定 SHA。

| target id | asset | 分层 | map | road_id | 锁定 start (node/dir) | 折线长 m | center | 最长半径 m |
| --- | --- | --- | --- | ---: | --- | ---: | --- | ---: |
| `A_day_clear_concrete` | A | `day_clear_bright_concrete` | hirochi_raceway | 23155 | 1184 / +1 | 814.93 | (-226.17, -94.853) | 331.565 |
| `A_dappled_tree_shadow` | A | `dappled_tree_shadow` | jungle_rock_island | 49514 | 3371 / +1 | 2041.92 | (173.038, 626.081) | 929.088 |
| `A_lowlight_dawn_night` | A | `lowlight_dawn_night` | industrial | 30348 | 6363 / +1 | 1254.382 | (-59.08, -202.205) | 642.885 |
| `A_right_dirt_shoulder` | A | `right_dirt_shoulder_negative` | small_island | 27782 | 353 / +1 | 1304.603 | (-281.692, -3.867) | 486.336 |
| `B_dark_lowlight_train` | B | `dark_background_lowlight_training` | jungle_rock_island | 49500 | 14873 / +1 | 2426.716 | (33.35, -719.843) | 492.967 |

最终预筛（5 目标均为 `selected=true`，全部硬门通过，跨目标校验
`passed=true`）的冻结证据摘要：

| target id | TOD / weather / hl | road_frac | road_luma_p50 | bg_luma_p50 | line_px | warmup m | 两步位移 m | 车灯增量 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `A_lowlight_dawn_night` | 19:30 / sunny_evening / 2 | 0.406 | 32.416 | 7.987 | 117 | 32.46 | 9.12, 9.00 | 22.886 |
| `A_day_clear_concrete` | 12:00 / sunny / 0 | 0.445 | 131.327 | 131.212 | 572 | 42.16 | 8.77, 8.73 | — |
| `A_right_dirt_shoulder` | 12:00 / sunny / 0 | 0.321 | 158.740 | 166.646 | 0 | 46.19 | 9.20, 8.90 | — |
| `A_dappled_tree_shadow` | 12:00 / sunny / 0 | 0.359 | 110.787 | 51.366 | 0 | 48.16 | 9.07, 8.88 | — |
| `B_dark_lowlight_train` | 19:00 / sunny_evening / 2 | 0.345 | 22.185 | 0.000 | 390 | 58.33 | 9.14, 9.11 | 25.772 |

目检要点（详见 visual review JSON，仅为代理目检）：A_day 为明亮浅灰
混凝土/铺装；A_dappled 明确可见树冠斑驳树影覆盖沥青；A_right 为铺装路
带明显土/草右肩；两个低光目标均为暗背景、车灯开启后路面与中线可见、
off/on 亮度差明显且无地平线眩光带。`L2_noon_rain` / `L2_dawn_fog`
沿用 `A_day_clear_concrete`（hirochi_raceway 23155）作非阻塞诊断。

## 2. Pilot-2 计划（4 个逐图 run，合计 7 格 / 48 帧）

Pilot-2 采集器强制**一个进程/一个 run 只处理同一张地图**（避免跨图脚本
会话残留与握手悬挂）；因此按地图拆分 4 份冻结 plan v2，逐图顺序执行，
最后由审计器多 run 合并。每份 plan 的 registry SHA 均指向
`exclusion_registry_v2.json`（`59f901c4…e59fa`）。

| run / map | plan 路径 | SHA256 | cell | asset | target id | road_id | TOD | weather_preset | 车灯 | 帧数 | 质量模式 | 阻塞性 |
| --- | --- | --- | --- | --- | --- | ---: | --- | --- | ---: | ---: | --- | --- |
| `industrial` | `logs/experiments/native536_p1/pilot2_plan_industrial.json` | `a8b1c025…28896` | `A_lowlight_dawn_night` | A | A_lowlight_dawn_night | 30348 | 19:30 | `sunny_evening` | 2 | 8 | lowlight | 阻塞报告 |
| `hirochi_raceway` | `logs/experiments/native536_p1/pilot2_plan_hirochi_raceway.json` | `7a8e0e03…7af5f0` | `A_day_clear_concrete` | A | A_day_clear_concrete | 23155 | 12:00 | `sunny` | 0 | 8 | day | 阻塞报告 |
| 同上 | 同上 | 同上 | `L2_noon_rain` | L2 | A_day_clear_concrete | 23155 | 12:00 | `rainy` | 0 | 4 | diagnostic | 非阻塞诊断 |
| 同上 | 同上 | 同上 | `L2_dawn_fog` | L2 | A_day_clear_concrete | 23155 | 06:30 | `foggy_morning` | 1 | 4 | diagnostic | 非阻塞诊断 |
| `small_island` | `logs/experiments/native536_p1/pilot2_plan_small_island.json` | `cb7b3b35…ca87aa` | `A_right_dirt_shoulder` | A | A_right_dirt_shoulder | 27782 | 12:00 | `sunny` | 0 | 8 | day | 阻塞报告 |
| `jungle_rock_island` | `logs/experiments/native536_p1/pilot2_plan_jungle_rock_island.json` | `c5697963…94f61b7` | `A_dappled_tree_shadow` | A | A_dappled_tree_shadow | 49514 | 12:00 | `sunny` | 0 | 8 | day | 阻塞报告 |
| 同上 | 同上 | 同上 | `B_dark_lowlight_train` | B | B_dark_lowlight_train | 49500 | 19:00 | `sunny_evening` | 2 | 8 | lowlight | 阻塞报告 |

- 执行命令固定为每图一次独立进程：
  `.venv/Scripts/python.exe scripts/m5_native536_p1_pilot_collect_v2.py
  --registry logs/experiments/native536_p1/exclusion_registry_v2.json
  --registry-sha256 59f901c4c3dd36418eeca69ece5b18dab7facdbbace3514751658e40a93e59fa
  --plan <对应 per-map plan> --out-dir
  logs/experiments/native536_p1/pilot2_20261216/<map>
  --launch --runtime tech --warmup-s 8.0 --speed 8.0 --rate 4.0
  --min-dist-m 8.0`，四图严格顺序执行（不并发重负载）。
- 采集输出目录：`logs/experiments/native536_p1/pilot2_20261216/<map>/`；
  **目录已存在即拒绝运行**；不得覆盖 `pilot_20261215/`。
  每格独立子目录、逐帧 npz + `meta.json`（含 registry/plan/script SHA、
  环境读回、灯光读回、每帧亮度/真值质量、锁定起点、warmup 位移与驱动
  状态读回、低光 off/on 车灯证据）。
- 采集器硬上限不变：≤8 格/run、每格 ≤8 帧、总帧数 ≤64；计划外路线、
  地图不匹配或超限即拒绝。
- 任一路线不可用/检查失败时如实记录状态并报告，不换用未登记道路或
  放宽隔离/质量门。

## 3. 冻结的环境、灯光、驱动与真值质量守卫（不放宽）

### 3.1 环境与车灯

1. 每格先应用并等待 `weather_preset` 动画落定，再设置 `tod`；必须读取
   引擎侧天气预设读回与 `get_tod().timeStr`（与请求差 ≤3 秒）。任一读回
   失败/缺失 → 该格 `env_invalid`，不写帧（L2 非阻塞诊断记跳过，不伪造）。
2. `headlights>=1` 格（`A_lowlight_dawn_night`、`B_dark_lowlight_train`、
   `L2_dawn_fog`）必须 `set_lights(headlights>=1)` 并由 Electrics 读回
   `lowbeam/lights/headlights/highbeam` 任一 ≥1 确认；失败或无法确认
   → **fail-closed**，该格不写低光/雾帧（L2 记跳过）。白天格设置
   `headlights=0` 并记录读回。
3. 相机沿用原生 536×403 `front_main` 标定（1076×806 采集后原生半分辨率
   保存，`prepare_annotation_sample`，引擎 Tech annotation）；不用窗口
   截屏或经典 CV 替代。每帧记录 `road_id_live`，与锁定 `road_id` 不一致
   即 `route_road_id_ok=false`、`eligible=false`。
4. 低光静态取证：teleport 前后与 `set_lights` 后重新施加刹车/驻车制动，
   采集 off/on 两帧并保存 `evidence/<cell>/headlight_{off,on}.npz`；要求
   `road_luma_p50` 增量 `>=2.0`（`HEADLIGHT_MIN_ROAD_LUMA_DELTA`），
   审计器将重算取证 npz 的像素、亮度与 SHA，任何篡改/不一致 fail-closed。

### 3.2 冻结真值质量阈值（pilot 执行前冻结，事后不放宽）

对保存在 536×403 的 RGB 与 engine annotation 标签逐帧计算（luma =
`0.299R+0.587G+0.114B`；road=`label==1`，line=`label==2`，bg=`label==0`）：

- `road_px >= 21600`（536×403 的 10%）；
- `road_luma_p50 >= 20.0`；
- `road_near_black_frac(luma<8) <= 0.50`；
- 若 `line_px >= 300`：要求 `line_luma_p50 >= 18.0` 且
  `line_luma_p50 >= road_luma_p50 + 2.0`（冻结
  `LINE_CHECK_MIN_PX=300`、`LINE_MIN_LUMA_P50=18.0`、
  `LINE_MIN_CONTRAST=2.0`）；
- `quality_mode=lowlight` 额外要求：`bg_luma_p50 <= 120.0` 且
  `headlights_verified == true`，且 off/on 车灯实测增量 `>=2.0`；
- `quality_mode=diagnostic` 只应用前四条，不应用低光 bg/车灯门
  （L2 诊断非阻塞）；
- 任一不满足 → 该帧 `truth_quality.ok=false`、列出原因、`eligible=false`；
  失败帧可留在 pilot 目录作证据，但不得计入资产 A/B 可用帧或正样本。
  每格若全帧不达标，如实报告该格不可得，不补采、不硬凑。

### 3.3 驱动与起步守卫（v2 新增，不放宽）

1. 起步必须使用锁定 `start_node_index` / `start_direction`（来自
   `exclusion_registry_v2.json` 与 prescreen 报告）；采集 meta 起点与锁定
   不一致 → 审计 `start_pose_ok=false`。
2. 先停 AI、关闭 `drive_in_lane` 并施加刹车/驻车制动，再 teleport；配置
   AI 完成后才释放刹车开始 warmup；warmup 固定 `--warmup-s 8.0`，要求
   `warmup_moved_m >= 5.0`，且驾驶中读回 `parkingbrake <= 0.5`、档位不在
   `("", "N", "P", "R")`；否则 `driving_state_issues` 非空、该格状态
   fail-closed（`ai_stalled`/`headlights_unverified` 等），不写“静止帧 0”
   充数。
3. 任何 `driving_state_issues` 非空、`parkingbrake_release` 命令失败、
   `warmup_moved_m < 5.0`、车灯驾驶中读回不验证 → 审计
   `driving_state_ok=false` / `pilot_integrity_pass=false`。

## 4. 审计交付与止损

Pilot-2 采集完成后，在隔离目录生成只读多 run 审计报告（JSON + Markdown）
与拼图：

- 审计命令：
  `.venv/Scripts/python.exe scripts/m5_native536_p1_pilot_audit.py
  --pilot-dir logs/experiments/native536_p1/pilot2_20261216/industrial
  --plan logs/experiments/native536_p1/pilot2_plan_industrial.json
  --pilot-dir logs/experiments/native536_p1/pilot2_20261216/hirochi_raceway
  --plan logs/experiments/native536_p1/pilot2_plan_hirochi_raceway.json
  --pilot-dir logs/experiments/native536_p1/pilot2_20261216/small_island
  --plan logs/experiments/native536_p1/pilot2_plan_small_island.json
  --pilot-dir logs/experiments/native536_p1/pilot2_20261216/jungle_rock_island
  --plan logs/experiments/native536_p1/pilot2_plan_jungle_rock_island.json
  --registry logs/experiments/native536_p1/exclusion_registry_v2.json
  --out-dir logs/experiments/native536_p1/pilot2_audit_20261216/`
  输出 `summary.json`、`summary.md`、跨 run 汇总 `contact_sheet.png` /
  `lowlight_mosaic.png` 与 `runs/<run_id>/` 逐 run 审计。
- 审计复核项：schema/registry/plan/collector/script SHA；逐帧隔离
  （文件/图像哈希与登记 union 零交集、同图 road_id 零交集、同图位置
  距离 ≥500 m 或官方新图空排斥集 vacuous 规则、属于 locked 目标）；
  逐帧重算亮度与 `truth_quality` 与 meta 一致；环境/灯光读回；
  `route_road_id_ok`；锁定起点；warmup 位移、驾驶档位/驻车制动、车灯
  读回；低光 off/on 证据重算与 SHA；`blocking_cells_complete`、
  `blocking_cells_eligible_complete`；多 run 合并要求
  `all_runs_integrity_pass=true` 且 5 个锁定目标均有阻塞 cell
  （`all_reserved_targets_have_blocking_cell=true`）。
- 验收口径：5 个阻塞 cell 全部 8/8 帧保存且 `eligible=true`
  （`blocking_cells_complete=true`、`blocking_cells_eligible_complete=true`、
  `driving_state_ok=true`、`headlight_effect_ok=true`），多 run
  `pilot_integrity_pass=true`、`all_runs_integrity_pass=true`、
  `all_reserved_targets_have_blocking_cell=true`；L2 两格为
  **非阻塞诊断**，按实际帧数/质量如实报告（可为 0，不得伪造）。
- 止损：任何泄漏/哈希碰撞、环境或车灯读回缺失仍写正样本、路线错配、
  超上限、改动冻结产物、锁定起点不一致、warmup/挡位/驻车异常、
  无法确认许可/游戏状态、或工作区不干净时立即停止采集并如实报告；
  在 Antigravity 审阅前不启动放量采集、不冻结数据集、不启动 Round-4、
  不改部署。
- 采集后如有任何 blocking cell 未达 8/8 或有失败帧：保留完整输出作为
  失败证据送审，不补采、不换参数、不重跑掩盖，待 Antigravity 指示。

## 5. 边界声明

本 Pilot-2 只验证替换资产 A/B 路线与低光/暗背景/土肩负例采集可得性、
环境灯光控制、起步驱动状态与标注质量，不构成动态闭环能力或实车能力
声明，不改变 Round-1/Round-2/Round-3 任何结论、C1–C4、
`s57_async2v2_prereg.json`、C2 真值审计基线或技术债基线；不授权训练/
Round-4/放量/部署/资产冻结。所有新产物写入忽略目录
`logs/experiments/native536_p1/`，旧冻结产物字节不改。

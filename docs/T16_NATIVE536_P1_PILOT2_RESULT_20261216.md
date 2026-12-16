# T16 原生 536×403 P1 Pilot-2 结果与止损报告（2026-12-16）

> 状态：**Pilot-2 正式采集 fail-closed 止损**。本报告只记录只读审计/
> 目检结果与工具缺陷，不授权放量、资产冻结、训练、Round-4、部署或实车/
> 在线驾驶；不改变旧冻结预注册、阈值、Pilot-1 产物或任何评估结论。
> 按预注册 §4 止损条款：阻塞格存在失败帧，保留完整输出作为失败证据
> 送审，不补采、不换参数、不重跑掩盖，待 Antigravity 指示。

## 1. 依据与冻结输入

- 预注册原版：
  `docs/T16_NATIVE536_P1_PILOT2_PREREG_20261216.md`
  SHA256 `b51db713a5a5e44dcc98857ab2225f94063d7726c075254156d8a67ce1fbd009`。
- 预注册修订 1：
  `docs/T16_NATIVE536_P1_PILOT2_PREREG_AMEND1_20261216.md`
  SHA256 `10a572e6959257d40a976b2e8f946a38f0a8971a461c73d22a04bd74f5c32336`。
- 预注册修订 2（本次执行依据）：
  `docs/T16_NATIVE536_P1_PILOT2_PREREG_AMEND2_20261216.md`
  （见该文档 SHA 与冻结输入；industrial 目标改为 road 30346 / start
  6547,+1，jungle 49500 起点改为 14623,-1；其余锁定目标不变）。
- 全局排斥登记 v2c：
  `logs/experiments/native536_p1/exclusion_registry_v2c.json`
  SHA256 `f67a6420ec12ea640f805a1398849100d21a71d83c3f1832e34648d46dbe903a`
  （reserved locked / validation passed，10 集合 13,665 帧记录不变）。
- 采集器（未改动，冻结执行）：
  `scripts/m5_native536_p1_pilot_collect_v2.py`
  SHA256 `c11f9d876c7ce3ec9d783111d442d7a5bae03033cbb763e36d1c741e8469c930`。
- 审计器（未改动，冻结执行）：
  `scripts/m5_native536_p1_pilot_audit.py`
  SHA256 `f04b0e5238426a98a12d7e77d44c26b613b62c3b7b84e9a7eaa93eb75da62d82`。

逐图 plan 与 SHA（均锁定 registry v2c）：

| map | plan | SHA256 |
| --- | --- | --- |
| industrial | `logs/experiments/native536_p1/pilot2c_plan_industrial.json` | `9efb97bfb7e0038e3f34f3b7590146083613dec4eb8a3d752900eca06a054928` |
| hirochi_raceway | `logs/experiments/native536_p1/pilot2c_plan_hirochi_raceway.json` | `5e2b4f392187929e960b179f77d2883cbcd1264488ef997dea7bb7911805f72b` |
| small_island | `logs/experiments/native536_p1/pilot2c_plan_small_island.json` | `5169686261932da3d2b10eb2dd80111870cf4d585012e921c172ccb2cba06e14` |
| jungle_rock_island | `logs/experiments/native536_p1/pilot2c_plan_jungle_rock_island.json` | `e36e085f62b8d362c44e02ee67351068cbe0fa7a5e99f79155afc15bf14aa005` |

## 2. 正式 Pilot-2 采集结果（4 图顺序独立进程）

输出目录固定为
`logs/experiments/native536_p1/pilot2_20261216_v3/<map>/`；此前失败目录
`pilot2_20261216/`、`pilot2_20261216_v2/` 字节未改。

| map / run | meta SHA256 | status | saved/req | eligible |
| --- | --- | --- | ---: | ---: |
| industrial | `852d61e9cd1081b383a7295ff82f5a6a038efc0d703025be542f0e5fe09c5566` | collected | 8/8 | 8/8（A_lowlight_dawn_night） |
| hirochi_raceway | `86d949bb6841b1d894db2e0cb4bec74e06a553b1e74c80a132d3fcfa5ce697ca` | collected | 16/16 | 16/16（A_day 8 + L2 rain 4 + L2 fog 4） |
| small_island | `810474568b2733324e91d4870360d6de7e849d4fe196ee49d4e69519e3c58cc0` | collected | 8/8 | 8/8（A_right_dirt_shoulder） |
| jungle_rock_island | `87af432a419025e30906108238ccf67b166daa40458f2740b6427621bb64761f` | collected | 16/16 | 15/16（A_dappled 8/8；B_dark 7/8） |

合计：7 格全部产出帧，保存 **48/48 帧**（计划 7 格 / 48 帧，
阻塞 5 格 + L2 非阻塞诊断 2 格），meta 中 `eligible` 合计 **47/48**。

采集器逐格记录（正式采集 meta，未修改）：
- 所有 7 格环境读回 `valid=true`（industrial 19:30 sunny_evening；
  hirochi 12:00 sunny；L2 12:00 rainy；L2 06:30 foggy_morning/foggy；
  small 12:00 sunny；jungle 12:00 sunny 与 19:00 sunny_evening）。
- 所有 7 格 `driving_state_issues=[]`，warmup 均 >28 m，parkingbrake 释放、
  行驶档位 gear=D，`_pose_probe.ok=true`。
- 所有 48 帧 `route_road_id_ok=true`（industrial 逐帧 30346；hirochi
  23155；small 27782；jungle 49514/49500），锁定起点与 registry 一致。
- 两个低光阻塞格（A_lowlight 30346 19:30 hl2；B_dark 49500 19:00 hl2）
  off/on 车灯证据与 delta 分别为 29.587 / 23.658（≥2.0 冻结阈值）。

### 2.1 真实阻塞失败项（Pilot-2 止损原因）

`B_dark_lowlight_train`（jungle_rock_island；road 49500，
start 14623/-1，19:00 sunny_evening，hl=2）共 8 帧全部保存，但 **frame 0**
`truth_quality.ok=false`，原因 `line_contrast_below_2`：

- `road_luma_p50 = 26.886`；`line_luma_p50 = 23.910`；
  `line_luma_p50 - road_luma_p50 = -2.976 < LINE_MIN_CONTRAST(2.0)`；
  `line_px = 794`、`road_px = 77801`、`road_frac = 0.360176`、
  `road_near_black_frac = 0.2472`、`bg_luma_p50 = 1.587`、headlights verified。
- frame 1–7 truth_quality.ok=true 且 `eligible=true`；因此该阻塞格
  7/8 eligible，**不是 8/8**。
- 按预注册 §3.2/§4：失败帧可留在 pilot 目录作证据，但不得计入资产
  A/B 可用帧；阻塞格未达 8/8、eligible 不完整 → `pilot_integrity_pass`
  必须 fail-closed；不补采/不调整阈值/不改起点/不挑帧充数，按止损报告
  并等待审阅指示。
- 其余 4 个阻塞格均 8/8 eligible（meta 记录）。

## 3. 多 run 审计与同时发现的审计工具缺陷

审计命令按原预注册 §4 执行，输出目录
`logs/experiments/native536_p1/pilot2_audit_20261216_v3/`：

- `summary.json` SHA256
  `bfd44be8d8ce1da5a061c23f810ba037f9cb97b388b8ac545e6e732954562660`；
- `summary.md` SHA256
  `df18b7ce2e3c6510551af8b32bbcde5530055c93d16e028d164c22ee39653fbb`；
- `contact_sheet.png` SHA256
  `e68f6215a4e5bbe41b749856775fb05b7be79596551c7bd3508c206bcd8f9041`；
- `lowlight_mosaic.png` SHA256
  `19f7e478838ce84d0951359622d9ad925f973bc67377bfb503d9a7da068933eb`。

审计输出的完整性检查为（原样记录，不修改审计 JSON）：

- `all_runs_integrity_pass=false`、`pilot_integrity_pass=false`、
  `all_reserved_targets_have_blocking_cell=true`、
  `blocking_cells_complete=true`、`blocking_cells_eligible_complete=false`；
- `schema_ok=true`、`registry_schema_ok=true`、`locked_registry_ok=true`、
  `collector_sha_matches_file=true`、`plan_sha_matches_meta=true`、
  `registry_sha_matches_meta=true`、`label_source_ok=true`、
  `plan_cells_match=true`、`fail_closed_skips_clean=true`、
  `env_readback_ok=true`、`driving_state_ok=true`、`start_pose_ok=true`、
  `headlight_effect_ok=true`、`route_road_id_ok=true`、`isolation_ok=true`；
- `headlights_verified_ok=false`、`truth_recompute_ok=false`；
- 逐 run 审计目录 `runs/industrial`、`runs/hirochi_raceway`、
  `runs/small_island`、`runs/jungle_rock_island` 同时保留。

### 3.1 审计工具缺陷（独立于 B frame 0 的真实数据失败）

只读复核发现审计器存在字段契约缺陷，导致 `headlights_verified_ok`
与 `truth_recompute_ok` 的 false 及 16 个“重算质量失败”属于工具误报：

- `scripts/m5_native536_p1_pilot_collect_v2.py` 在采集循环里计算了
  `hl_ok = headlights_verified(lights_driving, ...)`，但**没有把
  `headlights_verified` 写入 cell meta**；只在最终打印时读取
  `rec.get('headlights_verified')`（实际打印为 `lights=None`）。
- `scripts/m5_native536_p1_pilot_audit.py` 约 428 行与 471 行从 cell meta
  读取 `headlights_verified`，缺失即按 False 处理：重算
  `evaluate_truth_quality` 时对所有 lowlight 帧追加
  `headlights_unverified`，并给出 `headlights_verified_ok=false`；
  48 帧中 16 个 lowlight 帧（industrial 8 + B_dark 8）因此出现
  `truth_recompute_ok=false` 与 `quality_fail=16`。
- 以实际 meta 的 `lights_readback_driving` 逐格只读复核
  `collector.headlights_verified(readback, requested)`：所有 7 格均为
  True（A_lowlight highbeam=1/lights≈2；B_dark highbeam=1/lights≈2；
  L2_dawn_fog lowbeam=1；其余 req=0）。按正确 boolean 重算，48 帧中
  只有 **B frame 0** 一个真实质量失败（`line_contrast_below_2`），
  其余 47 帧质量通过；该结论只用于解释审计误报，不代替修正后的
  冻结审计，也不改变“B 格 7/8 eligible → Pilot-2 止损”的结论。
- 因当前 `collector_v2` / `audit` 均被预注册冻结，未在本次执行中修改
  脚本或伪造审计 JSON；建议由审阅决定修订版本（在采集器保存
  `headlights_verified` 或审计器从 `lights_readback_driving` 计算，并
  增加单测后再生成新版本审计报告）。

## 4. 目检记录（代理只读，不构成人工 LINE 签认）

- `contact_sheet.png` 与 `lowlight_mosaic.png` 已逐格查看：
  - industrial A_lowlight：暗天空/暗灌木背景，车灯照亮无中线铺装沥青路；
    标注绿色 ROAD 区域与亮度直方图正常；符合修订 2 的暗背景低光铺装
    路段目标。
  - hirochi A_day：明亮浅灰沥青/混凝土赛道引道，双黄线清晰，标注与
    亮度直方图正常；L2 雨/雾帧可见雨雾与地面反射/低对比，但属非阻塞
    诊断。
  - small A_right：铺装路与明显右侧干燥土/草肩，标注 ROAD 只覆盖路面；
    右肩负例分层匹配。
  - jungle A_dappled：树冠斑驳树影清晰覆盖路面，标注正常。
  - jungle B_dark：暗森林夜间路、车灯照明与左侧黄色标线可见；frame 0
    位于起步段线/路对比不足（见 §2.1），frame 1–7 线对比通过。
- 所有预览/拼图仅用于路线与分层目检，不是训练/评估帧；不授权任何
  数据集冻结或放量。

## 5. 结论与止损动作

1. **Pilot-2 正式采集 fail-closed 止损**：`B_dark_lowlight_train`
   阻塞格 `frame_00000` 因 `line_contrast_below_2` 不合格，阻塞格
   eligible 7/8，未达到预注册“5 个阻塞格全部 8/8 eligible”的验收；
   `pilot2_20261216_v3/` 与 `pilot2_audit_20261216_v3/` 原样保留，
   不补采、不换起点、不放宽阈值、不重新挑选帧。
2. **审计工具缺陷单独记录**：`collector_v2` 未写 cell meta
   `headlights_verified` 字段、`audit` 读取缺失字段导致低光验证/重算
   误报；该缺陷不改变 B frame 0 的真实质量失败结论，但应在后续版本
   修复并加回归测试，再决定是否重新生成同数据的修订审计。
3. **不进入**：资产 A/B 冻结、放量采集、训练/Round-4、部署、实车/
   在线驾驶；不改变 Round-1/2/3 或 C1–C4 结论、不修改任何旧冻结产物
   或旧预注册。待 Antigravity 审阅后给出下一步指示。

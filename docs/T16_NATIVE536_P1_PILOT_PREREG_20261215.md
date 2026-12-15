# T16 原生 536×403 P1 Pilot 预注册（2026-12-15）

> 状态：**Pilot 执行前冻结，只授权小批试采验证可得性与标注质量**。
> 不授权放量采集、不授权训练/Round-4、不授权资产 A/B 冻结、不授权
> 实车/在线驾驶或部署；不修改任何旧冻结清单、模型、阈值、评估结论或
> 部署权重 `fb643d5a…d47e22`。本预注册在 pilot 采集前提交并记录 SHA，
> 采集后不放宽本文阈值；不达标如实剔除/报告。

## 1. 依据与冻结输入

- P1 提案修订：`docs/T16_NATIVE536_P1_HOLDOUT_PROPOSAL_20261215.md`
  SHA256 `e769d9abd8e35c68709d84f61817d29eef633604f4884491c2ad27755bca4325`。
- 全局排斥登记 JSON
  `logs/experiments/native536_p1/exclusion_registry.json`
  SHA256 `fd830755f42ab1bd645a58678f5400f11b5f6ee179d6dbe2b94838860448ffc3`
  （sidecar 同目录 `.sha256`；10 个已消费集合，13,665 帧记录，
  5 个预留目标全部 `locked`、校验通过）。
- 登记构建脚本 `scripts/m5_native536_p1_exclusion_registry.py`
  SHA256 `4e8acf6e0c8e6444adfc391eae0699680f9b44b5376a21ab90abfcae64f1970e`。
- 预留目标规格 `logs/experiments/native536_p1/reserved_targets_spec.json`
  SHA256 `79aab7523c4c1bf023bb75b0dceb895575310d5d64a1be3b2bfff43f22fe8418`。
- Pilot 计划 `logs/experiments/native536_p1/pilot_plan.json`
  SHA256 `f463a673fd703a3c52183860f41f0d44e4269e2341557b31554ae5125e3554d1`。
- Pilot 采集脚本 `scripts/m5_native536_p1_pilot_collect.py`
  SHA256 `f3ef401f66a2335676546213baa93a941cf0c63002afa0d65a0f3370052c0deb`
  （独立新脚本；不改 `scripts/m5_collect_seg.py` 或评估器）。

### 预留路线（已锁死，不得临时换路）

| target id | asset | 目标分层 | map | road_id | center | bounds | 最长半径 m | 折线长 m | 距排斥集最小 m |
| --- | --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| `A_day_clear_concrete` | A | 白天亮色浅灰/混凝土 | italy | 45075 | (1348.748, 201.726) | [1212.195,-70.365,1611.519,434.055] | 302.618 | 1302.76 | 566.287 |
| `A_dappled_tree_shadow` | A | 斑驳树影 | italy | 45157 | (-1173.336, -1159.372) | [-1693.651,-1496.394,-368.316,-663.216] | 834.193 | 2706.718 | 517.741 |
| `A_lowlight_dawn_night` | A | 夜间/低光 | italy | 45323 | (-264.054, -1781.893) | [-318.308,-1889.941,-171.746,-1663.901] | 123.268 | 680.428 | 1106.247 |
| `A_right_dirt_shoulder` | A | 右侧土肩/草边负例 | italy | 44989 | (304.754, 1703.948) | [200.438,1558.453,366.66,1800.24] | 179.027 | 625.488 | 647.986 |
| `B_dark_lowlight_train` | B | 暗背景低光训练区 | italy | 44990 | (624.255, -1399.53) | [523.358,-1566.275,714.283,-1171.327] | 228.887 | 1344.352 | 544.812 |

所有目标 road_id 与全部 10 个已消费集合零重叠、同图 ≥500 m，A/B 互零重叠
且同图 ≥500 m；采集工具必须读取登记并逐帧复核，登记 SHA 不一致 fail-closed。

## 2. Pilot 采集计划（硬上限 7 格 / 48 帧）

| cell | asset | target id | road_id | TOD | weather_preset | 车灯 | 帧数 | 质量模式 | 阻塞性 |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | --- | --- |
| `A_day_clear_concrete` | A | A_day_clear_concrete | 45075 | 12:00 | `sunny` | 0 | 8 | day | 阻塞报告 |
| `A_dappled_tree_shadow` | A | A_dappled_tree_shadow | 45157 | 12:00 | `sunny` | 0 | 8 | day | 阻塞报告 |
| `A_lowlight_dawn_night` | A | A_lowlight_dawn_night | 45323 | 21:30 | `sunny` | 1 | 8 | lowlight | 阻塞报告 |
| `A_right_dirt_shoulder` | A | A_right_dirt_shoulder | 44989 | 12:00 | `sunny` | 0 | 8 | day | 阻塞报告 |
| `B_dark_lowlight_train` | B | B_dark_lowlight_train | 44990 | 18:30 | `sunny_evening` | 1 | 8 | lowlight | 阻塞报告 |
| `L2_noon_rain` | L2 | A_day_clear_concrete | 45075 | 12:00 | `rainy` | 0 | 4 | diagnostic | 非阻塞诊断 |
| `L2_dawn_fog` | L2 | A_day_clear_concrete | 45075 | 06:30 | `foggy_morning` | 1 | 4 | diagnostic | 非阻塞诊断 |

- 采集输出固定写入 `logs/experiments/native536_p1/pilot_20261215/`；目录已存在
  即拒绝运行；每格独立子目录、逐帧 npz + `meta.json`（含 registry/plan/script
  SHA、环境读回、灯光读回、每帧亮度分布与 `truth_quality`）。
- 采集脚本硬上限：≤8 格、每格 ≤8 帧、总帧数 ≤64；任何计划外路线/超限即拒绝。
- 地形不得随意更换路线：目标路线不可用/检查失败时记录状态并报告，不得换用
  未登记道路或放宽隔离。

## 3. 冻结的灯光、环境与真值质量守卫

### 3.1 环境与车灯

1. 每格先应用并等待 `weather_preset` 动画落定，再设置 `tod`；必须读取引擎侧
   天气预设读回（`extensions.core_weather.getCurrentWeatherPreset` 等于请求值）
   与 `get_tod().timeStr`（与请求差 ≤3 秒）。任一读回失败/缺失 → 该格
   `env_invalid`，不写帧（L2 非阻塞诊断为 `skipped`，不得伪造）。
2. 所有 `headlights>=1` 格（`A_lowlight_dawn_night`、`B_dark_lowlight_train`、
   `L2_dawn_fog`）必须 `set_lights(headlights>=1)` 并通过叠加 Electrics 传感器
   读回 `lowbeam/lights/headlights/highbeam` 任一 ≥1 确认；命令失败或读回
   无法确认 → **fail-closed**，该格不采集任何低光帧（L2 非阻塞格记跳过）。
   灯光命令与读回数组逐格留档；其余白天格设置 `headlights=0` 并记录读回。
3. 采集相机沿用原生 536×403 `front_main` 标定（1076×806 采集后原生半分辨率
   保存，`prepare_annotation_sample`，引擎 Tech annotation）；不得用窗口截屏
   或经典 CV 替代。每帧记录 `road_id_live`，与预留 `road_id` 不一致即标
   `route_road_id_ok=false`、`eligible=false`。

### 3.2 冻结真值质量阈值（pilot 执行前冻结，事后不放宽）

对保存在 536×403 的 RGB 与 engine annotation 标签逐帧计算（luma =
`0.299R+0.587G+0.114B`；road=`label==1`，line=`label==2`，bg=`label==0`）：

- `road_px >= 21600`（536×403 的 10%）；
- `road_luma_p50 >= 20.0`；
- `road_near_black_frac(luma<8) <= 0.50`；
- 若 `line_px >= 300`：要求 `line_luma_p50 >= 18.0` 且
  `line_luma_p50 >= road_luma_p50 + 2.0`；
- `quality_mode=lowlight` 额外要求：`bg_luma_p50 <= 120.0` 且
  `headlights_verified == true`；
- `quality_mode=diagnostic` 只应用前四条，不应用低光 bg/车灯门（L2 诊断非阻塞）；
- 任一项不满足 → 该帧 `truth_quality.ok=false`、列出原因、
  `eligible=false`；帧可留在 pilot 目录作为失败证据，但**不得计入资产 A/B
  可用帧或正样本**。每格若全部帧不达标，如实报告该格不可得，不补采、不硬凑。

## 4. 审计交付与止损

Pilot 采集完成后，在隔离目录生成只读审计报告（JSON + Markdown）与拼图：

1. 登记泄漏复核：逐帧 `file_sha256/image_sha` 与登记 union 零交集、同图
   `road_id` 零交集、同图位置距全部排斥帧 ≥500 m、路线属于 locked 目标；
2. 环境/灯光/路线/标签凭证复核：逐格核验 plan 与 meta 的 SHA、天气/TOD/车灯
   读回、`route_road_id_ok`、`label_source=beamng_tech_annotation`；
3. 逐帧亮度分布、每格通过/失败/UNKNOWN 计数与原因，明确区分 `eligible`
   与 `truth_quality=fail`；给出低光/暗背景可得性与可视真值质量统计；
4. 低光与各条件拼图：原图 + 标签叠加 + 亮度直方图（L2 雨/雾另列，不阻塞）；
   代理目检仅作 pilot 证据，不冒充人工签认；
5. 报告记录采集脚本/计划/登记/输出 `meta.json` SHA 与环境版本，后附
   “pilot 局限与未决项”。

止损：任何泄漏/哈希碰撞、环境或车灯读回缺失仍写低光正样本、路线错配、
超上限、改动冻结产物、无法确认许可/游戏状态、或工作区不干净时立即停止采集
并如实报告；pilot 报告提交审阅前不启动放量采集、不冻结新数据集、不启动
Round-4、不部署。

## 5. 边界声明

本 pilot 只验证资产 A/B 路线与低光/暗背景/土肩负例采集可得性、环境灯光
控制和标注质量，不构成动态闭环能力或实车能力声明，也不改变 Round-1/
Round-2/Round-3 任何结论、C1–C4、`s57_async2v2_prereg.json` 或技术债基线。

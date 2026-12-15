# 原生 536×403 P1 Pilot 采集合规审计结果（2026-12-15）

> 状态：**只读 pilot 执行/审计结果；不构成晋级、资产冻结、放量采集、
> 训练/Round-4、部署或实车能力依据**。按冻结预注册
> `docs/T16_NATIVE536_P1_PILOT_PREREG_20261215.md`（SHA256
> `b1a529db4ebe2d056b8cdc51bb745ba674eed266c16e13ef76016b21405d5f82`）
> 完成 7 格 / 48 帧计划的小批 pilot 采集，并在隔离目录
> `logs/experiments/native536_p1/pilot_audit_20261215/` 生成只读审计报告
> 与拼图。结果如实报告：**7 格中仅 3 格产出帧（共 10 帧，全部
> `eligible=true`）；4 个阻塞性单元格未达计划帧数
> （`blocking_cells_complete=false`、`pilot_integrity_pass=false`）**。
> 未修改任何冻结清单、模型、阈值、评估结论或部署权重
> `fb643d5a…d47e22`；本文在送审前不启动放量采集/训练/部署。

## 1. 结论摘要

- 采集计划 7 格 / 48 帧，实际保存 **10 帧 / 3 格**，审计逐帧重算
  `truth_quality` 全部通过（`frames_eligible=10`、`frames_quality_fail=0`），
  环境/车灯/路线/标签/隔离/哈希重算均通过；但
  **`blocking_cells_complete=false`**：`A_day_clear_concrete` 0/8、
  `B_dark_lowlight_train` 0/8、`A_lowlight_dawn_night` 1/8、
  `A_right_dirt_shoulder` 1/8；L2 两格均 0/4（非阻塞诊断）。
- `A_dappled_tree_shadow`（road 45157）8/8 全部 `eligible`：road 亮度
  p50 110.726–187.299、bg p50 87.514–156.689、road_px 59,717–65,519、
  line_px 2,029–2,168，label 真值与重算一致。
- 低光/暗背景仅取得 **1 帧**可用证据：`A_lowlight_dawn_night`（road 45323，
  21:30，headlights=1 且 Electrics 读回确认）frame 0：
  `road_luma_p50=56.736`、`bg_luma_p50=45.967`、`road_px=65008`、
  `road_near_black_frac=0.0`、`line_px=0`，`truth_quality.ok=true`。
  该格仅采到 1/8 帧；`B_dark_lowlight_train` 未采到帧，因此
  **资产 B 暗背景低光训练区在该锁定路线上不可得**。
- 根因证据（审计口径内）：`A_day_clear_concrete` 与 `B_dark_lowlight_train`
  的锁定中心节点 `pose_probe` 均 `road_frac=0.0`，相机 annotation 无路面
  像素；补充只读相机探针（非 pilot 数据帧）显示两处为砂石/土路面，
  annotation label 直方图 `{0: 216008}`（全 background）。`L2_noon_rain`
  与 `L2_dawn_fog` 使用 `A_day_clear_concrete` 同路线，因此同样无法产帧。
- `A_lowlight_dawn_night` 与 `A_right_dirt_shoulder` 探针通过并产出首帧后，
  warmup 位移约 0 m、48 次尝试均未满足 ≥8 m 位移门，状态
  `partial_1_of_8`；这是该路段上游戏内 `span + drive_in_lane` 的驱动停滞，
  不是阈值失败（已保存首帧质量均通过）。
- 冻结权重 `logs/m5_seg/seg_model/best.pt` SHA256
  `fb643d5af3d5967e61a623df9265344567ea933fa0b89c1635307dc463d47e22` 与
  评估器 `scripts/m5_native536_3seed_eval.py` SHA256
  `da52666864631d82531cd4cf54fbb829a7c44840f99a7c479ec3633b7c168f09`
  前后未变；游戏进程已清理，无残留。

## 2. 输入与 provenance

- 提案修订：`docs/T16_NATIVE536_P1_HOLDOUT_PROPOSAL_20261215.md`
  SHA256 `e769d9abd8e35c68709d84f61817d29eef633604f4884491c2ad27755bca4325`。
- Pilot 预注册：`docs/T16_NATIVE536_P1_PILOT_PREREG_20261215.md`
  SHA256 `b1a529db4ebe2d056b8cdc51bb745ba674eed266c16e13ef76016b21405d5f82`。
- 全局排斥登记：`logs/experiments/native536_p1/exclusion_registry.json`
  SHA256 `fd830755f42ab1bd645a58678f5400f11b5f6ee179d6dbe2b94838860448ffc3`
  （登记构建脚本 SHA256
  `4e8acf6e0c8e6444adfc391eae0699680f9b44b5376a21ab90abfcae64f1970e`，
  5 个预留目标 `locked`）。
- 预留目标规格：`logs/experiments/native536_p1/reserved_targets_spec.json`
  SHA256 `79aab7523c4c1bf023bb75b0dceb895575310d5d64a1be3b2bfff43f22fe8418`。
- Pilot 计划：`logs/experiments/native536_p1/pilot_plan.json`
  SHA256 `f463a673fd703a3c52183860f41f0d44e4269e2341557b31554ae5125e3554d1`。
- Pilot 采集脚本：`scripts/m5_native536_p1_pilot_collect.py`
  SHA256 `f3ef401f66a2335676546213baa93a941cf0c63002afa0d65a0f3370052c0deb`
  （未改动；独立脚本，未改 `scripts/m5_collect_seg.py`）。
- 审计脚本：`scripts/m5_native536_p1_pilot_audit.py`（commit `e4e5674`）
  SHA256 `480cfb35f14fe11a91a86b6d078311e52732dce8fcec6f2459a9457341ab37dc`。
- Pilot 输出：`logs/experiments/native536_p1/pilot_20261215/`，
  `meta.json` SHA256
  `22c5c8f20340aaa958bb8bc69fb3e6e91fe0afa3a5dde1d540797fceb9cb35d6`；
  `created_at_utc` 所在会话 map=`italy`，session map source 已由采集脚本
  核对；游戏 `BeamNG.tech.v0.38.5.0`、`beamngpy 1.35.1`；annotation
  `label_source=beamng_tech_annotation`、palette
  `beamng_get_annotations_v1`（`beamng_get_annotations`）。
- 审计输出（`logs/experiments/native536_p1/pilot_audit_20261215/`）：
  - `summary.json` SHA256
    `f735d7974f77e9c58a5eae1f9cb2204529b23596aa45e6d2eb669a5d59b37454`；
  - `summary.md` SHA256
    `b361a5bb1f73368b1002642f0747e3bac3ab6f3b835d14d2da737d6eec43e12e`；
  - `contact_sheet.png` SHA256
    `ed785c3bf18bf12a41b9a5de1cb6e98bee2f3c91cab802959b00af9eb564d7c4`；
  - `lowlight_mosaic.png` SHA256
    `208c6fb850a64ffe4acf0e47c6088fb148112d0246b6eb63930e10ae11a4cffc`。

补充只读相机探针（**非正式 pilot 帧，不计入任何数据集/统计**，仅用于解释
`pose_probe` `road_frac=0`）：

- `logs/experiments/native536_p1/debug_one.log` SHA256
  `c35078a71b4eda341a037a2a4db071d3a2fd24ccbe13a26987a57bb823f5923a`；
  `logs/experiments/native536_p1/preview/A_day_clear_concrete_dbg_colour.png`
  SHA256 `9f38f04e6142bb7f4417628838c63e9ab9d04b2cdef2f4fdb1b8fa1b10edc936`。
- `logs/experiments/native536_p1/debug_one_B.log` SHA256
  `8f33519c96def39f63c3e67ae6fd8ec3bf88ae654fa431beb9f59f1e1507462e`；
  `logs/experiments/native536_p1/preview/B_dark_lowlight_train_dbg_colour.png`
  SHA256 `e8d9b24caa631b0f82b69aec93c671ad00b620b97bd5e36602e03824b13438ab`。

## 3. 逐格执行结果（7 格）

| cell | asset | target / road_id | status | saved | eligible | quality_fail | env（weather / TOD 读回） | 车灯请求/验证 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| `A_day_clear_concrete` | A | A_day_clear_concrete / 45075 | `pose_probe_failed` | 0 | 0 | 0 | sunny / 12:00:00 | 0 / True |
| `A_dappled_tree_shadow` | A | A_dappled_tree_shadow / 45157 | `collected` | 8 | 8 | 0 | sunny / 12:00:00 | 0 / True |
| `A_lowlight_dawn_night` | A | A_lowlight_dawn_night / 45323 | `partial_1_of_8` | 1 | 1 | 0 | sunny / 21:30:00 | 1 / True |
| `A_right_dirt_shoulder` | A | A_right_dirt_shoulder / 44989 | `partial_1_of_8` | 1 | 1 | 0 | sunny / 12:00:00 | 0 / True |
| `B_dark_lowlight_train` | B | B_dark_lowlight_train / 44990 | `pose_probe_failed` | 0 | 0 | 0 | sunny_evening / 18:30:00 | 1 / True |
| `L2_noon_rain` | L2 | A_day_clear_concrete / 45075 | `pose_probe_failed` | 0 | 0 | 0 | rainy / 12:00:00 | 0 / True |
| `L2_dawn_fog` | L2 | A_day_clear_concrete / 45075 | `pose_probe_failed` | 0 | 0 | 0 | foggy_morning / 06:29:59 | 1 / True |

- 所有 7 格环境读回 `valid=true`：天气 preset 精确匹配；TOD 与请求差
  ≤3 s（`L2_dawn_fog` 06:29:59 对 06:30:00）。
- 三个 `headlights>=1` 格（`A_lowlight_dawn_night`、
  `B_dark_lowlight_train`、`L2_dawn_fog`）Electrics 读回
  `headlights=1.0`、`lowbeam=1.0`、`highbeam=0.0`、`lights≈0.9856`；
  白天格请求 0 且读回 0。灯光命令失败/未验证时写帧的 fail-closed
  条件未触发（保存帧数仍受路线/探针/位移限制）。
- `A_lowlight_dawn_night`、`A_right_dirt_shoulder`、`L2_noon_rain`、
  `L2_dawn_fog` 探针记录分别为：`road_frac=0.3009/0.3708/0.0/0.0`，
  `line_px=0/0/0/0`；两格前者允许无标线铺装路探针（`allow_no_line`）
  通过，后两者因 `road_frac<0.25` 失败。
- `A_day_clear_concrete` warmup 记录位移 6.95 m 但探针
  `road_frac=0.0`；`B_dark_lowlight_train`、`L2_*` warmup 位移 0.0 m。
- `A_lowlight_dawn_night` 与 `A_right_dirt_shoulder` 的 warmup 位移
  0.01/0.0 m，随后 48 次尝试均无 ≥8 m 位移，落盘首帧后达到尝试上限。

## 4. 逐帧真值质量与暗背景实证

逐帧重新读取 npz 的 `colour`（536×403×3）与 `label`（536×403），按冻结
公式重算亮度分布与 `truth_quality`；**10/10 与 meta 一致，全部通过**
（`truth_recompute_ok=true`、`frames_quality_fail=0`；标签来源逐帧均为
`beamng_tech_annotation`）。

### 4.1 汇总

| cell | frames | road_px | road_luma_p50 | bg_luma_p50 | road_near_black_frac | line_px | line_luma_p50 |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| `A_dappled_tree_shadow` | 8 | 59,717–65,519 | 110.726–187.299（median 176.536） | 87.514–156.689 | 0.0 | 2,029–2,168 | 179.879–223.0 |
| `A_lowlight_dawn_night` | 1（frame 0） | 65,008 | **56.736** | **45.967** | 0.0 | 0 | —（无标线） |
| `A_right_dirt_shoulder` | 1（frame 0） | 80,090 | 187.957 | 164.760 | 0.0 | 0 | —（无标线） |

- 逐帧原始亮度（含 p10/p90、road_frac、bg/line p10/p90）在
  `summary.json` 的 `frames[].brightness_recomputed`；
- 冻结阈值检查：
  - day 帧：`road_px>=21600`、`road_luma_p50>=20`、
    `road_near_black_frac<=0.50`、无标线时 line 门跳过，9 帧全部通过；
  - lowlight 帧（`A_lowlight_dawn_night` frame 0）：额外
    `bg_luma_p50<=120`（45.967）且 `headlights_verified=true`，通过；
  - `L2_*` 无保存帧，无诊断统计。

### 4.2 目检产物

- `logs/experiments/native536_p1/pilot_audit_20261215/contact_sheet.png`
  含全部 3 个有帧标段各最多 2 帧的“原图 + 标签叠加 + 亮度直方图”
  （A_dappled f0/f1、A_lowlight f0、A_right_dirt f0）。
- `logs/experiments/native536_p1/pilot_audit_20261215/lowlight_mosaic.png`
  含当前唯一低光可用帧 `A_lowlight_dawn_night f0` 的原图 + 标签叠加 +
  亮度直方图（road p50=56.736、bg p50=45.967、line_px=0）。
- 目检观察（送审复核后更正，详见 §8 勘误）：A_dappled 帧实际是强光海岸
  柏油路（仅 f4 有局部阴影），不是树影分层；A_lowlight 帧实际是带车辙的
  土路/砂石路，只是引擎材质标注把它涂成 `ROAD=1`，严禁混入铺装路面
  评估/训练集，且 21:30 海面地平线出现过曝亮带；A_right_dirt 帧为无标线
  铺装路面，右侧为岩壁/草边，未见明显土肩，因此该格“右侧土肩负例”分层
  证据不足。
- 以上为代理只读目检，**不构成人工 LINE 签认**。

## 5. 隔离、路线与完整性复核

- `checks`：`schema_ok=true`、`registry_sha_matches_meta=true`、
  `plan_sha_matches_meta=true`、`collector_sha_matches_file=true`、
  `label_source_ok=true`、`plan_cells_match=true`、
  `fail_closed_skips_clean=true`、`env_readback_ok=true`、
  `headlights_verified_ok=true`、`route_road_id_ok=true`、
  `isolation_ok=true`、`truth_recompute_ok=true`；
  **`blocking_cells_complete=false`、`pilot_integrity_pass=false`**。
- 逐帧隔离复核（对 10 个保存帧）：
  - `content_hash_collision=false`、`file_hash_collision=false`（与登记
    union 零交集）；
  - 同图 `road_id_overlap=false`（road_id_live 45157/45323/44989 与登记
    10 个已消费集合零重叠）；
  - 同图位置距全部排斥位置最小值：A_dappled 1,385.433–1,450.602 m、
    A_lowlight 1,202.711 m、A_right_dirt 675.072 m（均 ≥500 m）；
  - `matches_reserved_target=true`（均属于 locked 预留目标）。
- 每帧 `road_id_live` 均等于 plan/target `road_id`，`route_road_id_ok=true`；
  `A_day_clear_concrete`、`B_dark_lowlight_train`、`L2_*` 未写任何帧
  （失败/跳过帧保留为空目录，不伪造）。
- 补充路线元数据发现（来自只读 roadnet 快照，不影响本次审计通过项）：
  road 45075 与 road 44933 的节点高度/坐标高度重合（45075 的 364 个节点
  中 321 个距 44933 节点 <2 m，z 差中位数约 0），合并路网时可能造成
  `_road_id_at` 归属歧义；后续重选目标时应避免重叠 DecalRoad ID。

## 6. 失败、局限与未决项

1. **资产 A 白天浅灰/混凝土目标不可得**：`A_day_clear_concrete`
   （road 45075）中心节点探针 `road_frac=0.0`（warmup 移动 6.95 m 后），
   无路面 annotation；补充只读相机探针显示为砂石/土路、annotation
   全 background。该目标层未取得帧。
2. **资产 B 暗背景低光训练目标不可得**：`B_dark_lowlight_train`
   （road 44990）中心节点 warmup 位移 0、探针 `road_frac=0.0`；
   补充只读相机探针同样显示砂石/土路、annotation 全 background。
   因此资产 B 在本锁定路线上没有可用帧，不能据此建立 B 训练区。
3. **L2 雨/雾诊断全部未取得**：两格沿用 `A_day_clear_concrete` 路线
   （road 45075），因此被同一无 annotation 路面阻断；环境/灯光控制本身
   读回正常（rainy 12:00、foggy_morning 06:29:59、车灯确认），但无帧
   可供诊断，按预注册非阻塞如实记 0/4。
4. **部分采集与低光样本量**：`A_lowlight_dawn_night` 仅 1/8 帧，
   `A_right_dirt_shoulder` 仅 1/8 帧；两格首帧均合格，但游戏内
   `span+drive_in_lane` 起步后未能持续行驶（warmup ≈0 m、48 次尝试无
   ≥8 m 位移）。因此目前暗背景路面亮度只有 1 帧实证，不能作为多样性
   统计或资产 A 低光冻结集。
5. **路线目标选择缺陷**：预注册目标仅按 roadnet 长度/隔离距离选择，
   未预先校验“路面材质是否落入引擎 annotation road 类、是否铺装可通行、
   是否有重叠 DecalRoad ID”。Pilot 证明这会把砂石/无标注道路选成
   目标，并可能选到 AI `span` 停滞路段。
6. **建议送审的下一步（未执行）**：
   - 由 Antigravity 决定是否接受“目标路线重选”并另立预注册：在保留
     全局排斥登记与 ≥500 m/零 road_id 重叠规则的前提下，对候选路线做
     只读预筛（annotation road 类像素/铺装材质、无重叠 road ID、
     可驱动性/持续位移验证、必要时按道路实际分层命名目标）；
   - 在获批前不换路、不放宽任何阈值、不补采凑帧、不把本次 10 帧并入
     任何训练/评估集、不启动 Round-4/部署；
   - 本次 pilot 审计与低光拼图已可供审阅，若需正式资产 A/B 冻结，
     需先完成上述路线修订与重新 pilot（含 B 暗背景与 L2 诊断、
     至少满足每格计划帧数）。

## 7. 边界声明

本 pilot 与审计只验证小批路线/环境/灯光/亮度/真值质量可得性；
不构成动态闭环或实车能力声明，不改变 Round-1/Round-2/Round-3 任何结论、
C1–C4、`s57_async2v2_prereg.json`、C2 真值审计基线或技术债基线。
未修改任何旧冻结评估器、模型权重、数据集清单或部署产物；所有新产物均在
忽略目录 `logs/experiments/native536_p1/` 内。到此处停止并送审，等待
Antigravity 指示后再决定后续路线修订或正式 P1 采集。

## 8. 送审复核勘误（2026-12-15，不改动已归档 pilot 数据）

Antigravity 对本结果与拼图复核后追加以下勘误，均不改变已归档
`pilot_20261215/` 的字节内容与审计数值：

1. `A_lowlight_dawn_night`（road `45323`）唯一帧目检实为**带车辙的土路/
   砂石路**，BeamNG `italy` 的材质 annotation 把它误标为 `ROAD=1`；
   21:30 `sunny` 下海面地平线出现异常高亮带（`bg_luma_p90=213.5`），
   路面未见明显车灯光锥。按项目驾驶约束，**土路误标 `ROAD=1` 严禁混入
   铺装路面评估/训练集**；该 1 帧仅作为失败 pilot 证据归档，不得作为
   低光铺装资产使用。
2. `A_dappled_tree_shadow`（road `45157`）8 帧中 7 帧为无树影的强光海岸
   柏油路（`road_luma_p50=173–187`），仅 f4 有局部阴影（`110.7`）；
   名实不符。该道路本身铺装可行驶，若未来复用只能改归 `A_day_clear`，
   不能冒充树影层，且需在 Pilot-2 重新正式采集。另：`italy` 海岸路仅
   中线标为 `LINE=2`，右侧白边线落在 `ROAD=1` 内，标线口径需在预筛/
   新预注册中单独确认。
3. C2 结果留档补充（供未来 C2 v2 预注册参考，不改 C2 审计数值）：
   `DecalRoad` 右缘略收在白边线内侧，四模型在窄带帧均有
   `paved_outside=344–370`，未来 C2 预算不能把 `paved_outside` 设为
   接近 0；C2 overlay 取证图写出时未做 RGB→BGR 转换，仅影响取证图偏色，
   不影响 `T_i` 几何或任何数值。
4. 本勘误之后按 Antigravity 指示先修复审计直方图坐标轴、采集器静止起步
   与 registry 重叠 `DecalRoad` 检查，再执行跨图只读路线预筛；在新
   `exclusion_registry_v2` 与 Pilot-2 预注册冻结前不进入任何放量/训练/
   Round-4/部署。

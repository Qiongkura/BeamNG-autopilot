# T16 原生 536×403 P1 Scaleup 预注册修订 1（2026-12-17）

> 状态：**正式采集完成、首次清洁导出在写出目录前被拒绝后，按审查裁定冻结的
> 导出前预注册修订**。本修订只登记 `road_truth_quality`（rtq）逐帧过滤语义、
> `<= 5%` 单 cell eligible 坏帧率硬护栏、`sky_checked` 硬阻断、配额核验与
> 修订后导出器 SHA；**不放宽**任何冻结阈值（`ROAD_CHECKER_FRAC=0.40` 保持
> 不变），不修改原始采集目录任何字节，不手删帧，不补采、不换路、不重跑、
> 不挑选/截断帧，不手工修改标签或凭证。任何新的真实数据/质量/导出/配额/
> 审计/LINE 矛盾仍按原预注册 §9 fail-closed 立即停止送审。
> 原预注册 `docs/T16_NATIVE536_P1_SCALEUP_PREREG_20261216.md`
> SHA256 `f47c28d372c81fad52edacaf599f5e4d73e66a5edbed428c1a329ebee44853e5`
> （提交 `b1afe60`）原字节不动；冲突处以本修订为准，未提及处原预注册继续有效。
> 本修订不授权训练（含 Asset B 训练扩展）、Round-4、部署或实车/在线驾驶；
> 代理只读目检仍不构成人工 LINE 签认（`human_line_signoff=false`）。

## A1. 触发事实与冻结证据

9 个正式采集进程（12 个 cell、642 个已保存源帧、600 个 collector
`eligible=true` 帧、42 个 collector `eligible=false` 帧）已按原预注册完成，
原始采集目录 `logs/experiments/native536_p1/scaleup_20261216/` 保持原样。

按原预注册 §4 运行首次 Asset A 清洁导出时，原冻结导出器
`scripts/m5_native536_p1_scaleup_export.py` SHA256
`7ccf663f20c60d0c496ed06f1bfeeff2c0e0dd8ef3ae34b2acce38650e9510ce`
（提交 `86c4955`）在写出任何目录前 fail-closed 拒绝，日志：
`logs/experiments/native536_p1/scaleup_20261216/logs/export_asset_a.log`
SHA256 `262722d1c062117807f16b90d568e494241329d1499785cfb4643ed44de15787`。

事后只读取证扫描（原始采集目录与 curated 目录均未写入/修改）：
`logs/experiments/native536_p1/scaleup_20261216/logs/export_blocker_scan_20261217.json`
SHA256 `65b6397f51b99a5a7a3e433345594f4c6a5a222825b19f34fb6f8c564b33d191`。
扫描按导出器相同口径（meta 的 `palette_version` + `annotation_classes`
解析对齐 `annotation`）对全部 642 源帧重算 `road_truth_quality`，全部事实：

- **Asset A**：315 源帧 / 310 collector eligible / 5 ineligible；310 个
  eligible 帧 rtq 全部 `bad=[]`、`sky_checked=true`；唯一 rtq 失败为
  `A_lowlight_dawn_night__industrial/frame_00019.npz`
  （源 meta SHA `1eaf65877f9605c73c16597a3b83198b6c517cc682366edc8f1bbb2f5464e48e`，
  npz SHA `897d0c08fc20cc900ef3294dd5c3f17ab82a20a9295f7338d01467046f2e1988`，
  `road_frac=0.285499`、`checker_frac=0.425653`、`bad=["checker"]`），
  该帧在 collector meta 中已因 `route_road_id_mismatch` 标记
  `eligible=false`，本不进入导出集。原导出器在过滤前对整批（含
  ineligible 帧）抛 `ExportError` 导致拒绝。
- **Asset B**：327 源帧 / 290 collector eligible / 37 ineligible；290 个
  eligible 帧中 289 个 rtq 通过、**唯一 1 个**失败为
  `B_dark_lowlight_jungle_49495__jungle/frame_00017.npz`
  （源 meta SHA `dd4002705d75e032573b7dd3bffdc2c2a43130744ac7174ce34b45536be359e2`，
  npz SHA `515ccccd3beaffb3893ea00a2b6131578e454ede05406d7778bb025a2c4cb7d1`，
  `road_frac=0.104385`、`checker_frac=0.775679`、`bad=["checker"]`），
  collector 将其标为 `eligible=true`；同 cell 另 2 个 ineligible 帧
  `frame_00018.npz`（`road_frac=0.011995`，`bad=["empty"]`，npz SHA
  `050e72ba23484a62dfd8f7a01b02600d2c593edce7ff10f1749300c7adf0fe9c`）与
  `frame_00019.npz`（`road_frac=0.031008`，`bad=["empty"]`，npz SHA
  `3fc0a3a83612e16f3c23b547c0953cc0b6cc4c527359574f28a40132923adeaf`）
  也 `bad`，但均为 `eligible=false`，本就不进入导出集。其余 8 个 cell
  eligible rtq 失败均为 0。
- 合计 642 源帧中 4 个 rtq `bad` 源帧：3 个为 collector `eligible=false`
  （不计入导出集），1 个为 collector `eligible=true`（Asset B
  `jungle_49495/frame_00017`，占该 cell eligible `1/82 = 1.2195%`）。
- 首次导出拒绝后未创建
  `logs/m5_seg/curated_p1_asset_a_20261216/` 与
  `logs/m5_seg/curated_p1_asset_b_20261216/`（证据 JSON 记录
  `curated_asset_a_exists=false`、`curated_asset_b_exists=false`）。

## A2. 修订后导出规则（不放宽阈值）

修订后冻结导出器：`scripts/m5_native536_p1_scaleup_export.py`
SHA256 `dc505ef1b92d29aa9cac9f56e61388ae53f705880317a35db2fdd801568a78ca`
（独立 `scripts/` + `tests/` 提交）。修订仅改变 rtq 校验/过滤阶段顺序与报告留痕，
仍保持冻结 `checker_frac <= 0.40`、空路/天空规则及全部原预注册校验：

1. 对每个已保存源帧照常计算对齐 `road_truth_quality`（palette 由 meta 的
   `palette_version` + `annotation_classes` 解析）。
2. **`not rtq.get("sky_checked")` 永远硬抛 `ExportError`**：palette/annotation
   无法验证看天规则时 fail-closed，不中断例外、不写目录。
3. collector `eligible=false` 帧：保留原 `truth_quality`/route 丢弃原因；
   若 `rtq.bad` 非空，额外将 `road_truth_quality:<bad>` 写入该帧
   `drop_reasons` 并记入报告 `rtq_filter.ineligible_rtq_bad_details`，
   照常进入 dropped 统计，**不再中断整批导出**。
4. collector `eligible=true` 且 `rtq.bad` 非空帧：从导出集剔除，
   `drop_reasons` 写入 `road_truth_quality:<bad>`，原始采集目录与源帧字节
   不动；报告逐 cell 单列 `eligible_frames_before_rtq_filter`、
   `eligible_rtq_dropped`、`eligible_rtq_drop_frac` 与完整明细
   `eligible_rtq_dropped_details`（源索引、源相对路径、源文件 SHA、rtq、
   drop_reasons），并计入 `totals` 与 `dropped_by_reason`。
5. **单 cell eligible `rtq` 坏帧率硬上限**：`eligible_rtq_dropped /
   eligible_frames_before_rtq_filter > 0.05`（严格大于 5%）即抛
   `ExportError`；过滤后零 eligible 仍抛 `ExportError`。
   可选显式单 cell 下限 `--min-cell-frames CELL=MIN`（缺省不臆造数值下限，
   零 eligible 已硬阻断）；导出前还须满足原预注册配额。
6. **导出配额硬核验**：修订后正式命令加 `--enforce-prereg-quotas`。导出器
   在写目录前核对：
   - Asset A 阻塞分层下限各 `>=60`、阻塞合计 `240..320`、阻塞 routes
     `>=6`、maps `>=4`；L2 诊断仅报告非阻塞计数；
   - Asset B 暗背景低光 `180..220` 且 `dark_maps` 同时含 `italy` 与
     `jungle_rock_island`、右土草肩 `100..140`、合计 `280..360`、
     routes `>=3`、maps `>=2`。
   任一不满足即 `ExportError`，不写目录；通过时把核验明细写入
   `export_report.json.prereg_quotas`。
7. 导出仍只导出全部满足 collector eligible 且 rtq `bad=[]`、
   `sky_checked=true` 的帧，连续重编号并保留 `source_frame_index`/源路径/
   源 SHA；任何阈值、plan、registry、原始采集目录、旧冻结预注册/数据均未改动。

## A3. 配额合规核验（含 `jungle_49495` 81 帧）

依据上述规则及导出前只读重算：

| 项 | 源 saved | collector eligible | eligible rtq dropped | 导出帧 | 原预注册下限/范围 | 结果 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Asset A lowlight（industrial 40 + italy44989 30） | 70 | 38+30=68 | 0 | 68 | `>=60` | 合规 |
| Asset A day（hirochi day 70） | 70 | 67 | 0 | 67 | `>=60` | 合规 |
| Asset A shoulder（small30 + italy45079 40） | 70 | 30+40=70 | 0 | 70 | `>=60` | 合规 |
| Asset A dappled（jungle49482 65） | 65 | 65 | 0 | 65 | `>=60` | 合规 |
| Asset A 阻塞合计 | 275 | 270 | 0 | 270 | `240..320`；6 routes/>=4 maps | 合规（6 routes/5 maps） |
| Asset A L2 rain / fog（非阻塞诊断） | 20 / 20 | 20 / 20 | 0 | 20 / 20 | 报告实际数量，非阻塞 | 记录：20 / 20 |
| Asset A 总导出（含 L2） | 315 | 310 | 0 | **310** | — | 预期 310 |
| Asset B dark italy_45157 | 110 | 101 | 0 | 101 | 合计 `180..220` 且两图覆盖 | 合规 |
| Asset B dark jungle_49495 | 110 | 82 | 1 | **81** | 同上；本 cell 仅 1 个 eligible rtq drop | `1/82=1.2195% <= 5%` |
| Asset B dark 合计 | 220 | 183 | 1 | **182** | `180..220`；含 italy+jungle | 合规 |
| Asset B shoulder fwd55+rev52 | 107 | 107 | 0 | **107** | `100..140` | 合规 |
| Asset B 合计 | 327 | 290 | 1 | **289** | `280..360`；3 routes/2 maps | 合规 |
| Asset B 总计 eligible rtq drop | — | — | 1 | — | 单 cell <=5% | 合规（其余 cell 0） |

关于 `jungle_49495` 81 帧：原预注册对 Asset A/B 只规定分层/资产合计配额、
两图覆盖、6/3 条路线及 cell 完整采集后导出全部 eligible 帧，**没有单 cell
独立数值配额下限**（cell 硬门为采满 requested、零 eligible 拒绝、单 cell
rtq 坏帧率 `<=5%`）。剔除该 1 帧后 `jungle_49495` 仍导出 81 帧（>0，坏帧率
`1.2195% <=5%`），Asset B 暗背景合计 `101+81=182 >=180` 且
italy/jungle_rock_island 两图均有导出帧，Asset B 合计 `289 >=280`、
右土草肩 `107 >=100`，均满足原预注册配额与范围；因此**无需补采，也不暗降
任何配额**。Asset A 310 帧（含 L2 诊断 40 帧）全部 rtq 干净，阻塞分层
68/67/70/65 均 `>=60`，阻塞合计 270 在 240–320 范围内。

## A4. 修订后正式导出命令（先 A 后 B）

输出目录仍为独立新目录、带 `--mark-read-only`、拒绝覆盖；相对仓库根执行：

```
.venv/Scripts/python.exe scripts/m5_native536_p1_scaleup_export.py \
  --asset A --mark-read-only --enforce-prereg-quotas \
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
  --asset B --mark-read-only --enforce-prereg-quotas \
  --registry logs/experiments/native536_p1/exclusion_registry_v5.json \
  --registry-sha256 1b910da2a2df5f1e0df2b69b2fa3091cbbd0325b12e718cf3ba079b15e738403 \
  --out-dir logs/m5_seg/curated_p1_asset_b_20261216 \
  --collection logs/experiments/native536_p1/scaleup_20261216/asset_b/italy_45157 \
  --collection logs/experiments/native536_p1/scaleup_20261216/asset_b/italy_45057 \
  --collection logs/experiments/native536_p1/scaleup_20261216/asset_b/jungle_49495
```

- 预期 Asset A 导出 **310** 帧（8 runs；ineligible 5 帧 dropped，eligible
  rtq dropped 0）；Asset B 导出 **289** 帧（4 runs；ineligible 37 帧 +
  eligible rtq dropped 1 帧 dropped，dropped 合计 38）。导出报告
  `export_report.json` 必须 `all_checks_passed=true`、
  `prereg_quotas.ok=true`、每 cell `rtq_filter.guard_ok=true`、
  `leakage.all_ok=true`、`human_line_signoff=false`，全部导出帧
  `road_truth_quality.bad=[]` 且 `sky_checked=true`。
- 其余导出/凭证/泄漏/零骑线/审计/拼图/只读目检/结果文档/送审与收手条件
  全部沿用原预注册 §4–§9（含 Asset B + 既有冻结池联合审计与 Asset A
  独立审计必须 `verdict: PASS`；任何新 `ExportError`、审计非 PASS、
  配额/覆盖失败、泄漏/骑线/凭证失败或 LINE/分层矛盾仍立即停止送审）。
- 本修订后的统一收手点：Asset A/B 导出、双审计、拼图、代理只读目检与结果
  文档全部落盘、工作区干净、部署权重未动；审定前不并入训练集、不启动训练。

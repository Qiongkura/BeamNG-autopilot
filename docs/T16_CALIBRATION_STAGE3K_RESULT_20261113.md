# T16 独立物理标定 Stage 3k 结果：本地纯蓝靶面（2026-11-13）

> 状态：**目标门通过；九参数单站拟合 `NOT_IDENTIFIED/view_holdout`。**
> 本地纯蓝靶面 96/96 帧可用、4 视角各 8/8 姿态过 IoU ≥0.55；
> 但留一视角 `cal_low` 中位 0.1174 m、最大 3.2809 m，留一姿态
> `center` 中位 0.1105 m、最大 1.2295 m，±5% `fx` 剖面最大
> 仅 1.079×，均未过原判据。不扩四站、不产生
> `CALIBRATED_STAGE3`。
>
> 数据边界：只使用全新 attempt `attempt_qvlrff69`（96 帧）与
> 全新 smoke `attempt_6xj9gfn7`；Stage 3a–3j 的帧没有进入本判断。
> smoke 帧只确认可见性，不进入目标门/拟合/profile/留出。
> 首次 smoke `attempt_l4i91kfn` 只作为“材质未注册”诊断证据保留。

## 1. 输入与采集证据

- 完整采集 attempt：`logs/m5_seg/calibration_live/attempt_qvlrff69`
  - 状态 **`EVIDENCE_READY`**，96 帧，帧清单有效；
  - `engine_gone=true`、`ownership_verified=true`；
  - `target_materials`: `required=true`、`applied=true`、
    `response=ok`、材质 `m5_calibration_blue`；
  - `local_mod`: `staged=true`、`reused=true`、
    SHA-256 `f957f1b7…d41ef5`（与预注册一致）；
- 4 视角：`front_main`、`front_narrow`、`cal_high`、`cal_low`；
- 8 姿态：站点 8/10/14/18/22/26 m × 横向 0 × yaw 0，
  加 18 m × 横向 ±2 m × yaw 0；每姿态每视角 3 帧；
- 目标：`local_blue_panel_v1`、`station_m=35`、`lateral_m=0`、
  `yaw_deg=0`；
- 环境：`tod_after=12:00:00`、`tod_matches=true`；天气读回
  `null`（未独立读回 clear，沿用既有记录口径）。

## 2. 材质缺陷修正（smoke 前）

- 首次 smoke `attempt_l4i91kfn`：4 帧、0 蓝色像素，但预测框内
  中位 RGB ≈ `[127, 12, 5]`（暗红），靶面实际已渲染；
- `beamng.log`：
  `[NO-MATERIAL] Unable to find material mapping to:
  m5_calibration_blue in unknown`；
- 运行时归因：材质 JSON 在 VFS 中存在且能被
  `FS:findFiles('art/')` 找到，但
  `scenetree.findObject('m5_calibration_blue')` 为 `nil`；显式
  `loadJsonMaterialsFile` 后注册成功。原因是客户端
  `loadDirRec("art/")` 早于 zip mod 挂载；
- 修正：探针在 `load_scenario()` 之前显式注册材质（`58ddd33`
  代码提交），资产 SHA/几何/材质/姿态/观测/判据
  均未改变（预注册 §10）；
- 修正后 smoke `attempt_6xj9gfn7`：4/4 帧最大蓝色连通区
  **3443–14072 px**，≥300 px，smoke 通过。

## 3. 目标门（通过）

预注册：`T16_CALIBRATION_STAGE3K_PREREG_20261113.md`。
观测：网格 `geom-m5_calibration_panel`（12 三角面）中
`m5_calibration_blue` 的片元，逐像素深度遮挡后取最大蓝色连通区；
门限不变：IoU ≥0.55、每姿态/视角 2/3 帧、每视角 ≥6/8 姿态、
每站 ≥24 目标帧。

| 视角 | 姿态尝试 | 接受姿态 | 目标帧 | IoU 中位 | IoU 范围 |
| --- | ---: | ---: | ---: | ---: | ---: |
| front_main | 8 | 8 | 24 | 0.6635 | 0.6379–0.6824 |
| front_narrow | 8 | 8 | 24 | 0.6554 | 0.6321–0.6739 |
| cal_high | 8 | 8 | 24 | 0.6517 | 0.6288–0.6763 |
| cal_low | 8 | 8 | 24 | 0.6626 | 0.6445–0.6838 |

- 96/96 帧有 ≥300 px 的蓝色连通区，且全部过 0.55；
- 每视角 8/8 姿态、每站 96 目标帧（要求 24）；
- 目标门 **PASS**，进入九参数拟合。

## 4. 九参数单站拟合（未通过）

主拟合（4 视角共享 `gz_off`，每视角 `fx/cx`；目标残差权重 0.5）：

| 参数 | 值 |
| --- | ---: |
| `fx_front_main` | 370.2853 |
| `cx_front_main` | 277.6729 |
| `fx_front_narrow` | 744.1171 |
| `cx_front_narrow` | 282.2167 |
| `fx_cal_high` | 340.5100 |
| `cx_cal_high` | 275.9615 |
| `fx_cal_low` | 347.2101 |
| `cx_cal_low` | 275.4244 |
| `gz_off` | 0.1841 |

- 无参数触边（`bound_hit=[]`）；
- 线位样本 `n_samples=64`；目标残差加权中位 0.1216 m、
  最大 0.3800 m（只训练用）。

### 4.1 留一视角

| 留出视角 | 中位 (m) | 最大 (m) | 判定 |
| --- | ---: | ---: | --- |
| cal_high | 0.0260 | 0.1255 | 中位过、最大超 0.10 |
| cal_low | **0.1174** | **3.2809** | 中位/最大均失败 |
| front_main | 0.0409 | 0.1601 | 中位过、最大超 0.10 |
| front_narrow | 0.0620 | 0.1936 | 中位超 0.05、最大超 0.10 |

### 4.2 留一姿态

| 组 | 中位 (m) | 最大 (m) | 判定 |
| --- | ---: | ---: | --- |
| lat_neg | 0.0352 | 0.1370 | 最大超 0.10 |
| lat_pos | 0.0453 | **3.3292** | 最大超 0.10 |
| center | **0.1105** | **1.2295** | 中位/最大均失败 |
| yaw_pos / yaw_neg | — | — | 空组（`unknown_empty`） |

### 4.3 `fx` 剖面与 `gz`

- ±5% `fx` 剖面相对基线的最大比值：
  - `cal_high` 0.785×、`cal_low` 1.079×、
    `front_main` 0.642×、`front_narrow` 0.360×；
  - 全部 **<2×**，`fx` 脊仍存在；
- 留一视角 `gz_off` 极差 **0.00062 m**（≤0.05 m，通过）。

### 4.4 verdict

- `verdict=NOT_IDENTIFIED`、`reason=view_holdout`；
- 按判据顺序，`view_holdout` 先失败；同一批数据还同时不满足
  留一姿态和 `fx` 剖面判据；
- 不是 `NOT_IDENTIFIED/bound`（无触边），也不是
  `UNKNOWN/target_not_usable`（目标门已过）；
- 单站即使全部通过也只能是
  `UNKNOWN/single_site_target_feasibility`；本批未到该步。

## 5. 解释与边界

- 本地纯蓝靶面解决了 Stage 3a–3j 的“目标不可用”问题：目标
  可见、颜色稳定、IoU 0.63–0.68，且无 `no_target`；
- 失败点转移到**识别**：`front_main`/`front_narrow` 的 `fx`
  比声明值高约 17%（370.29 vs 316.29、744.12 vs 639.08），
  `cal_low` 留一视角与 `lat_pos` 的 3.28/3.33 m 级最大残差
  与 Stage 2b/2c 的近场 +2 m 右线双峰同源，`center` 组也退化；
- 本次不产生新的标定结论：R-5 仍 `UNKNOWN`，
  `training_qualified=false`，P4 未进入；不扩四站、不改标签/
  门禁/模型；
- 0.55、2/3、6/8、24、0.05/0.10/2×/5%/2 px/0.05 m 均未放宽；
- `attempt_l4i91kfn`（材质未注册诊断）与 `attempt_qvlrff69`
  全部保留，不删除、不覆盖、不重导出；
- 下一步若继续，应另行预注册：先解释并处理 `cal_low`/`lat_pos`
  的 3.3 m 级近场残差与 `fx` 脊（例如更严格的近场可见性/单峰
  门、或改变拟合参数化），而不是继续换靶面。

## 6. 产物与代码

- 完整采集：`logs/m5_seg/calibration_live/attempt_qvlrff69/`
  （`EVIDENCE_READY`，96 帧）
- smoke：`attempt_6xj9gfn7`（4/4 帧蓝色）；诊断
  `attempt_l4i91kfn`（材质未注册）
- 拟合/目标门 JSON：
  `logs/m5_seg/proving_diagnostics/calibration_stage3k_s1_feasibility_20261113.json`
- 预注册：`T16_CALIBRATION_STAGE3K_PREREG_20261113.md`
- 代码：
  - `57fa00b`：本地靶面 mod 资源
  - `cffc181`：资产/mod 暂存接线
  - `58ddd33`：场景加载前显式注册 mod 材质

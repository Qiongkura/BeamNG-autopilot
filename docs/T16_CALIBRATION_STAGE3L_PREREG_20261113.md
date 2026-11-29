# T16 独立物理标定 Stage 3l 预注册：目标尺寸主约束（2026-11-13）

> 状态：**预注册，先于 Stage 3l live。** 本文写定时尚未执行
> Stage 3l 采集；不得用 Stage 3k 或更早的帧做参数选择、门限调整
> 或补判。Stage 3k 的 verdict 保持
> `NOT_IDENTIFIED/view_holdout` 不变。
>
> 依据：`T16_CALIBRATION_STAGE3K_DIAGNOSTIC_20261113.md` 的只读
> 诊断。修复 bbox 投影缺陷后，目标已知尺寸（3.2 m × 2.6 m）在
> ±5% `fx` 处给出 6–13× 的残差增长；联合拟合的线残差在目标一致的
> `fx` 下反而在 `cal_low` 恶化到 0.46 m 中位/3.68 m 最大，说明
> **线观测（尤其近场 +2 m）与目标几何不一致**。因此本阶段把
> `fx/cx` 的主约束改为目标尺寸/中心，线位只用于 `gz`（中心直线）
> 与验证，不再让近场线残差决定 `fx`。

## 1. 目标与边界

- 用**全新 S1 attempt** 检验：目标尺寸能否独立识别 `fx/cx`，
  同时用中心直线位估计共享 `gz`；
- 单站通过只记为 `UNKNOWN/single_site_target_feasibility`；
  四站确认必须另行预注册；
- 不改 0.55 目标门、0.05/0.10 留出、2× 剖面、5% `fx` 极差、
  2 px `cx`、0.05 m `gz`、无贴边；
- 不新增人工标注、不消费池、不训练/评测/晋级模型；
- 失败 attempt、帧、日志全部保留，不删除、不覆盖、不重导出。

## 2. 数据

- 站点 S1，`noon_clear`，TOD 12:00；
- 4 视角：`front_main`、`front_narrow`、`cal_high`、`cal_low`；
- 8 姿态：站点 8/10/14/18/22/26 m × 横向 0 × yaw 0，
  加 18 m × 横向 ±2 m × yaw 0；每姿态每视角 3 帧 = **96 帧**；
- 目标：`local_blue_panel_v1`，与 Stage 3k 相同的 mod/SHA：
  - mod SHA-256 `f957f1b7…d41ef5`；
  - DAE SHA-256 `3079263b…b32b`；
  - 材质 `m5_calibration_blue`，`station_m=35`、`lateral_m=0`、
    `yaw_deg=0`；
- 采集前显式注册材质（`58ddd33` 的路径），并记录
  `target_materials.response=ok`；
- 采集门禁沿用：单实例、帧清单 SHA-256、`EVIDENCE_READY`、
  `engine_gone=true`、`ownership_verified=true`；
- Stage 3k 的 `attempt_qvlrff69` 只作诊断，不进入本阶段判据。

## 3. 观测

### 3.1 目标门（不变）

- `blue_mask` 最大连通区 ≥300 px；
- 目标 bbox IoU ≥0.55；
- 每姿态/视角 2/3 帧；每视角 ≥6/8 姿态；每站 ≥24 目标帧；
- 目标门失败 → `UNKNOWN/target_not_usable`，不拟合。

### 3.2 主残差（目标尺寸/中心）

对每个通过目标门的样本：

- 预测框：8 个已知角点按当前 `fx_v/cx_v/gz_off` 投影
  （`_predicted_target_bbox`，`d863a1c` 修复后）；
- 尺寸残差（平移不敏感，单位米）：
  - `w_err = (obs_w - pred_w) * depth / fx_v`，
  - `h_err = (obs_h - pred_h) * depth / fx_v`；
- 中心残差（只取 u，避免把未建模的 cy/pitch 偏差算进 fx）：
  - `u_err = (obs_u_center - pred_u_center) * depth / fx_v`；
- 每个样本 3 个残差，目标样本权重 **0.5**（与线位样本同量级）；
- 尺寸残差用于 `fx`；`u_err` 与中心线共同用于 `cx`；
- 目标样本的 `v` 中心/上下边只作**诊断**，不进入拟合
  （当前模型固定 `cy=HEIGHT/2`，无每视角 cy/pitch）。

### 3.3 `gz` 与验证线位

- `gz_off` 只由**中心直线位**（`lateral_m=0`、`yaw_deg=0`）估计：
  - 使用 `front_main`、`front_narrow`、`cal_high` 三个视角；
  - `cal_low` 中心线与所有 ±2 m 线位**不进入拟合**，只作验证；
- 理由：Stage 2b/2c/3k 已证明 `cal_low` 近场 +2 m 右线双峰和
  偏置；在目标一致的 `fx` 下其残差中位 0.46 m、最大 3.68 m。
  把它们放进 `gz` 拟合会把测量缺陷写成相机参数；
- 验证线位（含 `cal_low`、±2 m）全部报告中位/最大与逐姿态值，
  作为 R-5/真值链诊断，不参与本阶段 verdict。

## 4. 拟合

- 参数仍为 9 个：每视角 `fx_v/cx_v`（8）+ 共享 `gz_off`（1）；
- 残差向量：目标尺寸/中心（权重 0.5）+ 中心直线位残差
  （`front_main`、`front_narrow`、`cal_high`）；
- 求解器与 Stage 3k 相同（`max_nfev=1200`、`ftol=xtol=gtol=1e-9`、
  线性 loss、边界 `fx∈[0.8,1.25]×声明`、`cx∈center±25 px`、
  `gz∈[-0.5,0.5]`）；
- **多起点**：从声明 `fx`、`0.95×`、`1.05×` 三个初值各拟合一次，
  取 cost 最小者；报告三次的 cost/参数，防止单起点局部极小被当作
  识别结果；
- 全数据拟合后做留一姿态（8 折）与 `fx` 剖面；不做事后挑折。

## 5. 判据（不放宽）

全部满足才记为单站可行：

1. 目标门通过：8/8 姿态/视角、≥24 目标帧/站；
2. 留一姿态 8 折：目标尺寸/中心残差（米）每折中位 ≤0.05、
   最大 ≤0.10；8 折全部报告；
3. `fx` 剖面：对每个视角固定 `fx` 为 ±5%，**每个 factor
   （含 1.0）都用同一过程重拟合 `cx/gz`**，以
   `|线残差| + |目标残差|` 的组合中位计算；±5% 任一侧 ≥2×；
   ±10% 只报告；
4. `fx` 极差 ≤5% 均值、`cx` 极差 ≤2 px、`gz` 极差 ≤0.05 m、
   无参数贴边；
5. 多起点三次拟合的 `fx` 差异 ≤5%（否则说明仍不可识别）。

判定顺序：

- 采集不 `EVIDENCE_READY` / 目标门失败 → `UNKNOWN`；
- 任一判据失败 → `NOT_IDENTIFIED`（贴边则 `NOT_IDENTIFIED/bound`）；
- 全部通过 → `UNKNOWN/single_site_target_feasibility`（单站上限）；
- 只有另行预注册的四站确认全部通过，才允许
  `CALIBRATED_STAGE3`。

## 6. 失败解释

- **目标尺寸仍不能约束 fx**（剖面 <2×）：结论是“该目标尺寸/掩码
  边缘不足以识别”，不是相机不可标定；不降 2×；
- **中心线仍不能约束 gz**（留出/极差失败）：结论是“中心直线位
  不足以定 gz”，不改用 ±2 m/`cal_low` 线位救场；
- **目标门通过但留一姿态失败**：报告是尺寸/中心哪一项失败，
  不改权重/不挑折；
- **验证线位仍大**：作为 R-5 诊断记录，不反推修改 `fx/cx/gz`。

## 7. 实现边界

预计改动（另提交，不与本预注册混提）：

- `scripts/m5_calibration_multiview_fit.py`：
  - `target_measurement="mesh_size"`（尺寸+中心残差）；
  - target-primary 拟合入口（目标主残差 + 中心线 gz）；
  - 修正版 `fx` 剖面（1.0 也重拟合、组合中位、报告线/目标分量）；
  - 多起点拟合与三次结果记录；
- `tests/test_calibration_live.py`：
  - 合成目标矩形恢复 `fx/cx`（±5% 剖面 ≥2×）；
  - 多起点选择最低 cost；
  - 中心线 gz 合成恢复；
  - 修正版剖面在 factor=1.0 也重拟合；
- 采集侧复用 `m5_calibration_capture.py`，无新资产、无新材质；
- 若 live 前发现需要改变资产/姿态/观测/判据，必须先改本文并
  说明理由；不得在 live 后修改。

## 8. 边界

- 本阶段仍是单站、`noon_clear`、静态靶面；鱼眼、`cal_roll`、
  R-5、标签、池、训练集、模型、门禁均不改变；
- 线位从“判据”降为“验证”是**模型变化**，不是降低门槛：目标门、
  0.05/0.10、2×、5%、2 px、0.05 m 全部保留；单站通过也不等于
  四站标定；
- 所有 Stage 3a–3k 的 verdict、帧和日志保留，不回写、不重导出。

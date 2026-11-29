# T16 独立物理标定 Stage 3m 预注册：共享相机横向偏移（2026-11-13）

> 状态：**预注册，先于 Stage 3m live。** 本文写定时尚未执行
> Stage 3m 采集；不得用 Stage 3l 或更早的帧做参数选择、门限调整
> 或补判。Stage 3l 的 verdict 保持
> `NOT_IDENTIFIED/target_holdout` 不变。
>
> 依据：`T16_CALIBRATION_STAGE3L_DIAGNOSTIC_20261113.md` 的只读
> 诊断。Stage 3l 的中心 u 残差对深度满足 `a + b/d`（拟合残差
> ≤0.44 px），四视角 `b/fx` 一致在 0.333–0.357 m；在 9 参数模型上
> 加一个所有视角共享的车辆右向偏移 `cam_dx_off`，同一批帧的
> 中心 u 中位降到 0.009–0.018 m、8/8 折目标残差过 0.05/0.10，
> `cam_dx_off` 折间极差 0.0134 m。该结果是**诊断**，不是通过；
> 本阶段用全新 S1 验证它是否可复现、可识别。

## 1. 目标与边界

- 在 Stage 3l 的 target-primary 模型上增加**一个**共享参数
  `cam_dx_off`（相机安装点在车辆右向轴的偏移，单位米），
  用全新 S1 attempt 检验目标尺寸/中心、中心线 `gz` 和该偏移
  能否同时识别；
- 单站通过只记为 `UNKNOWN/single_site_target_feasibility`；
  四站确认必须另行预注册；
- 不改 0.55 目标门、0.05/0.10 留出、2× 剖面、5% `fx` 极差、
  2 px `cx`、0.05 m `gz`/横向偏移、无贴边；
- 不新增人工标注、不消费池、不训练/评测/晋级模型；
- 失败 attempt、帧、日志全部保留，不删除、不覆盖、不重导出。

## 2. 数据

- 站点 S1，`noon_clear`，TOD 12:00；
- 4 视角：`front_main`、`front_narrow`、`cal_high`、`cal_low`；
- 8 姿态：站点 8/10/14/18/22/26 m × 横向 0 × yaw 0，
  加 18 m × 横向 ±2 m × yaw 0；每姿态每视角 3 帧 = **96 帧**；
- 目标：`local_blue_panel_v1`，与 Stage 3k/3l 相同的 mod/SHA：
  - mod SHA-256 `f957f1b7…d41ef5`；
  - DAE SHA-256 `3079263b…b32b`；
  - 材质 `m5_calibration_blue`，`station_m=35`、`lateral_m=0`、
    `yaw_deg=0`；
- 采集前显式注册材质，记录 `target_materials.response=ok`；
- 采集门禁沿用：单实例、帧清单 SHA-256、`EVIDENCE_READY`、
  `engine_gone=true`、`ownership_verified=true`；
- Stage 3l 的 `attempt_plvrqvwt` 只作诊断依据，不进入本阶段判据；
  Stage 3l 的 `cam_dx_off=-0.303 m` **不得作为初值或先验**。

## 3. 观测

### 3.1 目标门（不变）

- `blue_mask` 最大连通区 ≥300 px；
- 目标 bbox IoU ≥0.55；
- 每姿态/视角 2/3 帧；每视角 ≥6/8 姿态；每站 ≥24 目标帧；
- 目标门失败 → `UNKNOWN/target_not_usable`，不拟合。

### 3.2 目标残差（与 Stage 3l 相同）

对每个通过目标门的样本：

- 预测框：8 个已知角点按当前 `fx_v/cx_v/gz_off/cam_dx_off`
  投影；
- 尺寸残差（米）：
  - `w_err = (obs_w - pred_w) * depth / fx_v`，
  - `h_err = (obs_h - pred_h) * depth / fx_v`；
- 中心残差（米，只取 u）：
  - `u_err = (obs_u_center - pred_u_center) * depth / fx_v`；
- 每样本 3 个残差，权重 **0.5**；
- v 中心/上下边仍只作诊断，不进入拟合。

### 3.3 相机横向偏移与 gz 线位

- `cam_dx_off` 加到所有视角的相机安装点在车辆右向轴的坐标：
  `C = pos + Rv @ (mount_offset + [cam_dx_off, 0, 0])`；
- `gz_off` 只由**中心直线位**（`pose lateral_m=0`、`yaw_deg=0`）
  估计，使用 `front_main`、`front_narrow`、`cal_high` 三个视角；
- `cal_low` 中心线与所有 ±2 m 线位**不进入拟合**，只作验证；
- 验证线位全部报告中位/最大与逐姿态值，作为 R-5/真值链诊断，
  不参与本阶段 verdict。

## 4. 拟合

- 参数 **10 个**：每视角 `fx_v/cx_v`（8）+ 共享 `gz_off`（1）+
  共享 `cam_dx_off`（1）；
- 残差向量：目标尺寸/中心（权重 0.5）+ 中心直线位残差
  （`front_main`、`front_narrow`、`cal_high`）；
- 求解器与 Stage 3l 相同（`max_nfev=1200`、`ftol=xtol=gtol=1e-9`、
  线性 loss、边界 `fx∈[0.8,1.25]×声明`、`cx∈center±25 px`、
  `gz∈[-0.5,0.5]`、`cam_dx_off∈[-1.0,1.0]`）；
- **多起点**：从声明 `fx`、`0.95×`、`1.05×` 三个初值各拟合一次，
  `cam_dx_off` 三次均从 **0** 开始；取 cost 最小者；报告三次的
  cost/参数，防止单起点局部极小被当作识别结果；
- 全数据拟合后做留一姿态（8 折）与 `fx` 剖面；不做事后挑折；
- 8 折与剖面都使用同一 10 参数模型；剖面固定该视角 `fx`，
  重拟合该视角 `cx`、共享 `gz_off` 和共享 `cam_dx_off` 中
  除 fx 外的参数（与预注册 §4 的“同一过程”一致）。

## 5. 判据（不放宽）

全部满足才记为单站可行：

1. 目标门通过：8/8 姿态/视角、≥24 目标帧/站；
2. 留一姿态 8 折：目标尺寸/中心残差（米）每折中位 ≤0.05、
   最大 ≤0.10；8 折全部报告；
3. `fx` 剖面：对每个视角固定 `fx` 为 ±5%，每个 factor
   （含 1.0）都用同一过程重拟合其余参数，以
   `|线残差| + |目标残差|` 的组合中位计算；±5% 任一侧 ≥2×；
   ±10% 只报告；
4. 参数极差（8 折）：`fx` ≤5% 均值、`cx` ≤2 px、
   `gz_off` ≤0.05 m、`cam_dx_off` ≤0.05 m；无参数贴边；
5. 多起点：三次拟合的 `fx` 差异 ≤5%，`cam_dx_off` 差异
   ≤0.05 m（否则说明仍不可识别）。

判定顺序：

- 采集不 `EVIDENCE_READY` / 目标门失败 → `UNKNOWN`；
- 任一判据失败 → `NOT_IDENTIFIED`（贴边则 `NOT_IDENTIFIED/bound`）；
- 全部通过 → `UNKNOWN/single_site_target_feasibility`（单站上限）；
- 只有另行预注册的四站确认全部通过，才允许
  `CALIBRATED_STAGE3`。

## 6. 失败解释

- **`cam_dx_off` 折间/多起点不稳定**：结论是“单站无法把共享
  横向偏移与每视角 `cx` 分开”，不改用 Stage 3l 的 −0.303 m
  先验、不挑折；
- **目标中心仍失败**：结论是该偏移不足以解释中心通道，不删
  中心分量、不调权重；
- **`fx` 剖面 <2×**：结论是目标尺寸仍不足以识别 `fx`，不降 2×；
- **验证线位仍大**：作为 R-5 诊断记录，不反推修改
  `fx/cx/gz/cam_dx_off`。

## 7. 实现边界

预计改动（另提交，不与本预注册混提）：

- `scripts/m5_calibration_multiview_fit.py`：
  - `view_axes` 读取共享 `cam_dx_off`；
  - `_param_spec`/`fit`/`fit_multistart`/`_fx_profile_target_primary`
    支持第 10 参数；
  - 折/多起点/剖面报告 `cam_dx_off`；
- `tests/test_calibration_live.py`：
  - 合成目标矩形 + 已知非零 `cam_dx_off` 的恢复；
  - 多起点选择最低 cost 且 `cam_dx_off` 初值为 0；
  - 折间极差与无贴边；
  - 修正版剖面在 factor=1.0 也重拟合；
- 采集侧复用 `m5_calibration_capture.py`，无新资产、无新材质；
- 若 live 前发现需要改变资产/姿态/观测/判据，必须先改本文并
  说明理由；不得在 live 后修改。

## 8. 边界

- 本阶段仍是单站、`noon_clear`、静态靶面；鱼眼、`cal_roll`、
  R-5、标签、池、训练集、模型、门禁均不改变；
- 增加共享横向偏移是**模型变化**，不是降低门槛：目标门、
  0.05/0.10、2×、5%、2 px、0.05 m 全部保留；新增的
  `cam_dx_off` 还有 0.05 m 稳定性门；
- 单站通过也不等于四站标定；所有 Stage 3a–3l 的 verdict、
  帧和日志保留，不回写、不重导出。

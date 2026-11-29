# T16 独立物理标定 Stage 3n 预注册：四站确认（2026-11-13）

> 状态：**预注册，先于 Stage 3n live。** 本文写定时尚未执行
> Stage 3n 采集，也未实现四站拟合代码；不得用 Stage 3m 的
> `attempt_fpz2zh2p` 或任何历史 attempt 做本阶段判定、调参或补判。
> Stage 3m 的 verdict 保持
> `UNKNOWN/single_site_target_feasibility` 不变。
>
> 依据：Stage 3m 在全新 S1 上以 10 参数模型（每视角 `fx/cx` +
> 共享 `gz_off` + 共享 `cam_dx_off`）通过全部单站判据；
> `T16_CALIBRATION_STAGE3M_RESULT_20261113.md` 明确该结果只到
> 单站上限，四站确认必须另行预注册。本阶段回答：
> **同一组 10 个参数能否在 S1/S2/S3/P 四个站点上同时成立，
> 并预测留出站点的目标几何？**

## 1. 目标与边界

- 用四个**全新**站点 attempt（S1、S2、S3、P，各 96 帧）联合
  拟合同一组 10 参数，并做留一站点（LOSO）确认；
- 全部判据通过才记 `CALIBRATED_STAGE3`；该 verdict 只表示
  **相机几何标定四站确认**，不表示 R-5 右线偏移来源已解决；
- 单站参数（含 Stage 3m 的 `cam_dx_off=-0.3163 m`）**不得**
  写入运行时标定、默认配置或生产相机模型；本阶段不产生任何
  运行时参数文件；
- 不改 0.55 目标门、0.05/0.10 留出、2× 剖面、5% `fx` 极差、
  2 px `cx`、0.05 m `gz`/横向偏移、无贴边；新增的站间稳定性
  仍用这些上限；
- 不新增人工标注、不消费池、不训练/评测/晋级模型、不触碰
  最终集；
- 失败 attempt、帧、日志全部保留，不删除、不覆盖、不重导出；
- 四站必须**串行**采集，单实例；站间不并发启动 BeamNG。

## 2. 数据

### 2.1 站点与采集预算

- 站点：S1、S2、S3、P，均为 `gridmap_v2` + `proving_lane`，
  平地 50 m 走廊，`noon_clear`，TOD `12:00`；
- P 的 `proving` 划分保持 `holdout` 不变；本阶段只写
  `calibration_live` 的标定帧，不把 P 的标定帧写入 proving
  池、训练集或评测集，也不改变 P 的留出用途；
- 每站一个**独立 attempt**，四站四次采集，串行；
- 姿态与 Stage 3m 完全相同：
  - 站点 8/10/14/18/22/26 m × 横向 0 × yaw 0（6 个）；
  - 18 m × 横向 −2 m × yaw 0；
  - 18 m × 横向 +2 m × yaw 0；
- 4 视角：`front_main`、`front_narrow`、`cal_high`、`cal_low`；
- 每姿态每视角 3 帧，落稳 0.6 s；
- 预算：4 站 × 8 姿态 × 4 视角 × 3 帧 = **384 帧**；
- 目标：`local_blue_panel_v1`，每站 `station_m=35`、
  `lateral_m=0`、`yaw_deg=0`；mod SHA-256
  `f957f1b7…d41ef5`、DAE SHA-256 `3079263b…b32b`、材质
  `m5_calibration_blue` 与 Stage 3m 相同；
- 采集前显式注册材质，记录 `target_materials.response=ok`；
- 采集门禁沿用：单实例、帧清单 SHA-256、`EVIDENCE_READY`、
  `engine_gone=true`、`ownership_verified=true`、TOD 匹配。

### 2.2 数据隔离与失败处理

- Stage 3n **不复用** `attempt_fpz2zh2p` 或更早的 Stage 3a–3m
  帧；这些只作历史证据/诊断，不进入本阶段拟合、初值、折或
  目标门统计；
- 每站 attempt 必须完整；若采集因**操作性原因**失败（引擎未
  就绪、缺 `beamngpy`、帧清单不完整、环境读回失败），可保留
  失败 attempt 后用同一冻结参数重试一次；不得改站点、姿态、
  角色、目标位置或帧数；
- 若完整 attempt 的目标门失败，**不重试、不换姿态、不换站点**；
  该站记 `UNKNOWN/target_not_usable`，整阶段 `UNKNOWN`，不拟合；
- 任一站点 attempt 非 `EVIDENCE_READY`、帧数不是 96、目标门
  未过，整阶段 `UNKNOWN`；不得用其余三站先拟合再补第四站；
- 站点标签重复、缺失、顺序不符或 attempt 目录不唯一 → 拒绝
  分析，不产生 partial verdict。

## 3. 观测

### 3.1 目标门（不变）

- `blue_mask` 最大连通区 ≥300 px；
- 目标 bbox IoU ≥0.55（对引擎角点投影框）；
- 每姿态/视角 2/3 帧；每视角 ≥6/8 姿态；每站 ≥24 目标帧；
- 每站必须四视角各 8/8 姿态通过；任何一视角不足即该站
  `UNKNOWN/target_not_usable`；
- 每姿态/视角用 3 帧的中位框与中位深度形成 **1 个**姿态级
  目标观测；每站 32 个目标观测（4 视角 × 8 姿态），四站
  **128 个**。

### 3.2 目标残差（与 Stage 3m 相同）

对每个通过目标门的样本：

- 预测框：8 个已知角点按 `fx_v/cx_v/gz_off/cam_dx_off` 投影；
- 尺寸残差（米）：
  - `w_err = (obs_w − pred_w) × depth / fx_v`；
  - `h_err = (obs_h − pred_h) × depth / fx_v`；
- 中心残差（米，只取 u）：
  - `u_err = (obs_u_center − pred_u_center) × depth / fx_v`；
- 每样本 3 个残差，权重 **0.5**；判定用**未加权**米制值；
- v 中心/上下边只作诊断，不进入拟合。

### 3.3 中心线与验证线

- `gz_off` 只由**中心直线位**（`lateral_m=0`、`yaw_deg=0`）估计，
  使用 `front_main`、`front_narrow`、`cal_high` 三个视角；
- 每站 `fit_center` 样本数：6 姿态 × 2 线位 × 3 视角 = **36**，
  四站 **144**；每站另采 `cal_low` 与 ±2 m 线位，只作验证；
- `cal_low`、`lat_pos`、`lat_neg` 全部报告中位/最大与逐姿态值，
  作为 R-5/真值链诊断，不参与本阶段 verdict；
- 线位残差若在留出站点仍大，不能反推修改
  `fx/cx/gz/cam_dx_off`，也不能据此删站点或挑折。

## 4. 模型与拟合

### 4.1 联合模型（10 参数，共享）

- 每视角 `fx_v/cx_v`（4×2 = 8）；
- 共享 `gz_off`（1）；
- 共享 `cam_dx_off`（1，车辆右向轴，单位米）；
- 四站**共用同一组 10 参数**；不引入每站 `cx`、每站 `gz`、
  每站 `cam_dx` 或每站姿态修正；
- `cam_dx_off` 加到所有视角的相机安装点：
  `C = pos + Rv @ (mount_offset + [cam_dx_off, 0, 0])`；
- 固定 `fy=fx`、`cy=HEIGHT/2`、offset/pitch/roll 用保存的声明基；
- 残差向量：128 个目标观测的宽/高/中心 u（权重 0.5）+
  144 个中心线残差；`cal_low`/±2 m 不进入；
- 求解器与 Stage 3m 相同：`max_nfev=1200`、
  `ftol=xtol=gtol=1e-9`、线性 loss；
- 边界：`fx∈[0.8,1.25]×声明`、`cx∈center±25 px`、
  `gz∈[-0.5,0.5]`、`cam_dx_off∈[-1.0,1.0]`；
- 参数/目标观测 ≈ 10:128，参数/目标残差 ≈ 1:38；不靠增加
  每站自由度换拟合。

### 4.2 多起点

- 从声明 `fx`、`0.95×`、`1.05×` 三个初值各拟合一次；
- 三次 `cam_dx_off` 均从 **0** 开始，不得用 Stage 3m 的
  −0.3163 m 或任何历史值作初值/先验；
- 取 cost 最小者；报告三次的 cost、状态、`nfev`、参数和
  `bound_hit`；
- 三次都必须收敛；任一不收敛或贴边 → 不通过。

### 4.3 每站独立拟合（站间稳定性）

- 对每站单独做 10 参数 `fit_multistart`（同样三次起点、
  `cam_dx_off` 从 0），得到 4 组独立参数；
- 这 4 组只用于**站间稳定性**判据和诊断，不作为最终标定值，
  也不用它们替换联合拟合；
- 四站全部报告，不挑“最好”的站点。

### 4.4 留一站点（LOSO，主确认）

- 4 折：每次用 3 站拟合 10 参数，预测留出站的 32 个目标观测；
- 每折也独立 `fit_multistart`（三次起点、`cam_dx_off=0`），
  不使用全数据解 warm start，避免信息泄漏；
- 每折报告留出站目标宽/高/中心 u 的中位/最大、逐视角分量、
  参数和 `bound_hit`；
- 另报告留出站 `fit_center` 线位残差（中位/最大）作为
  **验证诊断**，不参与 verdict；`cal_low`/±2 m 同样只报告。

### 4.5 `fx` 剖面（联合数据）

- 对每个视角，把联合拟合的 `fx` 固定为 `0.80–1.25×`（步长
  0.05），每个 factor（含 1.0）都重拟合其余 9 个参数
  （该视角 `cx`、共享 `gz_off`、共享 `cam_dx_off`）；
- 统计 `|线残差| + |目标残差|` 的组合中位，以 factor=1.0
  为基线；
- ±5%（0.95/1.05）任一侧 <2× → 该视角 `fx` 未识别；
- ±10%（0.90/1.10）只报告，不参与判定；0.80–0.90 与
  1.10–1.25 也只用于检查脊外是否还有第二个低残差盆地，
  不作为判定因子；
- 剖面 warm start 用联合全数据拟合解；固定 `fx` 后其余参数
  仍受同样边界约束。

## 5. 判据（不放宽）

全部满足才记为四站确认：

1. **数据门**：4/4 站 `EVIDENCE_READY`、每站 96 帧、帧清单
   `actual=declared=96`、`engine_gone=true`、
   `ownership_verified=true`、目标材质 `response=ok`、TOD 匹配；
2. **目标门**：4/4 站、每站 4 视角各 8/8 姿态、≥24 目标帧；
   每站 32 个姿态级目标观测；
3. **LOSO 目标**：4/4 折留出站目标残差（宽/高/中心 u 合并，
   未加权米制）中位 ≤0.05、最大 ≤0.10；每折都报告，不挑折；
4. **`fx` 剖面**：4 个视角的 ±5% 两侧都 ≥2×（联合四站数据）；
5. **站间稳定性**：
   - 每站独立 10 参数拟合的 `fx` 相对极差 ≤5%（按视角，
     极差/四站均值）；
   - `cx` 极差 ≤2 px；
   - `gz_off` 极差 ≤0.05 m；
   - `cam_dx_off` 极差 ≤0.05 m；
   - LOSO 4 折参数极差同样满足上述上限；
6. **多起点**：联合拟合三次的 `fx` 相对极差 ≤5%，
   `cam_dx_off` 极差 ≤0.05 m；三次都收敛；
7. **无贴边**：联合拟合、4 个每站拟合、4 个 LOSO 折、
   4 个视角剖面的**判定因子**（0.95/1.00/1.05）中，任何参数
   都不得贴边（相对边界 1e-6）；0.80–0.90 与 1.10–1.25 的
   极值剖面只作脊诊断，贴边照实记录，不参与 verdict。

判定顺序：

- 数据门或目标门失败 → `UNKNOWN`（`data_not_ready` /
  `target_not_usable`），不拟合；
- 任一参数贴边 → `NOT_IDENTIFIED/bound`；
- LOSO 目标失败 → `NOT_IDENTIFIED/site_holdout`；
- 剖面 <2× → `NOT_IDENTIFIED/fx_ridge`；
- 站间稳定性失败 → `NOT_IDENTIFIED/site_stability`；
- 多起点失败 → `NOT_IDENTIFIED/multistart_unstable`；
- 全部通过 → **`CALIBRATED_STAGE3`**（仅四站相机几何标定证据）。

`CALIBRATED_STAGE3` 不等于：
- R-5 右线偏移来源已解决（R-5 仍 `UNKNOWN`）；
- `training_qualified=true`；
- P4 可进入；
- 可把参数写入运行时/生产配置；
- 可训练、评测或晋级模型。

## 6. 失败解释

- **某站目标门失败**：该站目标/观测协议不可用；整阶段
  `UNKNOWN`，不换姿态、不重试挑帧、不用其余三站补判；
- **LOSO 目标失败**：同一组 10 参数不能预测留出站目标几何；
  结论是四站不可识别，不删站点、不增加每站自由度、不调
  0.05/0.10；
- **站间 `cam_dx_off` 不稳定**：单站共享偏移不能外推到四站；
  不改用 Stage 3m 的 −0.3163 m 先验，不挑站；
- **`fx` 剖面 <2×**：目标尺寸在四站数据上仍不足以识别 `fx`；
  不降 2×，不换目标资产；
- **验证线位仍大**：作为 R-5 诊断记录，不反推修改参数；
- **多起点/贴边失败**：记为不可识别/边界解，不把某一起点
  的结果当作标定值。

## 7. 实现边界

预计改动（预注册提交后再另提交，不与本文混提）：

- `scripts/m5_calibration_multiview_fit.py`：
  - 新增 Stage 3n 四 attempt 入口（例如
    `--attempts <S1> <S2> <S3> <P> --target --target-measurement
    mesh_size --target-primary --target-shared-dx --four-site`）；
  - 逐站加载并校验 `EVIDENCE_READY`、站点唯一/完整、目标门；
  - 联合 `fit_multistart`、每站独立 `fit_multistart`、
    4 折 LOSO、联合 `fx` 剖面、站间/折间稳定性；
  - 输出 `joint_fit`、`site_fits`、`site_holdout`、
    `site_stability`、`multi_start`、`fx_profile`、
    `validation_lines`、`criteria`、`verdict`；
  - 沿用 `--out` 拒绝覆盖已有 JSON；
- `tests/test_calibration_live.py`：
  - 合成四站、共享非零 `cam_dx_off` 与每站目标投影的恢复；
  - 留一站点预测与 4 折全部报告；
  - 站间/折间 `fx/cx/gz/cam_dx` 极差与无贴边；
  - 重复站点、缺站、非 `EVIDENCE_READY` 拒绝；
  - 多起点 `cam_dx_off` 初值为 0；
- 采集侧复用 `m5_calibration_capture.py`，无新资产、无新材质；
- 若 live 前发现需要改变资产/姿态/观测/判据，必须先改本文并
  说明理由；不得在 live 后修改。

## 8. 采集命令（授权后执行）

每站一次，串行；示例 S1，S2/S3/P 只改 `--site`：

```
.venv/Scripts/python.exe scripts/m5_calibration_capture.py --run \
  --site S1 \
  --roles front_main front_narrow cal_high cal_low \
  --stations 8 10 14 18 22 26 --laterals 0 -2 2 --yaws 0 \
  --frames-per-pose 3 --settle-s 0.6 \
  --target --target-kind panel --target-asset local_blue_panel_v1 \
  --target-station 35 --target-lateral 0 --target-yaw 0
```

- 每站启动前确认没有已有 BeamNG 进程；任一站未
  `EVIDENCE_READY` 就停止后续站点，不并发；
- 采集只写 `logs/m5_seg/calibration_live/`；不写池、不重导出；
- 四站完成后再运行四站拟合，输出
  `logs/m5_seg/proving_diagnostics/calibration_stage3n_fit_<日期>.json`；
- 在用户明确授权 live 前，本文不启动任何 BeamNG、不写
  `calibration_live`。

## 9. 边界

- 本阶段仍是 `noon_clear`、静态靶面、四个平地站点；鱼眼、
  `cal_roll`、R-5、标签、池、训练集、模型、门禁均不改变；
- 从单站模型到四站联合模型是**验证范围变化**，不是降低门槛：
  0.55、2/3、6/8、24、0.05/0.10、2×、5%、2 px、0.05 m
  全部保留，且新增站间/折间稳定性；
- 单站 Stage 3m 的 `UNKNOWN/single_site_target_feasibility`
  保持；Stage 3n 只在其后另行判定；
- 所有 Stage 3a–3m 的 verdict、帧和日志保留，不回写、不重导出。

## 10. 修订案（live 前，2026-11-13）

初稿 §5 第 7 条把剖面的全部 factor（含 0.80/0.85/1.15–1.25）
都纳入“无贴边”，与 §4.5 “±10% 只报告、极值只查脊外盆地”
不一致。现明确：**只有判定因子 0.95/1.00/1.05 的剖面拟合**
参与无贴边判据；0.80–0.90 与 1.10–1.25 的极值剖面仍全部
报告，贴边照实记录，但不改变 verdict。该修订不改变
0.55、0.05/0.10、±5% 的 2×、5%、2 px、0.05 m 或任何
数据/模型要求，只修正“极值脊诊断”和“判定因子”的范围；
修订发生在任何 Stage 3n live 采集之前。

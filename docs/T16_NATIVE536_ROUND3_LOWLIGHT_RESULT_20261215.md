# 原生 536×403 Round-3 单种子低光探索结果（2026-12-15）

> 状态：**单种子只读诊断结果，永久不可晋级、不可部署**。本轮按
> `docs/T16_NATIVE536_ROUND3_LOWLIGHT_PREREG_20261215.md`（SHA256
> `c0009ca50b3a39125dc51342ea9cdb23da1afaea8ff81203d0d42ba874e1452d`）
> 在隔离目录 `logs/experiments/native536_round3_explore/seed2026_lowlight/`
> 完成训练与诊断，未修改任何冻结预注册、阈值、部署权重或 Round-2 产物。
> 本文只报告事实；`promotion_pass=false` 的 Round-2 结论仍永久留档。

## 1. 结论

- 训练凭证有效：`returncode=0`、40 epoch、`steps_done=12000`、
  `stopped_by=epochs`、`errors=[]`、`source_unchanged=true`、
  `lowlight_provenance_verified=true`。
- 冻结诊断判据：**`diagnostic_target_pass=false`（6/7 通过）**。
- 唯一失败项：`night_clear_bg_to_asphalt_le_0_08`。探索 checkpoint 在
  `P_fold/night_clear` 的 `background_called_asphalt = 0.148899`
  （65,109 px），高于冻结目标 `≤0.08`；相对 Round-2 `s2026_last`
  的 `0.184122`（80,511 px）下降 **3.52pp**（少 15,402 px，−19.13%），
  但仍高于目标 6.89pp，也高于部署参考 `0.053752`（23,504 px）9.51pp。
- 其余 6 项均通过：`training_valid`、`c1_pass`、`c3_12_of_12`（12/12）、
  `p_noon_line_iou_ge_deployed`、`holdout_west_clean_line_iou_ge_deployed`、
  `f56_no_regression`。
- 按预注册 §6 止损：本轮探索到此为止；**不调参、不换 seed、不追加训练臂**。
  不据此部署/替换权重，不宣称动态闭环或实车能力。后续如需夜间/暗背景
  扩池，只能走 `docs/T16_NATIVE536_P1_HOLDOUT_PROPOSAL_20261215.md` 的
  资产 B 独立预注册（严禁混入 `P_fold` / 评估近邻帧），并先送审。

## 2. 训练与凭证核验

| 项目 | 实际值 | 预注册要求 | 结果 |
| --- | --- | --- | --- |
| 返回码 | 0 | 0 | 通过 |
| 训练耗时 | 5904.3 s（约 98.4 min） | — | 记录 |
| epoch / steps | 40 epoch，12000 steps | 12000 steps | 通过 |
| 停止原因 | `epochs` | `epochs` | 通过 |
| 打印帧数 | train 2397 / val 161 / total 2558 / skipped 0 | 2397 / 161 / 2558 / 0 | 通过 |
| LINE/ROAD 凭证 | `LINE.measured=102320`、`ROAD.measured=102320`、`masked_frames=0`、`line_ignored_frames` 缺失/0 | 102320 / 102320 / 0 | 通过 |
| `train_args`（best 与 last） | `seed=2026`、`aug_lowlight=true`、`white_line_aug=0.0`、`aug_dappled_shadow=true`、`line_weight=2.0`、`paint_source=engine_verified` | 同上 | 通过 |
| `source_unchanged` | true | true | 通过 |
| 部署权重 SHA（训练前后） | `fb643d5a…d47e22`（未变） | 不变 | 通过 |
| 数据集 `dataset_id` | `e70167e9…52f68` | 同左 | 通过 |
| `errors` | `[]` | `[]` | 通过 |

产物 SHA256（`logs/experiments/native536_round3_explore/seed2026_lowlight/`）：

- `checkpoint_last.pt`：`c67c67ad0e2147602aac851ca028c4db7ca851150be52ed04060e1e307b653e3`
- `best.pt`：`3288fb453426eb1388ffc1054615dcd05614529bc36ba7aac5f8eba14d481356`
- 产物：`train.log`、`train_hist.json`、`curve.png`、`bn_anchor.json`、
  `diagnostics.json`、`summary.json`、`summary.md`。

## 3. 冻结诊断判据（7 项）

| criterion | pass | 实际值 | 阈值/参考 |
| --- | --- | --- | --- |
| `training_valid` | True | errors `[]` | 全部凭证通过 |
| `c1_pass` | True | `pass=True, bad={}, min=1.0`（trip mean/min 46–68 均为 1.0） | `criteria_c1` |
| `c3_12_of_12` | True | 12/12 | 12 |
| `night_clear_bg_to_asphalt_le_0_08` | **False** | **0.1488985091625102** | ≤ 0.08 |
| `p_noon_line_iou_ge_deployed` | True | 0.5231573497235816 | ≥ 0.5033915857605178 |
| `holdout_west_clean_line_iou_ge_deployed` | True | 0.5377960261016204 | ≥ 0.3671308263153506 |
| `f56_no_regression` | True | own_median 1.0、right_half_median 1.0、f56 own 1.0 / right_half 1.0 / grass 0.14、grass_max 0.18 | 下限 1.0 / 1.0 / 1.0 / 1.0，上限 0.14 / 0.18 |

### 3.1 P_fold 拆分（noon_clear 10 帧 / night_clear 3 帧）

| model | split | frames | bg→asphalt px | background_called_asphalt | line IoU | split C3 pass |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| deployed | noon_clear | 10 | 384,756 | 0.2634 | 0.5034 | True |
| deployed | night_clear | 3 | 23,504 | 0.0538 | 0.8826 | True |
| s2026_last | noon_clear | 10 | 367,294 | 0.2514 | 0.7227 | True |
| s2026_last | night_clear | 3 | 80,511 | 0.1841 | 0.9025 | False |
| explore | noon_clear | 10 | 363,528 | 0.2488 | 0.5232 | True |
| explore | night_clear | 3 | 65,109 | 0.1489 | 0.8962 | False |

夜间补充事实（同一混淆表）：explore 的 `P_night_clear` 线 IoU 0.8962
（s2026_last 0.9025、deployed 0.8826）；但三个模型的夜间沥青召回都极低
（deployed 0.0322、s2026_last 0.0328、explore 0.0325），即夜帧真实沥青
像素大量未被输出为 class-1。因此 bg→asphalt 下降不能被解读为夜间路面
感知已达标，需在后续协议中同时监控夜间真路面覆盖。

### 3.2 冻结 C3 12 项（explore 相对 deployed）

| item | value | delta | pass |
| --- | ---: | ---: | --- |
| holdout_west_clean.background_iou | 0.9215 | +0.0615 | True |
| holdout_west_clean.asphalt_iou | 0.8734 | +0.0841 | True |
| holdout_west_clean.line_iou | 0.5378 | +0.1707 | True |
| holdout_west_clean.miou | 0.7776 | +0.1054 | True |
| holdout_west_clean.asphalt_precision | 0.9374 | +0.0574 | True |
| holdout_west_clean.background_called_asphalt | 0.0341 | −0.0307 | True |
| P_fold.background_iou | 0.6947 | −0.0118 | True |
| P_fold.asphalt_iou | 0.5037 | +0.0013 | True |
| P_fold.line_iou | 0.5881 | +0.0321 | True |
| P_fold.miou | 0.5955 | +0.0072 | True |
| P_fold.asphalt_precision | 0.6002 | −0.0072 | True |
| P_fold.background_called_asphalt | 0.2258 | +0.0107 | True |

### 3.3 线指标

| model | set | line IoU | precision | recall | pred/true px |
| --- | --- | ---: | ---: | ---: | ---: |
| deployed | holdout_west_clean | 0.3671 | 0.7733 | 0.4114 | 0.5320 |
| deployed | P_noon_clear | 0.5034 | 0.5773 | 0.7973 | 1.3812 |
| deployed | P_night_clear | 0.8826 | 0.9570 | 0.9190 | 0.9603 |
| s2026_last | holdout_west_clean | 0.5125 | 0.7251 | 0.6361 | 0.8772 |
| s2026_last | P_noon_clear | 0.7227 | 0.7602 | 0.9362 | 1.2315 |
| s2026_last | P_night_clear | 0.9025 | 0.9435 | 0.9541 | 1.0113 |
| explore | holdout_west_clean | 0.5378 | 0.7141 | 0.6854 | 0.9597 |
| explore | P_noon_clear | 0.5232 | 0.7383 | 0.6422 | 0.8698 |
| explore | P_night_clear | 0.8962 | 0.9428 | 0.9477 | 1.0052 |

### 3.4 C1/C2 与 f56 诊断

- C1：explore `pass=True`，46–68 帧沥青占比最小 1.0、均值 1.0；
  `s2026_last` 同样通过；deployed 不通过（min 0.3833、mean 0.47029）。
- C2（旧口径，本轮非门槛，仅诊断；见 C2 真值口径提案草稿）：
  explore 仅第 15 帧失败（57 格 vs deployed 60 格，跌 3 格）；`s2026_last`
  失败 6 帧（6、8、11、12、13、15）；deployed C2 通过。
- f56/草肩：explore 与 `s2026_last` 相同——`own_median=1.0`、
  `right_half_median=1.0`、f56 own 1.0 / right_half 1.0 / grass 0.14、
  `grass_max=0.18`；deployed 为 own_median 0.4833、right_half_median
  0.2667、grass_max 0.14、f56 own 0.4833 / right_half 0.2667 / grass 0.08。
- `s51_x236` evidence-off 只读摘要（production_plane c1 检查/通过；road_plane_eval
  c1/c12 检查/通过）：deployed 57/52、57/47；`s2026_last` 54/54、54/54；
  explore 55/55、57/57。explore 配对帧 53、usable 61；c12 相对 c1
  `mean_frac_delta=0`、0 flips，仅可驾驶栅格平均多约 6–8 格。

## 4. 结果解读与边界

1. `--aug-lowlight` 使 seed=2026 的 night_clear 暗背景→沥青虚警从
   0.1841 降到 0.1489（−3.52pp），但未达到预注册的绝对 ≤0.08 目标；
   按冻结判据判定失败，不做事后阈值调整、不追加 seed、不重跑。
2. 同时观测到 `P_night_clear` 的真实沥青召回仍约 3.25%，说明当前低光
   增强并未同时解决夜间路面覆盖；夜间问题不能仅靠压低背景虚警一项指标
   判断。该事实支持后续扩池须同时覆盖暗背景负例与低光有线/路面正样本。
3. 白昼侧指标保持正向：C1 全过、C3 12/12 全过、P_noon 与 holdout 线 IoU
   均不低于 deployed、f56 草肩不外扩。
4. 本轮所有旧评估集（`P_fold`、`holdout_west_clean`、`s51_x236`）是选择集，
   不是独立终验；探索 checkpoint 只是诊断权重，永远不可部署。

## 5. provenance

- 冻结预注册：`docs/T16_NATIVE536_ROUND3_LOWLIGHT_PREREG_20261215.md`
  （SHA256 `c0009ca50b3a39125dc51342ea9cdb23da1afaea8ff81203d0d42ba874e1452d`）。
- trainer：`scripts/m5_train_seg.py` 提交 `5837653`，SHA256
  `3a0f6a5ddddeac67d33f778afaff5cccacbb85a53e3d0d6d37038c9e2165e4cc`；
  Round-3 runner：`scripts/m5_native536_round3_explore.py` 提交 `14d9c88`，
  SHA256 `126ae4675e0f4121decb911fc6df3c6d032bd0364d07ec3a575d31841ad89c87`。
- 输出目录：`logs/experiments/native536_round3_explore/seed2026_lowlight/`
  （`summary.md`、`summary.json`、`diagnostics.json`、`train.log`）。
- 冻结对照：Round-2 s2026_last
  `logs/experiments/native536_round2_3seed/seed2026/checkpoint_last.pt`
  SHA256 `020d02258769ae86a866f071faf1e06b73d402e9f0f493de33e26faed5f7be2e`；
  deployed `logs/m5_seg/seg_model/best.pt` SHA256
  `fb643d5af3d5967e61a623df9265344567ea933fa0b89c1635307dc463d47e22`
  （训练后复核未变）。
- 输入冻结池：`logs/m5_seg/curated_native536_20261211/`（2397+161=2558 帧，
  `dataset_id=e70167e92deda9ca82175cabf4047fc5fc11303af553210ad89cf6b5bcc52f68`）。
- 前序只读诊断：
  `logs/experiments/native536_round2_diagnostics/diagnostics_20261215_164308/`。
- 提案草稿（尚未冻结、不授权执行）：
  `docs/T16_NATIVE536_P1_HOLDOUT_PROPOSAL_20261215.md`、
  `docs/T16_NATIVE536_C2_TRUTH_REFERENCE_PROPOSAL_20261215.md`。
- 本结果不修改 Round-1/Round-2 冻结评估、阈值或 `s57_async2v2_prereg.json`。

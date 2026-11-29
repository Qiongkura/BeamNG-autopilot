# T16 独立物理标定 Stage 3p 结果：λ 修正观测四站确认（2026-11-14）

> 状态：**`CALIBRATED_STAGE3/four_site_confirmation`——Stage 3
> 系列首次四站标定确认。** 在全新四站 batch（384 帧）上，
> λ 修正蓝色度 50% 边观测 + 10 参数 target-primary 联合拟合
> 通过全部冻结判据：LOSO 4/4 折中位 0.0181–0.0207 m、最大
> 0.0600–0.0839 m；±5% 剖面最低 3.319×；站间/折间参数稳定；
> 多起点稳定；无贴边。
>
> 边界：`CALIBRATED_STAGE3` 仅表示**四站相机几何标定确认**
> （预注册 `T16_CALIBRATION_STAGE3P_PREREG_20261114.md`）。
> R-5 右线偏移仍未解决（`lat_pos` 验证残差 3.64–3.66 m 依旧）；
> `training_qualified=false`、P4 未进入、**参数未写入运行时**、
> 不构成模型晋级。修正常数 b 冻结自 Stage 3n/3o 帧
> （对旧 batch 是 in-sample 验证；本 batch 对观测模型是
> out-of-sample）。

## 1. 输入与采集证据

| 站点 | attempt | 帧数 | 状态 | `engine_gone` | `ownership` | 目标 mod SHA | 材质 | TOD |
| --- | --- | ---: | --- | :---: | :---: | --- | --- | --- |
| S1 | `attempt___70i8t3` | 96 | `EVIDENCE_READY` | true | true | `f957f1b7…d41ef5` | `ok` | 12:00 |
| S2 | `attempt_8mb84tz4` | 96 | `EVIDENCE_READY` | true | true | `f957f1b7…d41ef5` | `ok` | 12:00 |
| S3 | `attempt_1lll_3d8` | 96 | `EVIDENCE_READY` | true | true | `f957f1b7…d41ef5` | `ok` | 12:00 |
| P | `attempt_72jskime` | 96 | `EVIDENCE_READY` | true | true | `f957f1b7…d41ef5` | `ok` | 12:00 |

- 帧清单 `actual=declared=96`、`valid=true`；
- 采集窗口 `2026-11-14T08:47:50Z`–`08:52:51Z`，四站串行；
- 判定 JSON `tool_sha256` 与提交 `ea8d41c` 的脚本一致。

## 2. 目标门（四站通过）

| 站点 | 视角 | 接受姿态 | 目标帧 | IoU 中位 | IoU 范围 |
| --- | --- | ---: | ---: | ---: | ---: |
| S1 | front_main | 8/8 | 24 | 0.6536 | 0.6256–0.6747 |
| S1 | front_narrow | 8/8 | 24 | 0.6576 | 0.6239–0.6714 |
| S1 | cal_high | 8/8 | 24 | 0.6598 | 0.6274–0.6787 |
| S1 | cal_low | 8/8 | 24 | 0.6602 | 0.6315–0.6867 |
| S2 | front_main | 8/8 | 24 | 0.6467 | 0.6261–0.6737 |
| S2 | front_narrow | 8/8 | 24 | 0.6549 | 0.6422–0.6685 |
| S2 | cal_high | 8/8 | 24 | 0.6524 | 0.6390–0.6808 |
| S2 | cal_low | 8/8 | 24 | 0.6599 | 0.6458–0.6815 |
| S3 | front_main | 8/8 | 24 | 0.6564 | 0.6258–0.6728 |
| S3 | front_narrow | 8/8 | 24 | 0.6496 | 0.6242–0.6708 |
| S3 | cal_high | 8/8 | 24 | 0.6395 | 0.6268–0.6598 |
| S3 | cal_low | 8/8 | 24 | 0.6588 | 0.6343–0.6813 |
| P | front_main | 8/8 | 24 | 0.6578 | 0.6147–0.6749 |
| P | front_narrow | 8/8 | 24 | 0.6625 | 0.6252–0.6760 |
| P | cal_high | 8/8 | 24 | 0.6543 | 0.6170–0.6924 |
| P | cal_low | 8/8 | 24 | 0.6627 | 0.6309–0.6868 |

- 四站各 96/96 帧过目标门（全体 IoU 0.6147–0.6924）；
- IoU 门按整数 blob bbox 计算（预注册 §2.8，不变）。

## 3. 联合拟合与多起点

| 参数 | 值 |
| --- | ---: |
| `fx_front_main` | 306.4100 |
| `cx_front_main` | 267.4209 |
| `fx_front_narrow` | 630.7328 |
| `cx_front_narrow` | 266.5735 |
| `fx_cal_high` | 311.0699 |
| `cx_cal_high` | 267.5313 |
| `fx_cal_low` | 309.1277 |
| `cx_cal_low` | 267.0668 |
| `gz_off` | 0.340021 |
| `cam_dx_off` | −0.327857 |

- 全数据 cost `0.06729695`，`bound_hit=[]`；
- 联合目标残差（128 目标 / 384 残差）：宽度中位/最大
  `0.0216/0.0540`、高度 `0.0255/0.0829`、中心 u
  `0.0113/0.0553`；合并 `0.0196/0.0829`；加权
  `0.0098/0.0415`；
- 多起点：1.00×/0.95× cost `0.06729695`、1.05×
  `0.06729698`，`fx` 相对极差 ≤1.75e-5，`cam_dx_off` 极差
  `4.0e-5 m`，无贴边。

## 4. 留一站点（4 折）：全部通过

| 留出站 | 中位 (m) | 最大 (m) | 宽最大 | 高最大 | 中心 u 最大 | `cam_dx_off` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | 0.0194 | 0.0839 | 0.0552 | 0.0839 | 0.0507 | −0.3254 |
| S2 | 0.0207 | 0.0825 | 0.0481 | 0.0825 | 0.0551 | −0.3281 |
| S3 | 0.0199 | 0.0630 | 0.0508 | 0.0630 | 0.0468 | −0.3259 |
| P | 0.0181 | 0.0600 | 0.0520 | 0.0600 | 0.0451 | −0.3300 |

- 中位 4/4 折 ≤0.05、最大 4/4 折 ≤0.10（与 Stage 3n/3o 的
  S3 失败格 0.1162/0.1194 m 对照：λ 修正后消失）。

## 5. `fx` 剖面与参数稳定性

| 视角 | −5% | +5% | 判定 |
| --- | ---: | ---: | --- |
| front_main | 3.319× | ≥3.319 | 通过 |
| front_narrow | 4.571× | — | 通过 |
| cal_high | 3.854× | — | 通过 |
| cal_low | 9.900× | — | 通过 |

（表中数值为两侧较低者；全侧 ≥2×。）

- 每站独立拟合 `fx` 相对极差：front_main 0.035%、
  front_narrow 0.077%、cal_high 0.186%、cal_low 0.205%
  （≤5%）；`cx` 极差 ≤0.39 px（≤2 px）；`gz_off` 极差
  `0.00468 m`、`cam_dx_off` 极差 `0.00792 m`（各 ≤0.05 m）；
- LOSO 折间 `cam_dx` 极差 `0.00469 m`、`gz` 极差 `0.0016 m`；
- 无贴边。

## 6. 验证线位（不参与 verdict）

| 站点 | fit_center 中位/最大 | cal_low_center 中位/最大 | lat_pos 最大 | lat_neg 最大 |
| --- | ---: | ---: | ---: | ---: |
| S1 | 0.0138/0.0633 | 0.0213/0.0869 | 3.6464 | 0.0776 |
| S2 | 0.0128/0.0652 | 0.0277/0.0998 | 3.6463 | 0.0743 |
| S3 | 0.0128/0.0475 | 0.0245/0.0688 | 3.6384 | 0.0775 |
| P | 0.0134/0.0618 | 0.0290/0.0873 | 3.6559 | 0.0544 |

- `lat_pos`（+2 m 近场右线）四站最大仍 3.638–3.656 m——
  **R-5 右线偏移来源未解决**，与标定确认无关（按预注册
  只作诊断）。

## 7. verdict 与边界

- `verdict=CALIBRATED_STAGE3`、
  `reason=four_site_confirmation`；十项判据全过
  （数据门、目标门、目标计数、每站拟合收敛、LOSO、剖面、
  站间稳定性、折间稳定性、多起点、无贴边）；
- 观测 = λ 修正蓝色度 50% 边（`mesh_size_lambda`），常数
  `b` 冻结自 Stage 3n/3o 机理诊断（跨 batch 斜率一致
  −0.041…−0.076 m/px），对旧 batch in-sample、对本 batch
  **out-of-sample**；
- **不写入运行时标定**；不改标签/池/模型/门禁；
  `training_qualified=false`、P4 未进入、R-5 仍 `UNKNOWN`；
- 按开发方案 P4 入口链，下一步是**真值链复核**
  （用四站标定复核左/右线偏移、跨度和 C 残差，处理 R-5），
  必须另行预注册；
- 所有 Stage 3a–3o 的 verdict、帧和日志保留，不回写。

## 8. 产物与代码

- S1：`logs/m5_seg/calibration_live/attempt___70i8t3/`
- S2：`logs/m5_seg/calibration_live/attempt_8mb84tz4/`
- S3：`logs/m5_seg/calibration_live/attempt_1lll_3d8/`
- P：`logs/m5_seg/calibration_live/attempt_72jskime/`
- 判定 JSON：
  `logs/m5_seg/proving_diagnostics/calibration_stage3p_fit_20261114.json`
- 预注册：`T16_CALIBRATION_STAGE3P_PREREG_20261114.md`
- 验证决策：`T16_CALIBRATION_STAGE3P_VALIDATION_20261114.md`
- 代码：`ea8d41c`（`mesh_size_lambda` 观测 + `subpixel_edge_frame`
  + 判定路径接受该测量 + 测试）

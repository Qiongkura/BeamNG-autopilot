# T16 独立物理标定 Stage 2c 结果（4 站新采集，2026-11-13）

> 预注册：`T16_CALIBRATION_STAGE2C_PREREG_20261113.md`（先于
> 本轮执行提交）。本文分别记录：
>
> 1. **replay（开发集，仅诊断）**：用 Stage 2b 四站帧开启测量门
>    重跑；阈值来自这批数据，不能当确认证据。
> 2. **confirmatory（确认集）**：四站全新采集 576 帧，开启测量门
>    拟合并按预注册判据判定。
>
> 结论：确认集判 **`NOT_IDENTIFIED/site_holdout`**。门成功删除了
> +2 m 近场双峰样本（3 m 级残差消失），但站点/姿态留出和 3 个
> 视角的 `fx` 剖面仍未过；没有放宽任何判据。R-5 仍 `UNKNOWN`，
> P4 未进入，`training_qualified=false`。

## 1. 结论摘要

- **测量门只拒绝了目标样本**：确认集 372/384 样本通过；12 个被拒
  样本全部是 `cal_low` +2 m 右线 p09–p11（每站 3 个），逐帧原因
  为 `node_mad` / `bimodal_node`；其余视角/姿态 100% 通过。
- **验收下限通过**：每站 `cal_low` 21/24（0.875），其余视角
  24/24；留姿态组 84/96/92/92/128，均 ≥24。
- **确认集判定 `NOT_IDENTIFIED/site_holdout`**：
  - 全数据 372 样本，中位 **0.02250 m**、最大 **0.10327 m**；
  - 留一站 P/S1/S2/S3 中位 **0.0233/0.0232/0.0190/0.0219 m**，
    最大 **0.0901/0.0814/0.0836/0.1127 m**；S3 最大超 0.10；
  - 留姿态：lat_pos 0.0239/0.1344、lat_neg 0.0331/0.1712、
    yaw_pos 0.0307/0.1015、yaw_neg 0.0232/0.0779、
    center 0.0276/0.0832；前三组最大超 0.10；
  - `fx` 剖面 ±5%：`cal_high` 3.99×、`cal_low` 1.28×、
    `front_main` 1.23×、`front_narrow` 1.51×；后三者 <2×。
- **最大残差已从 3.28 m 降到 0.1033 m**（S3 p11
  `front_narrow` 右线 +2 m），不再是双峰/错误线关联；但“没有
  3 m 离群”不等于“标定通过”。
- **replay 也判 `NOT_IDENTIFIED/site_holdout`**（P 站最大
  0.1047 m；剖面 2.92/1.39/1.29/1.58），说明门在开发集上的
  改善是真实的，但确认集独立复现了“仍不识别”的结论。
- 参数稳定（`gz` 极差 0.00248 m、无贴边）不能替代残差/剖面判据。

## 2. 执行与证据

### 2.1 确认集采集

| 站点 | attempt | 帧数 | 状态 | `cal_low` 漆像素 |
| --- | --- | ---: | --- | ---: |
| S1 | `attempt_7badb6ns` | 144 | `EVIDENCE_READY` | 8970 |
| S2 | `attempt_ndch4gc7` | 144 | `EVIDENCE_READY` | 8988 |
| S3 | `attempt_oml262p1` | 144 | `EVIDENCE_READY` | 9000 |
| P | `attempt_kuqmskb4` | 144 | `EVIDENCE_READY` | 8961 |

- 四站均单实例串行、TOD 12:00 匹配、天气 clear 读回、engine
  已清理、`ownership_verified=true`；每站 12 姿态 × 4 视角 ×
  3 帧 = 144 帧，共 **576 帧**。
- `cal_low` 几何仍为 `(0,2.6,0.8)`、pitch −6°；首帧漆像素
  8961–9000，非遮挡。
- 采集前确认无其他 BeamNG 进程；每站结束后引擎集合为空。

### 2.2 replay（开发集）

- 输入：Stage 2b 重采四站 `attempt_4pm5i328`、`attempt_5esd99go`、
  `attempt_mxfm5rse`、`attempt_k4h909hk`；
- 输出：`calibration_stage2c_replay_20261113.json`；
- 门拒绝 12 个 `cal_low` +2 m 右线样本，n=372；
- 该结果只用于检查门实现/估计改善，**不是** Stage 2c 通过证据。

## 3. 测量门执行结果

### 3.1 确认集验收

| 站点 | `cal_high` | `cal_low` | `front_main` | `front_narrow` |
| --- | ---: | ---: | ---: | ---: |
| S1 | 24/24 | 21/24 (0.875) | 24/24 | 24/24 |
| S2 | 24/24 | 21/24 (0.875) | 24/24 | 24/24 |
| S3 | 24/24 | 21/24 (0.875) | 24/24 | 24/24 |
| P | 24/24 | 21/24 (0.875) | 24/24 | 24/24 |

留姿态组通过样本：`lat_pos` 84、`lat_neg` 96、`yaw_pos` 92、
`yaw_neg` 92、`center` 128；`measurement_gate.pass=true`。

拒绝明细（四站相同）：`cal_low/right` p09（`node_mad`）、
p10/p11（`bimodal_node`），每站 3 个；没有误拒其他视角/线位。
`insufficient_gate_frames` 是样本级原因（3 帧均未过逐帧门），
逐帧原因保留在 JSON。

### 3.2 replay 验收

同样只拒绝 12 个 `cal_low` +2 m 右线样本，n=372；
`cal_low` 每站 21/24，其余 24/24。

## 4. 确认集拟合与判定

### 4.1 全数据

| 参数 | 拟合值 | 声明值/中心 | 偏差 |
| --- | ---: | ---: | ---: |
| `fx_cal_high` | 313.047 | 316.29 | −1.03% |
| `cx_cal_high` | 276.210 | 268 | +8.21 px |
| `fx_cal_low` | 313.134 | 316.29 | −1.00% |
| `cx_cal_low` | 278.588 | 268 | +10.59 px |
| `fx_front_main` | 309.580 | 316.29 | −2.12% |
| `cx_front_main` | 276.726 | 268 | +8.73 px |
| `fx_front_narrow` | 630.013 | 639.08 | −1.42% |
| `cx_front_narrow` | 283.086 | 268 | +15.09 px |
| `gz_off` | +0.3150 m | – | – |

残差中位 **0.02250 m**、最大 **0.10327 m**；无参数贴边。
按视角：`front_main` 0.0273/0.0825、`front_narrow`
0.0253/0.1033、`cal_high` 0.0110/0.0568、`cal_low`
0.0348/0.0844。最大残差是 S3 p11 `front_narrow` 右线
−0.1033 m，不再是 Stage 2b 的 3 m 双峰。

### 4.2 留一站（主判据）

| 留出站 | 中位 | 最大 | 贴边 |
| --- | ---: | ---: | --- |
| P | 0.0233 | 0.0901 | – |
| S1 | 0.0232 | 0.0814 | – |
| S2 | 0.0190 | 0.0836 | – |
| S3 | 0.0219 | **0.1127** | – |

S3 最大 0.1127 >0.10，主判据失败；四折中位均 ≤0.05。

### 4.3 留一姿态组

| 留出组 | 中位 | 最大 |
| --- | ---: | ---: |
| 横向 +2 m | 0.0239 | **0.1344** |
| 横向 −2 m | 0.0331 | **0.1712** |
| yaw +6° | 0.0307 | **0.1015** |
| yaw −6° | 0.0232 | 0.0779 |
| 中心（0 m/0°） | 0.0276 | 0.0832 |

三组最大超 0.10，次判据失败。

### 4.4 `fx` 剖面（±5%）

| 视角 | 0.95× | 1.05× | 是否 ≥2× |
| --- | ---: | ---: | --- |
| `cal_high` | 2.39 | 3.99 | 是 |
| `cal_low` | 1.28 | 1.15 | 否 |
| `front_main` | 1.23 | 1.14 | 否 |
| `front_narrow` | 1.41 | 1.51 | 否 |

`cal_low`/`front_main`/`front_narrow` 的 `fx` 仍没有被约束到
2×；这是确认集失败的第二条独立原因。

### 4.5 稳定性

跨 4 个留一站折：

| 参数 | 极差 | 相对均值 |
| --- | ---: | ---: |
| `fx_cal_high` | 0.413 | 0.13% |
| `fx_cal_low` | 0.846 | 0.27% |
| `fx_front_main` | 1.339 | 0.43% |
| `fx_front_narrow` | 2.750 | 0.44% |
| `cx` | 0.0295–0.1250 px | – |
| `gz` | **0.00248 m** | – |

`site_stability.stable=true`、无贴边；但残差/剖面已失败，
稳定性不作为通过证据。

### 4.6 判定

```
verdict = NOT_IDENTIFIED
reason  = site_holdout
```

## 5. replay 与确认集对比

| 指标 | replay（开发集） | 确认集 |
| --- | ---: | ---: |
| 门后样本 | 372 | 372 |
| 全数据中位/最大 | 0.02205 / 0.09694 | 0.02250 / 0.10327 |
| 留一站最大范围 | 0.0835–0.1047 | 0.0814–0.1127 |
| 留姿态最大范围 | 0.0893–0.2388 | 0.0779–0.1712 |
| `fx` 剖面 <2× 的视角 | `cal_low`/`front_main`/`front_narrow` | 同 |
| 判定 | `NOT_IDENTIFIED/site_holdout` | `NOT_IDENTIFIED/site_holdout` |

两者一致：门解决了“3 m 双峰”，但没有解决“内参/线位模型仍不
识别”。replay 的 P 站最大 0.1047 与确认集 S3 最大 0.1127 都是
同量级的边界失败，不是随机噪声差异。

## 6. 已经建立 / 没有建立

### 6.1 已经建立

1. 测量门按预注册工作：只拒绝 `cal_low` +2 m 右线的双峰/节点内
   离散样本，12/384，未误拒其他视角；验收下限通过。
2. 确认集独立复现：门后最大残差 0.1033 m，3 m 级离群消失；
   全数据中位 0.0225 m。
3. 但确认集仍 **`NOT_IDENTIFIED/site_holdout`**：S3 最大
   0.1127 m；三组姿态最大 0.1015–0.1712 m；三个视角 `fx`
   剖面 1.23–1.51×。
4. 稳定性/`gz` 一致性良好，说明共享 `gz` 与站点基线不是主要
   障碍；剩余问题更可能是 `fx/cx` 与线位测量的系统性退化。

### 6.2 没有建立

- 没有建立 `fx/cx/gz` 标定；没有达到 `CALIBRATED_STAGE2C`。
- 没有修 R-5：右线偏移的物理来源仍 `UNKNOWN`；本结果不能用于
  改标签/门禁/池。
- 没有解释为什么 `front_main`/`front_narrow`/`cal_low` 的 `fx`
  剖面仍平；地面漆线 + 单一时段/站点几何不足以提供独立焦距
  约束。
- 没有竖直标靶/已知高度目标；鱼眼未标定；`cal_roll` 仍未修复。
- 没有训练/评测/晋级，`training_qualified=false`。

## 7. 下一步（建议，未执行）

1. **不要放宽 0.05/0.10/2×**；当前失败是识别力不足，不是阈值
   太严。
2. 若要继续，优先做**独立几何激励**：已知高度的竖直标靶/标定板，
   或显著不同的俯仰/高度组合，让 `fx` 剖面出现真正的低谷；继续
   增加同型地面线站点只会重复当前退化。
3. 若要复用地面线，需要单独预注册“线位测量模型”的改进（例如
   逐节点深度/消失点联合约束），并明确它是否改变判定口径；不能
   在看到本结果后回头调门限或挑站点。
4. 任何新实验另立预注册；本文的 `NOT_IDENTIFIED` 不被 replay
   或任何事后三视角诊断覆盖。

## 8. 产物与复现

- 预注册：`T16_CALIBRATION_STAGE2C_PREREG_20261113.md`
- replay：
  `logs/m5_seg/proving_diagnostics/calibration_stage2c_replay_20261113.json`
- 确认集 attempts：
  `attempt_7badb6ns`（S1）、`attempt_ndch4gc7`（S2）、
  `attempt_oml262p1`（S3）、`attempt_kuqmskb4`（P）
- 确认集拟合：
  `logs/m5_seg/proving_diagnostics/calibration_stage2c_fit_20261113.json`
- 复现：

  ```
  .venv/Scripts/python.exe scripts/m5_calibration_multiview_fit.py \
    --attempts logs/m5_seg/calibration_live/attempt_7badb6ns \
               logs/m5_seg/calibration_live/attempt_ndch4gc7 \
               logs/m5_seg/calibration_live/attempt_oml262p1 \
               logs/m5_seg/calibration_live/attempt_kuqmskb4 \
    --roles front_main front_narrow cal_high cal_low \
    --measurement-gate \
    --prereg docs/T16_CALIBRATION_STAGE2C_PREREG_20261113.md \
    --out logs/m5_seg/proving_diagnostics/calibration_stage2c_fit_20261113.json
  ```

  拟合只读 attempt，不启动引擎；工具拒绝写池/采集/训练目录。

## 9. 边界

- 仍是地面漆线、`noon_clear` 单时段、无竖直标靶；Stage 2c 没有
  改变目标类型或测量模型，只加了测量门。
- 门阈值来自 Stage 2b 开发集；确认集是新的四站采集，二者独立。
  确认集失败后没有改阈值重跑同一批数据。
- `NOT_IDENTIFIED` 是预注册判据下的结论；replay 的最大值略低
  不改变确认集判定。
- 即使将来某轮通过，也只说明“这批地面上相机-渲染线位一致”，
  不自动修 R-5、标签、门禁或池。

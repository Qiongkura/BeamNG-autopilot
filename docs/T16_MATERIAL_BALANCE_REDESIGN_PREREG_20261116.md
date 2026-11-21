# 材质平衡重设计预注册（2026-11-16）

> 预注册先于实验。本文件冻结**重设计**的折、指标、重复数与判据；结果另立
> `T16_MATERIAL_BALANCE_REDESIGN_RESULT_*.md`。**不改任何既有门限。**
>
> 上一轮（`T16_MATERIAL_BALANCE_PREREG_20261116.md` / `..._RESULT_...md`）
> 四臂全部 FAIL，但结果文档 §7 判定**该轮设计失效**：噪声底 17.59 pp 大于
> 判据阈值 8.0 pp，且留出 west 把白线训练原料抽空。本文件是对该失效的
> 修正，不是对结果的重新解释。

## 1. 上一轮为什么失效（三条硬事实）

| 失效点 | 实测证据 | 后果 |
| --- | --- | --- |
| 噪声底 > 判据阈值 | 10 个同配置同种子 M0 复本的白线覆盖率 sd = **0.0896**，95% 半宽 **±17.55 pp**；判据要 +8.0 pp | 单次比较无法检出 |
| 留出 west = 抽空白线原料 | 白线帧 87/93 在 west；W 折留出 west 后训练侧只剩 italy 6 帧，且 `--split tail` 把这 6 帧全划到验证侧 → **训练侧实际 0 帧** | M1/M2/M3 都无原料，M2 空转 |
| 白线决策是场景级二值 | 黄线 31/31 目录十次训练判定一致（sd 0.0022），白线只有 22/31（sd 0.0896） | 有效样本量是目录数，不是行数 |

**根本矛盾**：白线只存在于 west（87 帧）与 italy（6 帧）。留出 west 就没
白线训练；训练含 west 就没白线留出。**必须在 west 内部切分。**

## 2. 折设计（冻结）

### 2.1 白线数据分布（实测，2026-11-16）

| 组 | 目录 | 帧 | 白线帧（占比 ≥0.30） |
| --- | ---: | ---: | ---: |
| **west** | 31 | 93 | **87** |
| italy | 2 | 6 | 6 |
| east | 17 | 51 | 0 |
| utah_early | 15 | 50 | 0 |
| utah_late | 6 | 18 | 0 |

west 的 31 个目录来自 **14 个 batch**（每个 offset 一个 batch）。实测各
batch 之间的相机世界位置中心相距 37–2871 m，**batch 内不同场景也相距数百
至千米**（如 off80 的 a0 在 (−1376,−729)、a1 在 (569,−817)、a3 在 (555,796)）。
因此**聚类单元是目录（31 个），不是 batch（14 个）**；按目录切分不会引入
同路段泄漏。

### 2.2 新折 `Wsplit`（冻结）

在 west 的 31 个目录上按 **batch 分层**切分（同一 batch 的目录整体分到
同一侧，进一步降低泄漏），目标留出侧 ≈1/3 目录、≈1/3 白线帧：

| 侧 | 目录 | 帧 | 白线帧 |
| --- | ---: | ---: | ---: |
| **训练侧**（west 部分） | 21 | 63 | **58** |
| **留出侧** | 10 | 30 | **29** |

训练集 = `utah_early + utah_late + east + italy + west(训练侧 21)` =
**61 目录 / 188 帧**，其中白线帧 **58 + 6 = 64**（上一轮 W 折训练侧是 0）。
留出集 = **west 留出侧 10 目录 / 30 帧**，白线帧 29。

**冻结的目录清单**（写死在本节，训练与评测都按此清单，不重新计算）：

留出侧 10 目录（`HOLD`）：

```
logs/experiments/t16_west_coast_usa_10x_export_20261102_off70/m5auto_a1_known_line_a1s0/front_main
logs/experiments/t16_west_coast_usa_10x_export_20261102_off85/m5auto_a0_known_line_a0s0/front_main
logs/experiments/t16_west_coast_usa_10x_export_20261102_off85/m5auto_a1_known_line_a1s0/front_main
logs/experiments/t16_west_expand_export_20261102_off45/m5auto_a0_known_line_a0s0/front_main
logs/experiments/t16_west_expand_export_20261102_off45/m5auto_a1_known_line_a1s0/front_main
logs/experiments/t16_west_expand_export_20261102_off45/m5auto_a3_known_line_a3s0/front_main
logs/experiments/t16_west_export_20261102_off20/m5auto_a0_known_line_a0s0/front_main
logs/experiments/t16_west_export_20261102_off20/m5auto_a1_known_line_a1s0/front_main
logs/experiments/t16_west_export_20261102_off20/m5auto_a2_known_line_a2s0/front_main
logs/experiments/t16_west_export_20261102_off20/m5auto_a3_known_line_a3s0/front_main
```

训练侧 21 目录（`TRAIN_WEST`）：

```
logs/experiments/t16_west_coast_usa_10x_export_20261102_off60/m5auto_a0_known_line_a0s0/front_main
logs/experiments/t16_west_coast_usa_10x_export_20261102_off60/m5auto_a1_known_line_a1s0/front_main
logs/experiments/t16_west_coast_usa_10x_export_20261102_off60/m5auto_a4_known_line_a4s0/front_main
logs/experiments/t16_west_coast_usa_10x_export_20261102_off65/m5auto_a2_known_line_a2s0/front_main
logs/experiments/t16_west_coast_usa_10x_export_20261102_off75/m5auto_a0_known_line_a0s0/front_main
logs/experiments/t16_west_coast_usa_10x_export_20261102_off75/m5auto_a1_known_line_a1s0/front_main
logs/experiments/t16_west_coast_usa_10x_export_20261102_off80/m5auto_a0_known_line_a0s0/front_main
logs/experiments/t16_west_coast_usa_10x_export_20261102_off80/m5auto_a1_known_line_a1s0/front_main
logs/experiments/t16_west_coast_usa_10x_export_20261102_off80/m5auto_a3_known_line_a3s0/front_main
logs/experiments/t16_west_coast_usa_10x_export_20261102_off95/m5auto_a0_known_line_a0s0/front_main
logs/experiments/t16_west_expand_export_20261102_off30/m5auto_a2_known_line_a2s0/front_main
logs/experiments/t16_west_expand_export_20261102_off30/m5auto_a4_known_line_a4s0/front_main
logs/experiments/t16_west_expand_export_20261102_off35/m5auto_a2_known_line_a2s0/front_main
logs/experiments/t16_west_expand_export_20261102_off35/m5auto_a3_known_line_a3s0/front_main
logs/experiments/t16_west_expand_export_20261102_off40/m5auto_a0_known_line_a0s0/front_main
logs/experiments/t16_west_expand_export_20261102_off40/m5auto_a3_known_line_a3s0/front_main
logs/experiments/t16_west_expand_export_20261102_off50/m5auto_a1_known_line_a1s0/front_main
logs/experiments/t16_west_expand_export_20261102_off50/m5auto_a3_known_line_a3s0/front_main
logs/experiments/t16_west_expand_export_20261102_off50/m5auto_a4_known_line_a4s0/front_main
logs/experiments/t16_west_expand_export_20261102_off55/m5auto_a1_known_line_a1s0/front_main
logs/experiments/t16_west_expand_export_20261102_off55/m5auto_a3_known_line_a3s0/front_main
```

**为什么留出侧只有 10 个目录**：这是白线数据量的硬约束。留出侧白线帧
29 个、目录 10 个，意味着**场景级指标的噪声会很大**（见 §3）。本预注册
用**增大重复数**而不是增大留出集来对抗噪声——后者需要新采集，本轮不做。

### 2.3 与既有折的关系

`Wsplit` **不是** 4 折 CV 的一部分，不进入 12 格矩阵，**不用于晋级判定**。
它是一个**机制检验折**：只回答"材质平衡干预是否改变了白线表征"。
晋级仍须走既有 4 折 × 2 seed 的完整矩阵，本预注册不替代、不降低该门。

## 3. 指标（冻结，全部左右分开）

主指标（留出侧，近带 0.55–0.90，**白线单独统计**）：

| 编号 | 指标 | 定义 |
| --- | --- | --- |
| **M-A** | 白线行覆盖率 | 命中行 / 真值行（现行口径，`eval_matbal_arms.py`） |
| **M-B** | 白线场景命中率 | 覆盖率 ≥0.5 的目录数 / 总目录数 |
| **M-C** | 白线概率均值 | line 概率在真值白线像素上的均值（模型分辨率） |
| **M-D** | 白线概率覆盖率 | line 概率 ≥0.3 的行占比（argmax 前） |

**四个指标都报告，但只有 M-A 作主判据**。理由：M-A 是既有口径，与历史
可比；其余三个是辅助诊断，用于判断"覆盖率变化是否伴随概率变化"。

**为什么不用 M-B 作主判据**：实测 M-B 的噪声底最大（sd 0.1326，95% 半宽
±26.0 pp），比 M-A 更差。改用 M-B 会让判据更难达成，不是改进。

### 3.1 噪声底（实测，10 个 M0 复本，W 折 31 目录）

| 指标 | mean | sd | 极差 | 95% 半宽 |
| --- | ---: | ---: | ---: | ---: |
| **M-A 行覆盖率** | 0.2530 | **0.0898** | 0.3059 | **±17.59 pp** |
| M-B 场景命中率 | 0.2806 | 0.1326 | 0.5161 | ±25.99 pp |
| M-C 概率均值 | 0.3076 | 0.0801 | 0.2390 | ±15.71 pp |
| M-D 概率覆盖率 | 0.3847 | 0.0893 | 0.2795 | ±17.51 pp |

**口径说明（两个数字都对，别混用）**：

- 上表 M-A 的 sd = **0.0898** 是**目录均值**口径（先算每个目录的覆盖率，
  再对 31 个目录取均值与 sd），与 §3.2 的重复数计算配套；
- §1 表格里的 sd = **0.0896**、95% 半宽 ±17.55 pp 是**行加权汇总**口径
  （`eval_matbal_arms.py` 输出的 `coverage` 字段，命中行总数/真值行总数）。
  两者差 0.0002，不影响任何结论，但报告时必须说清用的是哪个。

**这四个数字是本预注册最重要的输入**：它们说明"换指标"不解决问题
（最好也只有 ±15.7 pp），必须**增大重复数**。

### 3.2 重复数与可检出效应

单次比较的标准误（两臂独立、各 n 次）：

```
SE(diff) = sd * sqrt(2/n)
```

以 M-A 的 sd = 0.0898 计：

| n（每臂重复数） | SE(diff) | 95% 半宽 | 可检出（80% 功效） |
| ---: | ---: | ---: | ---: |
| 1 | 12.70 pp | 24.9 pp | 35.6 pp |
| 3 | 7.33 pp | 14.4 pp | 20.6 pp |
| **5** | **5.68 pp** | **11.1 pp** | **15.9 pp** |
| **10** | **4.02 pp** | **7.9 pp** | **11.3 pp** |
| 20 | 2.84 pp | 5.6 pp | 8.0 pp |

**冻结 n = 10（每臂 10 次训练）**。理由：

- n=10 时 95% 半宽 7.9 pp，恰好低于判据阈值 8.0 pp；
- 单次训练实测约 **80 秒**（40 epoch / 520 step，RTX 5070），10 次/臂
  × 2 臂（M0 + 一个干预臂）= 20 次 ≈ **27 分钟**，成本可接受；
- n=20 才能把可检出效应压到 8.0 pp，但成本翻倍，且本轮只需回答
  "干预是否有方向性效果"，不需要精确估计效应量。

**同时冻结**：每臂的 10 次训练只在 **seed 42** 上做（同种子、同数据、
同配置），差异纯粹来自训练随机性（`deterministic=False`）。这测的是
**训练噪声**，正是上一轮失效的来源。

## 4. 臂设计（2 臂，先做一轮筛选）

| 臂 | 改动 | 相对上一轮的变化 |
| --- | --- | --- |
| **R0 对照** | 现行 v28 配置，新折 `Wsplit` | 新折，训练侧有 58 白线帧 |
| **R1 白线类权重** | `--white-line-weight 3.0` | 用**修复后**的损失（加权平均） |

**为什么只做 M1 一个干预臂**：上一轮 M2 空转（选帧条件在训练侧为空），
M3 机制未测定。本轮先验证"训练侧有白线原料时，白线加权是否有效"。
M2/M3 留到 R1 有方向性结果后再预注册。

**R1 的参数不变**：`white_weight=3.0` 与上一轮相同，不因结果调整。
损失实现已修复（`sum(mw*per_px)/sum(mw*valid)`，`mw.squeeze(1)`），
由 `test_white_weight_keeps_loss_scale` 与
`test_white_weight_does_not_scale_with_batch_size` 锁定。

**训练参数**（逐字取自 v28，仅折不同）：

```
--seed 42 --epochs 40 --batch 8 --lr 0.001 --val-frac 0.2 --split tail
--line-weight 2.0 --line-tversky-weight 1.0 --line-cldice-weight 1.0
--line-tversky-alpha 0.3 --line-tversky-beta 0.7 --sampler legacy
```

**注意 `--split tail` 的陷阱**（上一轮踩过）：该参数把 runs 列表**末尾**的
20% 划为验证集。实测（2026-11-16，按预注册清单逐 run 统计）：

| runs 顺序 | val_frac | 训练帧 | **训练侧白线帧** | 验证侧白线帧 |
| --- | ---: | ---: | ---: | ---: |
| utah→east→italy→**west** | 0.20 | 151 | **31** | 33 |
| 同上 | 0.15 | 160 | 39 | 25 |
| 同上 | 0.10 | 170 | 49 | 15 |
| **west→italy→utah→east** | 0.20 | 151 | **64** | **0** |
| 同上 | 0.15 | 160 | 64 | 0 |
| 同上 | 0.10 | 170 | 64 | 0 |

**冻结：runs 顺序 = `west(训练侧 21) → italy → utah_early → utah_late → east`，
`--split tail --val-frac 0.2`。** 这样训练侧保住全部 **64** 白线帧
（58 west + 6 italy），满足 §5 判据 5 的 ≥60 要求。

**必须如实记录的取舍**：该顺序下**验证侧白线帧为 0**（尾部 37 帧全是
utah/east 的黄线场景）。后果：

- 内部 `val_mIoU` / `val_lineIoU` **不反映白线**，`best.pt` 的选择依据
  里没有白线信息。这是已知偏差，不是 bug。
- 本预注册的**评测不依赖内部验证集**：所有判据都在独立的 west 留出侧
  （10 目录 / 30 帧 / 29 白线帧）上算。内部 val 只用于选 checkpoint。
- 若担心该偏差，可以改成 `--split per-run`，但实测 per-run 在每目录仅
  3 帧时训练侧只有 **42** 白线帧（`max(1,int(3*0.05))=1` 每 run 必留 1 帧
  验证），**不满足判据 5**。因此 per-run 不可用。

**训练前必须核验**（已实现为训练脚本的日志，不是口头约定）：
`m5_train_seg.py` 在开启任一材质平衡开关时打印

```
[train] 白线帧（占比>=0.3）: 训练侧 N / 验证侧 M（材质平衡判据 5 要求训练侧 >= 60）
```

**口径与预注册 §2 一致**（白线像素占该帧 line 像素 ≥0.30），不是 `.any()`
（只要有一个白线像素就算）。两者实测差 95 帧 vs 64 帧，用错口径会让判据 5
空过。

**端到端冒烟验证（2026-11-16 已执行）**：按本节冻结的 runs 顺序实际跑了一次
R1，日志为

```
[train] 共 188 帧: 训练 151 / 验证 37
[train] 白线帧（占比>=0.3）: 训练侧 64 / 验证侧 0
```

与本节表格的预测**逐字一致**，判据 5 PASS。产物
`logs/m5_seg/seg_model_matbal_redesign_R1_s42_r1` 作为冒烟证据保留。

## 5. 判据（冻结）

主判据（留出侧 10 目录，近带 0.55–0.90，白线单独统计，**n=10 次/臂**）：

1. **白线覆盖率（M-A）** 相对 R0 提升 ≥ **+8.0 pp**，且
   95% CI 下界 > 0（即差异显著）；
2. **白线条件误差 p90 不上升**（≤ +2.0 cm）——防止用精度换覆盖率；
3. **黄线覆盖率不下降**（≥ −1.0 pp）——防止"只修白线、牺牲黄线"。

次判据：

4. 辅助指标 M-C（白线概率均值）同向（≥ 0）；
5. 训练侧白线帧数 ≥ 60（设计有效性检查，不是性能判据）。

**判据 1 的"显著"定义**：两臂各 10 次的均值差，用 Welch t 检验，
`p < 0.05` 且差值 ≥ 8.0 pp。两者同时满足才算通过。

**为什么仍用 +8.0 pp**：与上一轮一致，不因噪声大就放宽。上一轮的问题是
**测不出**，不是**门槛太高**。若 n=10 仍测不出，结论是"效应 < 11.3 pp
（可检出下限）"，这是有效结论，不是失败。

## 6. 失败条件（预先声明）

出现任一即判负，如实记录，不重试调参：

- 主判据 1–3 任一不满足；
- 训练侧白线帧数 < 60（设计失效，该轮作废，不计入结论）；
- 任一臂训练不收敛（内部 val mIoU < 0.75）；
- 留出侧白线帧数 < 25（与 §2.2 的 29 对照，不足说明切分出错）。

**预先声明的"测不出"结论**：若 n=10 下 95% CI 覆盖 0，则结论为
"效应量小于 11.3 pp（80% 功效可检出下限）"，**不判 H-Mat 成立或否证**。
这是本轮允许的合法结论之一，必须如实报告，不得改判据重跑。

## 7. 与上一轮的关系（必须写清）

| | 上一轮 | 本轮 |
| --- | --- | --- |
| 折 | W（留出全部 west） | **Wsplit**（west 内部切分） |
| 训练侧白线帧 | **0**（italy 6 帧被 split=tail 划走） | **64** |
| 留出侧白线帧 | 87（但训练侧无原料） | 29 |
| 重复数 | 1 次/臂 | **10 次/臂** |
| 噪声底 | 17.59 pp（事后测得） | 7.9 pp（事前设计） |
| 判据阈值 | +8.0 pp | +8.0 pp（不变） |
| 干预臂 | M1/M2/M3 | **仅 R1**（M1 等价） |

**上一轮的结果不作废**：`logs/m5_seg/seg_model_matbal_*` 全部保留，
其结论（"该设计测不出"）仍然有效。本轮是新设计，不是重跑。

## 8. 边界（纪律）

- **不降门**：晋级门（target IoU ≥0.55、P 折 ≥ 基线+0.05、每折净 delta
  ≥ −0.5 pp、两 seed 同向、12 格矩阵）全部不变；本预注册不进入该流程。
- **不消费最终集、不新增人工标注、不晋级模型**。
- **不动运行时产物**：`logs/` 既有 attempt/pool 证据不重写、不重导出。
- 新臂产物落 `logs/m5_seg/seg_model_matbal_redesign_{R0,R1}_s42_r{1..10}`，
  **不覆盖**上一轮的 `seg_model_matbal_*`。
- 失败/隔离证据全部保留。
- 感知铁律不变：禁止导航线/地图线 + 固定偏移作为横向定位。
- BeamNG 单实例：本阶段全部离线，不启动引擎。

## 9. 成本估计

- 训练：2 臂 × 10 次 = **20 次**，单次约 80 秒 → **约 27 分钟**；
- 评测：20 个模型 × 10 个留出目录 × 3 帧 = 600 帧推理，CPU 约 **15 分钟**；
- 合计约 **45 分钟**。若 R1 有方向性结果，再预注册 M2/M3 与 seed 43。

## 10. 未决问题（如实）

- 留出侧只有 10 个目录，场景级指标（M-B）噪声极大，本轮不用于判定；
- `Wsplit` 的切分是按 batch 分层 + 白线帧数平衡做的**一次**搜索，未做
  敏感性分析（换一个切分是否改变结论未知）。切分已冻结落盘，不因结果调整；
- 白线仍只有 west 一个来源，"白 vs 黄"与"west 内不同路段"在 Wsplit 里
  部分共线——但本轮切分让训练与留出**都含白线**，比上一轮的完全共线好；
- 若 R1 有效，仍需在完整 4 折 × 2 seed 上验证，本预注册不替代该流程。

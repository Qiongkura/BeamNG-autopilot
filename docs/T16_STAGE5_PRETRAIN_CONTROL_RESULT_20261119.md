# 结果：阶段 5 骨干预训练对照（sim-only，从零 vs Cityscapes）

- **ID**：`T16_STAGE5_PRETRAIN_CONTROL_RESULT_20261119`
- **日期**：2026-11-19
- **预注册**：`T16_STAGE5_PRETRAIN_CONTROL_PREREG_20261119.md`（规则未改）
- **状态**：**已执行（一次性；无 post-peek 改动）**
- **代码改动**：`scripts/train_road_perception.py` 新增 `--no-pretrained`，
  并在 checkpoint/history 记录 `seed`、`pretrained`（默认路径行为不变）。
- **产物**：`stage5_holdout_sampling.json`、`holdout_manifest.json`、
  `out_stage5_pretrain.json`、`out_stage5_pretrain_analysis.json`、
  `out_stage5_governance.json`、5 个新 checkpoint。

## 0. 结论先行

1. **预训练不是无关项**：同数据、同架构、同配置、同种子下，去掉
   Cityscapes 预训练后真实域掉幅为 RLMD **−0.0338**、comma **−0.0466**、
   BDD 路面 **−0.3130**；arb-view −0.0233 未超 δ。对级判定
   **`PRETRAIN_GAIN`**（3 格 UP、1 格 TIE、0 DOWN）。
2. **阶段 4 的 BDD 零样本优势基本被解释**：CQ_SimOnly 在阶段 4 holdout
   的 BDD 路面 0.6857，而本批从零 sim-only 只有 0.42 左右。
   把该优势归因于架构或训练策略是**错误的**。
3. **sim 内部验证分数对预训练不敏感**：Pre 的 `best_selection_score`
   0.796–0.864，Scratch 0.776–0.850，完全重叠；只看 sim 选模无法发现
   预训练对真实域的作用。
4. 预训练带来的真实域绝对水平仍然很低（RLMD 0.071、comma 0.146），
   且 Pre_s44 明显偏低（RLMD 0.0235），3 种子的 δ 已覆盖大部分波动，
   RLMD/comma 的增益只是**刚超过**噪声带。

## 1. 训练臂与来源（P1）

| checkpoint | seed | pretrained | epochs×steps | best_selection_score | 来源 |
| --- | ---: | --- | --- | ---: | --- |
| `Pre_s42` | 42 | True（**代码改动前**，hardcoded；history 无字段） | 20×50 | 0.8640 | 复用 `cq_sim_only` |
| `Pre_s43` | 43 | True | 20×50 | 0.7961 | 本轮 |
| `Pre_s44` | 44 | True | 20×50 | 0.8144 | 本轮 |
| `Scratch_s42` | 42 | False | 20×50 | 0.8500 | 本轮 |
| `Scratch_s43` | 43 | False | 20×50 | 0.7759 | 本轮 |
| `Scratch_s44` | 44 | False | 20×50 | 0.8022 | 本轮 |

- 5 次新训练的完整命令行除 `--seed` / `--no-pretrained` / `--out` 外
  完全相同（`sim_only`、fold C、batch 8、lr 3.5e-4、448×448）。
- `Pre_s42` 是代码改动前的产物：`pretrained` 当时由代码硬编码为 True，
  history 无该字段 → 标 **`PRE_CHANGE`**；其余 5 个均带
  `seed` / `pretrained` 字段。
- `sim_only` 的训练/内部验证划分由 `seed` 决定，所以换种子同时改变
  初始化与划分；同一 seed 的 Pre/Scratch 划分一致，是**最干净的对照**。

## 2. holdout（P2）

| 数据集 | 余量（排除本地+v1） | 抽取 | 与本地 | 与 v1 | 哈希不符 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RLMD | 1087 / 200 | 100（全 val） | 0 | 0 | 0 |
| BDD100K seg | 6580 / 840 | 80（全 val） | 0 | 0 | 0 |
| comma10k | 9932（夜 4262 / 昼 5518） | 100（50 夜/50 昼） | 0 | 0 | 0 |

- 盐 `stage5_holdout_v1`；全量冻结哈希
  `332e2fedb668f7254eb0893b0eb28fc9c72b10f05b6d9e4027f14fa9fb72b425`，
  在下载前写入本文件头；560 个文件逐帧 sha256 核对，0 不符。
- 四套聚合值与未修改 suite 的对照：**mismatch=0**（Pre_s42）。

## 3. 单元格结果（真实域，标线 IoU；BDD 为路面 IoU）

| checkpoint | RLMD | arb-view | comma 标线 | BDD 路面 |
| --- | ---: | ---: | ---: | ---: |
| `Pre_s42` | 0.0711 | 0.0812 | 0.1463 | 0.7352 |
| `Pre_s43` | **0.0791** | **0.0924** | **0.1458** | **0.7576** |
| `Pre_s44` | 0.0235 | 0.0365 | 0.0953 | 0.7067 |
| `Scratch_s42` | 0.0373 | 0.0579 | 0.0992 | 0.4477 |
| `Scratch_s43` | 0.0413 | 0.0650 | 0.1050 | 0.4222 |
| `Scratch_s44` | 0.0289 | 0.0462 | 0.0901 | 0.4096 |
| **Pre 中位** | 0.0711 | 0.0812 | 0.1458 | 0.7352 |
| **Scratch 中位** | 0.0373 | 0.0579 | 0.0992 | 0.4222 |

- Pre 的种子极差：0.0556 / 0.0559 / 0.0510 / 0.0509；
  Scratch：0.0124 / 0.0188 / 0.0149 / 0.0381。
  **预训练臂的种子方差更大**（尤其 Pre_s44），这是 δ 的主要来源。

次要指标（3 种子中位，min–max；只报不判）：

| 指标 | Pre | Scratch |
| --- | --- | --- |
| RLMD 精确率 / 召回率 | 0.498 / 0.077 | 0.324 / 0.041 |
| arb 精确率 / 召回率 | 0.499 / 0.088 | 0.386 / 0.064 |
| comma 路面 IoU | 0.314 (0.304–0.389) | 0.324 (0.320–0.367) |
| comma 夜间标线 IoU | 0.122 (0.087–0.132) | 0.065 (0.056–0.075) |
| comma 路外标线虚警率 | 0.0024 (0.0013–0.0046) | 0.0030 (0.0025–0.0037) |
| comma `line_presence` | 0.90 (0.85–0.96) | 0.74 (0.73–0.76) |
| BDD 路缘 IoU | 0.0 | 0.0 |
| BDD `line_presence` | 0.8625 (0.825–0.8875) | 0.775 (0.7375–0.85) |

- 预训练的增益集中在**标线通道**与夜间；comma 路面 IoU 反而略低
  （0.314 vs 0.324），但差距未做判定、也不在 δ 判定范围内。
- 两臂 BDD 路缘都是 0：该通道对 sim-only 训练仍是能力缺失，预训练不改变。

## 4. 噪声带与判定（P4 / P5）

```text
δ_cell = max(0.01, 0.5 × max(range_Pre, range_Scratch))
Δ = median(Pre) − median(Scratch)
```

| 单元格 | Δ | δ | 95% CI | 判定 |
| --- | ---: | ---: | --- | --- |
| RLMD | **+0.0338** | 0.0278 | [+0.0193, +0.0494] | **UP** |
| arb-view | +0.0233 | 0.0279 | [+0.0036, +0.0435] | TIE（未超 δ） |
| comma | **+0.0466** | 0.0255 | [+0.0227, +0.0695] | **UP** |
| BDD 路面 | **+0.3130** | 0.0255 | [+0.2659, +0.3577] | **UP** |

**对级判定：`PRETRAIN_GAIN`**（3 UP、1 TIE、0 DOWN，无 MASKED）。

- arb-view 的 CI 排除 0 但 |Δ|<δ → 按预注册判 TIE：方向为正、幅度未过噪声带。
- BDD 的 +0.313 远大于其它格，且 Cityscapes 本身含 road 类：
  这部分增益**既可能是通用自然图像特征，也可能是标签空间重合**，本轮不拆分。

## 5. 对阶段 4 结论的影响

| 阶段 4 观察 | 阶段 5 的解释 |
| --- | --- |
| `CQ_SimOnly` BDD 路面 0.6857，远高于 T16 0.3414 | 预训练贡献 +0.313（本批 0.735 vs 0.422）→ 该差距**主要是预训练**，不是架构/训练策略 |
| `CQ_SimOnly` RLMD/comma 与 T16 差距在 δ 内 | 预训练在本批只带来 +0.034/+0.047；量级与阶段 4 的不可分辨一致 |
| CQ 三臂整体不能作纯 sim→real 证据 | **维持并加强**：现在有直接的同骨干对照，预训练贡献被量化 |

## 6. 判据

| ID | 结果 |
| --- | --- |
| P1 | **PASS**——5 个新 checkpoint 均记录 `seed/pretrained`；`Pre_s42` 标 `PRE_CHANGE`；命令行仅差标志/种子/输出 |
| P2 | **PASS**——100/100/80；与本地/v1 交集均 0；560 文件 0 不符 |
| P3 | **PASS**——6 checkpoint × 4 格全部输出 |
| P4 | **PASS**——每格 Δ、δ（两臂极差）、95% CI 齐全 |
| P5 | **PASS**——逐格判定 + 对级 `PRETRAIN_GAIN`；无跨域平均/总分/排名 |
| P6 | **PASS**——哈希先于下载；一次性；无 post-peek 改动（`out_stage5_governance.json`） |
| P7 | **PASS**——comma/Pre_s42 重跑逐帧整数一致；四套对照 mismatch=0 |

## 7. 限制

- **3 个种子**，δ 的自由度很小；Pre_s44 是明显低值，RLMD/comma 的增益只
  刚超过 δ，结论应视为"预训练有正贡献"，不是精确效应量。
- `Pre_s42` 是改动前产物，batch/lr 等未在 history 记录，只能按脚本默认值
  与 history 的 epochs/steps 核对；其余 5 个是同一命令行训练。
- 换种子同时改变内部划分（`stratified_beamng_split`），δ 混合了初始化与
  划分两种方差；同 seed 的 Pre/Scratch 对照不受此影响。
- 单批 holdout（100/100/80），只能分辨 ~0.02–0.03 以上的差异；TIE ≠ 等价。
- BDD 只有路面/路缘通道；Cityscapes 预训练与 BDD 的 road 类存在标签空间
  重合，+0.313 不能全算作"通用特征"。
- 全部为 2D 逐像素真实域评测；**不做** sim 侧、米制、时序、闭环声明。
- BDD100K Research License：仅非商业研究，不得用于部署/商用/对外声明。

## 8. 下一步

1. 若要把预训练效应量做准，需要每臂 ≥5 个种子（本轮 3 个只够定性）；
   属新预注册。
2. 预训练来源拆分（ImageNet vs Cityscapes vs 无）是另一个独立问题，
   本轮只回答了"有 vs 无 Cityscapes"。
3. 本 holdout 已开封；后续任何再评测标 `seen_holdout`，不得用于选型。
4. Legacy 的种子补训当前**不可复现**：`seg_model_v28_sslC` 只有
   `train_hist.json`（无训练参数/命令行），需先从旧命令或文档重建配置；
   CQ 侧已有 3 种子（本轮）。

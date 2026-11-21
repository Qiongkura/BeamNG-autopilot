# 预注册：阶段 4 游戏/现实跨域比较

- **ID**：`T16_STAGE4_CROSS_DOMAIN_PREREG_20261119`
- **日期**：2026-11-19
- **状态**：已执行（2026-11-19）→ `T16_STAGE4_CROSS_DOMAIN_RESULT_20261119.md`
  - 判据未改：**V1/V2/V3/V5 PASS；V4 逐对判定——Legacy raw→post = GAIN
    （sim +0.267，真实四套全部 TIE）；T16 raw→post 与 CQ_SimOnly→CQ_Joint
    均 INVALID（sim in-sample / unknown、Joint 真实 in-domain）**。
  - 严格"未参与训练或调参"的跨域比较 **BLOCKED**：本地无对所有臂都干净的
    holdout（foldC 对 T16 重叠 40/50，对 Legacy 0/50，CQ 未知），
    需从三套公开集未下载余量另取（本轮不下载）。
  - 预注册后发现的额外混淆（已单列）：CQ 三臂骨干为 **Cityscapes 预训练**
    （`train_road_perception.py:265 pretrained=True`），其真实域列不是
    纯 sim→real 迁移。
- **上游**：方案 §4；阶段 3 `T16_STAGE3_REAL_DOMAIN_{PREREG,RESULT}_20261119.md`
- **性质**：只读复用既有产物 + 一次 T16 的 sim 侧补跑。不训练、不下载、
  不选模型、不改阈值。

## 0. holdout 定义（本项第一交付物）

### 0.1 审计方法（可复现）

1. 读每个臂 checkpoint 的 `train_args.runs`（训练目录清单）；
2. 读 `I:\projects\tmp_stage3p\out_final71_groups.json` 的
   `folds.C.hold`（= `east + west + italy` 三组，50 个目录 / 150 帧）；
3. 目录路径归一化（去盘符前缀、去 `/front_main`、小写）后求交。

审计脚本：`I:\projects\tmp_stage3p\audit_stage4_contamination.py`，
产物 `out_stage4_contamination.json`。

### 0.2 审计结果

| 臂 | 训练目录数 | 与 foldC hold 重叠 | 判定 |
| --- | --- | --- | --- |
| `T16_R0_s42_r*` | 61 | **40 / 50（80%）** | **in-sample**（foldC 不是它的 holdout） |
| `Legacy v28_sslC` | 21 | **0 / 50（0%）** | **clean**（foldC 是它的真 holdout） |
| `CQ_SimOnly / RealOnly / Joint` | 未知 | 未知 | **UNKNOWN**（`train_history.json` 无 fold 字段） |

### 0.3 真实侧的状态

| 数据 | 谁在它上面训练过 | 是否被报告过 | 可用性 |
| --- | --- | --- | --- |
| RLMD / comma10k / BDD val | **无臂**（三臂均为 sim 或 sim+real 混训，T16/Legacy 从未见真实数据） | T16 已在阶段 3 报告 | **同条件跨臂可比**，但对 T16 已"seen" |
| 同上 train 划分 | `CQ_RealOnly` / `CQ_Joint` 训练过 | — | 对这些臂 in-domain，**不可**当迁移集 |

### 0.4 结论：本地没有"对所有臂都干净"的 holdout

- foldC 对 **Legacy 干净**、对 **T16 in-sample（80% 重叠）**、对 **CQ UNKNOWN**；
- 真实 val 对各臂都**未用于训练**，但 T16 已在上轮报告过，且 CQ 的真实域
  数字是 in-domain（训练集内）；
- **因此严格意义的"未参与训练或调参"跨域比较在本地数据上不成立**。
  需要从三套公开数据集**尚未下载的余量**另取 holdout（RLMD 750/2 万+、
  comma10k 320/1 万、BDD 500/1 万）——**本轮不下载**，记为
  **BLOCKED（需新预注册 + 下载授权）**。

**但**：反掩盖规则不要求"所有臂都干净"，只要求**被抓来对比的单元格干净**。
所以本轮执行的是**按单元格标注有效性的比较**，而不是总排名。

## 1. 固定比较臂（6 个，不再增删）

| 臂 | 来源 | 训练域 | 角色 |
| --- | --- | --- | --- |
| `Legacy_raw` | `seg_model_v28_sslC` + `_LegacyRunner(raw_mode=True)` | sim | sim→real 迁移臂（**唯一 sim 侧干净的臂**） |
| `Legacy_post` | 同上 `raw_mode=False` | sim | 同上 |
| `T16_raw` | `R0_s42_r1..r10` 模型级中位 + `raw` | sim | sim→real 迁移臂（sim 侧 in-sample，**只能报不能用于跨域判决**） |
| `T16_post` | 同上 `post` | sim | 同上 |
| `CQ_SimOnly` | `data/road_perception_models/cq_sim_only/best.pt` | sim | sim→real 迁移臂（fold 状态 UNKNOWN） |
| `CQ_RealOnly` | `cq_real_only/best.pt` | real | real→sim 迁移臂 |
| `CQ_Joint` | `cq_joint/best.pt` | sim+real | **in-domain 参考**（不是迁移臂） |

`CQ_Joint_TTA` 不列入：它是同一权重的推理增强，不构成独立臂。

数据来源：T16 真实四 suite 取 `out_stage3_zero_shot.json`；Legacy 与 CQ
的真实/sim 数字取 `data/road_perception_eval/cross_domain_eval_matrix.json`
（同一套 suite 函数、同一批帧）；**T16 的 foldC 本轮补跑**（10 模型 × 2 臂 × 150 帧）。

## 2. 指标与统计单元

- **real**：RLMD 标线 IoU / comma10k 路面+标线（含夜间）/ BDD 路面 + 帧级
  `line_presence`（同阶段 3 定义）。
- **sim（foldC）**：标线 IoU、路面 IoU、`white_line_recall`、
  `white_collapse_rate`（同 `eval_beamng_foldc_suite`）。
- T16 报 **10 种子中位 + 极差**；Legacy/CQ 是单 checkpoint，报单点。
- **不做任何跨域加权平均**；每个 (臂, 域) 单元格独立列。

## 3. 判据

| ID | 判据 | 门槛 |
| --- | --- | --- |
| V1 | 污染审计可复现：重叠目录数逐臂列出 | 必须给出整数，缺一即 FAIL |
| V2 | 每个单元格标 `clean / in-sample / unknown / in-domain` | 缺标注即 FAIL |
| V3 | 无跨域汇总：不出现任何跨域平均分或"总分" | 出现即 FAIL |
| V4 | **反掩盖规则**（见下）逐变体对执行 | 必须逐对给判定 |
| V5 | 禁止"整体最优臂"排序；结论只能按条件给 | 出现单一排序即 FAIL |

### 3.1 反掩盖规则（核心，阈值先固定）

对每个**变体对**（`raw → post`；`CQ_SimOnly → CQ_Joint`）：

1. 算 `Δ_sim`（foldC 标线 IoU 之差）与 `Δ_real`（每个真实 suite 的标线 IoU 之差）。
2. 噪声尺 `δ_cell = 0.5 × (T16 十个种子在该单元格的极差)`，下限 **0.01**。
   T16 的极差取自阶段 3 已测值（不是本轮新调）；Legacy/CQ 单点无种子，
   **借用同单元格 T16 的 δ**。
3. 判定：

| 条件 | 判定 |
| --- | --- |
| `\|Δ_sim\| ≤ δ` 且 `\|Δ_real\| ≤ δ` | **TIE** |
| 一域 `> +δ`、另一域 `< −δ` | **MASKED**（禁止宣称整体更好） |
| 两域同向且至少一域 `> +δ` | **GAIN** |
| 任一单元格为 `in-sample` 或 `unknown` | **INVALID**（不得用于结论） |

**任何 MASKED 的变体都不得进入"改进"列表**，即使它在某一域涨得很大。

## 4. 明确不做

- 不下载、不新增数据、不新增标注；不训练、不微调、不选模型、不改阈值。
- 不把 foldC 当作 T16 的 holdout；不把 CQ_Joint 的真实域数字当迁移结果；
  不把 CQ 的真实域数字与迁移臂混排（它们是 in-domain）。
- 不做米制/时序/弯道/闭环声明（真实侧仍无标定）。
- 不修 BDD 路缘（T16 无该类，IoU 0 是能力缺失）。

## 5. 执行清单

1. 补跑 `T16_raw` / `T16_post` 的 foldC（150 帧 × 10 模型 × 2 臂）；
2. 从 `out_stage3_zero_shot.json` 取 T16 真实四 suite；
3. 从 `cross_domain_eval_matrix.json` 取 Legacy 两臂 + CQ 三臂；
4. 按 §3 逐单元格标注 + 逐变体对判 V4；
5. 写 `T16_STAGE4_CROSS_DOMAIN_RESULT_20261119.md` 并更新账本 §4。

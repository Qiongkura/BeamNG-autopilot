# 结果：阶段 4 游戏/现实跨域比较

- **ID**：`T16_STAGE4_CROSS_DOMAIN_RESULT_20261119`
- **日期**：2026-11-19
- **预注册**：`T16_STAGE4_CROSS_DOMAIN_PREREG_20261119.md`（判据未改）
- **状态**：已执行。**V1–V3/V5 PASS；V4 逐对判定：1 有效对 GAIN、2 对 INVALID**
- **代码改动**：无（补跑 T16 foldC 22 s + 只读组装）
- **产物**：`out_stage4_contamination.json`、`out_stage4_t16_foldc.json`、
  `out_stage4_compare.json`

## 0. 结论先行

1. **本地不存在对所有臂都干净的 holdout** → 严格意义的"未参与训练或调参"
   跨域比较 **BLOCKED**，需从三套公开数据集**未下载的余量**另取
   （本轮不下载）。这一条本身就是阶段 4 的第一个结论。
2. **foldC 对 T16 是 in-sample（40/50 = 80% 目录在训练池）**，
   对 **Legacy 干净（0/50）**，对 **CQ 三臂 UNKNOWN**（无 fold 记录）。
3. **唯一有效的反掩盖对比是 Legacy `raw→post`：GAIN**
   （sim +0.267 IoU，四套真实域全部 TIE、|Δ|≤0.011）。
4. **T16 `raw→post` 数字同型但判 INVALID**（sim in-sample）：
   sim +0.125，真实 −0.031 / −0.028 / −0.015 / +0.001，全部落在噪声带内。
5. **CQ `SimOnly→Joint` 判 INVALID**（Joint 真实域 in-domain、
   SimOnly sim 未知）；更关键的是——**CQ 三臂的骨干是 Cityscapes 预训练**
   （`scripts/train_road_perception.py:265` `pretrained=True` +
   `data/real_datasets/pretrained_segformer_b2`），
   **它们的真实域能力不是"纯 sim→real 迁移"**。这条限制了整个 CQ 列的可比性。
6. 零样本真实域按条件横比（**不排名**）：CQ_SimOnly 在 RLMD/comma/夜间/BDD
   最高（0.0688 / 0.1496 / 0.0978 / 0.7369），T16_raw 在 arb-view 最高
   （0.0775 vs 0.0643）——**但因第 5 条，CQ 的"更高"不能归因于架构或训练策略**。

## 1. V1 污染审计（holdout 定义，可复现）

审计：checkpoint `train_args.runs` ∩ `out_final71_groups.json::folds.C.hold`
（50 目录 / 150 帧），路径归一化后求交。

| 臂 | 训练目录 | 与 foldC hold 重叠 | 判定 |
| --- | ---: | ---: | --- |
| `T16_R0_s42_r*` | 61 | **40 / 50（80%）** | **in-sample** |
| `Legacy v28_sslC` | 21 | **0 / 50（0%）** | **clean** |
| `CQ_SimOnly / RealOnly / Joint` | 未知 | 未知 | **UNKNOWN**（无 fold 字段） |

真实侧：四 suite（RLMD 100 / arb 100 / comma 60 / BDD 80）**没有任何臂在
其上训练过**，但 T16 已在阶段 3 报告、Legacy/CQ 已在 2026-11-18 矩阵报告
→ 全部标 **`clean(seen)`**：可作同条件跨臂比较，**不可**称"未参与任何报告"。

**结论**：跨臂 × 跨域**同时干净**的单元格组合不存在。严格比较需新 holdout。

## 2. 单元格表（标线 IoU；BDD 列为路面 IoU）

| 臂 | sim 有效性 | foldC | RLMD | arb-view | comma | 夜间 | BDD 路面 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Legacy_raw` | clean | 0.2255 | 0.0406 | 0.0388 | 0.0451 | 0.0229 | 0.3338 |
| `Legacy_post` | clean | **0.4928** | **0.0519** | 0.0386 | 0.0391 | 0.0187 | 0.3452 |
| `T16_raw` | **in-sample** | 0.4877 | **0.0650** | **0.0775** | **0.1453** | **0.0938** | 0.3921 |
| `T16_post` | **in-sample** | 0.6123 | 0.0336 | 0.0494 | 0.1300 | 0.0658 | 0.3933 |
| `CQ_SimOnly` | **unknown** | **0.6450** | **0.0688** | 0.0643 | **0.1496** | **0.0978** | **0.7369** |
| `CQ_RealOnly` | clean(train)/unknown(sel.) | 0.5683 | 0.5177 | 0.5150 | 0.4799 | 0.4579 | 0.9189 |
| `CQ_Joint` | **in-domain** | 0.7679 | 0.5375 | 0.5348 | 0.5224 | 0.5041 | 0.9198 |

- T16 为 **10 种子模型级中位**（foldC 0.4877/0.6123，真实值同阶段 3）。
- `CQ_RealOnly` / `CQ_Joint` 的真实域数字是 **in-domain（训练集内）**，
  只能当"有真实训练时能达到什么"的上界参考，**不是迁移结果**。
- **`CQ_SimOnly` 的骨干是 Cityscapes 预训练**（真实街景），
  其真实域列同样**不是纯 sim→real**；与 T16/Legacy（从零训练）不可直接归因。

## 3. V4 反掩盖规则（δ = 0.5×T16 种子极差，下限 0.01）

| 单元格 | δ |
| --- | ---: |
| foldC | 0.0600 |
| RLMD | 0.0374 |
| arb-view | 0.0469 |
| comma 标线 | 0.0495 |
| BDD 路面 | 0.0928 |

### 3.1 `Legacy_raw → Legacy_post`：**GAIN**（唯一有效对）

| 单元格 | Δ | δ | 判定 |
| --- | ---: | ---: | --- |
| foldC | **+0.2673** | 0.0600 | **UP** |
| RLMD | +0.0113 | 0.0374 | TIE |
| arb-view | −0.0002 | 0.0469 | TIE |
| comma 标线 | −0.0060 | 0.0495 | TIE |
| BDD 路面 | +0.0114 | 0.0928 | TIE |

两个单元格都 clean → **判决有效**：后处理在 sim 上大幅增益，
真实域没有超过噪声的损失。**没有出现"一域大涨、另一域显著跌"的掩盖案例。**

### 3.2 `T16_raw → T16_post`：**INVALID**（sim in-sample）

| 单元格 | Δ | δ | 判定 |
| --- | ---: | ---: | --- |
| foldC | +0.1246 | 0.0600 | **INVALID**（in-sample） |
| RLMD | −0.0314 | 0.0374 | TIE |
| arb-view | −0.0281 | 0.0469 | TIE |
| comma | −0.0153 | 0.0495 | TIE |
| BDD 路面 | +0.0012 | 0.0928 | TIE |

**照实记 INVALID，不据此下判决**。但需注明：真实域的四个 Δ 都是**负号**
（RLMD −0.031 最靠近噪声边界 0.037），与阶段 3 的"post 在真实域掉 IoU"
一致；sim 侧的 +0.125 与 Legacy 的 +0.267 同型。
**若将来有新 holdout，这条是最该重测的一对。**

### 3.3 `CQ_SimOnly → CQ_Joint`：**INVALID**

| 单元格 | Δ | 判定 |
| --- | ---: | --- |
| foldC | +0.1229 | INVALID（SimOnly 的 sim 状态 unknown） |
| RLMD | +0.4687 | INVALID（Joint 真实 in-domain） |
| arb-view | +0.4705 | INVALID |
| comma | +0.3728 | INVALID |
| BDD 路面 | +0.1829 | INVALID |

真实域的 +0.47 是**训练集内的记忆**，不是跨域迁移增益；**不得引用为
"联合训练带来跨域提升"**。

## 4. 零样本真实域：按条件横比（不排名）

| 条件 | 最好的零样本臂 | 数字 | 说明 |
| --- | --- | ---: | --- |
| RLMD 标线 | CQ_SimOnly | 0.0688 | 骨干含真实预训练 |
| arb-view | **T16_raw** | 0.0775 | 唯一 T16 领先的条件 |
| comma 标线 | CQ_SimOnly | 0.1496 | |
| comma 夜间 | CQ_SimOnly | 0.0978 | |
| BDD 路面 | CQ_SimOnly | 0.7369 | 骨干含真实预训练 |
| foldC（sim） | CQ_Joint（in-domain） | 0.7679 | 不参与迁移比较 |

- 三臂在真实域**都很低**（标线 IoU 0.03–0.15），且顺序随条件变化 →
  **不存在"整体最优臂"**（V5）。
- T16 与 CQ_SimOnly 的差距（RLMD 0.065 vs 0.069）**远小于** δ（0.037），
  即"谁更好"在噪声内；只有 BDD 路面差距（0.392 vs 0.737）超过 δ，
  但那正是 CQ 骨干预训练最占优的通道。

## 5. 判据

| ID | 结果 |
| --- | --- |
| V1 | **PASS**——重叠目录数逐臂给出（40/50、0/50、UNKNOWN） |
| V2 | **PASS**——每个单元格都带 `clean/in-sample/unknown/in-domain` 标注 |
| V3 | **PASS**——无任何跨域平均分或总分 |
| V4 | **PASS（逐对判定）**——Legacy GAIN；T16 / CQ 两对 INVALID |
| V5 | **PASS**——只给条件结论，无整体排序 |

## 6. 限制

- Legacy/CQ 是**单 checkpoint**，无种子分布；δ 借用 T16 的种子极差，
  所以对它们的"显著/不显著"判定精度低于 T16。
- foldC 只有 **150 帧**；真实四 suite 合计 340 帧。样本量决定 δ 的量级。
- 真实域全部 `clean(seen)`：本轮结论**不是**未参与报告的独立评测。
- 全部 2D 逐像素：**不做米制、时序、弯道、闭环**声明。
- BDD100K 研究许可：不得用于部署/商用/对外声明。
- CQ 的骨干预训练是一条**未分离的混淆变量**；要分离它，需要同骨干从零训练
  的对照臂（属新实验，需新预注册）。

## 7. 下一步（严格跨域比较的唯一路径）

1. **新 holdout**：从 RLMD / comma10k / BDD 的**未下载余量**各取 N 帧
   （建议 ≥100/100/80，与现有 val 同量级），下载后**只评一次、不用于选型**；
   需下载授权 + 新预注册。
2. **噪声对齐**：为 Legacy 与 CQ 各训练/收集 ≥3 个种子，才能用同口径的
   种子极差做 δ，而不是借用 T16 的。
3. **分离骨干预训练**：加一个"同骨干、无预训练、sim-only"的对照臂，
   才能判断 CQ 的真实域优势来自架构还是 Cityscapes 预训练。

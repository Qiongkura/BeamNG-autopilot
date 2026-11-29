# 预注册：阶段 5 骨干预训练对照（sim-only，从零 vs Cityscapes）

- **ID**：`T16_STAGE5_PRETRAIN_CONTROL_PREREG_20261119`
- **日期**：2026-11-19
- **状态**：已执行（2026-11-19，一次性）→
  `T16_STAGE5_PRETRAIN_CONTROL_RESULT_20261119.md`
  - 判据未改：对级 **`PRETRAIN_GAIN`**（RLMD +0.0338、comma +0.0466、
    BDD 路面 +0.3130 超 δ；arb-view +0.0233 未超 δ → TIE）；
    无 MASKED。6 checkpoint × 4 格，δ 来自两臂各种子极差。
- **上游**：`T16_STAGE4_STRICT_HOLDOUT_RESULT_20261119.md` §0.4 / §8.2；
  阶段 4 已定性：CQ 三臂骨干为 Cityscapes 预训练
  （`scripts/train_road_perception.py:265 pretrained=True`），
  其真实域数字**不是纯 sim→real 迁移**。
- **性质**：训练新对照臂 + 新 holdout 一次性评测。不晋级、不部署、
  不改任何现有默认路径。

## 0. 问题

在**同数据、同架构、同配置、同种子**下，把骨干的 Cityscapes 预训练去掉，
真实域四格会掉多少？如果掉幅很小 → 阶段 4 的零样本差异主要来自数据/训练，
不是预训练；如果掉幅很大 → CQ_SimOnly 的真实域优势不能当作架构证据。

## 1. 固定臂（6 个 checkpoint，2 臂 × 3 种子）

| 臂 | 骨干初始化 | 种子 | 来源 |
| --- | --- | --- | --- |
| `Pre_s42` | Cityscapes 预训练（现状） | 42 | **复用** `cq_sim_only/best.pt`（不再重训） |
| `Pre_s43` / `Pre_s44` | 同上 | 43 / 44 | 本轮训练 |
| `Scratch_s42/43/44` | **从零**（`--no-pretrained`） | 42 / 43 / 44 | 本轮训练 |

- 只问"预训练 vs 从零"，**不**加入其他臂、不在看到结果后加臂。
- `Scratch` 与 `Pre` 的唯一配置差异是 `--no-pretrained`；
  数据、折、增强、优化器、epoch/step、batch、lr、分辨率全部相同。

## 2. 冻结训练配置

```text
--mode sim_only --backbone segformer_b2 --beamng-fold C
--epochs 20 --steps-per-epoch 50 --batch 8 --lr 3.5e-4
--train-h 448 --train-w 448
--folds-json I:\projects\tmp_stage3p\out_final71_groups.json
--seed {42,43,44}
```

- 与 `cq_sim_only/train_history.json` 记录的 20 epoch × 50 step 一致；
  其余取脚本默认值。
- `sim_only` 的 train/val 划分由 `stratified_beamng_split(..., seed=seed)` 决定，
  因此**换种子同时改变初始化与内部划分**；这是流水线级 run-to-run 方差，
  属于 §5 δ 的合法来源，不单独拆开。
- **不**改动数据、不重新导出游戏帧、不动 fold 定义。

## 3. 代码改动（唯一一处）

在 `scripts/train_road_perception.py`：

1. 新增 `--no-pretrained`（`store_true`，默认关）→
   `CQRoadNet(..., pretrained=not args.no_pretrained)`；默认路径行为不变。
2. checkpoint payload 与 `train_history.json` 增加
   `"seed"` 与 `"pretrained"` 两个来源字段（此前缺失，导致阶段 4
   只能假定 CQ 训练池/初始化）。
3. 不新增依赖、不改损失、不改数据管线、不改推理。

## 4. 新 holdout（`stage5_holdout_v1`）

- 复用阶段 4 的抽样规则，只换盐：
  `sha256("stage5_holdout_v1|ds|split|stem")` 升序；
- 排除集 = 本地 `train+val` 全部 stem **∪ 阶段 4 holdout（280 帧）**；
  目标仍为 RLMD **100** / comma **100**（50 夜 50 昼）/ BDD **80**；
- comma 仍做同日内 ±10 s 时间缓冲（对本地帧与 v1 帧都生效）；
- 冻结哈希先于下载写入结果文档；下载后逐帧 sha256 核对；
- 短缺 → 该数据集 `INSUFFICIENT`，不得替代。
- **一次性**：每 checkpoint × 每 suite 只评一次；看到数字后不改臂/阈值/
  checkpoint/帧列表；任何 post-peek 修复 → 该批降级为诊断，另取 `v2` 盐。

数据量与许可沿用阶段 4（RLMD/comma MIT、BDD Research License）；
本轮不新增其他数据源。

## 5. 指标、δ 与判定

- 单元格：RLMD 标线 IoU / arb-view 标线 IoU / comma 标线 IoU /
  BDD **路面** IoU；另报 P/R、夜间标线、路外虚警、`line_presence`（只报不判）。
- 点估计：臂内 3 个种子的**中位**；同时列 min..max。
- **δ_cell**：

```text
δ_cell = max(0.01, 0.5 × max(range_Pre, range_Scratch))
```

  两个 range 都是该单元格上 3 个种子的极差；这样 δ 覆盖两臂中较大的
  种子噪声。**不再借用 T16 的 δ**。
- 配对 CI：帧级 bootstrap 10,000 次、`seed=20261119`，取两臂
  **中位种子**的逐帧 tp/fp/fn；同一批帧严格对齐。
- 判定：`Δ = 中位 Pre − 中位 Scratch`；UP 需 `Δ > δ` 且 95% CI 不含 0；
  DOWN 对称；其余 TIE。**TIE ≠ 等价**。
- 反掩盖：四格中 ≥1 UP 且 0 DOWN → `PRETRAIN_GAIN`；
  ≥1 UP 且 ≥1 DOWN → `MASKED`；0 UP 且 ≥1 DOWN → `PRETRAIN_LOSS`；
  全 TIE → `TIE`。任何 MASKED 不得宣称"预训练整体更好"。
- 报告所有 6 个 checkpoint 的四格数值，不只报中位。

## 6. 判据

| ID | 判据 | 门槛 |
| --- | --- | --- |
| P1 | 来源可核：新 checkpoint 的 payload/history 记录 `seed`、`pretrained`；6 个 checkpoint 的配置除该标志外一致 | 缺一即 FAIL |
| P2 | holdout 完整：100/100/80；与本地及 v1 holdout 的 stem 交集为 0；逐帧哈希 0 不符 | 缺一即 FAIL |
| P3 | 覆盖：6 checkpoint × 4 格全部输出 | 静默缺格即 FAIL |
| P4 | 噪声带：每格 Δ、δ（两臂极差）、95% CI 齐全 | 缺一即 FAIL |
| P5 | 反掩盖逐格判定；无跨域平均/总分/排名 | 出现即 FAIL |
| P6 | 一次性：哈希先于下载；无 post-peek 改动 | 出现即 FAIL |
| P7 | 确定性：任选一格重跑，tp/fp/fn 整数一致 | 不一致即 FAIL |

## 7. 明确不做

- 不训练 `real_only` / `joint` 的新种子；不补 Legacy 种子（另立预注册）。
- 不把本实验的结论外推到架构或部署；不做 sim 侧新指标（本 holdout 是真实域）。
- 不因结果改默认模型、阈值、后处理或数据管线。
- 不宣称米制、时序、弯道、闭环能力。

## 8. 执行清单

1. 改 `train_road_perception.py`（§3）并冒烟验证 `--no-pretrained` 可构造；
2. 训练 5 个新 checkpoint（Pre_s43/44、Scratch_s42/43/44）；
3. 抽样并下载 `stage5_holdout_v1`（100/100/80），冻结哈希先写入结果文档；
4. 6 个 checkpoint × 4 格评测一次；
5. 按 §5 出逐格与对级判定，写
   `T16_STAGE5_PRETRAIN_CONTROL_RESULT_20261119.md`；
6. 更新方案账本 §4，跑纪律核查（BeamNG 进程、债棘轮、git status）。

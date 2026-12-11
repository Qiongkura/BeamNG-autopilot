# 原生 536×403 三种子训练预注册（2026-12-12）

> 状态：**训练开始前冻结**。承接
> `docs/T16_NATIVE536_COLLECTION_PREREG_AMEND3_20261211.md` C5（最终准入
> PASS）。本文件只授权 3 个 seed 的训练与冻结留出集评估；**不授权部署、
> 不替换 `logs/m5_seg/seg_model/best.pt`**。
> 审阅：Antigravity `ddd8ac15-0841-4618-add2-c2eca298677f`（2026-12-12）
> 批准先修训练器边角、再启动 3 种子；明确“ZCode 代理拼图目检足够放行本轮
> 训练，但不构成正式晋级所需的人工签认”。
> 训练器修复提交：`1d47e4c`（3 处边角 + 4 个单测；全门禁
> pytest 5148 passed / offline / debt / docs PASS）。

## 1. 训练输入（冻结）

- 根：`logs/m5_seg/curated_native536_20261211/{train,val}/`；
- `train/` **9 目录 2397 帧**：`run_native536_pool_east_a` 465、
  `east_b` 546、`east_c` 386、`east_shadow_a` 179、`east_shadow_b` 157、
  `east_shadow_c` 85、`west_a` 110、`west_b` 392、`west_shadow_c` 77；
- `val/` **7 目录 161 帧**：`utah_a` 20、`utah_line_a` 45、
  `val_shadow_west_a` 38、`b` 9、`c` 20、`d` 3、`e` 26；
- `dataset_id = e70167e92deda9ca82175cabf4047fc5fc11303af553210ad89cf6b5bcc52f68`
  （`native536_dataset_audit_curated.json`）；
- 0 旧 192×144 帧、0 隔离批次帧、0 哈希重复；训练↔验证同图最小距离
  **502.4 m**、`road_id` 交集 0、图像哈希交集 0；
- 全部 16 目录 `truth_contract=v1`、`label_source=engine_verified`、
  `channels.ROAD/LINE=measured`、`truth_verified=True`。

## 2. 训练协议（冻结）

统一 argv（`<seed>` 取 42 / 1337 / 2026）：

```
.venv\Scripts\python.exe scripts\m5_train_seg.py ^
  --runs <9 个 train 目录> <7 个 val 目录> ^
  --split tail --val-frac 0.06293979671618452 ^
  --arch strip --width 1.0 --init logs/m5_seg/ssl_strip_W_43.pt ^
  --epochs 40 --batch 8 --lr 0.001 --line-weight 2.0 ^
  --aug-dappled-shadow --aug-scale 0.15 ^
  --paint-source engine_verified ^
  --dataset-id e70167e92deda9ca82175cabf4047fc5fc11303af553210ad89cf6b5bcc52f68 ^
  --seed <seed> --out logs/experiments/native536_3seed/seed<seed>
```

- **验证集就是显式 val 树**：训练目录排在 `--runs` 前面、验证目录排在最后，
  `2558` 帧的全局尾部恰好是 161 帧验证帧。`161/2558 =
  0.06293979671618452`，实测 `int(2558*frac)=161`。训练器必须打印
  `共 2558 帧: 训练 2397 / 验证 161`；任何偏差（含整帧跳过）立即停止。
- 3 个 seed 串行；seed 42 完成并检查通过后才启动 1337 / 2026。训练期间
  游戏关闭。
- `--bn-anchor-orig` **保持关闭**；`--aug-dappled-shadow` 开；
  `--aug-scale 0.15`（0.30 臂在旧池负收益，不用）。其余超参与损失权重为
  默认值（line-weight 2.0、tversky 1.0、cldice 1.0、boundary 0、
  band 1.0；AMP 开、deterministic 默认关）。
- 每个 seed 必须满足：`train_hist.json` 的
  `channel_qualification.masked_frames == 0`，LINE `measured` 覆盖全部
  评估次数，且 `line_ignored_frames` 缺失或为 0（本轮不启用
  `--ignore-line-class`，LINE 监督由目录凭证的 `channels.LINE=measured`
  决定）。不满足即停止，不启动后续 seed。
- 轮数预算：40 轮 × `ceil(2397/8)=300` 步 = **12000 步/seed**。

## 3. 评估（冻结，训练完成后单独跑）

- 模型：部署基线（`fb643d5a...d47e22`，只读）+ 每个 seed 的 `best.pt` 与
  `checkpoint_last.pt`，共 7 个；每个都记录 sha256。
- 集合与工具不变：`holdout_west_clean` 30 帧（10 目录）、P 折 13 帧、
  录制行程 `s51_x236_frames` 69 帧；`m5_seg_eval_matrix.py`、
  `class_counts_sets.py`、`lane_ahead.py` 不改。
- 判据 1–4 逐字沿用 `clean_retrain_prereg.json`：
  1. 录制行程 46–68 每帧前方沥青占比 ≥0.6，且 38、40 帧 ≥0.6；
  2. 停车前 43 帧（0–45，除 3、38、40）没有任何一帧比部署模型低 0.05
     以上，且每帧 ≥0.6；
  3. `holdout_west_clean` 与 P 折：背景 IoU、沥青 IoU、线 IoU、mIoU、
     沥青准确率不低于部署 −0.03；背景被认成沥青不高于部署 +0.02；
  4. 同一组两个 seed 的 46–68 均值差 ≤0.1。本轮 3 个 seed，报告全部
     3 对差值，任一对 >0.1 记为不满足。
- 时延：`m5_seg_eval_matrix.py` 跑两遍，p50/p95 取两遍较小值；评估在
  安静机器上单独跑，不与训练/pytest 并发。
- 训练期 val（`utah` 存在引擎漏标黄线、`west` 阴影以立交桥硬阴影为主）
  **只作收敛监控**；唯一通过判据是上述冻结留出集实测，不放宽任何门槛。

## 4. 收手条件与不授权

- 收手：3 个 seed 训练完成、评估矩阵 JSON 与对比表落盘、部署权重 sha256
  仍未变动、每个 seed 的 LINE 通道未被屏蔽。到此处停止并回传评估矩阵。
- **不授权**：替换部署权重、实车验证、改 `s57_async2v2_prereg.json`/
  阈值/模型；不得用训练期 val 选型代替冻结判据；不得挑 seed。
- 晋升前仍需人类对 LINE 拼图做最终签认；在签认与 Antigravity 复核前，
  `logs/m5_seg/seg_model/best.pt` 保持
  `fb643d5af3d5967e61a623df9265344567ea933fa0b89c1635307dc463d47e22`。

## 5. provenance

- 数据：`native536_dataset_audit_curated.json`（verdict PASS）、
  `native536_curated_export_stats.json`、
  `native536_curated_final_summary.json`、`line_review_20261211/`。
- 采集与准入：AMEND3 C5；审阅对话 `ddd8ac15-0841-4618-add2-c2eca298677f`。
- 起始 HEAD：`1d47e4c`（训练器边角修复；代码门禁同上）。
- 运行器：`logs/experiments/shadow_fix/run_native536_3seed.py`（逐 seed
  串行、核对帧数与 LINE 通道、训练前后核对部署哈希）；
  评估器：`logs/experiments/shadow_fix/eval_native536_3seed.py`。

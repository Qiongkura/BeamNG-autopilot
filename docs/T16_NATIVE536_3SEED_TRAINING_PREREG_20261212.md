# 原生 536×403 三种子训练预注册（2026-12-12）

> 状态：**训练开始前冻结；AMEND 1 已锁定唯一主候选与输入哈希**。承接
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
- 训练前必须用现有 `DatasetManifest.build` 以 9 个 train 目录 + 7 个 val
  目录和 AMEND 1 列出的 7 个 `dev_groups` 重算；结果必须等于
  `e70167e92deda9ca82175cabf4047fc5fc11303af553210ad89cf6b5bcc52f68`。
  同时核对 AMEND 1 的逐 split 文件清单哈希；任何文件增删、改名或字节变化
  都立即停止。
- **LINE 覆盖按 split 精确断言**：当前 `_QUAL` 跨 train/val 累计，40 轮应
  恰为 train 2397×40=**95,880**、val 161×40=**6,440**、合计 **102,320**
  次；三处都必须等于期望值且 `LINE.measured` 等于帧次、`masked_frames=0`。
  不得只检查“非零”或写死 95,880。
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
- **唯一主候选是每个 seed 的 `checkpoint_last.pt`**。`best.pt` 只作诊断
  参考，不参与晋级、不允许在结果出来后替换 last。3 个 last 必须全部通过
  判据 1–3，且 3 对 last 全部通过判据 4；任一项失败即本轮不晋级，禁止按
  seed 择优。
- `holdout_west_clean` 30 帧**全部是 192×144**（不是“含”），评估走与部署
  相同的缩放输入路径；它只能证明该冻结低分辨率源域上的相对退化，不能作为
  原生 536×403 独立泛化证据。原报告若把该集合写成原生域证据，按此更正。
- 集合与工具不变：`holdout_west_clean` 30 帧（10 目录）、P 折 13 帧、
  录制行程 `s51_x236_frames` 69 帧；`m5_seg_eval_matrix.py`、
  `class_counts_sets.py`、`lane_ahead.py` 不改。
- 判据 1–4 逐字沿用 `clean_retrain_prereg.json`：
  1. 录制行程 46–68 每帧前方沥青占比 ≥0.6，且 38、40 帧 ≥0.6；
  2. 停车前 43 帧（0–45，除 3、38、40）没有任何一帧比部署模型低 0.05
     以上，且每帧 ≥0.6；
  3. `holdout_west_clean` 与 P 折：背景 IoU、沥青 IoU、线 IoU、mIoU、
     沥青准确率不低于部署 −0.03；背景被认成沥青不高于部署 +0.02；
  4. 同一组两个 seed 的 46–68 均值差 ≤0.1。本轮 3 个 seed，对
     **`checkpoint_last.pt`** 报告全部 3 对未舍入均值差值，任一对 >0.1
     记为不满足。
- 时延：`m5_seg_eval_matrix.py` 跑两遍，p50/p95 取两遍较小值；评估在
  安静机器上单独跑，不与训练/pytest 并发。
- **恢复 f56 右肩/草地诊断**：对 `s51_x236_frames` 的 44–68 帧逐模型报告
  `own`（−1.5..+1.5 m）、`right_half`（−3.0..−1.5 m）、`grass`
  （−6.0..−3.5 m）三个 5–10 m 前方栅格占比，并与部署逐帧对比。该诊断只
  用于解释右肩/草地误判，不新增晋级阈值、不覆盖判据 1–4。
- 训练期 val（`utah` 存在引擎漏标黄线、`west` 阴影以立交桥硬阴影为主）
  参与 `best.pt` 的 epoch 选型与收敛监控，但**不是晋级判据**。AMEND 1
  已把主候选固定为 `checkpoint_last.pt`，从而消除 val 选型对晋级的偏置；
  唯一通过判据仍是上述冻结留出集实测，不放宽任何门槛。

## 4. 收手条件与不授权

- 收手：3 个 seed 训练完成、7 模型评估矩阵与对比表落盘、部署权重 sha256
  仍未变动、每个 seed 的 LINE 通道未被屏蔽、三个 last 的 C1–C4 结论与
  f56 草肩诊断已写入报告。到此处停止并回传评估矩阵。
- **不授权**：替换部署权重、实车验证、改 `s57_async2v2_prereg.json`/
  阈值/模型；不得用训练期 val 选型代替冻结判据；不得挑 seed。
- 晋升前仍需人类对 LINE 拼图做最终签认；在签认与 Antigravity 复核前，
  `logs/m5_seg/seg_model/best.pt` 保持
  `fb643d5af3d5967e61a623df9265344567ea933fa0b89c1635307dc463d47e22`。

## 5. AMEND 1（2026-12-12，训练前冻结）

本修订不新增采集、不改任何 C1–C4 阈值，只锁定唯一主候选、输入身份与
诊断范围。

### 5.1 输入成员与哈希

- 根：`logs/m5_seg/curated_native536_20261211/`。
- train（9 目录，2397 帧）：
  `run_native536_pool_east_a`、`run_native536_pool_east_b`、
  `run_native536_pool_east_c`、`run_native536_pool_east_shadow_a`、
  `run_native536_pool_east_shadow_b`、`run_native536_pool_east_shadow_c`、
  `run_native536_pool_west_a`、`run_native536_pool_west_b`、
  `run_native536_pool_west_shadow_c`。
- val（7 目录，161 帧）：
  `run_native536_pool_utah_a`、`run_native536_pool_utah_line_a`、
  `run_native536_pool_val_shadow_west_a`、
  `run_native536_pool_val_shadow_west_b`、
  `run_native536_pool_val_shadow_west_c`、
  `run_native536_pool_val_shadow_west_d`、
  `run_native536_pool_val_shadow_west_e`。
- 逐文件清单哈希算法：对每个 split，按仓库相对 POSIX 路径排序，每行写
  `<相对路径>\t<该 npz 文件 SHA256>`，以换行连接并追加结尾换行；对整段
  文本再取 SHA256。得到：
  - train `c95a144ec5adec9d710d65c63e789a2fc736a7876ded61820d5c7eb2efce1ca5`
  - val `7ffaaed19cb3234160edefba99a3c45fa471014533ae47f92ebeed6e1dc170e8`
  - combined（对 `train_sha + "\n" + val_sha + "\n"` 取 SHA256）
    `d7507cc9765b8016c349809dd2e1581adb03814c12d6cea5d2a6482f1b3aff46`
- 逐文件清单由 runner 生成并落盘 `input_manifest.json`；上述任一哈希不符、
  多一帧、少一帧、改名或字节变化，训练立即停止。
- 用 `DatasetManifest.build` 传入 9 个 train 目录 + 7 个 val 目录，并传入
  下述 7 个 `dev_groups`，必须重算出
  `e70167e92deda9ca82175cabf4047fc5fc11303af553210ad89cf6b5bcc52f68`：
  `utah/collect_20261211_214151`、`utah/collect_20261211_230442`、
  `west_coast_usa/collect_20261211_224909`、
  `west_coast_usa/collect_20261211_231050`、
  `west_coast_usa/collect_20261211_232232`、
  `west_coast_usa/collect_20261211_233710`、
  `west_coast_usa/collect_20261211_234822`。

### 5.2 主候选与判定

- 主候选固定为三个 `checkpoint_last.pt`；`best.pt` 仅诊断。
- 晋级要求：三个 last **全部**通过 C1–C3；三对 last 的 C4 全部通过。
  不因某个 seed 更好而改选 last 或把 best 提为主候选。
- 训练器凭证按 split 精确核对 95,880 / 6,440 / 合计 102,320 帧次，
  `LINE.measured` 与帧次相等，`masked_frames=0`，`line_ignored_frames`
  缺失或为 0。
- `steps_done==12000`、`stopped_by=="epochs"`、训练正常退出且无整帧跳过。

### 5.3 评估工具与输出

- 版本化入口：`scripts/m5_native536_3seed_train.py` 与
  `scripts/m5_native536_3seed_eval.py`；旧的 `logs/experiments/shadow_fix/`
  副本在纳管后删除或加只读标记，禁止两份漂移。
- 评估器区分 `evaluation_completed`（测量完整则退出 0）与
  `promotion_pass`（`--gate` 模式下晋级失败非零退出）。任何缺帧、NaN、
  非有限值均为 `UNKNOWN/FAIL`，不得静默通过。
- C2 在固定的 60 格 band 上按整数判据：候选比部署少 **3 格**（3/60=0.05）
  即失败；C4 用未舍入均值计算差值。
- 缓存绑定模型 SHA256、数据清单哈希、`dataset_id`、runner/evaluator
  源码 SHA 与完整 argv；任一不一致必须重跑。
- 评估前核对部署权重 SHA、冻结参考曲线和安静环境；不一致立即停止。
- 产出：7 模型矩阵（主判定只看 3 个 last）、逐模型 C1–C4、
  f56 右肩/草地诊断、分图/分阴影/分分辨率报告及所有哈希凭证。

## 6. provenance

- 数据：`native536_dataset_audit_curated.json`（verdict PASS）、
  `native536_curated_export_stats.json`、
  `native536_curated_final_summary.json`、`line_review_20261211/`。
- 采集与准入：AMEND3 C5；审阅对话 `ddd8ac15-0841-4618-add2-c2eca298677f`。
- 起始 HEAD：`1d47e4c`（训练器边角修复；代码门禁同上）。
- 运行器：`scripts/m5_native536_3seed_train.py`（逐 seed 串行、核对输入
  清单与 `dataset_id`、帧次与 LINE 通道、训练前后核对部署哈希）；
  评估器：`scripts/m5_native536_3seed_eval.py`（7 模型矩阵、last 主判定、
  C1–C4、f56 诊断与哈希凭证）。这两个版本化入口取代旧的
  `logs/experiments/shadow_fix/` 副本，后者不再作为执行入口。

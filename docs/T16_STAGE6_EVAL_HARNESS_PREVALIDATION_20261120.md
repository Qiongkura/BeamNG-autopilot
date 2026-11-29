# 阶段 6：评测装置预验证（未消费新留出集）

日期：2026-11-20。性质：管线建设与离线验证。**本轮未对 RLMD/comma 新留出集做任何前向推理**——所有冒烟均用 5 帧子集或本地既有数据，新留出集的一次性机会未被消耗。

## 1. 为什么先做这件事

BDD 阻塞取决于外部主机恢复，不可控。但评测管线本身是可以先建好并验证的：若等 BDD 到位才发现计数口径有偏差，一次性评测机会就浪费了。因此本轮把管线建好、用**已知答案**验证，使正式评测退化为一条命令。

## 2. 装置

**`stage6_holdout_eval_v1.py`**（`I:\projects\tmp_stage3p\`）
逐帧整数计数（tp/fp/fn），计数逻辑逐行照抄 `scripts/eval_cross_domain.py` 的 suite 实现；仅目录布局适配（新留出集是平铺 `images/<stem>.ext`）。runner 直接复用 `_CQRunner`（`use_tta=False`、`infer_long_side=768`），与预注册口径一致。输出逐帧计数以便帧级配对 bootstrap。checkpoint 与冻结清单都强制校验 SHA-256，输出文件独占创建。

**`stage6_effect_analysis_v1.py`**
实现预注册统计：每 seed 先按全帧汇总算 IoU 再取差 `d_s`，主效应 `mean(d_s)`（非中位差），种子 t 区间 df=4，同帧配对 bootstrap（10000 次、seed=20261119、同索引驱动所有臂与种子），δ=0.01 判 UP/DOWN/INCONCLUSIVE，缺种子即 UNKNOWN。

## 3. 验证结果

### 3.1 确定性
同一 checkpoint、同一批 5 帧跑两遍，逐帧计数与汇总**完全相同**（`DETERMINISTIC: True`）。

### 3.2 与原 suite 交叉核对（关键）
把同一批帧同时喂给原 `eval_cross_domain.py` 与本装置，比较 IoU/P/R：

| Suite | 原 suite | 本装置 | 一致 |
| --- | --- | --- | --- |
| RLMD line | IoU 0.0865 / P 0.4821 / R 0.0954 | 同 | ✅ |
| comma road | 0.4230 | 0.4230 | ✅ |
| comma line | 0.2466 | 0.2466 | ✅ |
| comma 路外标线虚警率 | 0.000887 | 0.000887 | ✅ |
| BDD road | 0.4453 | 0.4453 | ✅ |
| BDD curb | 0.0000 | 0.0000 | ✅ |

三个 suite、六个量全部逐位相同，说明计数口径无偏差。BDD 分支用本地既有 500 帧中的 80 帧验证，未用新留出集。

### 3.3 统计管线自测（合成已知答案）
`--selftest` 通过，覆盖：
- 已知 +0.10 / −0.05 / +0.05 效应，`mean_d` 全部命中（误差 <5e-4）
- 种间零方差时区间正确坍缩为点，标签仍按 δ 判定（+0.10→UP、−0.05→DOWN）
- 低于 δ 的 +0.005 即使区间极窄也判 **INCONCLUSIVE**（不称等价、不误报显著）
- 删一个种子后该格变 **UNKNOWN**，不用其余种子填补
- bootstrap 可复现（两次结果相同）且区间覆盖已知效应

## 4. 过程中修掉的三处真实缺陷

1. **空目录优先**：`_resolve` 先命中空的 `root/images` 而非有文件的 `root/images/val`，导致 0 帧。改为优先选择含文件的目录。
2. **bootstrap 帧数校验错误**：用 `len(frames)`（dict 键数=3）比较帧数，永远失败。改为按 `len(frames["tp"])`。
3. **汇总键缺失**：RLMD 无 `road_tp` 键导致 KeyError。改为按存在的键求和。

## 5. 当前状态

- 15 个 checkpoint 哈希复核：15/15 未变（`ddc320ae…` 等）。
- 已冻结且已下载：RLMD 100 对、comma 100 对。
- **BDD 仍未冻结**：官方主机不可达（详见 `T16_STAGE6_BDD_OFFICIAL_CHANNEL_FAILURE_20261120.md`）。
- 12 格效应量仍 UNKNOWN。**未评测任何新留出集帧，未晋级、未部署。**

## 6. BDD 到位后的执行路径（已就绪）

1. 重试官方主机；可用则取官方 10K images + seg labels，记录哈希。
2. 用 `stage6_sealed_sampler_v2.py` 追加冻结 BDD 80 帧，生成 v2 清单。
3. 对 15 个 checkpoint × 4 格跑 `stage6_holdout_eval_v1.py`（每 checkpoint×suite 一次，允许预先声明的确定性重跑）。
4. 用 `stage6_effect_analysis_v1.py` 出 12 格、两个层次的区间与方向判定。
5. 写结果文档、更新账本。

## 7. 纪律核查

未读最终集帧；未对新留出集推理；未提交、未推送；债务棘轮与既有测试状态不变。

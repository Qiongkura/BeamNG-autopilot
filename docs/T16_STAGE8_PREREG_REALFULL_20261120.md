# 阶段 8 预注册：合规全量真实域扩容 + Real→Sim 闭环

日期：2026-11-20。状态：**冻结，执行中**。
前置：阶段 7 已封箱（`T16_STAGE7_RESULT_COLOUR_20261120.md`，判定 FALSIFIED_OR_ZERO_SUM）；
`sim_only Fold C` 支线正式关闭，不再起草 comma 颜色确认 / 颜色×尺度 2×2 预注册。

---

## 1. 目标

产出**许可完备**的真实域道路/标线模型，并查清 BeamNG 普通公路闭环能否被真实域模型接管。

**两条主线，不混算：**
- **主线 A**：合规真实域扩容（comma10k 标线正样本 + BDD 路面/负样本），训练池剔除 RLMD。
- **主线 B**：BeamNG Real→Sim 闭环。里程碑 1 已完成摸底（见 §3）。

---

## 2. 数据（100% 许可可举证）

### 2.1 comma10k —— **标线正样本的唯一来源**

| 项 | 值 |
| --- | --- |
| 许可 | 发布方签发 MIT 正文（`Copyright (c) 2020, Comma.ai, Inc.`），README 明确覆盖该 10,000 张 PNG |
| 固定 commit | 由 GitHub API 取分支头并与冻结清单 `revision` **逐字符断言相等**后使用 |
| 上游总对 | 10,352（`imgs/` 9,880 + `imgs2/` 472） |
| 排除后 eligible | **9,554** |
| 排除明细 | `excluded_stem` 620（含 Stage 6 留出 100）、`excluded_time_buffer` 156、`excluded_group` 22 |

**抽样（`stage8_sampler_v1_20261120.py`，复用冻结 Stage 6 口径）**：
同一 salt（`stage6_holdout_v1`）、同一 10 s 同日缓冲、同一"已知组为一个选择单元、
未知组各自为单元且**不构成独立性证据**"规则、同一夜定义（18–23、0–6）。

| 抽取 | 数量 | 昼夜 | canonical SHA-256 |
| --- | ---: | --- | --- |
| 训练池 | **2,400** | 昼 1,350 / 夜 1,050 | `7ada9b85…` |
| 全新留出 | **200** | 昼 100 / 夜 100 | `f69876a7…` |

**零重叠已核验**：train ∩ holdout = 0；train ∩ (本地 train 260 ∪ 本地 val 60) = 0；
train ∩ Stage 6 留出 = 0；holdout 同三项亦为 0。

**下载**：2,400/2,400 + 200/200 全部成功，`status_counts = {OK: 全部}`，
训练池 2,400 个图像哈希互不相同，留出 200 个互不相同，重读校验失败 0。

**几何上限（实测，非估计）**：留出 200 帧，448×448 网格，`area` 下采样 + `bilinear`
上采样往返：
- 标线 IoU 上限 **均值 0.960 / 中位 0.976 / P10 0.921**
- 路面 IoU 上限均值 0.999
- 标注笔宽中位 **10.0 px**
- 178/200 帧含标线像素（22 帧无，**保留不剔除**）

> **这是 comma 的诚实分母。** 它与 RLMD 纵向子集的 0.816 **不可混用**——两者笔宽
> （10.0 px vs 2.96 px）与标注来源都不同。

### 2.2 BDD100K —— 路面/路缘 + 路外负样本，**无标线类**

| 项 | 值 |
| --- | --- |
| 来源 | 官方原件 `I:\projects\stage6_bdd_official_20261120_01`（Regents 研究许可） |
| 训练 | 7,000 官方 train 减去 420 已见 = **6,580** |
| 内部留出 | 官方 val 1,000 减去 240 已见 = **760** |
| 标线类 | **不存在**。`train_id` 唯一值 `[0,1,2,4,5,6,7,8,10,11,13,255]`，Cityscapes 19 色板 |

**口径（硬约束）**：走项目 `decode_bdd100k_train_id` / `decode_bdd100k_offroad_negatives`。
BDD 只监督 `road` / `curb`，以及路外建筑/灯杆/树木/车辆等物理上不可能是标线的
`line = 0` 硬负例；**路面区的标线一律 `IGNORE_INDEX`**。

> **报告中绝不允许宣称 BDD 提供标线正样本。** BDD 不能抬高标线 IoU。

### 2.3 RLMD —— **训练剔除，仅评测**

RLMD 固定 commit 的完整 tree 内无任何许可文书（`license_like_paths: []`），
镜像的 `license: mit` 是再分发者标签，**不能创设权利**。故：
- **训练池不含 RLMD**（`--compliant-only`）；
- RLMD val 100 仅作**零样本**外部对照，本地非商业聚合。

> **禁止的减法**：Stage 4 的 `CQ_RealOnly 0.4179 / CQ_Joint 0.4571` 是**含
> `real_rlmd` 配额 0.48/0.38 的 in-domain 分数**，与本轮 RLMD 零样本分数
> **不可直接相减**。任何"提升/下降 X"的说法必须标注这一口径差异。

---

## 3. 里程碑 1 已完成：BeamNG 原生标注摸底

详见 `T16_STAGE8_M1_NATIVE_ANNOTATION_PROBE_20261120.md`。三条事实：

| 地图 | 出生点 `label==2` | 吸附后 | 判定 |
| --- | ---: | --- | --- |
| west_coast_usa | **799 px**（T16 同帧 795 px） | 沿路 40 帧，16 帧有标线，中位 23.5 px | 有，但**稀疏且路段相关** |
| east_coast_usa | 0 | 落在**土路**（`ASPHALT=0`） | 采样位置问题，**不是材质证据** |
| utah | 0 | 落在**土路**（`ASPHALT=0`） | 同上 |

**结论：里程碑 5 分支 B 的"原生 west 80–120 帧"选项不成立**（命中率 32%，
标线极稀），sim 侧只能走 `Fold A 168 帧`（含 23.19% 白线）。

**未确立**：east/utah 铺装路段的 annotation 覆盖仍 **UNKNOWN**。材质 alpha 假设
在这两张图上**未被本次探测检验**，不得写成"已验证"。

---

## 4. 训练配置（冻结）

| 项 | 值 |
| --- | --- |
| 骨干 | `segformer_b2`，`fpn_channels=128` |
| 初始化 | ImageNet `nvidia/mit-b2`（SHA-256 `4500b566…`，严格键/形状校验） |
| `mode` | `real_only` |
| 训练池 | comma 2,400 + BDD 6,580 |
| 域配额 | `real_comma = 0.65`，`real_bdd = 0.35` |
| 分辨率 | `train_h = train_w = 448` |
| batch / lr | 8 / 3.5e-4（encoder 0.30×） |
| epochs × steps | 30 × 200 = **6,000 steps** |
| 种子 | **42, 43, 44**（3 个配对种子） |
| 切分 | `--group-split`（组约束分层，val_frac 0.12） |
| 选模 | `--collapse-guard`（空帧率上限 0.35、标线 IoU 下限 0.01、几何均值乘子） |
| `whiten_p` | **0.0**（真实数据自带真白/黄线，不做合成白化） |
| 输出 | `data/road_perception_models/stage8_realfull_s{42,43,44}/` |

**内部验证集来源**：comma 组约束 12%（实测 291 帧，昼 166 / 夜 125）+ BDD 组约束
12%。**绝不使用** comma 留出 200 与 BDD val 760 做任何选模。

**为何 3 个种子**：主终点为"相对旧真实域基线的量级提升"，n=3 足以给出
均值±标准差；不做需要 n≥5 的 UP/CI 判定，因此**不报 95% CI**，只报均值与范围。

---

## 5. 评测协议（一次性冻结推理）

部署口径：阈值 0.54，`infer_long_side = 768`（服务默认），**不调任何后处理**。
同时报裸概率口径（PR-AUC）。

| ID | 数据 | 指标 |
| --- | --- | --- |
| **E1**（主） | comma 留出 200（昼/夜分报 + 汇总） | 标线 micro IoU（附几何上限 0.960 占比）、PR-AUC、空帧率、路面 IoU、`offroad_fp_rate` |
| **E2** | BDD val 760 | 铺装路面 IoU、路缘 IoU、路外标线虚警率 |
| **E3**（补充） | RLMD val 100 非留出 | 纵向白/黄/1–4 类 IoU（`ignore-framing`，`fp = count(pred & (sub==0))`）与 PR-AUC |
| **E4** | 对照 | 与 Stage 6 `imagenet` sim_only、Stage 4 `CQ_RealOnly/CQ_Joint`（**注明 in-domain 口径**）比较 |

**铁律**：不得用 `pred & bmask` 作 IoU（FP 恒为 0，退化成召回）；
不得用 RLMD 全量标线 IoU（49.3% 类不可表达）。

---

## 6. 判定规则（三档，执行前冻结）

主终点 **E1 comma 留出标线 IoU**：

| 判定 | 条件 |
| --- | --- |
| **达标** | 3 种子均值 ≥ **0.45** 且 ≥ 几何上限的 47% 且夜间子集 ≥ 0.35 |
| **部分达标** | 均值 ≥ 0.30 且 ≥ 上限 31% |
| **否证** | 均值 < 0.30，或任何种子出现空帧率 > 0.50，或 BDD 路面 IoU < 0.60 |

参考：Stage 4 `CQ_RealOnly` 在 comma 上为 **0.3440**（in-domain，含 RLMD 配额），
Stage 3 旧 sim_only 为 **0.145**。达标线 0.45 要求比旧真实域基线高出约 0.10。

**副终点（不参与主判定，只报告）**：E2 路面 IoU ≥ 0.85 为"未退化"；
E3 RLMD 零样本作为"异域泛化"观察值，**不设阈值**（无历史同口径基线可依）。

---

## 7. 里程碑 5：Real→Sim 闭环（自动分支）

选**内部验证分最高**的一个种子，挂到 `scripts/m5_cq_fsd_drive.py`，
在 west/east/utah 普通公路跑 `--speed 7 --seconds 45`，记录
`line_px` / `canon` / `marks` / 是否释放刹车 / 行驶距离 / 压线次数 / 停车原因。

**自动分支（无需请示）**：

- **分支 A（跑通）**：≥2 张图成功检出标线、解锁 placement、稳定行驶 ≥20 m 且零压线
  → 直接定案收官。
- **分支 B（未跑通）**：补训 **1 个**联合对照臂 `Stage8_Joint_s42`
  （`sim_beamng` 配额 0.15，sim 侧用 **`Fold A` 168 帧**，因 §3 已证原生 west 池不成立），
  复测三图闭环 + E1，比较 `RealFull` vs `Joint`。

**闭环纪律**（沿用既有）：带导航 `--goal`；禁止把导航线/地图线 + 固定偏移作为
横向定位；fail-closed；BeamNG 单实例（启动前查进程与端口，跑完清理）。

---

## 8. 纪律

- 不降门、不消费最终集、不新增人工标注、不晋级模型、每批实验先预注册。
- 一个模块一个提交（`check_commit_scope.py`）；技术债棘轮（`m5_debt_meter.py --check`）必须 OK。
- 不使用 `stage6_holdout_comma_20261120_01`（已在快筛中被额外消费 15 次）。
- probe/诊断输出绝不进训练池；失败/隔离证据保留，不删除。
- **不修改**：`beamng_autopilot/vision/seg_losses.py`、`scripts/m5_train_seg.py`、
  `tests/test_seg_loss_band_weight.py`、既有 `docs/T16_*.md`。
- 不读取最终集帧内容。
- 未提交、未推送。
- **许可表述**：不得把模型卡/镜像声明写成"权利人单独确认"；仅内部非商业研究，
  不商用、不部署、不再分发权重或派生 checkpoint。
- `road_perception/` 暂保持未跟踪；历史提交 `b44a294` 不重写。

---

## 9. 新增代码（本阶段）

| 文件 | 变更 |
| --- | --- |
| `road_perception/splits.py` | **新增**。组约束分层切分 + 防塌陷选模分。纯函数，不读像素 |
| `scripts/train_road_perception.py` | 新增 `--group-split` / `--compliant-only` / `--collapse-guard`；`_evaluate_internal_val` 增加空帧率统计。**三个开关默认全关，历史臂逐位不变** |
| `tests/test_stage8_splits.py` | **新增** 17 项测试，含真实池零泄漏回归 |

**已修的自身缺陷（如实记录）**：
1. 手工抄写 40-hex commit 时插入错误字符 → 200 次下载全 404。已改为 API 取 SHA 并
   逐字符断言。**教训：不可手工复制长哈希。**
2. `draw()` 在任意组合分支返回空 `Counter()` 而非已消费 unit 集合 → train/holdout
   重叠 200 帧被断言捕获。已修。
3. stratum 按**条目**分配 → 跨昼夜边界的 clip 可能两侧都出现。真实池实测泄漏 6 个
   组。已改为按**组**分配（众数 stratum），并加真实池回归测试。

---

## 9b. 冻结后纯 I/O 实现变更记录（2026-11-20，训练中断后追加）

**性质：只改数据读取方式，不改任何超参、数据清单、切分、选模规则、评测协议、判定规则。**
本预注册 §1–§8 全部条文继续有效；本节只记录实现层面的等价性证明与实测数字。
触发原因：s42 首轮跑至 6 个 epoch 时实测 215.1 s / 155.8 s 每 epoch，3 个种子 30 epoch
需 4.5–5.4 h，超出 3 h 预算。该轮已**整目录归档**为
`stage8_realfull_s42_aborted_io_20261120`（含 `.log`，6 个 epoch 记录完整保留），
未删除、未覆盖。

### 9b.1 四处变更

| # | 文件 | 变更 | 为什么等价 |
| ---: | --- | --- | --- |
| 1 | `road_perception/datasets.py` | `decode_comma10k_mask_rgb` 的 `known = np.isin(codes, (road, line, undriv, mov, ego))` 改为 `known = is_r \| is_bg` | 五个码互斥且 `is_r`、`is_bg` 恰好覆盖同一集合，布尔并集与原集合成员判定逐像素同值。`np.isin` 每次调用要对整幅 `(H·W)` 的 int32 码做排序/哈希，是冷样本主成本 |
| 2 | `datasets.py` | `RLMDDataset` / `BDD100KSegDataset` / `Comma10KDataset.__init__` 新增 `cache_in_ram: bool = True` | 默认 `True`，历史臂路径逐位不变。`False` 时只跳过 `self._cache` 的读写，`_downscale_for_cache(..., cache_max_side)` 与 `cache_max_side=768` 原样保留，解码结果不变 |
| 3 | `scripts/train_road_perception.py` | 新增 `--num-workers`（默认 0）与 `--no-ram-cache` | 默认值与历史一致。`--num-workers>0` 时训练与内部验证加载器都启用多进程，batch size / shuffle / 采样顺序不变 |
| 4 | 同上 | `compliant_only=True` 时**不再实例化** `RLMDDataset`（原先构造后 `del`） | RLMD 在该分支既不在训练池也不在验证池，构造它只为立刻丢弃；跳过不改变任何参与训练的样本 |

### 9b.2 明确禁止项

- **`persistent_workers=True` 全程禁用。** Windows 下 DataLoader 用 `spawn`，常驻子进程
  持有 `multi_ds` 的独立副本，主进程每 epoch 的 `multi_ds.set_epoch(epoch)` **不会**送达；
  30 个 epoch 会全部复用 `epoch=0` 的增强。代价是每 epoch 重启 worker 数秒。
- **未改动 `cache_max_side=768`**，也未改动 `train_h/train_w=448`：把缓存降到 448 会把
  16:9 源图压成方块并损失标线像素，属于数据变更，不在 I/O 变更范围内。
- **未使用 6 份独立内存缓存**：Windows `spawn` 下 6 个 worker 各持一份 `_cache`，
  实测首轮 RSS 已达 12.8 GB（32.5 GB 机器仅剩 3.9 GB），6 份会直接 OOM。

### 9b.3 等价性证据

`tests/test_stage8_io_equivalence.py`（**新增 11 项，全绿**）：

| 测试 | 断言 |
| --- | --- |
| `test_single_palette_colour_is_unchanged`（×5 色） | 每个调色板色单独喂入，新实现与**保留的原实现**在 `road`/`line`/`sub` 三通道逐像素相等 |
| `test_unknown_rgb_yields_full_ignore` | 非调色板色仍全 `IGNORE_INDEX` |
| `test_mixed_palette_matches_reference` | 五类混排 + 5% 离群色，逐像素相等，且确认画面里确有标线像素（否则该测试无意义） |
| `test_white_and_yellow_subclass_split_still_applies` | 子类启发式仍按中性→白、`r-b` 大→黄 |
| `test_real_frames_match_reference` | **真实 comma10k 帧 6 张、全分辨率**逐像素相等（至少比对 4 张） |
| `test_cache_in_ram_false_decodes_identically` | `cache_in_ram` 开/关取首末样本，`image/road/line/subclass/qual_mask` 全相等 |
| `test_cache_in_ram_false_populates_nothing` | 关缓存后 `_cache == {}`；开缓存仍记忆化 |

原实现作为 `_reference_decode` **保留在测试文件内**，不是重新手写一遍"看起来一样"的代码。

### 9b.4 实测 I/O 拆分（单进程冷读，中位数）

| 数据集 | 源分辨率 | 读盘 | 调色板解码 | 缓存降采样 | 增强+缩放 | `__getitem__` 合计 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| comma10k | 1928×1208 | 70.9 ms | 76.5 ms | 12.0 ms | 16.1 ms | 151.7 ms |
| BDD100K | 1280×720 | 8.5 ms | 3.2 ms | — | — | 16.8 ms |

comma 的读盘 + 解码占 97%，与 `np.isin` 的移除方向一致；BDD 本来就便宜。
按 0.65/0.35 配额，200 步 × 8 = 1,600 样本/epoch，其中 1,040 comma + 560 BDD，
单进程理论 ~169 s；6 worker 分摊后 I/O 不再是主项。

### 9b.5 GPU 单步实测（RTX 5070, bf16, 448×448, batch 8）

| 量 | 值 |
| --- | ---: |
| 参数量 | 25.7 M |
| forward | 88.6 ms（p10 85.6） |
| forward + backward + clip + step（含 `ChannelQualifiedRoadLoss`） | **192.5 ms**（p10 184.6） |
| 200 步/epoch | **38.5 s** |
| 30 epoch × 3 种子 | **1.92 h** |
| 显存 | 空闲 5.6 GB / 共 12.8 GB |

**结论**：算力侧 38.5 s/epoch，加上 6 worker 并行 I/O 与每 epoch worker 重启，
预期 ~60–70 s/epoch，远低于 95 s 自动阈值，**按原计划执行 3 个种子 × 30 epoch**，
不触发"缩减为 2 种子"分支。

### 9b.6 本轮自身的操作缺陷（如实记录）

| # | 缺陷 | 后果 | 处置 |
| ---: | --- | --- | --- |
| 1 | 提速脚本把 `ms×200×30×3` 除以 `3600` 当作小时数 | 打印出 "962.50 h" 的荒谬值 | 改为 `/3.6e6`；结论按正确单位重算（1.92 h），未据此改变任何决策 |
| 2 | 冒烟脚本按 2 元组解包 `multi_ds.entries`，实际是 4 元组 | 首跑在打印处崩 | 改为 `(n, len(d), hi-lo)` |
| 3 | 冒烟脚本用 `resource.getrusage`（Windows 无此模块） | 首次运行 `ModuleNotFoundError` | 改用 `psapi.GetProcessMemoryInfo` |

三次都只影响我自己的临时脚本，未触及训练代码与数据。

---

## 9c. 种子数自动缩减记录（2026-11-20，按预授权规则触发）

**触发的规则（执行前已授权，非事后改动）**：
> s42 的 ep02 之后测 T_ep。RSS < 6 GB 且 T_ep ≤ 95 s → 全量 3 种子 × 30 epoch；
> T_ep > 95 s → 缩减为 2 种子（s42、s43）× 30 epoch，并在标题与 §纪律 写明
> "按 3h 时间预算缩减为 2 种子"，只报逐种子值与均值，不做 CI、不做显著性声明。

**实测**：s42 稳态 T_ep =

| epoch | 01 | 03 | 05 | 06 | 08 | 09 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 秒 | 183.2 | 163.6 | 121.1 | 124.3 | 116.2 | 114.1 |

稳态 **114–124 s > 95 s 阈值**，且 30 epoch × 3 种子需约 3.0 h 训练（不含评测与
里程碑 5），会挤掉 Real→Sim 闭环。**据此执行缩减分支：2 种子（s42、s43）。**

**如实说明未能达到 95 s 的原因**：GPU 单步实测 192.5 ms → 38.5 s/epoch，
其余 75–85 s 仍在数据侧。6 worker 并行把 cold sample（comma 151.7 ms）
分摊到 6 进程，理论上限约 28 s/epoch，实测未达到，说明瓶颈在
Windows `spawn` 每 epoch 重启 worker + 大 PNG 解码的 CPU 争用，而不是
`np.isin` 单独一项。该差额已记录，未再追加优化以避免改动冻结后的训练路径。

**结论的统计口径（随之冻结）**：
- 报告 s42、s43 的**逐种子值**与**两者均值**；
- **不做** 置信区间、**不做** 种子间显著性、**不做** "3 种子 mean±std"；
- 两种子均值仍按 §6 三档判定（PASS / PARTIAL / FALSIFIED）比较阈值，
  但结论强度降级为"两种子点估计"，在结果文档标题与结论段明示。

---

## 10. 执行清单

1. ✅ 里程碑 1 原生标注摸底 + 文档
2. ✅ comma 抽样冻结（2,400 / 200，零重叠）
3. ✅ 下载 2,600 对，零失败
4. ✅ comma 几何上限实测（0.960）
5. ✅ BDD 全量接入（6,580 / 760，排除 660 已见）
6. ✅ 组约束切分 + 防塌陷选模 + 17 项测试
7. ✅ 冻结本预注册 + manifest
8. ✅ 冻结后纯 I/O 变更（§9b，11 项等价性测试全绿）
9. ⬜ 训练 `Stage8_RealFull`：**s42、s43 两种子**（§9c 自动缩减）
10. ⬜ E1–E4 评测
11. ⬜ 里程碑 5 闭环 + 自动分支

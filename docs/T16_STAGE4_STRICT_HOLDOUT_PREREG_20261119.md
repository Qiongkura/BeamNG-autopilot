# 预注册：阶段 4 严格 holdout（公开集未下载余量，一次性评测）

- **ID**：`T16_STAGE4_STRICT_HOLDOUT_PREREG_20261119`
- **日期**：2026-11-19
- **状态**：已执行（2026-11-19；下载授权后一次性评测）→
  `T16_STAGE4_STRICT_HOLDOUT_RESULT_20261119.md`
  - 判据未改：`Legacy raw→post` = **TIE**；`T16 raw→post` = **TIE**；
    `CQ_SimOnly→CQ_Joint` = **GAIN**（四格全 UP，条件 `ASSUMED_LOCAL`）；
    **无 MASKED**。帧 100/100/80，`chosen ∩ 本地 = 0`，560 文件哈希 0 不符。
- **上游**：`T16_STAGE4_CROSS_DOMAIN_{PREREG,RESULT}_20261119.md` §0.4 / §7；
  渠道资格沿用 `T16_STAGE3_REAL_DOMAIN_PREREG_20261119.md` §1
- **性质**：新增评测数据（只评测，不训练）。不选模型、不改阈值、
  不改仓库代码、不新增标注。

## 0. 为什么必须另取数据

阶段 4 审计已证明本地无"对所有臂都干净"的 holdout：

| 本地候选 | T16 | Legacy | CQ 三臂 |
| --- | --- | --- | --- |
| foldC（50 目录 / 150 帧） | **in-sample（40/50）** | clean（0/50） | UNKNOWN |
| 真实四 suite（RLMD/comma/BDD val） | clean(seen) | clean(seen) | **in-domain**（Real/Joint） |

因此严格意义的跨域比较只能来自**三套公开数据集尚未下载的余量**：
这些帧既不在任何臂的本地训练池里，也从未被任何报告评测过。

## 1. 余量口径（"未下载"如何定义）

### 1.1 本地池与上游清单

| 数据 | 许可 | 本地已下载（train/val） | 上游清单来源 | 本次目标 | 优先取源 |
| --- | --- | --- | --- | ---: | --- |
| RLMD 1080p | MIT | 650 / 100 | 远程 zip 中央目录：`RLMD_1080p/images/<split>/` ∩ `labels/<split>/` | **100** | 先 `val` 余量，不足再从 `train` 余量补 |
| comma10k | MIT | 260 / 60（**本地随机切分**，非官方 split） | `files_trainable` 中 `masks/` + `masks2/` 的 `.png` | **100**（50 夜 / 50 昼） | 全池余量；无官方 split 概念 |
| BDD100K seg | BDD100K Research License | 420 / 80 | HF API `siblings`：`images_10k/10k/<split>/` ∩ `seg_maps/labels/<split>/*_train_id.png` | **80** | 先 `val` 余量，不足再从 `train` 余量补 |

**余量** = 上游清单 stem 集合 − 本地 `data/real_datasets/<ds>/images/` 下
**全部** split 的 stem 集合（train+val 都排除）。本地 val 就是既往报告用过的
那批帧，排除它即同时满足"未训练"和"未报告"。

上一轮拉取只打印了 `len(chosen)/len(common)`，**没有把上游总数写进
`manifest.json`**，这是一处记录缺口。本次采样必须把 `n_upstream`、
`n_local`、`n_remainder` 写进 `sampling.json`，不再依赖终端输出。

### 1.2 为什么余量帧对每个臂都"池外"

- `T16`、`Legacy`：**从未使用任何真实数据**（sim-only），任何真实帧都是 clean。
- `CQ_RealOnly` / `CQ_Joint`：只在本地池上训练过；但三个
  `train_history.json` **都没有记录 `real_root`**，checkpoint 也无 `train_args`。
  因此其真实训练池只能按 `scripts/train_road_perception.py:223` 的默认值
  `data/real_datasets` **假定**为本地池 → 标注 **`ASSUMED_LOCAL`**。
  该假定不成立时，CQ 两臂在 holdout 上的判定降为 `UNKNOWN`（见 H1）。
- 结论的准确表述是：**"文件级不重叠 + CQ 池为默认值假定"**，
  不是"已证明所有臂都没见过这些帧"。

### 1.3 已知的泄漏风险（不掩盖）

- comma10k 文件名带 `YYYY-MM-DD--HH-MM-SS`，可做时间缓冲（§2.4）。
- RLMD / BDD stem 不含时间戳，**无法**排除"与本地帧同一段视频的相邻帧"。
  这是帧级不重叠方案固有的残余风险，写进结果限制，不声称视频级独立。

## 2. 抽样规则（冻结，只看文件名）

### 2.1 排除集

`exclude = local_stems(ds, train) ∪ local_stems(ds, val) ∪ 已冻结过的 holdout stem`
（本轮 holdout 为空）。排除按 **stem 精确匹配**，不按路径。

### 2.2 确定性排序

对每个候选 stem：

```text
key = sha256("stage4_holdout_v1|" + dataset + "|" + source_split + "|" + stem).hexdigest()
```

按 `key` 升序取前 N。不用 RNG、不看图像内容、不依赖清单顺序；
同一份上游清单重跑必须得到**逐字节相同**的 chosen 列表。

### 2.3 分层

- **comma10k**：夜/昼按现有 `_is_night_comma_entry`（文件名 `--HH-` ∈
  {18..23, 0..6}）分层，各取 50。夜间余量 <50 时取全部夜间 + 昼间补足，
  并记 `night_shortfall = 50 - n_night`；**不得**用本地夜间帧补。
- **RLMD / BDD**：不分层，只按 §2.2 排序取满。

### 2.4 comma 时间缓冲（近似去重）

从 stem 提取 `YYYY-MM-DD--HH-MM-SS` 时间键，与本地全部 comma stem 的时间键
比较；**同日内相差 ≤10 s** 的候选剔除。解析失败率 >10% 时整条缓冲标记
`buffer_applied=false`、`buffer_mode=timestamp`，并在结果中披露。

### 2.5 数量与短缺

固定目标 **RLMD 100 / comma 100 / BDD 80**，不多取。
某数据集余量不足目标时：该数据集标 **`INSUFFICIENT`** 并停止其评测，
**不得**用其他数据集或本地帧替代，也不得缩小目标后继续。

### 2.6 产物与冻结顺序

1. `I:\projects\tmp_stage3p\stage4_holdout_sampling.json`（下载前）：
   每数据集 `{n_upstream, n_local, n_remainder, chosen[], source_split, is_night}`，
   外加全量 chosen 的规范哈希 `chosen_sha256`；
2. 把 `chosen_sha256` 抄进结果文档后才允许下载；
3. 下载后写 `data/real_datasets/holdout_stage4/holdout_manifest.json`：
   每帧 `{stem, source_split, is_night, image_sha256, label_sha256, bytes}`；
4. 任何哈希不符 → 中止，不评测。

## 3. 下载授权前提（本节的每一条都必须满足）

1. **显式授权**：需要用户单独一句话，点名三套数据集与数量
   （RLMD 100 / comma10k 100 / BDD100K 80）。本轮指令只要求"写预注册"，
   **不构成下载授权**；在收到该授权前状态保持 BLOCKED。
2. **许可范围**：
   - comma10k（MIT）与 RLMD（MIT）：允许研究用途，保留出处；
   - BDD100K（Research License）：**仅非商业研究**，不转售、不再分发，
     不用于部署、商用或对外性能声明。
3. **不扩散**：帧只落 `data/`（已被 `data/*` 忽略），不进 git、不进
   `docs/`、不进日志附件；文档只写聚合指标与文件名清单。
4. **只走既有主机**：复用 `scripts/fetch_real_road_bench.py` 里的
   `RLMD_ZIP_URL`、`COMMA_LIST_URL`/`COMMA_RAW_PREFIX`、
   `BDD_API_URL`/`BDD_RESOLVE_PREFIX`；**不新增镜像或第三方源**。
5. **不覆盖**：新目录 `data/real_datasets/holdout_stage4/{rlmd,comma10k,bdd100k_seg}/`
   从空目录开始；既有 `images|labels/{train,val}` 一个字节都不动。
6. **实现方式**：现有脚本只支持随机抽样，且会重算 split；因此下载用
   `I:\projects\tmp_stage3p\stage4_holdout_fetch.py`，**逐字 import**
   上述 URL 常量与 `_http_get` / `_parse_remote_zip_cd` /
   `_extract_remote_zip_entry`，按 §2 的冻结列表逐帧取；不改仓库代码。
7. **规模**：三套合计 < 1 GB、约 300 对图像+标签；预计 <5 min。
8. **单实例与清理**：下载是纯网络任务，不启动 BeamNG；结束后无残留进程。

## 4. 一次性治理（"只评一次"的确切含义）

1. **一次抽样**：§2.6 的 chosen 列表冻结后不重抽。
2. **一次评测**：每臂 × 每 suite 只跑一次；结果写入
   `out_stage4_holdout.json`，带 `peek_state` 字段。
3. **允许的重跑**只有一种：同脚本、同帧、同臂的**确定性复核**，
   要求 tp/fp/fn 整数完全一致，并标 `rerun_determinism`。
4. **看到任何数字之后**，不得再改：臂集合、阈值、后处理、checkpoint、
   suite 代码、帧列表。发生即把该臂标 `POST_PEEK`，其结论不得进入判定。
5. **harness 缺陷**：若在见到数字后才发现实现错误，受影响数字标
   `POST_PEEK_FIX` 并原样保留；要得到干净判定，必须用**第二个盐**
   （`stage4_holdout_v2`）从余量再抽一批，作为正式 holdout；
   第一批降级为诊断集，两批结果都写入文档。
6. **结果只写一次**：结果文档在全部单元格跑完后一次成文；
   不边跑边改判据，不因中间结果调整任何设置。

## 5. 固定臂与指标

| 臂 | 来源 | 真实域训练暴露 | holdout 身份 |
| --- | --- | --- | --- |
| `Legacy_raw` / `Legacy_post` | `seg_model_v28_sslC`，`_LegacyRunner(raw_mode=…)` | 无 | clean |
| `T16_raw` / `T16_post` | `R0_s42_r1..r10`，10 种子模型级中位 + 极差 | 无 | clean |
| `CQ_SimOnly` | `cq_sim_only/best.pt` | 无（仅 sim） | clean(sim-only) |
| `CQ_RealOnly` | `cq_real_only/best.pt` | 本地池（假定） | clean(ASSUMED_LOCAL) |
| `CQ_Joint` | `cq_joint/best.pt` | 本地池（假定） | clean(ASSUMED_LOCAL) |

臂集合**冻结为 7 个**；`CQ_Joint_TTA` 仍不列入（同一权重的推理增强）。
"同骨干无预训练"对照臂属另一项实验，**不得**在看到 holdout 数字后追加。

指标（逐字沿用 `scripts/eval_cross_domain.py`，只换 root）：

| suite | 数据 | 指标 |
| --- | --- | --- |
| `eval_rlmd_suite` | holdout RLMD 100 帧 | 标线 IoU + 精确率/召回率 + 子类 |
| 同上 `arbitrary_view=True` | 同一批帧 | 同上（±14/18° 与竖屏裁剪） |
| `eval_comma10k_suite` | holdout comma 100 帧 | 路面 IoU、标线 IoU、夜间标线、`offroad_line_fp_rate` |
| `eval_bdd100k_suite` | holdout BDD 80 帧 | **仅路面** IoU + 路缘 IoU + `line_presence` |

BDD 的标线通道在标签里不可测（阶段 3 已定性为 unknown），
**不得**用 BDD 结果支持任何标线结论。sim 侧（foldC）不属本 holdout，
本轮不产生新的 sim 数字，也不据此改变阶段 4 的 sim 结论。

统计单元：**帧**；IoU 用帧级 tp/fp/fn 汇总后计算（与 suite 一致）。
每格同时报精确率与召回率，避免只看 IoU 掩盖"召回瓶颈"。

## 6. 噪声带口径（判定阈值先固定）

### 6.1 δ_cell

```text
δ_cell = max(0.01, 0.5 × 该单元格上可用种子的极差)
```

- 优先用**参与该变体对的臂自己的种子**（≥3 个才可用）；
- 两臂都是单 checkpoint（Legacy/CQ）时，借 **T16 十种子在 holdout 同单元格
  的极差**作代理，标 `δ_proxy`；
- δ 必须**在该 holdout 上重算**，不沿用阶段 3/4 的旧值（帧不同，噪声不同）。

### 6.2 配对置信区间

同一批帧上逐帧配对：

- 对每帧算 `(tp_a, fp_a, fn_a, tp_b, fp_b, fn_b)`；
- bootstrap 10,000 次、按帧有放回重采样、`seed=20261119`，
  每次从重采样后的计数重算 IoU，取 Δ 的 2.5%/97.5% 分位；
- 逐像素 bootstrap 不用（像素高度相关，会低估方差）。

### 6.3 判定

| 条件 | 判定 |
| --- | --- |
| `Δ > +δ` 且 95% CI 不含 0 | **UP** |
| `Δ < −δ` 且 95% CI 不含 0 | **DOWN** |
| 其余 | **TIE** |

**TIE 只表示"在本设计的噪声带内没有证据"，不等于等价**；不出具
"无差异""性能相同"的表述。

### 6.4 分辨率与检验力（先说清做不到什么）

n=100（BDD 80）时，配对 Δ 的 95% CI 半宽经验量级约 **0.02–0.03**
（逐帧 IoU 标准差 0.1–0.3 时）。因此：

- 小于 ~0.02 的差异一律落在 TIE，**不得**解读为方向；
- δ 代理值（阶段 4 为 0.037–0.093）大于 CI 半宽时，**δ 是约束项**；
- 本 holdout 不能检测 <0.02 的改进，也不为"更优架构"提供证据。

### 6.5 反掩盖（只在真实四单元格内）

对每个变体对（`Legacy raw→post`、`T16 raw→post`、`CQ_SimOnly→CQ_Joint`）：

| 四单元格结果 | 判定 |
| --- | --- |
| ≥1 UP，0 DOWN | **GAIN** |
| ≥1 UP，≥1 DOWN | **MASKED**（不得宣称整体更好） |
| 0 UP，≥1 DOWN | **REGRESS** |
| 全 TIE | **TIE** |

- 任一单元格命中 `INSUFFICIENT` / `POST_PEEK` / CQ 池假定不成立 →
  该对 **INVALID**；
- **不做**跨域平均、加权总分或"最优臂"排序（沿用阶段 4 V3/V5）；
- 12 个格（3 对 × 4 suite）逐一列出，不做多重比较校正后的
  "族系显著性"声明。

## 7. 判据

| ID | 判据 | 门槛 |
| --- | --- | --- |
| H1 | 完整性/清洁性：帧数达 100/100/80；`chosen ∩ 本地 stem = ∅` 逐数据集给出整数；CQ 池标 `ASSUMED_LOCAL` | 缺一即 FAIL |
| H2 | 冻结可核：`sampling.json` 先于下载；`chosen_sha256` 与文件级哈希逐帧核对 | 缺一即 FAIL |
| H3 | 一次性：`peek_state`、脚本哈希、每次运行记录齐全；无 post-peek 改动 | 出现 post-peek 改动即 FAIL |
| H4 | 覆盖：7 臂 × 4 suite（RLMD 双视角算两套）全部有输出或显式 UNKNOWN | 静默缺格即 FAIL |
| H5 | 噪声带：每格给出 Δ、δ（含来源）、95% CI 三件套 | 缺一即 FAIL |
| H6 | 反掩盖：逐对逐格判定；无跨域平均/总分/排序 | 出现即 FAIL |
| H7 | 确定性：任选一格重跑，tp/fp/fn 整数完全一致 | 不一致即 FAIL |
| H8 | 报告如实：UNKNOWN ≠ PASS；TIE ≠ 等价；BDD 只报路面；不下米制/时序/闭环结论 | 违反即 FAIL |

## 8. 明确不做

- **本轮不下载、不联网、不打开任何新帧**；不预取、不试探 URL。
- 不训练、不微调、不选 checkpoint、不改阈值/后处理、不改 suite 代码。
- 不用 holdout 做任何早期停止、超参选择、模型晋级或路线选择。
- 不新增人工标注；不修 BDD 路缘（T16 无该类，属能力缺失）。
- 不把本 holdout 的结果与阶段 3/4 的数字混排成同一张"改进表"
  （帧不同、δ 不同）。
- 不宣称米制精度、时序一致性、弯道能力或闭环驾驶；真实侧仍无标定。
- 不把 BDD 数字用于部署、商用或对外声明（Research License）。

## 9. 执行清单（授权后按序）

1. 用户给出 §3.1 的显式下载授权（点名三套 + 数量）；
2. 写 `stage4_holdout_fetch.py --dry-run`（只列清单、不下载），
   产出 `sampling.json` 与 `chosen_sha256`，人工核对数目与 split 来源；
3. 执行下载（新目录），写 `holdout_manifest.json`，逐帧校验哈希；
4. 把 `chosen_sha256` 与清单写入结果文档头部，然后才跑第一臂；
5. 7 臂 × 4 suite 跑完（T16 10 种子、Legacy/CQ 单点），
   逐格算 Δ / δ / CI，按 §6.5 出对级判定；
6. 写 `T16_STAGE4_STRICT_HOLDOUT_RESULT_<执行日期>.md`，
   更新方案账本 §4；跑纪律核查（BeamNG 进程、债棘轮、git status）。

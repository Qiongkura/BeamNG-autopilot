# 阶段 6：留出集数据许可与历史排除证据补齐

日期：2026-11-20。性质：只读元数据/许可文本核验，不是法律意见。未下载图片、标签或档案，未读取最终集帧，未运行模型。结论：**许可与场景独立性仍未全部可证，正式抽样保持 BLOCKED；但历史排除范围已收窄为四个可枚举来源并全部核对无缺口，且 15 个待评模型被证明从未接触任何真实域数据。**

## 1. 本轮新增证据（固定版本原文与哈希）

新目录 `I:\projects\stage6_license_evidence_20261120_02\`，`evidence.json` SHA-256 `966b5f7753f206bfd6af9528cff764d6a7d9ba09bba421afdf1bd239cbce2f26`。只取许可/README/tree 元数据字节；镜像文本是发布方自述，不是独立来源证明。

| 文件 | 固定版本 | 字节 | SHA-256 |
| --- | --- | ---: | --- |
| comma10k LICENSE | `6c205fe4…` | 1059 | `6543c4a6…6d13` |
| comma10k README | `6c205fe4…` | 5306 | `ffdb01a8…8eca` |
| RLMD 作者 README | `e4b694f0…` | 2933 | `9c6b3d91…5ea1` |
| RLMD 作者完整 tree | `e4b694f0…` | 833 | `dcdd1443…20e0` |
| RLMD 镜像 README | `a1f0fdbc…` | 2503 | `0459fcb7…598d` |
| BDD 官方数据许可 | `6144873b…` | 1893 | `44577849…5a3b` |
| BDD 官方下载说明 | `9ac17c6c…` | 10276 | `6f005b9e…3a7f` |
| BDD 镜像 README | `ad52fb95…` | 13839 | `ed11889c…fb69` |

这两个此前只掌握二手描述的缺口，现在已有固定版本原文：comma10k 与 RLMD。

## 2. 三套数据的许可强度并不相同

**comma10k — 有发布方自己签发的许可正文（本轮实质加强）。** 固定 commit 的 `LICENSE` 是 `Copyright (c) 2020, Comma.ai, Inc.` 的 MIT 全文；同一 commit 的 README 就该 10,000 张 PNG 明确写 “It's MIT license, no academic only restrictions or anything”。签发者即图像发布者，因此这是权利人自己给出的授权，不是再分发者的转述。本轮把之前“MIT（README 声明，待核验）”升级为**已取得发布方 MIT 许可正文**。MIT 的义务是在副本或实质性部分中保留版权与许可声明。仍需保留：数据集许可不解决画面内第三方权利，本审计也未评估。

**RLMD — 权利人授权仍 UNKNOWN，且这是本轮再次确认的否定结果。** 固定 commit `e4b694f0…` 的完整 tree 未截断、`sha` 与 commit 一致，其中**没有任何 license/licence/copying/notice/terms 类文件**（`license_like_paths: []`）；README 只给 Google Drive 下载链接与引用要求，二者都不是授权文书。镜像固定 revision 的兄弟文件只有 `.gitattributes`、`README.md`、ZIP、`classes.csv`，**没有独立 LICENSE**；其 `cardData.license = "mit"` 是镜像标签。镜像不是权利人，其 MIT 标签不能创设权利。**缺许可不等于禁止研究，但也不等于获准**；本项维持 UNKNOWN。

**BDD — 官方许可可用于研究，但“这份副本是否就是该数据集”仍未证实。** Regents of the University of California 的数据许可允许教育、研究和非营利用途下的使用、复制、修改与分发，须在副本、修改与分发物中保留版权声明、授权段落及两段免责声明；商业权限限于条款列明的主体。许可本身支持内部研究；缺口在于固定镜像为非官方再分发，未与官方发行物逐文件对照，故**该许可对这份具体副本的适用性为 UNKNOWN**。

## 3. 历史排除：从“无法证明的全体”收窄为四个可枚举来源

原先的表述要求排除“所有已报告与所有已冻结 holdout”，但没有界定可枚举边界，因而无法完成。核对账本与磁盘后，真实域被消费过的来源实际只有四类，且都可枚举：

| 数据集 | 本地 train | 本地 val（已报告，视为已见） | 阶段 4 冻结 | 阶段 5 冻结 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RLMD | 650 | 100 | 100 | 100 | 950 |
| comma10k | 260 | 60 | 100 | 100 | 520 |
| BDD 分割 | 420 | 80 | 80 | 80 | 660 |

阶段 3 报告明确“val 即报告集，本轮之后 val 视为已见”（`T16_STAGE3_REAL_DOMAIN_RESULT_20261119.md:125`），因此本地 val 属于必须排除的已见集合，已计入上表。四个来源的 stem 在排除输入中**逐项命中、无缺口**（阶段 4/5 缺失均为 0），与之前独立核验一致。重跑记录：`I:\projects\tmp_stage3p\stage6_input_reverify_20261120.json`，SHA-256 `2f798f87cf82eeeab2297b7b6f44cee0c5a3794758cfd6603a72bc11fecc27ec`。

这解决的是**范围界定**问题：排除不再是开放集合。仍未解决的是**存在性**问题——四个来源之外若还有未记录的报告集或冻结集，无法证明其不存在；该残余风险如实保留为 UNKNOWN，不以“已核验”掩盖。

## 4. 15 个待评模型与真实域无关（本轮的可证收窄）

阶段 6 的 15 个 checkpoint 全部 `mode = sim_only`，每个模型记录的 21 个 train/val 目录**无一例外**位于 `logs/experiments`（游戏导出）之下，越界数为 0。代码层面同样成立：`build_datasets_for_mode` 只有 `real_only`/`joint_cq` 分支才读取 `real_root`，`sim_only` 分支根本不进入该路径（`scripts/train_road_perception.py:241-305`）。

因此“新留出集必须对全部历史模型干净”这一要求，对本次待评的 15 个模型**不构成约束**：它们在构造上从未消费真实域图像。留出集只需要对第 3 节四个来源保持新鲜。这是把可证事实用足，而不是放松门槛；对阶段 3–5 历史模型的既往结论不受此影响。

## 5. 仍然 UNKNOWN 的范围（不得当作通过）

1. **RLMD 权利人授权**：无权利人许可文书，镜像 MIT 标签不足。
2. **BDD 副本身份**：官方许可适用，但镜像文件未与官方发行物对照。
3. **三套数据的场景独立性**：comma 的 e/f 分组、BDD 的文件名前缀分组都是保守启发式，不是同场景事实；不同名也不证明独立。
4. **四来源之外的未记录报告/冻结集**：存在性无法证明。
5. **许可与用途的最终一致性**：本审计不是法律意见；comma10k 也未核对画面内第三方权利。

## 6. 预检与状态

抽样器合成自测通过（`PASS: targets, split priority, reproducibility, exclusion/buffer, unknown time, duplicate, shortfall`）；对真实输入包重跑预检仍返回 `BLOCKED: rlmd: license or pairing not verified`，未生成任何抽样清单，`--output` 指定的文件确认不存在。旗标维持：三套 `license_verified = false`、三套 `coverage_verified = false`，`pairs_verified` 仅表示元数据路径配对。

**不做的处置**：不把镜像 MIT 标签当成 RLMD 已核验；不用用户授权代替权利人许可；不用 BDD 官方许可代替副本身份；不因为“其余都查过”就把 UNKNOWN 改写成 PASS；不缩量、不临时改 Sampling 规则、不用已开封留出集冒充新数据。

**下一步要解除阻塞，至少需要**：RLMD 权利人（或其授权代表）就图像与标签研究使用给出可核验声明；BDD 取得与官方发行物的内容对照（或官方渠道直接下载并记录哈希）；场景分组取得可核验的采集/序列标识。在这些到位前，阶段 6 的 12 格效应量保持 UNKNOWN，15 个 checkpoint 仅作已冻结的训练产物保留，不评测、不晋级、不部署、不再分发。

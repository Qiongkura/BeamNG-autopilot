# 阶段 6 留出集：固定来源与历史排除复核

日期：2026-11-20；状态：**部分元数据已核验，正式抽样 BLOCKED**。本文件补充 `T16_STAGE6_HOLDOUT_METADATA_STATUS_20261120.md`，不改变预注册数据资格门。

## 固定来源与图像/标签路径

本轮固定版本的原始元数据及哈希保存在 `I:\projects\tmp_stage3p\upstream_metadata_20261120_audit_04\evidence.json`，配对表及原始响应同目录。先前失败尝试保留在 `audit_01`–`audit_03`，未覆盖。

| 数据集 | 固定修订 | 路径级结果 | 许可与来源边界 |
| --- | --- | --- | --- |
| RLMD | `a1f0fdbcb3f56c0a6cc999c7dbf860d67246bbb0` | 上游目录仅暴露 ZIP；本轮未取得 ZIP 内逐文件路径清单，配对 UNKNOWN | [镜像数据卡](https://huggingface.co/datasets/veetinator/Road_Line_Marking_Dataset/raw/a1f0fdbcb3f56c0a6cc999c7dbf860d67246bbb0/README.md)标 MIT，未独立证明上传者及原始图像/标签权利范围；UNKNOWN |
| BDD | `ad52fb95eaace2df06774e81e37eba2ea1f83519` | train 7000、val 1000 对，规范化 stem 无重复；文件名两侧均见于分页树 | [镜像卡](https://huggingface.co/datasets/dronefreak/BDD100K-Semantic-Segmentation/raw/ad52fb95eaace2df06774e81e37eba2ea1f83519/README.md)自称非官方再分发并指向 BDD 数据许可；[官方许可](https://github.com/bdd100k/bdd100k/blob/9ac17c6c7c51d2fc83065fccd707cd5b1882a293/doc/source/license.rst)规定研究等用途及通知条件，镜像各文件来源和通知链未独立证明 |
| comma10k | `6c205fe4c43cc53b2b1befafb1060d0606555027` | 前向 `masks/`、`masks2/` 10352 对，图片及标签路径见于各自树；无重复 stem | [固定版 README](https://raw.githubusercontent.com/commaai/comma10k/6c205fe4c43cc53b2b1befafb1060d0606555027/README.md)声明数据 MIT；仍须核查适用范围及历史覆盖 |

配对仅表示文件树中命名对应和存在，不是对像素、标注正确性或独立性的检验。BDD 分页完整性依赖上游 API 的下一页链接。comma 全递归树查询 HTTP 500，整体树截断状态 UNKNOWN；四个相关独立子树返回 `truncated=false`。不将这两者混同。

**边界事件**：探索 BDD 仓库结构时，一次递归元数据请求返回含上游 `test` 路径的响应；未请求或读取任何图像或标签内容，亦未读取本地最终集帧。正式元数据采集只枚举 train/val。失败及事件记录保留在证据附录中。

## 历史排除核验

只针对已识别的本地 train/val 和阶段 4、5 抽样及下载 manifest 文件名比较，草稿 stem 无遗漏：RLMD 950、comma 520、BDD 660；两代 sampling 与各自下载 manifest 的 stem 对称差均为 0。来源文件的哈希及检查范围记录于 `stage6_metadata_evidence_20261120.json` 和本次审计日志。此结果**不能证明**位于其他目录的所有已报告/冻结数据都被发现；旧 CQ 真实训练根目录仍为 `ASSUMED_LOCAL`。

comma 已识别 e/f 相关候选通过组排除逻辑处理；此外，源草稿有 172 个非历史 stem 与历史项共享设备标识和日期时间前缀（去重/时间缓冲之前）。上游 README 未定义完整命名与路线语义，不能将这些数字称为已证实泄漏或场景组；应进一步核验，或在冻结前采取保守排除并如实声明。RLMD/BDD 视频场景映射未证实。文件级不重叠 ≠ 场景级独立。

## 判定与后续

当前 `stage6_source_draft_20261120.json` 的来源、配对和 `stage6_exclusions_draft_20261120.json` 的覆盖核验标志未全部通过；正式 sampler 应 fail-closed。需取得固定 RLMD ZIP 中央目录并核实完整路径对及其授权依据、补齐 BDD 镜像许可链、确认 comma 的独立路径核验与历史/关联组范围，形成有来源、哈希、适用范围及 UNKNOWN 的可审计输入后才能采样。不得把未经证明的许可或覆盖布尔值设置为 true；不足项保持 UNKNOWN/INSUFFICIENT。本轮未下载帧、未运行模型、未形成新 holdout，阶段 6 效果量仍 UNKNOWN。

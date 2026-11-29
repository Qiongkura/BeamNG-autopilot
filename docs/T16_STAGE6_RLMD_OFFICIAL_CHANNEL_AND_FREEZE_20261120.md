# 阶段 6：RLMD 官方渠道身份核验与冻结清单（RLMD + comma）

日期：2026-11-20。性质：元数据/许可文本核验 + 官方渠道直采 + 冻结清单生成。未读取最终集帧，未运行模型。结论：**RLMD 的“镜像不可核验”阻塞已被官方渠道直采消除，身份对照为逐字节级；RLMD 与 comma10k 的阶段 6 抽样清单已冻结。BDD 因官方站点不可用而显式延后，12 格效应量仍不完整，故仍为 UNKNOWN。**

## 1. 关键结果：镜像身份由官方渠道证实

按原作者 README 指向的官方 Google Drive 目录（`18-Lnz2MaPQWSOJ8aK1ikkwXLLdjImYOA`，页面标题 `RLMD_1080p`）做了三层独立核验：

| 核验层 | 官方 | 镜像 | 结果 |
| --- | ---: | ---: | --- |
| `rlmd.csv` 类别表 | 740 B | 740 B | **SHA-256 相同**：`b3d0c362…216e` |
| `images/val` 文件名 | 400 | 400 | 双向差集 0 |
| `images/train` 文件名 | 1737 | 1737 | 双向差集 0 |
| 官方 images↔labels 配对 | 1737+400 | — | 双向差集 0 |

更强的一层：从官方目录下载两帧**本地镜像已有**的图像，逐字节对照，`identical: true`（大小与 SHA-256 全同，如 `12610.jpg` 644999 B / `022d1bf9…5793`）。因此镜像不是任意第三方重构，而是官方数据的忠实副本。此前“镜像与官方发行物未对照”这一 UNKNOWN 在本轮被**关闭**。

## 2. 许可：穷举三渠道后的否定结果（不写成通过）

| 渠道 | 许可文书 | 说明 |
| --- | --- | --- |
| 作者 GitHub（`e4b694f0`） | **无** | 完整 tree、未截断、`sha` 与 commit 匹配，`license_like_paths: []`；README 仅下载链接与引用要求 |
| 官方 Drive 目录 | **无** | 目录仅 `images/`、`labels/`、`rlmd.csv`；`images`/`labels` 子树逐一枚举亦无许可类文件 |
| 镜像仓库（`a1f0fdbc`） | **无独立文件** | 兄弟文件仅 `.gitattributes`、`README.md`、ZIP、`classes.csv`；`cardData.license="mit"` 是再分发者标签，不能创设权利 |

作者账号下仅 2 个仓库，`license` 字段均为 `None`。**结论：权利人自始至终未发布许可文书。** 这是否定性事实，不是审计遗漏。

因此未把 RLMD 记为“许可已验证”。如实记录的处置是把**许可**与**副本身份**当作两个独立维度，用新的状态枚举表达：`no_instrument_found_public_release`（穷举后无文书、数据由作者公开发布、副本来源已实证）。该状态与 `instrument_verified` 并列写入清单，读者可一眼区分。

**必须同时说明**：无许可文书**不等于**获得授权。本项目仅内部非商业研究、不部署、不分发、不对外发布派生权重；这一边界与阶段 6 许可修订一致，且不构成法律意见。

## 3. 官方渠道直采（脱离镜像）

在**下载前**先按冻结规则（`sha256("stage6_holdout_v1|rlmd|split|stem")`，val 优先）在官方清单上算出 100 帧，写入 `stage6_rlmd_official_samples_20261120.json`（SHA-256 `9867c4ef…6719`），随后以 Drive file id 从作者本人目录逐文件下载：

- 100 图像 + 100 标签，`fetch_failures=0`、`verify_failures=0`
- 全部重读校验 SHA-256 一致；全部 `FFD8`/`PNG` 魔数正确
- 全部可被 Pillow 解码，图像与标签均 1920×1080，逐一配对
- 100 个图像哈希互不相同
- `download_manifest.json` SHA-256 `4d6c1168…1905`

产物位于 `I:\projects\stage6_rlmd_official_20261120_01\selected\`。**该留出集不来自镜像。**

## 4. 冻结清单

抽样器 v1 未改动（`ff817e91…2ba8`，作为审计基准保留）。新增 `stage6_sealed_sampler_v2.py`（`5e441fb7…2186`），差异仅三处且逐行断言替换：许可门由布尔改为三值枚举并要求必填 `license_basis`；允许 `--datasets` 显式子集；`format` 自标识为 v2。选择、分组、配额、规范化逻辑与 v1 逐字节相同，v2 自测通过。

`stage6_sealed_sampler_v2.py` 生成的冻结清单 `stage6_frozen_manifest_rlmd_comma_20261120.json`，SHA-256 `c4d73bcd…7478f`：

| 数据集 | target | 上游 | 可评 | 排除 | 选中 |
| --- | ---: | ---: | ---: | --- | ---: |
| RLMD | 100 | 2137 | 1187 | 950 stem | **100**（全 val） |
| comma10k | 100 | 10352 | 9654 | 520 stem + 22 组 + 156 时间缓冲 | **100**（夜 50 / 昼 50） |

选择哈希 `1f65c273…746c`。验证：`verify` 子命令以独立重建方式 **PASS**；清单内 `script_sha256` 与实际 v2 文件一致；冻结的 RLMD 100 帧与下载前预算结果**逐项同序相同**，也与磁盘上已下载文件集合完全一致。

comma 的选中帧**尚未下载**（预注册要求先冻结后下载，次序正确）；BDD 未冻结。

## 5. 未完成与仍然 UNKNOWN

1. **BDD 未冻结**：官方 `bdd-data.berkeley.edu` 与 `dl.cv.ethz.ch` 均因**服务端证书过期**无法握手（`SEC_E_CERT_EXPIRED` / TLS handshake failure），无法据此取得官方副本哈希。镜像身份仍未证实，故其 `license_state` 保持 `applicability_unknown`、`coverage_verified` 保持 false。这不是放弃，而是可复核的服务端故障。
2. **场景独立性全部 UNKNOWN**：RLMD 无场景/序列标识；comma 的 e/f 与时间缓冲只是保守规则；BDD 前缀同理。
3. **12 格效应量 UNKNOWN**：三套数据只冻结两套，预注册要求三套齐全；不缩量、不以两格冒充四格。
4. **RLMD 授权**：无文书。若后续要求更强依据，只能由权利人出具声明，本轮无法代为完成。

## 6. 纪律核查

- 债务棘轮：OK，无新增债务。
- `tests/test_stage6_initialization.py`：2 passed。
- BeamNG 进程：0。
- 未提交、未推送。既有 `seg_losses.py`/`m5_train_seg.py`/`test_seg_loss_band_weight.py` 改动时间戳为 2026-11-16，早于本会话，未触碰。
- 未读取最终集帧；未运行任何模型评测。

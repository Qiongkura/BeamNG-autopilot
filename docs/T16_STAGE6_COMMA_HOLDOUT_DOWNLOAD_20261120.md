# 阶段 6：comma10k 冻结帧下载与校验

日期：2026-11-20。性质：按已冻结清单下载指定 100 对并逐文件校验。未重新抽样，未运行模型，未读取最终集帧。

## 1. 结果

来源为冻结清单记录的固定 commit `6c205fe4c43cc53b2b1befbafb1060d0606555027`（`raw.githubusercontent.com/commaai/comma10k`），只取清单点名的 100 对，未重新推导选择。

产物 `I:\projects\stage6_holdout_comma_20261120_01\`（新建空目录，`images/` + `masks/`），`download_manifest.json` SHA-256 `d200bc97…b694`。

| 项 | 结果 |
| --- | --- |
| 取回对 | 100 / 100，`fetch_failures = 0` |
| 逐文件 SHA-256 记录 | 全部写入清单 |
| 重读核验 | 100/100 `sha_match = true` |
| PNG 魔数 | 100/100 正确 |
| Pillow 可解码 | 100/100 成功 |
| 夜 / 昼 | **50 / 50** |
| 图像与掩码尺寸一致 | 100/100 |
| 与冻结清单逐项比对 | stem 集合相同，`image`/`label`/`period` 字段 **0 处不符** |
| 绑定选择哈希 | 下载记录的 `selection_sha256` 与清单 `selection_canonical_sha256` 相同 |
| 不同图像哈希数 | 100（无重复） |

`stage6_sealed_sampler_v2.py verify` 重跑：**PASS**（`manifest hash and deterministic reconstruction`），输入与清单哈希同前（source `73a4c37f…`、exclusions `3a98d052…`、manifest `c4d73bcd…`）。

## 2. 上游存在两套配对树，脚本据此收紧

上游并行存在 `imgs/`+`masks/` 与 `imgs2/`+`masks2/` 两族。冻结项中 98 对属前者、2 对属后者（`00150_f_…`、`…`）。首版脚本硬编码 `imgs/`+`masks/`，在遇到 `imgs2` 时**直接中止而非静默跳过**，这正是期望行为。修正后仍按族断言：图像与掩码必须同族（`imgs↔masks` 或 `imgs2↔masks2`），跨族即拒。理由是跨族会静默地把双目左图与单目掩码混配。

## 3. 掩码通道差异及其实测影响

100 个掩码中 **90 个 RGB、10 个 RGBA**。项目读取路径为 `cv2.imread(..., IMREAD_COLOR)`（`road_perception/datasets.py:446`），会丢弃 alpha。实测这 10 个 RGBA 掩码的 alpha 恒为 255（完全不透明），且用项目自身 `decode_comma10k_mask_rgb` 解码后 10/10 正常、未知像素为 0。因此**通道差异不影响类别读取**，不作为缺陷记，但保留为已知数据特性。

## 4. 必须披露的数据特性：1 帧无路面无标线

`h425_7bc8162fb97b9607_2019-07-22--16-34-49_16_992`（昼）掩码仅含背景 `#808060` 70.9% 与自车遮挡 `#cc00ff` 29.1%，**可行驶路面与标线像素均为 0**。这是上游标注的真实内容，不是下载或解码错误（文件完整、可解码、哈希已记录）。

影响：该帧对 comma 标线 IoU 的贡献为分母 0 的空项。按预注册的逐帧 tp/fp/fn 汇总口径，它不会抬高或压低 IoU，但会稀释"有标线帧"的比例。留出集其余统计：**92/100 帧含标线像素**，标线总计 772,748 px、路面 22,092,004 px，均值 7,727 标线 px/帧。该帧**不剔除、不替换**——剔除即事后挑样本；如需处理须新预注册说明口径。

## 5. 与另一数据集的口径一致性

RLMD 100 对由官方 Drive 直采、comma 100 对由固定 commit 直取，两者都在**冻结之后**下载，且都核验到逐文件哈希。两套均未使用第三方镜像作为来源（RLMD 早前已证明镜像与官方逐字节相同，但本留出集取的是官方）。

## 6. 未完成项

1. **BDD 仍未冻结**：官方 `bdd-data.berkeley.edu` 证书过期（`SEC_E_CERT_EXPIRED`）、`dl.cv.ethz.ch` TLS 握手失败，无法取得官方副本哈希，镜像身份未证实，保持 `applicability_unknown`。
2. **场景独立性**：comma 的 e/f 分组与昼夜时间缓冲均为保守规则，非场景事实；RLMD 无场景标识。总体仍 UNKNOWN。
3. **12 格效应量仍 UNKNOWN**：三套只达成两套，预注册要求齐全；不缩量、不以两格冒充四格，未评测、未晋级、未部署。

## 7. 纪律核查

债务棘轮 OK（无新增）；`tests/test_stage6_initialization.py` 2 passed；BeamNG 进程 0；未提交、未推送；未读最终集帧；未运行任何模型推理。

# 阶段 6：BDD 官方下载渠道全面失效审计

日期：2026-11-20（UTC 2026-11-20T05:36）。性质：只读可达性/证书核验。未下载任何 BDD 图像或标签，未读取最终集帧。结论：**官方渠道已全部失效，且失效原因各不相同；官方 download.rst 未列出任何替代官方镜像。BDD 副本身份在当前条件下无法用官方渠道解除，保持 `applicability_unknown`。**

## 1. 重试结果：两个渠道均未恢复

| 入口 | 本轮观测 | 与上轮对比 |
| --- | --- | --- |
| `https://dl.cv.ethz.ch/bdd100k/data/` | **DNS NXDOMAIN**（`Non-existent domain`） | 上轮为 TLS 握手失败；现域名已不存在 |
| `https://bdd-data.berkeley.edu/` | 证书 `CERTIFICATE_VERIFY_FAILED: hostname mismatch` | 上轮 schannel 报 `SEC_E_CERT_EXPIRED` |

两者不是"临时抖动"，而是实质性变化：ETH 域名消失，Berkeley 证书错配。

## 2. 证书实读

`bdd-data.berkeley.edu:443` 出示的证书（DER 938 B）：

- Subject CN：**`unlisted.berkeleyvision.org`**（与所请求主机名不符）
- 有效期：`2026-08-04` → **`2026-11-02`**（今日 11-20，已过期 18 天）
- 签发：Let's Encrypt（`YE1`）

`berkeleyvision.org` 本身亦证书过期；`unlisted.berkeleyvision.org` 同样过期。故 Berkeley 侧是**证书过期 + 主机名错配**双重损坏，不是本机 TLS 兼容问题（已分别用 Windows schannel 与 Python OpenSSL 两个后端确认，结果一致）。

## 3. 官方是否给出替代镜像：没有

逐条核查官方 `doc/source/download.rst`（固定 commit `9ac17c6c`）全文，下载主机**只有一处**：`https://dl.cv.ethz.ch/bdd100k/data/`。文中其余链接均指向格式说明或引用，不是下载源。因此"改用官方列出的其他官方镜像"这一分支**在官方文档层面不存在**。

同时核查官方 GitHub 组织 `bdd100k`：仅 3 个仓库（`bdd100k` 工具、`doc-media`、`TrackEval`），**均无数据资产**；`bdd100k` 仓库唯一的 release `v1.0` 资产数为 0。

## 4. 官方 README 指向的域名同样不可用

官方 README 列出的 `www.bdd100k.com`、`bdd100k.com`、`doc.bdd100k.com`：

| 域名 | 结果 |
| --- | --- |
| `doc.bdd100k.com` | NXDOMAIN |
| `www.bdd100k.com` / `bdd100k.com` | HTTP 301 → `http://www.vis.xyz/bdd100k`，该地址返回 **503**；HTTPS 侧 EOF/握手失败 |

## 5. S3 线索的结论：存在但封闭

`https://s3.amazonaws.com/bdd100k/data/...` 返回 301 并带 `x-amz-bucket-region: ap-south-1`，说明存在名为 `bdd100k` 的桶。改按区域访问 `https://bdd100k.s3.ap-south-1.amazonaws.com/` 得到 **403 AccessDenied**（列桶亦 403）。该桶存在但禁止公共读取，**不是可用下载源**，也不能据此取得官方哈希。

## 6. Hugging Face 上没有官方发布

检索 `BDD100K` / `bdd100k` / `Berkeley DeepDrive`，返回的 20 个结果全部为第三方个人上传（`dronefreak`、`dgural`、`clairexu198`、`yirundo-io`、`minhletran` 等），**不存在 Berkeley / BDD 官方组织账号**。因此 HF 无法作为"官方渠道"替代。

## 7. 官方哈希为何仍不能用于身份反证

官方 `download.rst` 公布了归档级 MD5（如 10K Images `08f26aecceda982568063d3d5873378e`、Semantic Segmentation `9a2968dde3345eeb689cffb1e26f9c78`），但：

- 这些是**归档文件**（zip/tar）的 MD5，依赖打包顺序、时间戳与压缩参数；
- 固定镜像 `dronefreak/…@ad52fb95` 是**逐文件**托管（26004 个对象），没有对应归档，无法重打包出可比的 MD5；
- 官方未发布逐文件哈希清单（已检索 `download.rst` 全文，仅有归档级 MD5）。

所以"用 MD5 反证镜像身份"在数据形态上不可行，不是没尝试。

## 8. 已取得的正面证据（不构成身份证明）

- 镜像 `id2label.json` 为 19 类 + `255 unlabeled/ignore`，与 BDD 官方语义分割类别定义**逐项一致**（`road`…`bicycle`）。
- 镜像 `images_10k` 的 train/val 计数 7000 / 1000，与官方 10K 包的 train/val 划分一致；另有 2000 test 未被输入包采用。
- 镜像 README 转载了 Regents 版权、许可授权段落与两段免责声明。

这些支持"很可能是同一数据"，但**类别定义与目录结构可被任何人复制**，不能证明逐文件来源。按预注册证据标准，仍为 UNKNOWN。

## 9. 处置

- BDD 在输入包中保持 `license_state = applicability_unknown`、`coverage_verified = false`，不冻结。
- 不使用第三方镜像冒充官方；不因"其他两套都已就绪"而缩小配额或改判。
- 12 格效应量继续 UNKNOWN。已冻结并可评测的只有 RLMD 与 comma（各 100 对，均已下载校验）。
- 若后续需要解除：须等官方主机恢复（Berkeley 续签证书并修正 CN，或 ETH 域名重新上线），或由 BDD 团队/Regents 提供可核验的官方副本哈希。本会话无法代为完成，也不会用推测替代。

## 10. 纪律核查

未下载 BDD 图像或标签；未读取最终集帧；未运行模型；未提交或推送。RLMD 与 comma 的既有冻结清单未受影响，`stage6_sealed_sampler_v2.py verify` 状态不变（上一轮已 PASS）。

# 阶段 6：BDD 阻塞的当前状态与所需外部输入

日期：2026-11-20（最后一轮重试）。结论：**两个官方下载主机仍然不可用，且故障性质未变。BDD 三格无法在不降低证据标准的前提下补齐。**

## 1. 本轮重试结果

| 主机 | curl (schannel) | Python (OpenSSL) |
| --- | --- | --- |
| `https://bdd-data.berkeley.edu/` | 连接失败（code=000） | `CERTIFICATE_VERIFY_FAILED: Hostname mismatch` |
| `https://dl.cv.ethz.ch/bdd100k/data/` | 连接失败（code=000） | `getaddrinfo failed`（NXDOMAIN） |

证书字段复核：subject CN 为 `unlisted.berkeleyvision.org`，有效期 `260804152136Z`–`261102152135Z`（2026-08-04 → **2026-11-02**，已过期）。这是服务端配置损坏（证书与主机名不匹配 + 已过期），不是本机 TLS 兼容问题——两个独立 TLS 后端给出相同结论。

## 2. 已穷举的替代路径（均不可行）

| 路径 | 结果 |
| --- | --- |
| 官方 `download.rst` 列出的其他镜像 | **不存在**，全文只有 `dl.cv.ethz.ch` 一处下载主机 |
| 官方 GitHub 组织 `bdd100k` | 3 个仓库全为工具/文档；唯一 release `v1.0` 资产数 0 |
| 官方 README 指向的 `bdd100k.com` / `doc.bdd100k.com` | 前者 301→`vis.xyz` 后 503；后者 NXDOMAIN |
| S3 桶 `bdd100k` | 存在（301 带 `ap-south-1`），但改区域后 403 AccessDenied，列桶亦 403 |
| Hugging Face | 无 Berkeley/BDD 官方组织；20 个结果全为第三方个人上传 |
| 官方归档级 MD5 反证 | 官方仅发布**归档** MD5；镜像是**逐文件**托管（26004 对象），无归档可重打包，形态上无法对证 |

## 3. 为什么不能"降一格"放行

镜像 `dronefreak/BDD100K-Semantic-Segmentation@ad52fb95` 已有正面旁证：`id2label.json` 与官方 19 类 + `255 ignore` 逐项一致；train/val 为 7000/1000，与官方 10K 包划分一致；README 转载了 Regents 版权与许可段落。

但这些证据的强度上限是"很可能是同一数据"：**类别定义与目录结构任何人都能复制**。预注册要求的是可核验的来源，若把"看起来一致"当作"已验证"，则 BDD 三格会与 RLMD/comma 九格处于不同的证据等级，而结果表会把它们并列呈现——这正是预注册要防止的情况。

因此 BDD 保持 `applicability_unknown`、不冻结、不评测。**12 格中 9 格已完成且有据，3 格 UNKNOWN。**

## 4. 需要你提供什么（任一即可解锁）

以下任一项都能让我在不放松标准的前提下补齐 BDD 三格。我把可接受的**验收形式**写清楚，避免来回确认。

### 选项 A：官方归档哈希（最直接）
官方 `download.rst` 已公布，我需要的是**能与之对上的本地归档**，或**官方渠道的等价哈希**：

- `10K Images`：MD5 `08f26aecceda982568063d3d5873378e`
- `Semantic Segmentation`：MD5 `9a2968dde3345eeb689cffb1e26f9c78`
- `Drivable Area`：MD5 `0abc320461200b1d7916f82fdcd64a96`

若你能从官方渠道（或其他任何你信任的渠道）取得这些**归档文件**并放到本机，我会：算 MD5 与上表比对 → 一致则解 `applicability_unknown` → 用官方归档冻结 BDD 80 帧 → 补评三格。

### 选项 B：逐文件哈希清单
BDD 团队若提供过逐文件校验和（csv/json 皆可），我会用它对现有镜像的文件逐个校验，命中率与不命中项都如实记录。

### 选项 C：BDD 团队/权利人的书面说明
一封明确"该镜像副本与官方发布一致"或"该副本可用于研究"的声明（邮件、issue、官方页面均可），我记录其出处与原文，并据此解除 `applicability_unknown`，同时在结果文档中标注该格的授权依据来自团队声明而非本仓库独立核验。

### 选项 D：官方主机恢复
你自己或团队修复 Berkeley 的证书 CN/有效期，或 ETH 域名恢复解析。我会重试并走原有流程。

## 5. 如果你认为应当按现有旁证放行

那需要一次**预先声明的口径变更**，而不是我私下决定：明确"以 id2label 一致 + 划分一致 + README 许可转载作为 BDD 副本身份的可接受证据"，并接受由此产生的证据等级差异（BDD 格的来源强度低于 RLMD/comma）。我会按新口径执行、在结果文档中显著标注，并保留原 UNKNOWN 记录。**在收到这个明确指示之前，我不会自行放宽。**

## 6. 当前已完成的交付（不受本阻塞影响）

- 15 个 checkpoint 训练完成、配对 PASS、哈希冻结（15/15 未变）。
- RLMD 100 对经官方 Drive 直采并逐字节校验；comma 100 对经固定 commit 直取并 100/100 校验。
- 冻结清单 `c4d73bcd…`，`verify` PASS。
- 评测装置与原 suite 六项逐位一致；统计自检 PASS。
- **9 个非 BDD 格已出**：ImageNet−Scratch 三格 UP；Cityscapes−Scratch 在 RLMD 两格 UP、comma INCONCLUSIVE；Cityscapes−ImageNet 三格 INCONCLUSIVE。无 DOWN、无 MASKED。
- 结果见 `T16_STAGE6_PRETRAIN_EFFECT_RESULT_20261120.md`。

## 7. 纪律

未读最终集帧；未对新数据推理；未提交、未推送；未修改任何受保护文件。BDD 的 `license_state` 仍为 `applicability_unknown`，`coverage_verified` 仍为 false。

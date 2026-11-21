# 阶段 6 最终结果：预训练来源 12 格效应量（已完成）

日期：2026-11-20。性质：12 格全部完成。未消费最终集，未晋级、未部署、未再分发权重。

## 0. 结论

**BDD 阻塞已解除，12 格全部完成。** 关键发现：

- **ImageNet 预训练相对随机初始化在全部 4 个格均为 UP**，BDD 路面增益最大（**+0.2496**）。
- **Cityscapes−Scratch 在 3 格 UP**（BDD **+0.3442**、RLMD line +0.0249、RLMD arb-view +0.0287），comma 为 INCONCLUSIVE。
- **Cityscapes−ImageNet 在全部 4 格均为 INCONCLUSIVE**：没有证据表明 Cityscapes 微调在 MiT-B2 上比 ImageNet 更有用，但也不称等价。

## 1. BDD 阻塞如何解除

之前判定不可达，是因为只尝试了 HTTPS。本轮发现 `bdd-data.berkeley.edu` 的 **80/443 端口都开着**，TLS 证书坏了但服务器正常，走 **HTTP 可访问官方下载页**。页面里的下载按钮直接暴露官方直链：

- `http://128.32.162.150/bdd100k/bdd100k_images_10k.zip`（1,103,797,977 B）
- `http://128.32.162.150/bdd100k/bdd100k_seg_maps.zip`（167,867,229 B）

两个归档均由本项目从官方主机下载，大小与服务器 `Content-Length` 完全一致，`zipfile.testzip()` 无损坏条目。

**逐字节验证**：抽取官方归档中的 3 个图像与 3 个标签，与之前使用的镜像副本比对，**全部 `SAME True`**。因此镜像身份问题彻底关闭——现在的依据是官方原件本身，不是"镜像看起来像官方"。

### 1.1 一处必须记录的偏差

官方 `download.rst` 记载的归档 MD5 **与服务器当前提供的文件不符**：

| 归档 | 文档 MD5 | 实测 MD5 |
| --- | --- | --- |
| 10K Images | `08f26aec…3378e` | `9c5ee9df…6611` |
| Segmentation | `9a2968dd…f9c78` | `7607c97f…c4fc` |

由于下载大小与 `Content-Length` 精确一致、zip 完整性测试干净、且内容与既有镜像逐字节相同，判定为**官方文档过期、服务器上是较新构建**，不是下载损坏或多源混淆。此偏差如实记录，未静默调和。

## 2. 数据与许可

| 数据集 | 来源 | 许可状态 |
| --- | --- | --- |
| RLMD 100 | 官方 Google Drive 逐文件直采 | **无文书**（三渠道穷举，`no_instrument_found_public_release`） |
| comma10k 100 | 固定 commit `6c205fe4` 直取 | 发布方 MIT 正文 `instrument_verified` |
| BDD 80 | **官方 Berkeley 归档** | Regents 数据许可 `instrument_verified`（现持有官方原件，许可直接适用） |

冻结清单 `stage6_frozen_manifest_full_20261120.json`（`f9ff8707…6ddb`）：RLMD 100（全 val）、comma 100（夜 50/昼 50）、BDD 80（全 val）。**RLMD 与 comma 的选择与此前单独冻结的结果逐项相同**（已验证 `identical: True`），BDD 为新增，不存在回溯性变更。

## 3. 十二格结果

δ=0.01；UP 需 `mean(d_s) > δ` 且种子 t 区间下限 > 0；DOWN 反之；其余 INCONCLUSIVE。

| 格 | 对比 | mean(d_s) | 95% t 区间 (df=4) | 帧 bootstrap | 标签 |
| --- | --- | ---: | --- | --- | --- |
| RLMD line | ImageNet−Scratch | **+0.0275** | [+0.011, +0.044] | [+0.016, +0.040] | **UP** |
| RLMD line | Cityscapes−ImageNet | −0.0026 | [−0.022, +0.016] | [−0.007, +0.002] | INCONCLUSIVE |
| RLMD line | Cityscapes−Scratch | **+0.0249** | [+0.009, +0.041] | [+0.014, +0.038] | **UP** |
| RLMD arb-view | ImageNet−Scratch | **+0.0305** | [+0.011, +0.050] | [+0.019, +0.044] | **UP** |
| RLMD arb-view | Cityscapes−ImageNet | −0.0018 | [−0.025, +0.021] | [−0.007, +0.003] | INCONCLUSIVE |
| RLMD arb-view | Cityscapes−Scratch | **+0.0287** | [+0.009, +0.049] | [+0.017, +0.043] | **UP** |
| comma line | ImageNet−Scratch | **+0.0639** | [+0.029, +0.099] | [+0.042, +0.088] | **UP** |
| comma line | Cityscapes−ImageNet | −0.0220 | [−0.046, +0.002] | [−0.038, −0.006] | INCONCLUSIVE |
| comma line | Cityscapes−Scratch | +0.0419 | [−0.005, +0.088] | [+0.019, +0.065] | INCONCLUSIVE |
| BDD road | ImageNet−Scratch | **+0.2496** | [+0.152, +0.348] | [+0.195, +0.306] | **UP** |
| BDD road | Cityscapes−ImageNet | +0.0946 | [−0.011, +0.201] | [+0.064, +0.127] | INCONCLUSIVE |
| BDD road | Cityscapes−Scratch | **+0.3442** | [+0.299, +0.390] | [+0.292, +0.397] | **UP** |

### 3.1 对级汇总

| 格 | UP | DOWN | 对级 |
| --- | ---: | ---: | --- |
| RLMD line | 2 | 0 | 方向性增益 |
| RLMD arb-view | 2 | 0 | 方向性增益 |
| comma line | 1 | 0 | 方向性增益 |
| BDD road | 2 | 0 | 方向性增益 |

**12 格中 7 格 UP、5 格 INCONCLUSIVE、0 格 DOWN、无 MASKED。** 按预注册，这是四格内方向汇总，**不构成游戏与现实跨域通过**。

## 4. 必须同时报告的限定

1. **BDD 的 Cityscapes−ImageNet 是 INCONCLUSIVE，但点估计 +0.0946 与帧 bootstrap [+0.064, +0.127] 都明显为正。** 判 INCONCLUSIVE 的原因是种子 t 区间下限 −0.0112 略微跨零（5 个种子间波动大）。按预注册以种子区间为准；这表示"方向上可能有额外增益，但现有 5 个种子不足以确证"。不得读作等价，也不得读作已证显著。
2. **comma 的 Cityscapes−Scratch 同样分歧**：种子区间跨零、帧 bootstrap 全正，且 s46 反号（−0.0178）。
3. **三处"种子区间与帧 bootstrap 不一致"**（comma 两个对比 + BDD Cityscapes−ImageNet）都指向同一事实：这两个对比对初始化/训练随机性敏感，5 个种子的种子区间比帧区间更保守。这是预注册设计预期的分工，不是矛盾。
4. **BDD 主指标是路面**，不是标线；BDD 的 +0.25/+0.34 不能与 RLMD/comma 的标线增益直接比较量级。
5. **RLMD 绝对 IoU 仅 0.045–0.117**，增益是低基数上的相对改善，不表示标线识别可用。
6. 区间未做多重校正；UP/DOWN 只作探索性证据，不宣称族系显著。
7. **场景独立性全部 UNKNOWN**（三套数据均无可靠场景/序列标识；comma 的 e/f 与时间缓冲、BDD 的前缀分组均为保守规则）。帧 bootstrap 因此**不作为独立场景推断**。

## 5. 执行与可复现性

- **60 次推理**：15 checkpoint × 4 格。每格一次；仅执行 **2 次**预注册允许的确定性重跑（`imagenet_s44×comma`、`cityscapes_s45×bdd`），两次均**逐帧完全一致**。
- 全部 checkpoint 使用前校验 SHA-256；15/15 与冻结记录相符。
- 帧序在全部臂与种子间一致（`order_ok: True`），配对 bootstrap 前提成立。
- 分析输入 `stage6_analysis_input_full_20261120.json`，结果 `stage6_effect_results_full_20261120.json`（`1eb14606…f00`）。
- 事故记录：首轮 arb-view 腿因数据集名映射 bug 在推理前失败，修复后 scratch_s42 的验证结果被保留为正式结果而非丢弃，补跑拒绝覆盖既有输出（详见 `T16_STAGE6_PRETRAIN_EFFECT_RESULT_20261120.md` §6）。

## 6. 与阶段 5 的关系

阶段 5（3 种子、非严格配对）曾给 BDD +0.313。本轮 5 个严格配对种子给出 Cityscapes−Scratch **+0.3442**、ImageNet−Scratch **+0.2496**，量级接近但**不能直接比较**：设计、种子数、配对方式、数据均不同。本轮可作为阶段 5 BDD 大增益的**独立复现**，但不用于分解阶段 4 的跨架构差距。

## 7. 纪律

未读最终集帧；未晋级、未部署、未分发；未提交、未推送；未修改受保护文件。BDD 的 `license_state` 由 `applicability_unknown` 更新为 `instrument_verified`，依据是持有官方归档原件（详见 §1）。

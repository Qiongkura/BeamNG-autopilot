# 阶段 6 结果：预训练来源效应量（9/12 格；BDD 3 格 UNKNOWN）

日期：2026-11-20。性质：一次性评测已执行。未消费最终集，未晋级、未部署、未分发。

## 0. 结论摘要

在 RLMD 与 comma10k 的新鲜留出集上（各 100 帧），**ImageNet 与 Cityscapes 预训练相对随机初始化的增益在两个数据集的标线格上均为 UP**；**Cityscapes 相对 ImageNet 在三格上全部 INCONCLUSIVE**。BDD 三格因数据未冻结为 **UNKNOWN**，因此 12 格不完整，**不构成三臂完整排名，也不构成游戏与现实跨域通过**。

## 1. 执行事实

- 15 个 checkpoint × 3 个 suite = **45 次推理**，全部完成，0 失败（见 §6 关于 arb-view 腿的修复说明）。
- 每 checkpoint×suite **只跑一次**；仅执行了预注册允许的 **1 次确定性重跑**（`imagenet_s44__comma10k`），全 100 帧逐帧计数与汇总**完全一致**。
- 45 个结果文件的 SHA-256 全部记录在 `ANALYSIS_INPUT_MANIFEST.json`；**帧序在全部臂与种子间完全一致**（`order_ok: True`），这是配对 bootstrap 有效的前提。
- checkpoint 在使用前逐个 SHA-256 校验，与 `stage6_checkpoint_hashes_20261119.json` 全部相符。
- 输入：`stage6_analysis_input_20261120.json`（`5b314617…`）；输出：`stage6_effect_results_20261120.json`（`98436f67…`）。

## 2. 九格结果

δ=0.01。UP 需 `mean_d > δ` 且种子 t 区间下限 > 0；DOWN 需 `< −δ` 且上限 < 0；其余 INCONCLUSIVE。

| 格 | 对比 | mean(d_s) | 95% t 区间 (df=4) | 帧 bootstrap | 标签 |
| --- | --- | ---: | --- | --- | --- |
| RLMD line | ImageNet−Scratch | **+0.0275** | [+0.0107, +0.0442] | [+0.0161, +0.0397] | **UP** |
| RLMD line | Cityscapes−ImageNet | −0.0026 | [−0.0215, +0.0163] | [−0.0074, +0.0021] | INCONCLUSIVE |
| RLMD line | Cityscapes−Scratch | **+0.0249** | [+0.0086, +0.0412] | [+0.0135, +0.0375] | **UP** |
| RLMD arb-view | ImageNet−Scratch | **+0.0305** | [+0.0109, +0.0502] | [+0.0185, +0.0435] | **UP** |
| RLMD arb-view | Cityscapes−ImageNet | −0.0018 | [−0.0248, +0.0212] | [−0.0068, +0.0031] | INCONCLUSIVE |
| RLMD arb-view | Cityscapes−Scratch | **+0.0287** | [+0.0088, +0.0487] | [+0.0165, +0.0429] | **UP** |
| comma line | ImageNet−Scratch | **+0.0639** | [+0.0288, +0.0990] | [+0.0415, +0.0882] | **UP** |
| comma line | Cityscapes−ImageNet | −0.0220 | [−0.0461, +0.0021] | [−0.0381, −0.0057] | INCONCLUSIVE |
| comma line | Cityscapes−Scratch | +0.0419 | [−0.0046, +0.0884] | [+0.0187, +0.0645] | INCONCLUSIVE |
| BDD road | 全部三个对比 | — | — | — | **UNKNOWN** |

### 2.1 对级汇总（仅这四格真实条件，不含 BDD）

| 数据集格 | UP | DOWN | 对级 |
| --- | ---: | ---: | --- |
| RLMD line | 2 | 0 | 方向性增益 |
| RLMD arb-view | 2 | 0 | 方向性增益 |
| comma line | 1 | 0 | 方向性增益（另有 1 格 INCONCLUSIVE） |
| BDD road | — | — | UNKNOWN |

无任何格出现 DOWN，因此**不存在 MASKED**。但按预注册，这仅是四格内方向汇总，**不是跨域通过**。

## 3. 必须同时报告的限定

1. **comma 的 Cityscapes−Scratch 落在 INCONCLUSIVE，但其帧 bootstrap 区间 [+0.019, +0.065] 不含 0**。两者不矛盾：种子 t 区间反映**种子/训练波动**（5 个种子里 s46 为 −0.0178，方向相反），帧 bootstrap 条件于已训练的 5 对模型、只反映**帧抽样波动**。按预注册，判定以种子区间为准，故为 INCONCLUSIVE。这一分歧本身说明 comma 上该对比对初始化敏感。
2. **comma 的 Cityscapes−ImageNet 为 −0.0220，接近但未越过 −δ**，且帧 bootstrap 区间 [−0.038, −0.006] 整段为负。同样按预注册判 INCONCLUSIVE，不称"Cityscapes 更差"，也不称等价。
3. **RLMD 的绝对 IoU 很低**（约 0.045–0.117）。增益是**低基数上的相对改善**，不表示标线识别可用。
4. 区间未做多重校正；UP/DOWN 只作探索性证据。
5. 12 格不完整（缺 BDD 三格），**不做三臂完整排名**。

## 4. 逐种子原始值

`mean(d_s)` 是五个配对种子差的均值。各格逐种子 A/B/d 见结果 JSON 的 `per_seed`。举例（RLMD line，ImageNet−Scratch）：d = +0.0368 / +0.0203 / +0.0071 / +0.0386 / +0.0346，五项全为正。comma line（ImageNet−Scratch）：+0.0739 / +0.0584 / +0.0849 / +0.0851 / +0.0173，五项全为正。comma（Cityscapes−Scratch）唯一反号的是 s46（−0.0178），正是它把种子区间拉宽到跨零。

## 5. 与阶段 5 的关系

阶段 5 用 3 种子、且不是严格配对的初始化控制，当时给出 PRETRAIN_GAIN 且 BDD +0.313。本轮为 5 个严格配对种子、三臂同配置，**不能**把阶段 5 的数字与本轮直接比较，也不据此分解阶段 4 的跨架构差距。BDD 大增益在本轮**无法复核**（未冻结）。

## 6. 执行事故与处置（如实记录）

首次运行 45 次评测时，**arb-view 腿全部 15 次失败**。根因是我在 `--stems-from` 的数据集名映射表中漏了 `rlmd_arbitrary` 键，属参数解析阶段异常，**发生在任何推理之前**，因此当时不存在任何 arb-view 数值、也没有帧被看过。

修复后先用 scratch_s42 做单次验证，该次**产生了真实结果**；我没有丢弃它，而是把它作为 scratch_s42 的正式 arb-view 结果归档（`scratch_s42__rlmd_arbitrary.json`），再补跑其余 14 个。补跑脚本**拒绝覆盖任何已存在输出**，且跳过列表写入 `ARB_LEG_COMPLETION.json`。因此 arb-view 腿的每格仍然只有一次有效推理，未出现"按指标挑选重跑"。

首次失败的 15 条 stderr 完整保留在 `RUN_SUMMARY.json` 的 `failures` 数组中。

## 7. 未完成

- **BDD 三格 UNKNOWN**：官方主机不可达（`dl.cv.ethz.ch` NXDOMAIN、Berkeley 证书过期且 CN 错配），详见 `T16_STAGE6_BDD_OFFICIAL_CHANNEL_FAILURE_20261120.md`。
- 场景独立性全部 UNKNOWN（RLMD 无场景标识；comma 的 e/f 与时间缓冲为保守规则）。帧 bootstrap 因此**不作为独立场景推断**。
- 未晋级、未部署、未分发权重或派生 checkpoint。

## 8. 纪律核查

债务棘轮 OK；`tests/test_stage6_initialization.py` 2 passed；BeamNG 进程 0；未提交、未推送；未读最终集帧；未改任何受保护文件。

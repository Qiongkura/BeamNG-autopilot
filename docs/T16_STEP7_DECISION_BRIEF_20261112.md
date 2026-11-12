# §10 第 7 步决策简报：集成默认化 / 默认模型归位（2026-11-12）

> 状态：**未执行**。本文只固化事实、前置条件、选项与回滚方案，供用户决策；
> 不改变任何运行时默认值。

## 1. 当前事实

| 项 | 现状 | 证据 |
| --- | --- | --- |
| 部署默认模型 | `logs/m5_seg/seg_model/` **不存在**，`default_model_path()` fail-closed | 目录检查 |
| 集成部署 | `EnsembleSegmenter` 已就绪，但保持显式 `--seg-model2`，未默认化 | `TRANSITION_20261107.md` §3 |
| 候选单模型 | `seg_model_v28_sslA/best.pt`、`seg_model_v29_ssl2A/best.pt` | 文件存在，10.1 MB |
| 模型资格 | **无 `training_qualified` 模型** | 第 6 步 V2 混练判负（P +2.5pp < +5pp） |
| live IoU 参考 | **缺失** | 交接文档要求默认化前先有 live IoU 可信参考 |
| 用户确认 | **未获得** | 两次询问均未作答 |

`pinned_weights.json` 的 `joint_default` 仍指向缺失的
`logs/m5_seg/seg_model/best.pt`；该文件目前无代码消费，仅作清单。

## 2. 前置条件（按 ROADMAP / 交接文档）

集成默认化 = 把 `--seg-model2` 的 ensemble 行为变成默认驾驶行为，必须同时满足：

1. **live IoU 可信参考**：在真实驾驶帧上对单模型/集成做同口径 IoU 对比；
   当前 §6.4 的 12 格 PASS/FAIL 是条件矩阵，不是 live IoU。
2. **D1–D4 审计**：时延 ≤1.55×、显存 ≤200MB、fail-closed 注入、放置可用性不降。
   离线 D1–D4 已过，但默认化前需在 live 驾驶链路复测。
3. **用户确认**：默认驾驶行为变更，必须显式授权。
4. **可回滚**：默认值变更必须能一步恢复 fail-closed。

当前 1、3 未满足；2 只有离线证据；因此**不具备执行条件**。

## 3. 选项

### A. 暂缓（推荐）

- 动作：不改 `seg_model/`，不改 `--seg-model2` 默认。
- 结果：保持 fail-closed；不引入未验证的默认驾驶行为。
- 回滚：无需回滚。
- 适用：没有新的正向证据或用户未指定模型时。

### B. 仅归位单模型（`v28_sslA` 或 `v29_ssl2A`）

- 动作：
  ```
  mkdir -p logs/m5_seg/seg_model
  cp logs/m5_seg/seg_model_v28_sslA/best.pt logs/m5_seg/seg_model/best.pt
  ```
  （或 `v29_ssl2A`）
- 结果：`default_model_path()` 不再 fail-closed；默认单模型可用。
- 回滚：`rm logs/m5_seg/seg_model/best.pt`，立即恢复 fail-closed。
- 风险：两者都是 **fold A 专家**，不是 joint 默认；在 B/C/W 折上未见
  与 ensemble 同级的泛化证据。归位≠晋级，不能据此声称能力提升。

### C. 集成默认化 + 单模型归位

- 动作：改代码把 `--seg-model2` 的 ensemble 设为默认，并归位一个单模型
  作为 `seg_model/best.pt`；同时补 live IoU 参考与 D1–D4 live 复测。
- 回滚：`git revert` 集成默认化提交 + `rm logs/m5_seg/seg_model/best.pt`。
- 风险：默认驾驶时延变为 1.55×；无 live IoU 参考时无法证明不倒退；
  且当前无 training_qualified 模型。**不建议在缺 1/3 时执行。**

## 4. 建议

**选 A（暂缓）**。理由：

- 第 6 步已判负，默认化缺少“全绿”前提；
- 集成默认化还缺 live IoU 参考，不是只缺一句确认；
- 单模型归位会把 fold 专家变成部署默认，风险大于收益；
- 保持 fail-closed 是当前唯一有证据支持的安全状态。

若用户要推进 B/C，请明确：模型（`v28_sslA` / `v29_ssl2A` / 其他）、
是否接受 fold 专家作为默认、以及是否先补 live IoU 审计。

## 5. 执行后的验证门（无论选 B/C）

1. `default_model_path()` 返回预期路径，且模型 SHA256 与源文件一致；
2. fail-closed 负例：删除/损坏模型后启动应拒绝，而不是静默降级；
3. T16 回归 7 组 PASS；`m5_offline_validate.py` ALL PASS；债务/scope OK；
4. 若默认化集成：live 驾驶链路 D1–D4 复测 + live IoU 对比；
5. 文档记录模型来源、SHA256、回滚命令与证据路径。

## 6. 决定（2026-11-12）：暂缓（A）

在未获用户对 B/C 明确选择的情况下，按方案门槛与本简报推荐，第 7 步
记录为 **A（暂缓）**：

- **不执行**集成默认化，**不执行**默认模型归位；
- `logs/m5_seg/seg_model/` 保持缺失，集成保持显式 `--seg-model2`；
- 这是**默认维持现状**的决定，不是对 B/C 的授权，也不代表用户已确认；
- 重开条件（满足任一即可重新评估）：
  1. 出现新的正向训练/评测证据，且有 `training_qualified` 模型；
  2. 用户明确选择 B 或 C，并指定模型（`v28_sslA` / `v29_ssl2A` / 其他）
     与是否先补 live IoU 审计；
  3. 完成 live IoU 可信参考 + D1–D4 live 复测后，用户确认默认化。

关闭对应 todo 的依据是“暂缓已记录、默认行为未变”，不是“第 7 步已完成”。

## 7. 产物

- 本文：`docs/T16_STEP7_DECISION_BRIEF_20261112.md`
- 模型候选：`logs/m5_seg/seg_model_v28_sslA/best.pt`、
  `logs/m5_seg/seg_model_v29_ssl2A/best.pt`
- 部署路径（当前不存在）：`logs/m5_seg/seg_model/best.pt`

运行时产物在 `logs/`（gitignored），本文只记录决策所需事实。

# T16 P4 训练 Stage 4f 预注册：域特定 BN 统计 + 原域 BN 锚定（2026-11-14）

> 状态：**预注册，先于实现与训练。** Stage 4e 判负后按预注册 §3.4
> 转"按域分头"路线；但 Stage 4f 只读诊断（§1）显示回归的主因是
> **BN running stats 被 proving 域漂移**，而非纯权重覆写——因此
> 先做代价最低、可逆、不改架构的 **BN 侧修复**，按域分头留作
> 备选（§6）。门与阈值全部不变。

## 1. 诊断证据（只读，已完成）

`logs/m5_seg/proving_diagnostics/stage4f_bn_drift_diag.json`、
`stage4f_bn_precise_summary.json`：

- 回归臂（`s4e_foldW_s42`，ratio 0.5）相对基线 `v28_sslA` 的 BN
  running_mean 漂移（按原标准差归一化）**均值 0.85 sd，最大 2.40 sd**
  （`e1.1`、`d0.1`、`d0.4` 最重）；
- 用 foldW **训练侧**帧精确重估 BN（`reset_running_stats` +
  `momentum=None` 累积平均，125 帧，无留出泄漏）后，官方评测器：
  - foldW：0.3928 → **0.4991**（+10.6 pp）；
  - foldC：0.5584 → **0.6426**（+8.4 pp）；
  - P 折：0.5323 → 0.5189（仍 +17.2 pp，门 +5 pp）；
- 分解：W 的 16.5 pp 回归中 **~10.6 pp 来自 BN 统计漂移**，
  ~5.9 pp 来自权重覆写；C 的 10.5 pp 中 ~8.4 pp 来自 BN，
  ~2.0 pp 来自权重。

结论：**BN 漂移是主因**，且它是"少量 proving 帧即可推动全局统计"的
机制——与 Stage 4e "回归对 proving 配额不敏感"的观测一致。

## 2. 修复设计（两个训练侧旋钮，均默认关闭）

实现于 `scripts/m5_train_seg.py`（`--bn-domain-stats`、
`--bn-anchor-orig`），不改网络结构、不改 checkpoint 键名
（BN 缓冲照旧存在，只是取值不同）。

1. **`--bn-domain-stats`（DSBN，域特定 BN 统计）**：训练时按帧所属域
   （proving 池 vs 原池）分别累计 BN running stats，checkpoint 里存
   **两套**（`state_dict` 保留原域那套，`bn_stats_proving` 另存 proving
   那套）。推理时按部署域选择：原域部署用原域统计，proving 域部署用
   proving 统计。这是标准 DSBN，不泄漏、不改门；
2. **`--bn-anchor-orig`（原域 BN 锚定）**：训练结束前，用该折**训练侧**
   原池帧（与 §1 诊断同口径，最多 400 帧）精确重估一次原域 BN 统计并
   写回 `state_dict`。它把"训练期间被 proving 漂移的统计"复位到原域，
   代价是一次前向遍历（~1 分钟）。

两个旋钮独立，构成 2×2 筛选（§3）。

## 3. 筛选（冻结）

- 臂：`{无, DSBN} × {无, anchor}` 四组 × fold **W**（最敏感折）×
  seed 42，共 4 臂；
- 判据（对每个臂，同集基线 Stage 4d 口径）：
  1. **P 折门**：`P IoU ≥ 0.3974`（基线 + 0.05）；
  2. **原域回归**：foldW delta **≥ −0.5 pp**（≥ 0.5530）；
  3. 两条件同时满足 → 该臂为候选；
- 多臂同时满足 → 取 **P 折 IoU 最高者**（并列取改动更小者：
  anchor 优先于 DSBN）；
- 无臂满足 → 按 §6 转按域分头。

## 4. 全折验证（冻结，仅对胜出臂）

- 胜出臂跑 fold **A/B/C/W** × seed **42/43**（8 臂）+ P 折；
- 判据：**每折每 seed** 的 delta ≥ −0.5 pp，且 **每臂** P 折
  ≥ +5 pp，且两 seed 同向；
- 全过 → 12 格条件矩阵（live，PASS ≥8/12、低照度 ≥5/9、noon 保持
  PASS）→ 全过 → 报告晋级建议（**晋级需用户单独确认**）→ D1–D4；
- 任一环节失败 → 如实记录，不晋级；若失败集中在权重覆写
  （BN 修复后仍回归）→ 按 §6 转按域分头。

## 5. 实现边界

- 只改 `scripts/m5_train_seg.py`（两个 `store_true` 开关 + 域标记
  + 收尾重估），默认关闭时**逐位等价**于现行行为（回归测试守护）；
- `scripts/m5_seg_t16v2_run.py` 只透传 `--extra`（已支持），不改；
- 输出目录 `seg_model_t16v2_s4f_*`；只写 `logs/m5_seg/` 与
  `proving_diagnostics/`；
- 不动运行时产物、不重导出历史证据、不消费最终集。

## 6. 备选路线（仅当 §4 判负）

**按域分头（per-domain head）**：共享编码器 + 两个解码头（原域 /
proving），训练时按域路由，推理时按部署域选头。需要另立预注册
（架构改动、checkpoint 键变化、部署侧选择逻辑），本轮不实现。

> **2026-11-15 修正（先于任何 Stage 4f 训练，只读证据）**：权重互换
> 诊断（`stage4f_swap_summary.json`，BN 已统一锚定到 foldW 训练侧）
> 显示——
>
> | 组合 | foldW | P |
> | --- | ---: | ---: |
> | 回归臂编码器 + 基线 head | 0.4981 | 0.5193 |
> | 基线编码器 + 回归臂 head | 0.5434 | 0.3154 |
>
> P 增益（0.5193 vs 0.3154）与原域回归（0.4981 vs 0.5434）**都随共享
> 编码器走，不随 head 走**。因此"共享编码器 + 两个头"的分头方案在
> 机制上无效（换 head 既拿不回原域、也保不住 P），§6 原备选作废。
> 若 §4 判负，下一路线改为**编码器侧隔离**（proving 侧适配器 /
> 编码器分层学习率 / 编码器冻结 + 轻量侧支），另立预注册。

## 7. 产物

- 实现：`scripts/m5_train_seg.py`（单独提交）+ 单元测试；
- 筛选与全折评测 JSON：`logs/m5_seg/proving_diagnostics/stage4f_*.json`；
- 结果文档：`T16_P4_TRAINING_STAGE4F_RESULT_20261114.md`。

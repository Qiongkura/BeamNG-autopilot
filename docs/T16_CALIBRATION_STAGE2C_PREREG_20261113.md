# T16 独立物理标定 Stage 2c 预注册（2026-11-13）

> 状态：**已执行（2026-11-13）。** replay（Stage 2b 开发集）
> 与四站新采集确认集均判 **`NOT_IDENTIFIED/site_holdout`**：
> 测量门只拒绝了 12 个 `cal_low` +2 m 右线双峰样本，3 m 级残差
> 消失，但 S3 留一站最大 0.1127 m、三组姿态最大
> 0.1015–0.1712 m、`cal_low`/`front_main`/`front_narrow` 的
> ±5% `fx` 剖面 1.23–1.51× 仍未过。判据未改。结果见
> `T16_CALIBRATION_STAGE2C_RESULT_20261113.md`。本文只冻结
> “+2 m 近场关联”的可见性/单峰性测量门和 Stage 2c 验证流程；
> 不改 Stage 2/2b 的已记录判定，不放宽 0.05/0.10/2×/5%/2 px/
> 0.05 m，不写池、不重导出、不改门禁/标签/模型、不训练/评测/
> 晋级。
>
> Stage 2b 的预注册判定是 `NOT_IDENTIFIED/site_holdout`，主因是
> `cal_low` 在 +2 m 右线 p09–p11 的双峰关联（近节点约 −2.3 m、
> 远节点约 +2.7 m，四站一致）。本文的门是在看到该失败模式后、
> 在 Stage 2c **新采集**前定义的；Stage 2b 帧只作为门开发的
> 开发集，不用它宣称 Stage 2c 通过。

## 1. 要解决的问题

Stage 2b 的 `cal_low` +2 m 右线样本不是“相机内参错”，而是
**一个线位样本内选到了两个不同的漆像素簇**：

- 每个投影节点按固定米制半径抓取最近的漆像素；
- 近场时半径可达 80 px，节点可能抓到另一条线或边缘漆；
- 节点中位数因此分裂：p09 右线近端 −2.26/−2.34/−2.34 m，
  远端 +2.69…+2.74 m；
- 现有 `measure()` 只取所有节点中位数的中位数，符号分裂时
  仍会给出一个“看似合理”的数值（+2.7 m），但残差 3.28 m。

Stage 2c 的门必须在**拟合前**识别并拒绝这种样本，而不是拟合后
按残差删样本。

## 2. 测量门（冻结）

### 2.1 适用范围与开关

- 门是 `m5_calibration_multiview_fit.py` 的显式选项
  `--measurement-gate`；默认关闭，保证历史 Stage 1/2/2b 的
  复现不变。
- Stage 2c 的 replay 和新采集拟合**必须**开启；JSON 记录
  `measurement_gate.enabled=true` 和全部常量。
- 门只用**声明参数**反投影（`fx/cx` = 声明值、`gz=0`），
  不使用拟合结果，因此不会用残差挑选样本。

### 2.2 逐帧门（每个 pose/role/line 的每一帧）

对 `_precompute()` 已选出的节点/漆像素（节点必须在画面内、
深度 5–25 m、每节点 ≥20 漆像素）：

1. **可见节点数**：至少 `GATE_MIN_NODES=4` 个节点有 ≥20 像素；
   否则该帧 `too_few_nodes`。
2. **节点内单峰性**：对每个节点的横向偏移排序，找最大间隙
   `gap` 和两侧较小簇的占比 `minority_share`；若
   `gap >= GATE_CLUSTER_GAP_M (1.00 m)` 且
   `minority_share >= GATE_MIN_MINORITY_SHARE (0.10)`，该帧
   `bimodal_node`。
3. **节点内离散度**：每个节点的横向偏移
   `MAD = median(|x - median(x)|)` 必须
   `<= GATE_NODE_MAD_MAX_M (0.20 m)`；否则 `node_mad`。
4. **跨节点单峰性**：节点中位数的
   `max - min <= GATE_NODE_RANGE_MAX_M (0.75 m)`；否则
   `node_range`。

通过后，该帧的线位值仍按现有口径：每个节点取中位数，再取
所有可见节点中位数的中位数。

阈值依据（在 Stage 2b 开发集上，仅用于定门，不用于判定）：
376 个非双峰样本的跨节点极差最大 **0.444 m**、节点内 MAD
最大 **0.127 m**；12 个双峰样本极差 **5.09–5.18 m**。门取
0.75 m / 0.20 m，分别比正常最大值高约 69%/57%，与坏样本
相差 6–7 倍；1.00 m 的簇间隙高于正常样本的最大间隙。
这些阈值在 Stage 2c 新采集前冻结，不按新结果调整。

### 2.3 逐样本门（3 帧）

- 每姿态/视角/线位采 3 帧；至少 `GATE_MIN_FRAMES=2` 帧通过
  逐帧门，否则该样本 `insufficient_gate_frames`。
- 通过帧的线位值极差必须
  `<= GATE_FRAME_AGREEMENT_M (0.30 m)`；否则
  `frame_disagreement`。
- 通过时取通过帧的中位数作为该样本值。

### 2.4 验收下限（防止“删到通过”）

门拒绝的样本必须计数，不能静默丢弃。对每个
`site/role/line`：

- `accepted_poses >= 8`；
- `accept_rate = accepted / attempted >= GATE_MIN_ACCEPT_RATE (0.75)`。

对每个 `site/role`（两条线合计）：

- `accepted_samples >= 16`；
- `accept_rate >= 0.75`。

对每个留一姿态组（跨站点合并）：

- 门后样本数 `>= GATE_MIN_GROUP_SAMPLES (24)`。

任一不满足 → `UNKNOWN/insufficient_measurement_quality`，不进入
`NOT_IDENTIFIED`，更不能判通过。0.75 的含义是“最多允许丢掉
四个姿态组中的一个”；如果门需要丢掉更多，说明测量协议本身
不成立，应判 UNKNOWN 而不是用剩余样本拟合。

## 3. 判定（与 Stage 2b 相同，不放宽）

- 主判据：4 站留一站，4 折全部中位 ≤0.05 m、最大 ≤0.10 m；
- 次判据：留一姿态组 5 组全部中位 ≤0.05 m、最大 ≤0.10 m；
- 视角留出仅作共享 `gz` 诊断，不作内参识别判据；
- 每视角 ±5% `fx` 剖面 ≥2×；
- 参数稳定：跨 4 个留一站折 `fx` 极差 ≤5% 均值、`cx` ≤2 px、
  `gz` ≤0.05 m，且无贴边；
- 覆盖：每站/视角 ≥8 姿态、≥16 线位样本，门验收下限见 §2.4；
- 判定顺序：缺视角/覆盖/门验收不足 → `UNKNOWN`；留一站超限 →
  `NOT_IDENTIFIED/site_holdout`；其余超限/贴边 → `NOT_IDENTIFIED`；
  全过 → `CALIBRATED_STAGE2C`（JSON `CALIBRATED_MULTIVIEW`）。

门只改变“哪些测量进入拟合”，不改变模型、参数、判据或阈值。
Stage 2b 的 `NOT_IDENTIFIED` 不被覆盖；Stage 2c 是新的预注册
实验。

## 4. 执行流程

### 4.1 先做离线 replay（开发集，仅诊断）

用 Stage 2b 重采的四个 attempt（`attempt_4pm5i328`、
`attempt_5esd99go`、`attempt_mxfm5rse`、`attempt_k4h909hk`）开启
门重跑：

```
.venv/Scripts/python.exe scripts/m5_calibration_multiview_fit.py \
  --attempts logs/m5_seg/calibration_live/attempt_4pm5i328 \
             logs/m5_seg/calibration_live/attempt_5esd99go \
             logs/m5_seg/calibration_live/attempt_mxfm5rse \
             logs/m5_seg/calibration_live/attempt_k4h909hk \
  --roles front_main front_narrow cal_high cal_low \
  --measurement-gate \
  --prereg docs/T16_CALIBRATION_STAGE2C_PREREG_20261113.md \
  --out logs/m5_seg/proving_diagnostics/calibration_stage2c_replay_20261113.json
```

Replay 结果只回答“门是否按预期拒绝了双峰样本、剩余样本拟合
如何”，**不能**作为 Stage 2c 通过证据：阈值来自这批数据，
属于开发集。Replay 的 verdict 若为 `CALIBRATED_MULTIVIEW`，
也只记 `diagnostic`，不晋级、不修 R-5、不写池。

### 4.2 再执行新采集（确认集）

四站 S1/S2/S3/P，条件 `noon_clear`、TOD `12:00`，12 姿态 ×
4 视角 × 3 帧 = **576 帧**，单实例串行；命令与 Stage 2b 相同，
仅使用新的 attempt 目录：

```
.venv/Scripts/python.exe scripts/m5_calibration_capture.py --run \
  --site S1 --roles front_main front_narrow cal_high cal_low \
  --stations 10 14 18 26 --laterals -2 0 2 --yaws -6 0 6 \
  --frames-per-pose 3 --settle-s 0.6 --timeout-s 1800
# S2/S3/P 重复，--site 改站名
```

采集门禁沿用 Stage 2b：每站启动前引擎集合为空、逐帧 SHA-256、
TOD/天气读回、结束后 `taskkill /PID <pid> /T /F`、
`engine_gone=true`、`ownership_verified=true`；站间不并发。
首帧抽检 `cal_low` 漆像素 >0。

拟合：

```
.venv/Scripts/python.exe scripts/m5_calibration_multiview_fit.py \
  --attempts <S1_new> <S2_new> <S3_new> <P_new> \
  --roles front_main front_narrow cal_high cal_low \
  --measurement-gate \
  --prereg docs/T16_CALIBRATION_STAGE2C_PREREG_20261113.md \
  --out logs/m5_seg/proving_diagnostics/calibration_stage2c_fit_20261113.json
```

新采集不得复用 Stage 2b 的 attempt；若新采集因环境/引擎/权限
无法完成，Stage 2c 记 `UNKNOWN/not_executed`，不能用 replay
代替。

## 5. 产物

- 预注册：本文（先于 Stage 2c 执行提交）；
- replay：
  `calibration_stage2c_replay_20261113.json`（开发集诊断）；
- 新采集 attempt：4 个新目录（gitignored）；
- 确认拟合：`calibration_stage2c_fit_20261113.json`；
- 结果：`T16_CALIBRATION_STAGE2C_RESULT_20261113.md`，必须同时
  写 replay 与确认集，分别标注 diagnostic / confirmatory；
- 代码：`m5_calibration_multiview_fit.py` 的门实现与测试。

## 6. 边界

- 门修的是**测量关联**，不是相机模型；即使 Stage 2c 通过，也
  只说明“这批地面线位在该门下跨站点一致”，不自动修 R-5、标签、
  门禁或池。
- 仍是地面漆线、`noon_clear` 单时段、无竖直标靶；鱼眼未标定。
- `cal_roll` 仍未修复，不进入 Stage 2c。
- 门阈值来自 Stage 2b 开发集；确认集是新的四站采集。若确认集
  仍失败，不得回头改阈值重跑同一批数据来“通过”。
- `UNKNOWN` / `NOT_IDENTIFIED` 都是有效结果，不记通过。

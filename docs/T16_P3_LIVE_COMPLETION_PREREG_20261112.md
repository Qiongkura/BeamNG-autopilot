# T16 P3 live：雨雾同条件重采 pilot 预注册（2026-11-12）

> 状态：**预注册，先于实现与运行**。本实验在**不改协议、不降门、
> 不改天气/场景**的前提下，对 3 个 noon_fog + 3 个 noon_rain 格各做
> 一次独立 live 重采，离线用当前同一 `label_and_gate_frame` 重算，
> 回答“同条件重采能否补出可用雨雾数据”。**不写池、不重导出、
> 不改 capture.json、不训练/评测/晋级。**

## 1. 背景

P3 离线分类（`T16_P3_OFFLINE_FAILURE_RESULT_20261112.md`）：
40 格 1080 帧中 kept 272、rejected 808；fog **324/324 全拒**
（无组件 243、左线跨度不足 81），rain 80/351 kept。v2 采集预注册
（`T16_PROVING_CAPTURE_PREREG_V2_20261108.md`）已记录 fog 在现有
矩阵下“零漆像素 / 远衰减撞 10 m 跨度门”，并按移除处理；但当前
40 格证据仍保留 fog 负样本。

本实验不假设重采一定更好；它要区分：

- 同条件重采仍 0 可用 → 同条件补数据不可行，需要改可见性/协议；
- 同条件重采出现可用帧 → 数据补全有希望，但仍需正式池协议。

## 2. 目标格（6 个）

| 站点 | 格 | 现有池 kept/27 |
| --- | --- | ---: |
| S1 | noon_fog | 0 |
| S2 | noon_fog | 0 |
| S3 | noon_fog | 0 |
| S1 | noon_rain | 16 |
| S2 | noon_rain | 25 |
| S3 | noon_rain | 27 |

不增加、不替换格；不因结果挑选帧。P holdout 不参与本 pilot。

## 3. live 方法

- 每格全新 BeamNG 实例；启动前必须明确读到进程集合为空，否则停止
  整批；跑完按 `probe.json` 的 `engine_pid` 清理并再次确认空集合，
  失败即停止整批。
- 场景/材质/线约定/运动学参数与正式采集完全相同
  （`proving_lane`、`line_yellow_double`、right_lane、edge_margin
  按站点、step 1.0 m、span 30 m、lat jitter 0.25 m、yaw jitter 2.0°、
  settle 0.6 s）。
- 输出只写
  `logs/m5_seg/proving_diagnostics/p3_live_completion_20261112/<site>_<cell>/`；
  **不写 `proving_capture` / `proving_pool`，不改 `capture.json`**。
- 每格 27 帧；超时 600 s；超时按进程树强杀并记 `UNKNOWN`。
- 不使用 `--reclaim`，不触碰历史 attempt。

## 4. 离线重算

- 用该格 `probe.built.json` 的构建线生成 `geometry_from_built`，
  对每帧调用与导出器相同的 `label_and_gate_frame`；不新增门、不改
  阈值。
- 记录每帧 `ok`、`reasons`、`metrics`；用 P3 分类器的
  `reason_category` / `reason_flags` / `component_subcause` 归因。
- 与现有池 manifest 的同格 kept 数对照（只读 manifest，不改它）。

## 5. 判据（描述性，不改池）

- 每格必须 27 帧、环境读回有效、清理确认；否则该格 `UNKNOWN`。
- fog：3 格合计新 kept = 0 → `FOG_STILL_ZERO`；>0 → `FOG_RECOVERABLE`。
- rain：3 格合计新 kept 与现有同格合计 kept（68）比较：
  - 新 kept ≥ 现有 kept − 7（约 ±10pp）→ `RAIN_REPRODUCIBLE`；
  - 新 kept < 现有 kept − 7 → `RAIN_LOWER_YIELD`；
  - 新 kept > 现有 kept + 7 → `RAIN_HIGHER_YIELD`。
- 任何格 `UNKNOWN` 时，只报告可判定格，不把 UNKNOWN 当 0。
- 无论结果如何，**不把新帧写入池、不改 `training_qualified=false`、
  不训练**。若 fog 出现可用帧，也必须先另立池协议预注册。

## 6. 产物

- 预注册：本文件。
- 工具：`scripts/m5_p3_live_completion.py`（live 编排 + 只读重算）。
- 正式产物：
  `logs/m5_seg/proving_diagnostics/p3_live_completion_20261112_v1.json`
  （gitignored），含每格环境/帧数/清理、逐帧 ok/reasons、分类汇总。
- 结果：`T16_P3_LIVE_COMPLETION_RESULT_20261112.md`。

## 7. 边界

- 每格只做 1 次 live；不能给方差/稳定率。
- 同条件重采成功/失败都不证明其他站点/其他天气；不外推。
- 诊断 attempt 没有正式 attempt 的池 provenance，**不能直接入池**。
- 不改变 P2 live 结论、残差协议 A/B/C、右线 R-5、默认门禁或模型。

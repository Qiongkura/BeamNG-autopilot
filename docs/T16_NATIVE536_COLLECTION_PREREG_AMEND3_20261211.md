# 原生 536×403 训练集采集预注册 · 修订 3（2026-12-11）

> 状态：**已预注册，未执行**。承接修订 2
> （`docs/T16_NATIVE536_COLLECTION_PREREG_AMEND2_20261211.md`）。
> 触发：AMEND2 B2 两趟定向补采（6 段×60）后 shadow 段仍 1/4；审计证实
> 根因是段长与林荫物理长度错配（前 25 帧 shadow 48%/56%，整段被 ~480 m
> 开出林荫带后稀释到 30%/37%）与选区重叠（137 帧位姿重复）。审阅
> （Antigravity `ddd8ac15-0841-4618-add2-c2eca298677f`）批准**有限短段
> 补采**，**不改 40%/20%/≥60/≥1000/500 m 任何判据**。

## C1. 冻结（本修订只授权以下内容）

- 训练短段补采**最多 2 趟**，每趟：
  - `--segments 6 --frames-per-seg 25`（≈200 m，匹配真实树冠长度；
    其余沿用 A2/B2：`--probe-tries 10`、`--stall-attempts 90`、
    `--warmup-s 4.0`、`--min-dist-m 8.0`、`--rate 4.0 --speed 8.0`；
    **不开** `--probe-allow-no-line`；`--max-attempt-factor 4`）。
  - 1 趟 `west_coast_usa`：区域中心 **(-114, 1632)**、半径 120 m
    （既有保留帧 0 帧覆盖，距 west 冻结 holdout 623 m）；仅当该区域
    路网无节点时，允许改用评审给出的 **(-751, 434)**、半径 120 m。
  - 1 趟 `east_coast_usa`：区域中心 **(200, 197)**、半径 100 m
    （既有保留帧 shadow 11/16，road 30080，距 east holdout 545 m、
    记录趟 811 m、test box 797 m；**避开**已产生重复的 (-64,-287)
    与 (-43,-242) 旧区）。
  - 运行名 `native536_pool_west_shadow_c` / `native536_pool_east_shadow_c`
    （seed 20261225 / 20261226）。
- **硬止损**：这 2 趟完成后与既有 7 趟合并审计；若 shadow 段 ≥4，
  立即冻结最终训练池（固定全部训练帧坐标与 `road_id` 清单）；若仍 <4，
  **立即停采训练池并回传**，不得第 3 次补采，不得改 40% 段判据或滑窗
  改判。sunny 段/帧、≥1000、0 泄漏、拼图无骑线继续按原判据检查。
- **B3 同图隔离树影验证折**：等训练池冻结后再选区；段长改为
  `--segments 4~6 --frames-per-seg 25~30`（不冲出林荫区、不误闯训练
  500 m 禁区）；与最终训练池的比较仍须同图最小距离 ≥500 m 且
  `road_id` 交集为空。
- 跨图有线折、验证总量 150–200、sunny ≥60、shadow ≥60、no_line ≤20%、
  清洗导出与 ROAD/LINE 凭证签发口径（AMEND2 B4/B5）全部不变。

## C2. 本修订仍不授权

- 不改 `s57_async2v2_prereg.json`、s57 三条判据、趟次/顺序/2.0 Hz/
  阈值/模型。
- 不修改 `beamng_autopilot/`、`scripts/m5_train_seg.py`。
- 不移动 40% 段阈值、20% 无标线上限、≥60 验证配额、≥1000 训练下限、
  500 m 跨 split 距离；不挑段/挑帧；不混入隔离批次或旧 270 帧。
- 不训练、不跑 3 seed、不替换部署权重（哈希仍为
  `fb643d5af3d5967e61a623df9265344567ea933fa0b89c1635307dc463d47e22`）。
- 不碰 `tech.key`、不回拨时钟、不绕许可。

## C3. provenance

- 审阅：Antigravity `ddd8ac15-0841-4618-add2-c2eca298677f`
  （2026-12-11，批准最多 2 趟短段补采与硬止损）。
- 依据：`logs/experiments/shadow_fix/native536_pool_audit_train7.json`
  （7 趟 2248 final，34 段 sunny 11 / shadow 1 / mixed 22；137 位姿重复）。
- 起始 HEAD：`af8a8dc`（AMEND2 ROAD/LINE 判据冻结；代码门禁仍为
  `acafac1` 的 pytest 5144 passed / offline / debt / docs PASS）。

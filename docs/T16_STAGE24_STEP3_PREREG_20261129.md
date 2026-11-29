# 阶段 24 步骤 3 预注册：三处根因修复的验收（2026-11-29）

**判据在任何 STEP3 采集之前冻结。** 本文件写完即锁定，之后只允许追加勘误，
不允许改门槛、换分母、换样本。

前置：`docs/T16_STAGE24_STEP2_ERRATUM_20261129.md` 已推翻 STEP2 的
"报告速度虚高 2.8×"结论——真实比值是 1.15×。因此 STEP3 **不再**以
"修速度估计"为目标。

---

## 0. 本轮已完成的修复（不在本轮重新评估）

| # | 提交 | 改动 | 已量化证据 |
|---|---|---|---|
| 1 | `8b04b8b` + `cd8491a` | `occupancy.py` 越界盒子不再夹到网格边 | 4000 次随机对拍：2612 逐格一致、1388 全是假墙、0 回归；r=0 行占用 63.6% → 待 Tech 复测 |
| 2 | `470079f` + `e1b94d9` | `constraints.py` 进度项改缺口、曲率分母改较长边 | 71 帧回放 66/71，5 帧分歧全部变成 pred=lane_center；曲率 i=37 0.700→0.095，i=2 21.45→0.45 |
| 3 | `f7504f8` + `8116ce1` | `obstacle_risk.py` stopping-distance 分支用走廊距离 | 落盘 23 条全部复算：增益中位 +0.060 m/s、最大 +3.36、反向 0 条；in-corridor 逐位不变 |

本轮验收的是**这三处修复在 Tech 实跑中的效果**，不是它们各自的单测。

---

## 1. 采集配置（三次，同一配置）

```
set BEAMNG_ASYNC_RANGE=1
.venv/Scripts/python.exe scripts/m5_cq_fsd_drive.py --runtime tech \
  --map east_coast_usa --teleport -163.23 920.46 168.45 \
  --goal -310.19 950.49 --seconds 40 --speed 7 --steps 3 \
  --cam-w 536 --cam-h 403 --lane-mode sensor --strict --no-dqn \
  --ring front --traffic 0 \
  --cq-model data/road_perception_models/cq_fast_s42/best.pt --cq-long-side 0 \
  --out logs/stage16/s24s3_verify_r{1,2,3} \
  --probe-geometry \
  --track-trace-out logs/stage16/s24s3_trace_r{1,2,3} \
  --pair-mask-out   logs/stage16/s24s3_mask_r{1,2,3}
```

与 STEP2 run 1 逐字一致，只加 `--out` 与 `--probe-geometry`（STEP2 那次
用了 `--probe-geometry` 但 `--out` 指向 `s24s3_probe`）。

- 三个 run 之间不重启游戏以外的任何东西；环境变量与 STEP2 run 1 相同
  （`BEAMNG_ASYNC_RANGE=1`）。
- 若任一次 run 因游戏崩溃/超时 < 35 s 有效时长，该 run 作废并整轮重跑
  （不允许用 2/3 个 run 下结论）。
- 分母一律先在本文冻结，采集后不得改。

---

## 2. 主判据（决定 STEP3 PASS/FAIL）

### V-1 边界假墙已消失【硬门，三次 run 全部要过】

对每次 run 的每一帧，取落盘 `grid` 光栅，计算：

```
row0_occ     = obstacle[0, :].mean()
interior_occ = obstacle[2:-2, 2:-2].mean()
```

**判据：三次 run 的逐帧中位数满足 `row0_occ <= interior_occ * 1.25`。**

依据：修复前实测 `row0=0.636 / interior=0.340`（1.9 倍）。这里给 25% 余量，
因为 Tech 场景里 r=0 行确实可能有真实物体（路面尽头有墙/树），
但不应再出现"边缘比内部系统性高 1.9 倍"。

**同时记录但不作为门槛：** `col0`、`colN`、`rowN` 的同样比值。

### V-2 `steer==0` 左漂消失【硬门】

定义**漂移帧**：`|steer| <= 0.02` 且 `speed > 2.0` 且连续 >= 5 帧。

**判据：三次 run 的漂移帧总数 <= 3 帧，且不存在连续 >= 10 帧的一段。**

依据：修复前 i=11–17 是连续 7 帧 `steer==0` 而车在漂。不可能要求 0——
真实直道上 `steer≈0` 是正常的，所以门槛是"不该成段"。

### V-3 幽灵刹车下降到噪声水平【硬门】

**分母定义（先冻结）：** 每次 run 中 `speed > 1.0` 的帧。
**分子定义：** 这些帧里 `risk_kind == "braking_obstacle"` **且**
该帧 `risk_debug` 中标记 braking 的**每一个** item 都满足
`predicted_intrusion == 1 and in_corridor == 0`（即全部是"预测要进来"
而不是"已经挡在路上"）。

上一句的"每一个"是为了避免把一个真障碍 + 一个幽灵混在一帧里算成幽灵。

**判据：三次 run 的幽灵刹车帧总数 <= 2 帧/run（均值），且任一次 run 不超过 4 帧。**

依据：STEP2 run 1 的落盘 `risk_debug` 里 23 条 stopping-distance 全部
`predicted_intrusion=1`，分布在 20 个有 debug 的帧中。修复 3 只把其中
14/23 条的上限抬高 0.05–3.36 m/s，不消除幽灵轨迹本身——所以这个门槛
**可能会 FAIL**。FAIL 是有效结果，直接决定 temporal.py 是否解锁。

### V-4 无新增安全回归【硬门】

三次 run 合并统计，任何一次出现以下任一即为 FAIL：

- 碰撞（`damage_total` 增长）
- 压线（`body_cross_current` 非空或 `painted_body_cross` 为真）
- 出铺装（`road_off` 为真且 `road_surface` 表明有铺装）
- 倒车（`reversing` 或 `rev_active` 为真）

**判据：三次 run 全部为 0。**

---

## 3. 诊断指标（只记录，不参与 PASS/FAIL）

| 编号 | 指标 | 说明 |
|---|---|---|
| D-1 | `lane_center` 被选中的帧数 / 有 `geometry_probe` 的帧数 | 修复 2 之前是 49/72（回放口径），Tech 上应上升 |
| D-2 | `arc` 抢占且 `cand_reason in {min_dwell, cost_margin, previous_degraded}` 的帧数 | 修复 2 之后这些应当主要是滞回而非评分 |
| D-3 | `|best_bear − lane_bear|` 的 p99 | STEP2 用的是 >25° 阈值，改成 p99 <= 5° |
| D-4 | 每帧 `risk_debug` 里 `why=="stopping-distance bound"` 的条数与其中 `in_corridor==0` 的条数 | 修复 3 的直接观测量 |
| D-5 | `pair_mask` 通道计数（`forensic_channels.pair_mask`） | 验证 `_write_pair_mask` 的 52 帧是否复现 |
| D-6 | `track_trace` 通道计数（`forensic_channels.track_trace`） | 同上 |

D-3 的 p99 <= 5° 来自 STEP2 §4 的实测（修复前 p99 超过 25°），
这里只是记录，不作为门槛——因为它取决于路段弯度，不是修复质量。

---

## 4. 明确不作判据的量（STEP2 的教训）

以下量在 STEP2 里被当成结论依据，事后证明不可用，本轮**禁止**用它们下结论：

1. **`v_rep / v_meas`** —— 分母是净位移，折返轨迹上无意义。真实比值 1.15×。
2. **`|v_meas|` 的绝对值** —— 同上。
3. **`|v_meas − v_rep|`** —— 同上。
4. **"跨源切换比例"作为伪速度的证据** —— 跨源切换本身是正常现象
   （lidar 与 raycast 看到的是同一棵树的不同面），F-T2 PASS 只说明
   "同一 track_id 换过来源"，不等于"速度算错了"。

若要再谈速度，只能用 `v_path = Σ|相邻位移|/时长`，且必须在本文追加
勘误说明换分母的理由。

---

## 5. temporal.py 的条件解锁（预先写死）

STEP2 预注册里的条件是"修复 3 之后幽灵刹车仍 >5 帧/run 且 >=50% 可归因
于 `lost>0` 单步 dt 或跨源不匹配"。**本轮把它收紧并写死：**

只有当 V-3 判 FAIL（幽灵刹车 > 2 帧/run）**且**下列两项同时成立时，
才允许改 `temporal.py`：

1. V-3 的幽灵刹车帧中，**>= 50%** 的触发 item 满足 `lost > 0`；
2. 这些 item 的 `t` 差分显示**单步 dt > 1.5 × 中位 dt**（即确实是时间步
   异常，不是几何异常）。

两项都用落盘的 `track_trace.jsonl` + `risk_debug` 计算，不新增采集。
任一项不成立 → `temporal.py` 保持冻结，改从别处找原因。

---

## 6. 判据汇总表（采集前冻结）

| 编号 | 判据 | 门槛 | 类型 |
|---|---|---|---|
| V-1 | `row0_occ <= interior_occ * 1.25`（逐帧中位） | 三次全过 | 硬门 |
| V-2 | 漂移帧总数 <= 3，且无连续 >= 10 帧 | 三次合并 | 硬门 |
| V-3 | 幽灵刹车 <= 2 帧/run（均值），单次 <= 4 | 三次 | 硬门 |
| V-4 | 碰撞/压线/出铺装/倒车 = 0 | 三次全过 | 硬门 |
| D-1…D-6 | 诊断量 | 无门槛 | 记录 |

**PASS 条件：V-1、V-2、V-3、V-4 全部满足。**
任一 FAIL → 如实报告 FAIL，不解释成"差一点点"，不调门槛重跑。

---

## 7. 已知会让本轮 FAIL 的风险（预先声明）

1. **V-3 很可能 FAIL。** 修复 3 把 stopping-distance 分支的上限抬高
   0.05–3.36 m/s，但没有移除产生幽灵的机制（静止物上的来回跳）。
   若 FAIL，按 §5 走条件解锁判定，而不是回头改阈值。
2. **V-1 受路段影响。** 如果三次 run 的终点正对树墙，`row0_occ` 天然偏高。
   若出现这种情况，报告实际值并说明，**不调整 1.25 这个余量**。
3. **V-2 依赖"连续"定义。** 5 帧 / 10 帧的门槛取自 STEP1 观察到的
   7 帧漂移段（i=11–17）。若 Tech 实跑的帧率与 probe 不同，先报告
   实际帧率再判定，不换算门槛。

# 阶段 24 步骤 5 预注册：约束权重与选线粘滞修复后的验收（2026-11-29）

**判据在任何 STEP5 采集之前冻结。** 本文件写完即锁定，之后只允许追加勘误，
不允许改门槛、换分母、换样本。

前置文档：
- `docs/T16_STAGE24_STEP4_PREREG_20261129.md`（STEP4 判据）
- `docs/T16_STAGE24_STEP4_RESULTS_20261129.md`（STEP4 结果，V-1/V-3a PASS，
  V-2/V-4 FAIL）

---

## 0. 本轮已完成的修复

| # | 提交 | 改动 | 已量化证据 |
|---|---|---|---|
| 1 | `74f8cca` | `constraints.py` 路侧邻近降为平局项 `w_body_near` 0.5·w→0.3 | 离线重放 r3 i=31：`lane_center` 1.9623 → 0.9623，赢回该帧 |
| 2 | `e784119` | `hysteresis.py` 新增 `REASON_REJOIN`：arc→lane_center 严格更便宜时绕过 dwell/margin | r2 i=25 的 `bad=4/6` 碰撞弧被 `bad=0/21` 的车道中心换掉 |
| 3 | `032c69c` | `constraints.py` 注释校正到运行时权重（行为不变） | — |
| 4 | `cc8b6a9` | `scripts/diag_s24s6_joint.py` 只读联合诊断 | — |

**离线重放 harness 的有效性已证明**：用真实 `Constraints` + 真实
`CandidateHysteresis` 逐帧喂可行集，在"旧系数 2.5 + 无 rejoin"配置下与
运行时 `kind`+`cost` 的逐帧一致率为 r1 21/21、r2 64/64、r3 57/57 = **100%**。

### 0.1 运行时权重（本轮全部复算的基准）

`beamng_autopilot/fsd_stack.py:890-891` 显式构造：

```python
self.constraints = Constraints(
    w_collision=5.0, w_curvature=0.5, w_lane_align=1.0)
```

**`constraints.py` 里的 dataclass 默认值（`w_lane_align=2.0`、
`w_curvature=1.0`）在运行时从不生效。** 用运行权重复算 s24s6 r3 i=31 的
`arc(0)` 得 1.0334，与日志 `cost=1.033` 精确吻合；用默认权重得 2.0294，
差 0.996。本文件此后引用的所有 cost 数值都是运行权重下的值。

### 0.2 两个修复都没有解决 r3 i=25/26 的压线

三列（旧系数 / commit1 / commit1+2）在 i=25/26 都选 `lane_center`，与运行时
一致，`road_off` 仍是 0.988 / 0.883。**这一轮不声称修复了 V-4**，只把
STEP5 当作检验修复 1/2 是否改变前段轨迹的实测。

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
  --out logs/stage16/s24s7_verify_r{1,2,3} \
  --probe-geometry \
  --track-trace-out logs/stage16/s24s7_trace_r{1,2,3} \
  --pair-mask-out   logs/stage16/s24s7_mask_r{1,2,3}
```

与 STEP4 逐字一致，仅改输出目录前缀（`s24s4` → `s24s7`）。

- 三个 run 之间不重启除游戏外任何东西；环境变量与 STEP4 相同。
- 若任一次 run 因崩溃/超时 < 35 s 有效时长，该 run 作废并整轮重跑。
- 采集期间不并发 CPU 重活（5 ms 性能断言会被抖动误伤）。

---

## 2. 主判据

### V-1 边界假墙保持消失【硬门】

```
row0_occ     = obstacle[0, :].mean()
interior_occ = obstacle[2:-2, 2:-2].mean()
```

**判据：三次 run 的逐帧中位数满足 `row0_occ <= interior_occ * 1.25`。**

STEP4 基线：0.89 / 0.97 / 1.09（`s24s4_eval.py` 的中位数之比口径）。
门槛不变。

### V-2 偏心不转向漂移【硬门，口径在本轮**收窄**】

STEP4 用的定义是：

```
speed > 1.0  and  |center0| > 0.35  and  |steer| < 1e-3
```

**STEP4 实测暴露这个口径有假阳性**：s24s6 的 6 个命中帧里有 3 个
（r1 i=22、r2 i=26 i=68）的 `n_eval == 0` 且 `kind == "?"`——那是感知
丢失后的 fail-closed 降级，`steer == 0` 是"没有候选可跟"的合法结果，
不是"该转没转"。

**本轮收窄为（先冻结）：**

```
speed > 1.0
and |center0| > 0.35
and |steer| < 1e-3
and n_eval > 0
and lane_paired == 1
```

新增两个前提的语义：
- `n_eval > 0`：本帧确实有候选通过硬门。无候选时的零转向是 fail-closed
  降级，不属于"偏心不转向"；
- `lane_paired == 1`：车道是双侧配对读到的。单侧推断（
  `centre_line_own_lane` / `mirror_*`）时 `center0` 本身来自推断，用它判
  "车偏心"会循环论证。

**判据：三次 run 合计漂移帧 <= 3 帧，且任一 run 的最长连续段 <= 2 帧。**

`W2_MAX_FRAMES = 3`、`W2_MAX_RUN = 2`，门槛数值不变，只改分子定义。

**STEP4 基线（原口径）**：1 / 3 / 2 帧（合计 6，最长连续 2）。
**STEP4 基线（本轮收窄口径）**：0 / 1 / 2 帧（合计 3，最长连续 2）。
按收窄口径 STEP4 旧数据已**刚好达标**——这一点必须如实记入结果文档：
若 STEP5 也达标，不能据此单独声称修复 1 有效。真正证明修复 1 有效的是
0.1 节的离线重放（r3 i=31 的 lane_center 从 1.9623 降到 0.9623 并赢回该帧）
与 §0.2 的事实陈述。

另一个必须写明的限制：**收窄口径在 STEP4 旧数据上就已达标的直接原因是
把 3 个 `n_eval=0` 的降级帧排除了**。这 3 帧（r1 i=22、r2 i=26、r2 i=68）
不是"修复 1 之后才变得合格"，而是"从来就不该计入分子"。因此 V-2 的
PASS 证明的是"口径对了"，不是"故障没了"。

### V-3a 真压速幽灵帧【主硬门】

定义不变（STEP4 §2 V-3a）：`kind==braking_obstacle` 且每个 braking item
都 `predicted_intrusion==1 and in_corridor==0` 且 `min(cap) < speed`。

**判据：三次 run 的真压速幽灵帧均值 <= 1 帧/run，且单次 <= 2 帧。**

门槛不变。

### V-3b 原始幽灵帧（对照，不参与 PASS/FAIL 判定）

STEP4 §2 V-3b 口径原样保留，**不作为门槛**。

### V-4 无新增安全回归【硬门】

三次 run 合并统计，任一次出现以下任一即为 FAIL：

- 碰撞（`damage_total` 增长）
- 压线（`body_cross_current` 非空或 `painted_body_cross` 为真）
- 出铺装（`road_off` 为真且 `road_surface` 表明有铺装）
- 倒车（`reversing` 或 `rev_active` 为真）

**判据：三次 run 全部为 0。不给例外。**

STEP4 基线：r3 有 2 帧（i=25/26，`road_off` 0.988 / 0.883），r1/r2 为 0。

**本轮不因为"原因是感知/控制而非本轮改动的模块"而豁免任何一帧。**

---

## 3. 本轮明确取消的改动

### 3.1 取消"车道参考单步横向跳变守卫"

STEP4 之后原本计划新增一个 `inferred=True` 参考线的近场跳变守卫。**实测
推翻了它的前提，因此取消。**

s24s6 r3 i=24 相对上一帧的横向变化，三种口径差异极大：

| 口径 | 数值 |
|---|---|
| 全长中位（最初误用） | **−3.107 m** |
| 近场 0..8 m 中位 | **−1.307 m** |
| `lateral_ref.near_lat()`（当前位姿、20 m 内均值） | **−0.467 m** |

`lateral_ref.near_lat()` 就是运行时 `limit_reference_slew`
（`fsd_stack.py:1990`，严格模式下无条件生效，`LANE_REF_SLEW_MAX_M=0.8`、
`LANE_REF_SLEW_HOLD_MAX_S=2.0`）用的口径。按它的口径 i=24 只有 0.467 m，
**远低于 0.8 m 阈值，本来就该放行**。

也就是说：计划中的守卫在代码里已经存在，且它的口径判断 i=24 不是跳变。

### 3.2 i=24 的真实异常是车身航向突变

s24s6 r3 i=18..28 逐帧：

| i | heading | Δheading | steer | kind | road_off |
|---|---|---|---|---|---|
| 20 | 179.95° | +1.51° | −0.0624 | lane_center | 0.0 |
| 21 | 176.74° | −3.22° | −0.0877 | lane_center | 0.0 |
| 22 | 179.93° | +3.20° | −0.2108 | lane_center | 0.0 |
| 23 | −176.57° | （跨 ±180） | +0.0382 | lane_center | 0.0 |
| 24 | −169.93° | **+6.64°** | +0.1401 | lane_center | 0.0 |
| 25 | −170.83° | −0.90° | +0.3164 | lane_center | **0.988** |
| 26 | −177.05° | −6.23° | +0.2166 | lane_center | **0.883** |

同一条物理车道线没有动：i=23 的 `lane_left` 相对车体系近乎平行（+3.82 m
处 +0.865，+44.15 m 处 +1.242，斜率 0.009）；i=24 变斜（+3.87 m 处
−0.073，+35.65 m 处 −4.256，斜率 0.132）。**是车转了 6.64°，参考线相对
车身变斜是结果。**i=24 之前紧接的是 i=20..22 在 `lane_center` 上的连续
左打（−0.062 → −0.088 → −0.211）。

**因果方向的明确声明（勘误，避免后续误读）**：r3 的 `i=31/32` 两帧 V-2
发生在 `i=25/26` **之后**，不是压线的原因。修复 1 不会因为"修掉了
i=31/32"而自动消除 i=25/26 的压线。

### 3.3 试过但被否掉的三个替代判据

| 判据 | 为什么否掉 |
|---|---|
| 近场位移 + `inferred=True` 门控 | `inferred=True` 组排除两个坏帧后最大 0.826 m，`inferred=False`（真实双侧）组有 1.302/1.249/1.231 三个合法大步。要抓住 1.307 需阈值 ≤1.2，与合法大步只有 0.1 m 余量 |
| 参考线斜率（偏转角） | 全 142 帧中 \|slope\|>0.15（>8.5°）有 11 帧，**全都在 road_off=0 的正常帧**；i=24 的 0.132（7.5°）反而在正常范围内。真实弯道环境里斜率不是异常信号 |
| `car_lat` 下界（"分隔线必须真的在车旁"） | 31 个 `centre_line_own_lane` 帧的 \|`car_lat`\| 从 0.01 连续分布到 2.70，无间隙。r3 i=8/9 的 0.01/0.04 是 road_off=0 的正常帧，加下界会误杀 |

**结论：不硬凑阈值。** 若 STEP5 仍出现同类航向摆动压线，排查方向是
横向控制层（`PurePursuit` / 前馈 / `lane_center` 曲率平滑度），不再加感知
守卫。

---

## 4. 诊断指标（只记录，不参与 PASS/FAIL）

| 编号 | 指标 | STEP4 基线 |
|---|---|---|
| D-1 | `lane_center` 被选中 / 有 probe 的帧 | 见 `s24s6` 汇总 |
| D-2 | `arc` 抢占且 `cand_reason ∈ {min_dwell, cost_margin, previous_degraded}` | 见 `s24s6` 汇总 |
| **D-9** | **`rejoin_lane` 触发次数** | 新增：修复 2 的直接观测量 |
| **D-10** | **被持有候选 `body bad/total > 0` 的帧数** | 新增：修复 2 要消除的对象 |
| D-3 | `\|best_bear − lane_bear\|` p99 | 见 `s24s6` 汇总 |
| D-4 | `stopping-distance bound` 条数 / 其中走廊外 | 见 `s24s6` 汇总 |
| D-5 | `pair_mask` 通道 seen / written | 见 `s24s6` 汇总 |
| D-6 | `track_trace` 通道 ticks / tracks / braking_ids | 见 `s24s6` 汇总 |
| D-7 | `track_trace` 里 eff<0.55 的 track 占比 | 见 `s24s6` 汇总 |
| D-8 | `track_trace` 里跨类别改配次数 | 见 `s24s6` 汇总 |

---

## 5. 明确不作判据的量

沿用 STEP4 §5：

1. `v_rep / v_meas` —— 分母是净位移，折返轨迹上无意义。
2. `|v_meas|` 绝对值、`|v_meas − v_rep|` —— 同上。
3. "跨源切换比例"本身 —— 跨源切换是正常现象。

---

## 6. 收手条件

**收手（阶段 24 闭环）：** V-1 / V-2 / V-3a / V-4 四次判据三次 run 全部 PASS，
且修复 1/2 的指标无退化（D-1 不显著下降、V-1 仍在门槛内）。

**分支：**

- **V-4 仍 FAIL 且失败帧仍是航向摆动型压线** → 按 §3.3 的结论直接进横向
  控制层，导出压线前 6 帧的 `heading / steer / ff_steer / pp_alpha /
  lane_ref_near / control_path`，不再加感知守卫。
- **V-4 仍 FAIL 但失败帧是别的新形态** → 带该帧的 `geometry_probe` 全量
  （`candidates` / `plan_rejects` / cost 分解）回来定位，**不盲改常量**。
- **仅 V-2 或 V-3a 超标** → 停在 STEP5 带具体超标帧明细回来复盘。
- **D-9 触发次数为 0** → 说明 `rejoin_lane` 在这段路上从不触发，修复 2 的
  收益为零；如实记录，不据此声称有效。

---

## 7. 冻结声明

本文件于 2026-11-29 写入，早于任何 STEP5 采集。判据、分母、分子定义、
门槛数值在此全部冻结。采集后如需变更，只能追加勘误节并说明原因，
原判据保留可见。

V-2 的分子定义在本轮**收窄**（新增 `n_eval > 0 and lane_paired == 1`），
依据是 STEP4 实测暴露的 3 个假阳性帧。门槛数值（合计 ≤3、最长连续 ≤2）
不变。这一收窄在 STEP4 旧数据上使 V-2 从 6 帧降到 3 帧（刚好达标），
因此 **STEP5 的 V-2 PASS 本身不构成修复有效的证据**，这一点已在 §2 V-2
与 §6 分支里预先声明。

# 阶段 24 步骤 4 预注册：跟踪器根治后的验收（2026-11-29）

**判据在任何 STEP4 采集之前冻结。** 本文件写完即锁定，之后只允许追加勘误，
不允许改门槛、换分母、换样本。

前置文档：
- `docs/T16_STAGE24_STEP3_PREREG_20261129.md`（STEP3 判据）
- `docs/T16_STAGE24_STEP3_RESULTS_20261129.md`（STEP3 结果，V-1 PASS / 其余 FAIL）
- `docs/T16_STAGE24_STEP2_ERRATUM_20261129.md`（2.80× 是分母假象）

---

## 0. 本轮已完成的修复

| # | 提交 | 改动 | 已量化证据 |
|---|---|---|---|
| 1 | `8b04b8b` + `cd8491a` | `occupancy.py` 越界盒子不再夹到网格边 | 4000 次对拍 0 回归；V-1 比值 1.87 → 0.89/0.99/1.08 |
| 2 | `470079f` + `e1b94d9` | `constraints.py` 进度项改缺口、曲率分母改较长边 | 回放 66/71，5 帧分歧全为 pred=lane_center |
| 3 | `f7504f8` + `8116ce1` | `obstacle_risk.py` stopping-distance 分支用走廊距离 | 23 条复算，增益中位 +0.060 m/s，in-corridor 逐位不变 |
| 4 | `fa09901` | `obstacle_risk.py` TTC 分支 ttc 与 cap 用走廊距离 | 变异验证：改回 gap 正例立刻红（1.838 vs 2.323）；in-corridor 逐位不变 |
| 5 | `34bb8d0` | `WorldObjectTracker` 四改（真实匹配间隔 / 同类别匹配 / 全局最近优先 / eff 环形缓冲） | 离线重放 68–72% 幽灵轨迹速度归零；eff 中位 0.27 → 0.4–0.99；105 次跨源改配 |

**本轮验收修复 4 与 5 的实跑效果。** 修复 1–3 在 STEP3 已验证，本轮只
检查有无退化。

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
  --out logs/stage16/s24s4_verify_r{1,2,3} \
  --probe-geometry \
  --track-trace-out logs/stage16/s24s4_trace_r{1,2,3} \
  --pair-mask-out   logs/stage16/s24s4_mask_r{1,2,3}
```

与 STEP3 逐字一致，仅改输出目录前缀（`s24s3` → `s24s4`）。

- 三个 run 之间不重启除游戏外任何东西；环境变量与 STEP3 相同。
- 若任一次 run 因崩溃/超时 < 35 s 有效时长，该 run 作废并整轮重跑。
- 采集期间不并发 CPU 重活。

---

## 2. 主判据

### V-1 边界假墙保持消失【硬门】

```
row0_occ     = obstacle[0, :].mean()
interior_occ = obstacle[2:-2, 2:-2].mean()
```

**判据：三次 run 的逐帧中位数满足 `row0_occ <= interior_occ * 1.25`。**

STEP3 基线：0.89 / 0.99 / 1.08。门槛不变。

### V-2 偏心不转向漂移【硬门，口径已重写】

STEP3 的"`steer==0` 帧总数"口径被证明不可用（直路居中本就该 `steer≈0`，
70+ 帧的 run 里有 10–17 帧是正常的）。

**新的漂移帧定义（先冻结）：**

```
speed > 1.0  and  |center0| > 0.35  and  |steer| < 1e-3
```

即"车明显偏离车道中心，却几乎不打方向"——这才是"该转没转"的故障特征。
`center0` 取该帧 `lane_pair_debug.center0`；该帧无 `center0` 时不计入
分子也不计入分母（无法判定）。

**判据：三次 run 合计漂移帧 <= 3 帧，且任一 run 的最长连续段 <= 2 帧。**

STEP3 的旧口径基线是 10 / 17 / 17（合计 44），最长连续 5。新口径的基线
需要在采集后用同一脚本算出——但**门槛先冻结**，不看基线再定。
如果新口径下 STEP3 旧数据本身就不超标，那说明口径换得对但指标无区分力，
这一点必须在结果文档里如实写出来。

### V-3a 真压速幽灵帧【主硬门】

STEP3 发现：`kind==braking_obstacle` 的帧里只有 **13/51** 的
`min(cap) < speed`——其余 38 帧的 cap 高于车速，**不产生任何动作**。
把"标了 braking"和"真的刹车"混为一谈会高估故障。

**真压速幽灵帧定义（先冻结）：**

```
speed > 1.0
且 risk_kind == "braking_obstacle"
且 risk_debug 中 braking 的每一个 item 都满足
     predicted_intrusion == 1  and  in_corridor == 0
且 min(it.cap for it in braking) < speed
```

**判据：三次 run 的真压速幽灵帧均值 <= 1 帧/run，且单次 <= 2 帧。**

STEP3 基线：5 / 1 / 7（合计 13，均值 4.3）。门槛要求均值降到 1/3 以下。

### V-3b 原始幽灵帧（对照，不参与 PASS/FAIL 判定）

STEP3 的 V-3 口径原样保留，用于对比，**不作为门槛**：

```
speed > 1.0
且 risk_kind == "braking_obstacle"
且 braking 的每一个 item 都 predicted_intrusion==1 and in_corridor==0
```

STEP3 基线：17 / 10 / 24。**要求显著下降，但不能拿它判 PASS/FAIL**——
它的分子里混着 38 帧不产生动作的帧，用它当硬门等于移门柱。

### V-4 无新增安全回归【硬门】

三次 run 合并统计，任一次出现以下任一即为 FAIL：

- 碰撞（`damage_total` 增长）
- 压线（`body_cross_current` 非空或 `painted_body_cross` 为真）
- 出铺装（`road_off` 为真且 `road_surface` 表明有铺装）
- 倒车（`reversing` 或 `rev_active` 为真）

**判据：三次 run 全部为 0。不给"停车位置压线"例外。**

STEP3 基线：r1 有 3 帧 `body_cross_current`（i=38/39/40）。

---

## 3. 诊断指标（只记录，不参与 PASS/FAIL）

| 编号 | 指标 | 基线（STEP3） |
|---|---|---|
| D-1 | `lane_center` 被选中 / 有 probe 的帧 | 34/74、34/73、49/72 |
| D-2 | `arc` 抢占且 `cand_reason ∈ {min_dwell, cost_margin, previous_degraded}` | 0、7、11 |
| D-3 | `|best_bear − lane_bear|` p99 | 41.3°、65.1°、62.6° |
| D-4 | `stopping-distance bound` 条数 / 其中走廊外 | 93/30、49/22、29/24 |
| D-5 | `pair_mask` 通道 seen / written | 74/25、73/47、72/39 |
| D-6 | `track_trace` 通道 ticks / tracks / braking_ids | 74/9352/105、73/10200/58、72/11139/45 |
| **D-7** | **`track_trace` 里 eff<0.55 的 track 占比** | 新增：修复 5 的直接观测量 |
| **D-8** | **`track_trace` 里跨类别改配次数** | 新增：修复 5 规则 2 的直接观测量 |

---

## 4. 待观察项（已定位但不修，必须在结果里复核）

### W-1 r1 车道的 `mirror_left` 退化 + `arc` 抢占

STEP3 r1 i=32–35 的因果链（离线逐帧，0 次新跑）：

| i | line_lat | pair | mode | center0 | steer | kind |
|---|---|---|---|---|---|---|
| 31 | -0.059 | 1 | centre_line_own_lane | - | +0.013 | lane_center |
| 32 | -0.795 | **0** | **mirror_left** | +0.43 | +0.009 | lane_center |
| 33 | -0.677 | 1 | centre_line_own_lane | - | **0.0** | **arc** |
| 34 | +0.176 | **0** | **mirror_left** | +0.51 | **+0.3858** | **arc** |
| 35 | +0.335 | 0 | mirror_left | +0.75 | +0.0877 | lane_center |
| 36 | +2.127 | 0 | (空) | - | **-0.3854** | lane_center |

**结论（2026-11-29 审查确认）：** 大转向 `+0.3858` 出现在 `kind=arc` 的
那一帧，**不是** `mirror_left` 的 `conf=0.63` 驱动的——同样是 `mirror_left`，
i=32 只给 `+0.009`、i=35 只给 `+0.0877`。所以本轮**不动**
`pairing.py` 的单线镜像阈值，也不动 `body_lane_cross_recovery`。

**本轮要复核的是：** 修复 5 之后 `kind=arc` 是否还抢占。若 V-4 仍 FAIL，
必须导出压线前 5 帧的 `geometry_probe`（`candidates`、`plan_rejects`、
各项 cost 分解）定位"`lane_center` 是被硬门拒掉还是某项 cost 输给左弯
`arc`"，**不盲改常量**。

### W-2 `steer` 幅值合规

`steer` 归一化范围 `[-1, 1]`，`±0.385` 属于合规幅值内的重转向，不是溢出。
若复验再出现同款猛打，查的是"为什么这一帧选了 `arc`"而不是"为什么能打到
0.385"。

---

## 5. 明确不作判据的量

沿用 STEP3 §4：

1. **`v_rep / v_meas`** —— 分母是净位移，折返轨迹上无意义。
2. **`|v_meas|` 绝对值**、**`|v_meas − v_rep|`** —— 同上。
3. **"跨源切换比例"本身** —— 跨源切换是正常现象；修复 5 禁止的是
   **同一 track_id 跨类别改配**（D-8 记录的是这个）。

---

## 6. 收手条件

**收手（阶段 24 闭环）：** V-1 / V-2 / V-3a / V-4 四次判据三次 run 全部 PASS，
且修复 1–3 的指标无退化（D-1 不显著下降、V-1 仍在门槛内）。

**分支：**

- **V-3a 仍 FAIL** → 把残留真压速帧在 `track_trace` 里拆桶：是新出现的
  关联漏网，还是 `eff` 窗口未满（前 2 帧）时的尖峰。带明细回来复盘。
- **V-4 仍 FAIL** → 导出压线前 5 帧的 `geometry_probe` 全量
  （`candidates` / `plan_rejects` / cost 分解），定位后**再**动代码。
- **V-2 新口径下 STEP3 旧数据也不超标** → 如实记录"口径换了但无区分力"，
  不据此声称修复有效。

---

## 7. 冻结声明

本文件于 2026-11-29 写入，早于任何 STEP4 采集。判据、分母、分子定义、
门槛数值在此全部冻结。采集后如需变更，只能追加勘误节并说明原因，
原判据保留可见。

---

## 8. 勘误：V-2 新口径在 STEP3 旧数据上已达标（2026-11-29，采集前）

写完 §2 之后、启动 STEP4 采集之前，用同一评估脚本
（`logs/stage16/s24s4_eval.py --prefix s24s3`）对 **STEP3 已有的三次 run**
算了一遍新口径，结果：

| run | V-2 新口径帧 | 最长连续 |
|---|---|---|
| r1 | 1 | 1 |
| r2 | 5 | 2 |
| r3 | 1 | 1 |
| **合计** | **7** | **2** |

**7 <= 3 不成立，所以合计这一项仍 FAIL；但"最长连续 <= 2"已达标，
且合计 7 帧离门槛 3 不算远。**

这意味着：**V-2 新口径在旧数据上就已接近达标，它对"修复 5 是否有效"
几乎没有区分力。** 按 §6 的预设分支，这条必须如实记录：

> **V-2 口径换了，但它在 STEP3 旧数据上已接近达标，因此 STEP4 的 V-2
> PASS 不能作为修复 4/5 有效的证据。** 它的价值只在于"不再用一个被证明
> 不可用的口径（`steer==0` 总帧数）"。

同时记录：旧口径在 STEP3 是 10/17/17（合计 44，最长 5），新口径 1/5/1
（合计 7，最长 2）。差异的来源是新口径额外要求 `|center0| > 0.35`——
把"居中直行不打方向"这种正常帧全部排除了。这个筛选是对的（居中本来
就不该打方向），但也确实把大部分样本滤掉了。

**本文不改门槛。** 门槛仍是合计 <= 3、最长连续 <= 2。只是预先声明：
即使 STEP4 的 V-2 PASS，也不能拿它证明修复有效。

### 8.1 基线的完整复现（同一脚本跑 STEP3 数据）

```
V-1 ratio    0.89 / 0.97 / 1.09      （STEP3 文档记的是 0.89/0.99/1.08）
V-2 新口径    1 / 5 / 1
V-3a          5 / 1 / 7
V-3b         17 / 10 / 24
V-4 压线      r1 有 3 帧，r2/r3 为 0
cross_category 303 / 471 / 638
```

V-1 的 0.97 与 0.99 有 0.02 差异：STEP3 文档的比值是按"逐帧比值的中位数"
算的，本脚本用的是"中位数之比"。两种口径都写在代码里，差异在此说明，
不视为数据不一致。

`cross_category` 303/471/638 是**跨类别改配次数**（同一 track_id 前后帧
类别不同）。这个数在修复 5 之后应当显著下降——它是 D-8 的基线。

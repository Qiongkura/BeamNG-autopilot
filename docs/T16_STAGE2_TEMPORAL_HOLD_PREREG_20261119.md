# 预注册：车道融合时序保持（连续遮挡 / 速度 / 帧率）

- **ID**：`T16_STAGE2_TEMPORAL_HOLD_PREREG_20261119`
- **日期**：2026-11-19
- **状态**：已执行 → **FAIL（A1 PASS / A2 PASS / A3 FAIL）**，
  结果见 `T16_STAGE2_TEMPORAL_HOLD_RESULT_20261119.md`
- **性质**：**测量，不改代码、不改常量、不改阈值**
- **对象**：`beamng_autopilot/lane/fusion.py::choose_sensor_lane` 的
  `state` 保持/滑行路径（生产 FSD 栈里**实际在用**的时序机制）

## 0. 为什么不是 `MarkingSmoother`

方案账本写的是「复核 `MarkingSmoother` 等已有时序机制」。核查结果：

```
grep -rn "MarkingSmoother" beamng_autopilot/fsd_stack.py beamng_autopilot/fsd_drive.py
→ 无匹配
```

`MarkingSmoother` 只出现在遗留的 `autopilot.py` 路径（`autopilot.py:97,693`），
**不在 T16 闭环（`fsd_drive` → `fsd_stack`）的调用链上**。
闭环里真正生效的时序机制是三处：

| 机制 | 位置 | 作用 |
| --- | --- | --- |
| 融合保持 / 滑行 | `lane/fusion.py:370-433` | 证据消失后继续发布旧 `LaneFrame` |
| 路径保持 | `fsd_stack` / 规划器 | 复用上一条已验证路径 |
| 候选迟滞 | `fsd_stack` | 源切换防抖 |

本轮只测**第一处**（对安全影响最直接：它决定"没有观测时还发不发参考线"）。
另两处只引用闭环实测（`Stage B`：`0 switch frames, 58 held frames`），不重测。

## 1. 问题

生产默认常量（`lane/constants.py:93-99`）：

```
LANE_FUSION_HOLD_FRAMES = 3
LANE_FUSION_PAIRED_HOLD_FRAMES = 4
LANE_FUSION_HOLD_NONE_FRAMES = 4          # env 可覆盖，默认 4
```

另外 `fusion.py:370-410` 有一条**中心线专属**的延长路径：
若最后帧是「配对但只有左边界」（`paired=True, left!=None, right is None`），
`hold_limit = max(4, 22)`，超限后再**滑行 6 帧**，每帧沿航向前推
`step = min(speed*0.15, 1.2) m`。

三个可疑点，全部可以用离线测量回答：

1. **保持以"帧"计，不以"秒/米"计**。帧率一降，同样 4 帧对应的时间/距离放大。
2. **滑行的 `dt` 写死 0.15 s**（=6.7 Hz），而闭环实测感知节拍是 **1.94 Hz**
   （Stage B 172 帧，`dt p50=0.562 s`）→ 滑行前推量比车实际前进量少 3.7 倍。
3. 保持期间 `obs_seq` 不变 → `fresh_obs=False`（`reference.py:1418`），
   消费方**能**看见过期；需要确认这条真的成立。

## 2. 方法（纯离线、确定性）

`choose_sensor_lane(vision, lidar=None, pos, heading, state)` 直接驱动，
`state` 用普通 dict（与生产同一个对象类型）。

**输入帧**：取 Stage B 闭环 172 帧里**稳定行驶段**的一张真实配对帧
（判定：`pair_lane_markings` 给出 `paired=True` 且世界跨度 ≥30 m 的第一帧，
位置 `x ≤ 20 m`）。用它的 `center/left/right/width/span_m/confidence/obs_seq`
原样构造 `LaneFrame`——**几何来自真实闭环帧，不是手搓直线**。

**两个条件**：

| 条件 | 构造 | 代表 |
| --- | --- | --- |
| C1 `paired` | 原帧（左右都在） | 正常双侧配对 |
| C2 `centre` | 同一帧，`right=None`、`inferred=True`、`paired=True` | 美式黄中心线（单侧实漆） |

**遮挡**：第 k 帧起把 `vision` 置 `None`，连续 1..40 帧，每帧 `pos` 沿航向
前进 `v·dt`（水平直线），`dt = 0.562 s`（实测 p50）。
`obs_seq` 按生产语义推进（`fsd_stack.py:2438` 只给**新帧**盖新号；
保持/滑行沿用旧号）。

**速度**：0（静止）、1.45（Stage B 中位）、5.0（Stage B 峰值）、
7.0（闭环目标速度）、15.0（契约上界假设）。速度只影响 `pos` 前进与滑行 `step`。

## 3. 终点（先固定）

| ID | 量 | 定义 |
| --- | --- | --- |
| T1 | `hold_frames` | 证据停止后仍返回非 `None` 的帧数 |
| T2 | `hold_s` | `T1 × 0.562` |
| T3 | `hold_m` | `v × T2`（保持期间车走过的距离） |
| T4 | `lookahead_loss_m` | 参考线远端前视因冻结而减少的量 = `T3`（C2 滑行段按实际前推量扣减） |
| T5 | `stale_frac` | 保持帧中 `obs_seq != 当前 tick` 的比例（期望 1.000） |
| T6 | `fail_closed_at` | 首次返回 `None` 的帧序号（期望 `hold_limit+1`） |

## 4. 判据（任一不过 → 本轮 FAIL，且**不得**同批调常量重试）

| ID | 判据 | 门槛 |
| --- | --- | ---: |
| A1 | `stale_frac`（C1 与 C2） | =1.000（过期必须可见） |
| A2 | `fail_closed_at - 1 == hold_frames`（无多帧、无误判） | =1.000 |
| A3 | **`hold_m` @ 7 m/s**（C1 与 C2） | **≤3.5 m（一条车道宽）** |

A3 的依据：保持期参考线的几何不再更新；车在旧参考上走过超过一条车道宽后，
"把车保持在车道内"这个前提就不再成立。3.5 m 取阶段 2 一直在用的车道宽，
**不是本轮新造的门**。

## 5. 弯道（声明为合成，不是真实数据）

现有 172 帧是**直线**段，库里没有弯道序列 → **真实弯道表现 = UNKNOWN**。
只报解析量：直线外推在半径 R、前进 d 后的横向误差 = `d²/(2R)`，
代入 `d = hold_m`、R = 50 / 100 / 200 m。
**该段不得计入判据，只作为后果说明。**

## 6. 明确不做

- 不改 `LANE_FUSION_*` 任何常量，不改 `dt=0.15`，不引入 env 覆盖。
- 不重测路径保持/候选迟滞（引用 Stage B 实测）。
- 不训练、不读最终集、不写任何池、不启动引擎。
- 不声称真实弯道/真实遮挡下的表现。

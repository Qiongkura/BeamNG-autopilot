# 阶段 34 Step 1：U-34-3 离线审计（转源闪跳 + 压线卡死）

> 数据：`logs/stage16/s33_live_r1/r2/r3`（只读）。
> 目的：查清 r3 的参考源每帧闪跳、以及结尾 11 帧压线卡死为什么没有恢复。
> 结论：两个都是**真问题**，但都不属于 `pairing.py` 的 bug，前者是上游
> 检测帧丢失的正常表现（稳定性门该拦而没拦，由 U-34-2 处理），
> 后者是**恢复条件与感知新鲜度互为前提的死锁**，需要单独一轮。

## 1. r3 i=8–25 的转源闪跳

r3 的 `ref_stability_reason` 逐帧：

| i | reason | ref_lat |
|---|---|---|
| 8 | paired and stable for 2 ticks | −0.489 |
| 10 | reference is not fresh perception evidence | +0.031 |
| 11 | unpaired reference (single edge / divider / hold) | +0.090 |
| 12 | paired and stable for 2 ticks | −0.023 |
| 13 | unpaired reference (single edge / divider / hold) | −0.028 |
| 14 | unpaired reference (single edge / divider / hold) | +0.296 |
| 15 | reference is not fresh perception evidence | **+1.940** |
| 16 | reference not yet stable (1/2 ticks) | +1.397 |
| 17 | reference is not fresh perception evidence | +0.780 |
| 20 | unpaired reference (single edge / divider / hold) | +0.600 |
| 23 | reference not yet stable (1/2 ticks) | +0.393 |

**三种原因轮换，没有一个是 `pairing.py` 的配对 bug**：

- `unpaired reference`：这一帧只有单边漆线可用，配对层没有左右成对。
  这是**上游检测**的结果，不是 `pairing.py` 判错——r3 这段是双向两车道、
  车在右道，正常情况只有右边缘与中央虚线可见，配对确实不成立。
- `reference is not fresh perception evidence`：本帧没有新的感知观测。
  `lane_ref_fresh_obs` 实测在这些帧为 0。
- `reference not yet stable (1/2 ticks)`：稳定门已经判出「还不够稳定」。

**所以问题不在「判错了」，而在「判出来之后没生效」**：`ref_authority`
在所有这些帧已经是 `'limited'`，但 `REF_STABILITY_ENABLED` 默认 `0`，
`±0.15` 限幅从未施加。这正是 U-34-2 修的。

**`ref_stable_ticks < 2` 的帧仍然全幅驱动转向，是开关默认关闭的直接后果**，
不是稳定性门本身失效。

## 2. r3 i=60–70 压线卡死

| i | v | steer | ref_lat | body_cross | effective_rule |
|---|---|---|---|---|---|
| 58 | 1.787 | 0.0 | −0.328 | 0 | planned vehicle body crosses lane boundary |
| 59 | 0.660 | 0.0 | −0.695 | 0 | planned vehicle body crosses lane boundary |
| 60 | 0.046 | 0.0 | −0.860 | **1** | current vehicle body crosses lane boundary |
| 61–70 | ~0.001 | 0.0 | −0.869 | **1** | current vehicle body crosses lane boundary |

`body_cross_current=1` → `body_crosses_boundary` 规则接管，`target=0.0`。
这是正确 fail-closed。

### 2.1 恢复分支为什么没触发

`safety_monitor.py:1482-1496` 的恢复条件：

```python
recovery = bool(
    body_now_cross and lane_ref_src == REF_SENSOR
    and not stale_sensor and not stale_planner
    and body_lane_cross_recovery(...))
```

i=65 的实测：

| 量 | 值 |
|---|---|
| `body_cross_current` | 1（满足）|
| `lane_src` | `sensor`（满足）|
| `lane_ref_fresh_obs` | **0** ← `stale_sensor=True`，**不满足** |
| `body_lat_left` | −0.081（车身左侧越界 8 cm）|

**`lane_ref_fresh_obs = 0` 使 `stale_sensor` 为真，恢复分支被短路。**
车停在压线位置等一帧新鲜感知，而感知在这段一直不新鲜——**互为前提的死锁**。

`rules_evaluated` 里 `lane_boundary_recovery` **确实被评估了**（顺序在
`body_crosses_boundary` 之前），但 `recovery=False`，所以没产生任何速度。

### 2.2 定性

这是**设计使然，不是 bug**：`stale_sensor` 的保护本意是「感知不新鲜时
不许动」。但它在「已经压线、需要挪回车道」的场景下变成了永久停机。

AGENTS.md 的硬性约束是：**感知不可用时合法降级只有刹停、保持当前航向
直行、落到路面安全点**。停在压线位置属于「刹停」，**不违反约束**。
它只是让这一段行程结束，不是安全问题。

**所以本轮不改。** 若要改，方向是给恢复分支一个「车身已在界内、
只是压线 8 cm」的低速挪回许可，但那需要新的安全论证，
不能顺手改。

## 3. 结论

| 项 | 定性 | 归属 |
|---|---|---|
| r3 转源闪跳 | 上游检测正常结果；门判对了但开关没开 | **U-34-2 修** |
| r3 压线卡死 | `stale_sensor` 与恢复条件互为前提的死锁 | **本轮不改**，记录待议 |

U-34-3 无需代码改动。r3 的 `ref_lat` 跳变（i=15 +1.940、i=42 +0.019
从 −2.181 跳回）在 U-34-2 打开限幅后会被限制在 0.15 转向行程内，
不再能直接甩出车道。

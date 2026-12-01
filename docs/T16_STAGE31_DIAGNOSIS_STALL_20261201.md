# 阶段 31 诊断：为什么 s30 三次实跑仍跑不满（U-31-1 / U-31-2）

> 状态：**诊断，未修。** 基于 s30 三次实跑遥测（`logs/stage16/s30_live_r{1,2,3}`），
> 0 次新实跑。前置：阶段 30 已修 U-29-1（限幅器病态持锁）。
>
> **本文件 §2–§4 已按离线取证（切片 1 item b/c/d）整体重写。**
> 初版把 `n_eval=0` 归因为「车道太窄 / 车身越界」，该结论是**错的**，
> 更正过程见 §7。

## 1. 三次实跑的实际结果

| run | 帧 | 里程 | 最高速 | 停滞率 | 终局卡死原因 |
|---|---|---|---|---|---|
| s28_r3（修前） | 75 | 19.06 m | 6.10 | 88% | 参考右偏 → 偏出铺装 |
| s30_r1 | 67 | 39.90 m | 6.63 | 73% | 感知参考丢失 → `strict_no_perception_lane` |
| s30_r2 | 72 | 35.75 m | 5.78 | 67% | 同上 |
| s30_r3 | 70 | 54.75 m | 7.31 | 60% | 推着物体撞到它（U-31-2） |

## 2. `n_eval = 0` 有两种成因，主导的**不是**边界冲突

对 r1/r2 逐帧统计 `plan_rejects`：

| 拒绝原因 | r1 | r2 | 含义 |
|---|---|---|---|
| `strict_no_perception_lane: 13` | **24 帧** | **24 帧** | 感知无车道参考，fail-closed 拒掉全部 13 条弧 |
| `lane_cross` / `body_cross` 混合 | 12 帧 | 9 帧 | 边界冲突 |

**主导项是前者（r1 24/36、r2 24/33 的 `n_eval=0` 帧）。**

`constraints.py:212-213`：

```python
if getattr(scene, "strict_perception", False) \
        and not _has_lane_reference(scene):
    return self._reject('strict_no_perception_lane')
```

这是**正确的 fail-closed**：严格模式不知道自己的车道在哪时，
不得把任何轨迹交给控制器。所以问题不在这一行的判据，
而在于**它被触发的频率**——感知参考必须持续存在才可行驶，
而实测是间歇性丢失。

### 2.1 感知参考为什么会丢

`lane_fusion_debug` 显示融合层在两个来源之间反复切换：

| i | vision 状态 | chosen | `lane_from` | `ref_lat_m` |
|---|---|---|---|---|
| 27 | **paired=True conf=0.83 span=20.59** | `('lidar','right')` conf=0.472 | `divider_right_shift` | −0.152 |
| 29 | **paired=True conf=0.80 span=14.79** | `('lidar','right')` conf=0.459 | `divider_right_shift` | −0.162 |
| 31 | paired=True conf=0.80 | `('vision',)` | None | **−1.110** |
| 33 | paired=False（掉成 `mirror_right`） | 保持 lidar | `divider_right_shift` | −1.109（持锁） |
| 38 | **paired=True conf=0.80 span=14.13** | `('lidar','right')` conf=0.459 | `divider_right_shift` | −0.163 |
| 42 | paired=True conf=0.80 span=22.74 | `('vision',)` | None | −1.067 |

三件事：

1. **vision 每隔 1–2 帧就掉一次配对**（i=33 掉成 `mirror_right`，
   `lane_ref_fresh_obs=0`，`lane_shadow.mode='predicted'`，
   `reason='held reference is not a measurement'`）。
2. 掉一次之后，状态机要**连续 3 帧**（`LANE_FUSION_HOLD_FRAMES=3`）
   才允许切回，所以 vision 恢复后仍被 lidar 占位若干帧。
3. 一旦连续 miss 超过 `LANE_FUSION_HOLD_NONE_FRAMES` 且无 last，
   `lane_src` 变 `perception-unavailable`，`strict_no_perception_lane` 触发。

### 2.2 vision 停摆时 lidar 反而更准——这推翻了"配对一定更好"的直觉

上面 6 个「vision 已配对却选了未配对 lidar」的帧，`ref_lat` 分别是
**−0.152 / −0.162 / −0.163 / −0.141 / −0.172 / −0.209**（全部健康）。
而 vision 夺回后的 i=31–34 是 **−1.110**、i=42–49 是 −1.07…−1.22。

**在这个路段，配对出的 vision 参考比 lidar 单边镜像偏了约 0.95 m。**

## 3. 为什么 vision 的配对参考会偏 0.95 m

直接原因：**`pair_width_m` 在 3.50 / 4.78 / 5.49 三个值之间跳，帧间最大跳 2.00 m。**

| run | `pair_width_m` 出现过的值（配对帧） | 帧间 \|Δwidth\| |
|---|---|---|
| r1 | 3.50×15、3.85、3.94、4.03、4.08、4.15、4.18、4.26、4.29×3、4.44、4.52、4.53、4.56、4.77、**4.78×4**、5.00、**5.49×2**、5.50×2 | median 0.00，**max 2.00**，17% 的帧 > 0.5 |
| r2 | **1.63×2**、3.50×32、3.90、4.06、4.19×2、4.70、4.71、5.10 | median 0.00，max 1.87，21% > 0.5 |
| r3 | 3.50×36、3.71×4、3.77、3.94、4.07、4.23、4.44、4.46、4.56、4.70 | median 0.00，max 1.20，10% > 0.5 |

配对宽度就是「两条检测到的线之间的横向距离」。它一变，
中点（= `lane_ref`）就跟着横移 `Δw/2`。4.78 → 3.50 的切换
让中点移动 **0.64 m**，4.78 → 5.49 让中点移动 0.36 m。

**关键：配对是否被接受，没有任何宽度一致性判据。**

- `lane_frame_usable`（`lane/tracking.py:311-367`）只查
  `LANE_PAIR_WIDTH_MIN_M(1.5) <= width <= LANE_WIDTH_MAX_M(6.5)` 与 `span`。
- `pair_width = 1.63`（r2 i=41–42）通过门 —— 那是**半条车道**。
- `pair_width = 5.49` 也通过 —— 那是**一条半车道**。
- `lane_pair_debug` 里记录了 `width_spread`（r1 i=42 是 **9.38 m**），
  但它只写进 debug（`pairing.py:907,934`），**从未被任何门读取**。

也就是说：两条互不平行、横向间距在 14–23 m 内变化 9.38 m 的线，
只要「端点间距」落在 1.5–6.5 m，就会被当成一条合法车道。

### 3.1 右边界本身是噪声

把 `lane_right` 投影到车体系（r1 i=31，18 点）：

```
along  +4.677  +4.870  +6.791  +7.168  +7.855  +8.315  +8.949 …
lat    -2.642  -2.203  -3.663  -2.800  -3.381  -2.403  -3.862 …
```

相邻点 `along` 只差 0.2–1.9 m，`lat` 却来回跳 1.5–1.8 m。
`lane_left` 同帧是光滑的（`+0.923, +0.898, +1.462, +1.469 …`）。

全量量化（`median |Δlat/Δalong|`，即每前进 1 m 的横向变化）：

| run | `lane_left` | `lane_right` |
|---|---|---|
| r1 | 0.096 (p90 0.407) | **0.773 (p90 2.203)** |
| r2 | 0.143 (p90 0.243) | 0.123 (p90 0.516) |
| r3 | 0.120 (p90 0.283) | 0.181 (p90 0.354) |

r1 的右边界锯齿度是左边的 **8 倍**。r1 的 `lane_right` 只有 25/67 帧存在
（其余帧为 `None`，走 `mirror_right` 单边）。

## 4. `n_eval=0` 的第二种成因：边界冲突（次要）

r1 i=31–34、i=46–49 与 r2 i=5、i=26、i=30–34 是这一类。
逐候选重放（r1 i=31，用录制几何）：

| j | kind | `body_cross` | 首次越界处 | side | `lane_cross` |
|---|---|---|---|---|---|
| 0 | arc | 4.00 m | idx 7 | right | 0.00 |
| 2 | arc | 5.00 m | idx 9 | right | 6.50 |
| 6 | arc | 3.50 m | idx 6 | right | 0.00 |
| 7–12 | arc | 2.50 m | idx 4 | **left** | 3.50–9.50 |
| **13** | **lane_center** | **7.57 m** | **idx 4** | **right** | 11.32 |

`lane_center`（即车道中心本身）在 7.57 m 处被**右**边界拒绝，
原因是 §3.1 那条锯齿的 `lat` 在 idx 4 处从 −2.800 跳到 −3.381
再回到 −2.403。**车道中心被车道边界拒绝** —— 两者不自洽。

`lane_cross_dist_m` 已有「已越界则允许收敛」的豁免
（`constraints.py:918-931`），但 `body_lane_cross_dist_m` 没有；
`body_lane_cross_recovery`（`constraints.py:745-775`）只被
`safety_monitor.py:1471` 调用，**未接入 `constraints.py:263` 的 score 循环**。
不过本次实测 `current body cross depth = 0.0000`（车没越界），
所以对该帧**加恢复豁免也救不了** —— 真正的问题是边界本身是噪声。

## 5. U-31-2：可推动物体被顶进接触带后永久卡死（r3，独立问题）

`track_id=498`（`raycast`）有自己的速度（+0.601 → −2.152 → 衰减到 0），
车体系偏移 along 3.27±1.25、lat −1.54±0.56，是**被车顶着的可推动物体**，
不是自车几何回波。它最终落在车前 2.72 m、横向 −0.95 m
→ `contact_m ≤ RISK_CONTACT_BAND_M(3.0)` → `hard_collision` → 永久停车。

`_contradicted`（`obstacle_risk.py:503-528`）本应让占据栅格反驳误检，但：

```python
if not grid_has_evidence(grid):
    return False        # ← 无栅格证据 = 无法反驳
```

r3 全帧 `nearfield_cov.observed_frac = 0.019`（540 格中 10 格），
`grid_has_evidence` 判否 → 矛盾检查直接放行。

**这是 `NEARFIELD_CAM=off` 的已知基线**（`docs/ROUND6_P0_PROGRESS.md` §4c，
2026-09 实测 `off` 模式就是 10/540），不是新发现。
它是 U-31-2 的**放大器**，不是成因；且 `docs/ROUND6_P0_PROGRESS.md` §4c
已实测 fisheye 把近场观测提到 70/540 后 `no_drivable_path` 并未下降。

## 6. 切片 1 四项取证结论（对应 Antigravity 的清单）

| 项 | 结论 |
|---|---|
| **(a)** `d0>2.0` 帧分解 | r1 的 7 帧**全部 `hold=False`**（`centre_line_own_lane`/`pair` 原生几何，首点本就在车前 3.5–3.8 m）；r2 的 1 帧 `hold=True` 但**合法**（持锁后分歧 1.0601→0.9601 是改善）；r3 零帧。**「病态持锁零复现」成立，「`d0>2.0` 零复现」不成立**，见 §8 更正。 |
| **(b)** `lane_side_offset_m` 符号 | 定义在 `arbiter.py:290-294`：**正 = 车道在路线行进方向左侧**；`lane_side_ok` 要求 `off <= limit`，strict 的 `limit = -0.2`。三次实跑 **209 帧里 `off > limit` 零帧**，`lane_reject` 只有 1 次 `heading`、其余全空。**`−2.03 → −2.82` 是合法右侧偏移，从未触发 `side_bad`。** Antigravity 的怀疑成立。 |
| **(c)** 逐帧导出 r1 i=1→31 | 车在 i=29→i=31 只前进 **9 mm**，`ref_lat` 却从 −0.16 跳到 −1.11（0.95 m）。**不是下游跟踪漂移，是感知参考在 vision 配对 / lidar 单边之间切换。** 见 §2.1–§3。 |
| **(d)** 逐候选导出 r1 i=31–34 | 14 个候选：11 条 `lane_cross`、4 条 `body_cross`（有重叠）。`lane_center` 自己被**右边界**在 7.57 m 拒绝。但**车当前越界深度 = 0**，所以恢复豁免无效。见 §4。 |

## 7. 本轮自我更正（初版诊断的错误）

| # | 初版写的 | 实际 | 证据 |
|---|---|---|---|
| 1 | 「视觉配对出的车道宽 3.7–5.3 m，而车宽 1.8 m，两侧各剩 0.5–1.4 m → 几何无解」 | **错。** 3.56 m 是标准车道宽，`lane_ref` 本来就在中心（`lane_side_off_m ≈ −2.0` 是相对路中心线的合法右侧偏移）。问题不在宽度不够，而在**宽度估计在 3.50/4.78/5.49 之间跳** | §3 表；`pair_width_spread` 最高 9.38 m |
| 2 | 「`observed_frac=0.019` 是死值，可能是 bug」 | **错。** 这是 `NEARFIELD_CAM=off` 的**已记录基线**（`ROUND6_P0_PROGRESS.md` §4c，2026-09 实测 10/540）。我三次实跑都没设 `BEAMNG_NEARFIELD_CAM` | `ROUND6_P0_PROGRESS.md` §4c |
| 3 | 「`n_eval=0` 是因为车身/车道越界」 | **部分错。** 主导成因是 `strict_no_perception_lane`（r1 24 帧 / r2 24 帧），即**感知参考丢失**；边界冲突只占 r1 12 帧 / r2 9 帧 | §2 表 |
| 4 | 「车道太窄是主因」 | **错。** 见 #1 | §3 |

**教训：** 先把 `plan_rejects` 的直方图拉出来，再谈机理。
初版直接跳到「窄车道」，是因为先看了 `body_cross` 计数而没看
`strict_no_perception_lane` 更大。

## 8. 阶段 30 收尾表述的更正

阶段 30 结果文档 §6.1 写过「`d0 > 2.0` 零复现」，**该表述不准确**。

| 表述 | 是否成立 |
|---|---|
| **病态持锁**（持锁后分歧变大）在所有三次实跑中零复现 | **成立**：r1 的 7 帧 `d0>2.0` 全部 `hold=False`，r2 的 1 帧持锁是改善（1.0601→0.9601），r3 零帧 |
| **`d0 > 2.0` 零复现 | **不成立**：r1 7/49、r2 1/48 仍有 `d0>2.0`，共 8 帧 |

8 帧的成因是**参考几何原生首点就在车前 3.5–3.8 m**
（`centre_line_own_lane` 与 `pair` 模式产出的折线，本身不锚在车下），
与限幅器无关，是**另一个已存在的行为**，需另开条目处理。

## 9. 明确的下一步（供切片 2 决策）

| 优先级 | 项 | 建议模块 |
|---|---|---|
| 1 | **配对宽度一致性**：`width_spread` 已在 debug 里算出但无人读取，且 `width ∈ [1.5, 6.5]` 对 1.63 与 5.49 都放行 | `beamng_autopilot/lane/` |
| 2 | `mirror_right` 单边默认宽 3.5 m 与配对宽 4.78 m 的**语义冲突**（同一路段两个值） | `beamng_autopilot/lane/` |
| 3 | 融合层 vision/lidar 抖动（`HOLD_FRAMES=3` 对 1–2 帧的 vision 掉线太长） | `beamng_autopilot/lane/fusion.py` |
| 4 | `d0>2.0` 的 8 帧（首点 3.5 m） | 另开，不与本项混 |
| 5 | U-31-2 可推动物体 | 另开（产品边界） |

## 10. 明确不做

- 不放宽 `RISK_*` / `LANE_*` 任何阈值，不把 `LANE_WIDTH_MAX_M` 调大
- 不加「停久了就强行前进」的逃逸（strict 的安全契约）
- 不改 `strict_no_perception_lane` 的 fail-closed 语义
- 不碰 `TemporalRoadTracker`、不启动训练、不动模型权重
- 不把 U-31-2 与 `observed_frac` 绑定

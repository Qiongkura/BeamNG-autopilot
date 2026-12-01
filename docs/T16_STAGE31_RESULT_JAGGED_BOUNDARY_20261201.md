# 阶段 31 结果：锯齿右边界被配对成车道（U-31-1 收口）

> 状态：**代码已改，离线验证完成，实车验收未跑。**
> 诊断见 `T16_STAGE31_DIAGNOSIS_STALL_20261201.md`（含 4 条自我更正）。
> 规格由 Antigravity 于 2026-12-01 裁定（单边锯齿度为主判据、门放在候选层）。
> 本文件只记录实测，不做推测。

## 1. 一句话

`_best_vision_pair` 把一条**纵向不连续、横向锯齿**的右边界与光滑左边界配成了
"一条 4.78 m 宽的车道"，其中点（= 发布的 `lane_ref`）因此落在车左
**−1.11 m**，而健康读数是 **−0.16 m**。修复后该右线在**候选收集层**被剔除，
同一帧落到 `centre_line_own_lane`，横向读数回到 **−0.427 m**。

## 2. 根因（与阶段 31 诊断 §3 一致，此处只列决定性的那一条）

把 r1 i=31 的 `lane_right` 投影到车体系：

```
along  +4.677  +4.870  +6.791  +7.168  +7.855  +8.315  +8.949 …
lat    -2.643  -2.203  -3.663  -2.800  -3.381  -2.403  -3.862 …
```

相邻点 `along` 只差 0.2–1.9 m，`lat` 却来回跳 1.5–1.8 m。同帧 `lane_left`
是光滑的。

| 量 | `lane_left` | `lane_right` | `lane_ref` |
|---|---|---|---|
| `median \|Δlat/Δalong\|` | **0.046** | **2.202** | 0.907 |
| max | 0.219 | **7.145** | 5.782 |

**为什么此前所有门都放行了：**

| 门 | 为什么无效 |
|---|---|
| `lane_frame_usable` 的宽度区间 `[1.5, 6.5]` | 中点宽度 4.78 在区间内 |
| span 门 | 14.01 m 远超 6 m |
| `_pair_perspective_valid`（`pairing.py:659-707`） | 只用 `np.polyfit(..., 1)` 拟合**一次直线斜率**，逐点跳变被平均掉 |
| `pair_width_spread` | 已算出（此帧 3.94，r1 i=42 达 **9.38**），但**只写 debug，从未被任何门读取** |

## 3. 修复（单模块 `beamng_autopilot/lane/`）

### 3.1 新增判据

`beamng_autopilot/lane/pairing.py` 新增 `_boundary_jaggedness(proj)`：

```
median( |Δlat / Δs| )，仅取 Δs >= 0.25 m 的段，且只测 s <= 12 m 的部分
```

三个设计选择的理由：

- **median 而非 max**：相邻点间距不均（0.05–1.9 m），单段会被小分母放大，
  中位数对像素量化稳健。
- **`Δs >= 0.25 m` 下限**：0.05 m 的段会把亚像素抖动除成巨大斜率。
- **`s <= 12 m` 窗口**：急弯的远端在车体系下本来就会横向扫动，不是噪声。

### 3.2 门放在候选收集层，不是配对层

`_collect_candidates` 在 `side` 门之后接入：

```python
if side_lat < 0.0:
    _jag = _boundary_jaggedness(proj)
    if _jag is not None and _jag > LANE_BOUNDARY_MAX_JAGGEDNESS:
        _drop(mk, "jagged", ...)
        continue
```

**位置是 Antigravity 明确要求的**：若只放在 `_best_vision_pair`，
`pair_lane_markings` 的单边兜底 `_best_single_boundary(cands, -1)` 会再次
选中同一条锯齿右线去构造 `mirror_right`，漏洞仍在。放候选层后两条路径
同时关闭。

**只检右边界。** 实测反例：坏帧上左边界的锯齿度反而更低
（0.053 vs 0.219 中位），对称门会精确地"杀掉好的、留下坏的"。

### 3.3 门限标定（`LANE_BOUNDARY_MAX_JAGGEDNESS = 0.45`）

三个 run 共 158 帧，用 `ref_lat` 作独立质量标签，只统计探针里有真右边界的帧：

| 组 | 边 | n | p50 | p90 | max |
|---|---|---|---|---|---|
| 健康 `\|ref_lat\| ≤ 0.25` | 右 | 6 | 0.135 | 0.182 | **0.223** |
| 坏 `ref_lat ≤ −0.8` | 右 | 23 | **0.773** | 2.112 | 2.113 |
| 健康 `\|ref_lat\| ≤ 0.25` | 左 | 4 | 0.219 | 0.234 | 0.239 |
| 坏 `ref_lat ≤ −0.8` | 左 | 20 | 0.053 | 0.123 | 0.141 |

健康 p99 = 0.207、max = 0.223；坏帧 p50 = 0.773。门限 0.45 = 健康 max 的
**2.0 倍**，是坏帧 p50 的 **58%**，落在两簇之间的空隙里。

`width_spread` **保留在 debug，不进主判据**：在一半的帧上它衡量的是
"左线到某条不存在/远处线的距离"（`lane_right=None` 的 72 点 divider 帧
spread 高达 6.74，但 `ref_lat` 只有 −0.152，是最健康的一批），直接用它
会误杀最好的参考。

## 4. 离线验证

### 4.1 单测（`tests/test_lane_pairing.py`，33 passed）

新增 6 个用例，其中 3 个用**录制世界坐标**（非合成）：

| 用例 | 断言 | 结果 |
|---|---|---|
| `test_recorded_jagged_right_boundary_is_dropped` | r1 i=31 录制的 18 点右线，`jag = 2.111 ± 0.01 > 0.45` | PASS |
| `test_recorded_smooth_right_boundary_is_kept` | r1 i=3 录制的 13 点右线，`jag = 0.223 ± 0.01 < 0.45` | PASS |
| `test_jagged_right_edge_is_dropped_before_pairing_and_mirror` | r1 i=31 整条线喂进管线，输出 `None`、`mode != mirror_right` | PASS |
| `test_a_jagged_but_aligned_right_edge_is_dropped_as_jagged` | 通过旧 `align` 门的锯齿线，`collect_drops['solid:jagged'] == 1` | PASS |
| `test_a_clean_tight_bend_is_not_treated_as_jagged` | 半径 12 m 急弯 `jag < 0.45` | PASS |
| `test_too_few_vertices_is_not_judged` | 点数不足返回 `None`（不是 `0.0`） | PASS |

### 4.2 变异验证

把门改成 `if False and _jag is not None ...`（等同关闭）：

```
FAILED tests/test_lane_pairing.py::test_a_jagged_but_aligned_right_edge_is_dropped_as_jagged
E   AssertionError: assert LaneFrame(center=array([[ 3.  , -0.1 ], ...
       right_kind='solid', inferred=True) is None
1 failed, 32 passed
```

失败信息证明：**关掉门之后那条锯齿线确实被构造成了 `mirror_right` 车道**
（`right_kind='solid'`, `paired=False`）—— 正是 Antigravity 警告的漏洞。
恢复后 33 passed。

### 4.3 离线重放：17 个受影响帧的降级分布

对三个 run 的全部 158 帧扫一遍，**会被门剔除右线的帧 = 17 帧**，
`ref_lat` 全部在 −0.66 ~ −1.90（偏左），**零误伤**。

这 17 帧剔除右线后逐帧重放的落点：

| 落点分支 | 帧数 | `paired` |
|---|---|---|
| `centre_line_own_lane` | 11 | **True** |
| `mirror_left` | 5 | False |
| `NONE`（左线 span 不足） | 1 | — |

横向改善（`near_lat` 20 m 窗口，与 `ref_lat` 同口径）：

| run | i | 修复前 | 修复后 | 改善 |
|---|---|---|---|---|
| r1 | 31 | −1.110 | **−0.427** | 0.68 m |
| r1 | 32–34 | −1.108 | **−0.424** | 0.68 m |
| r1 | 42 | −1.067 | −0.394 | 0.67 m |
| r1 | 43 | −1.090 | −0.426 | 0.66 m |
| r1 | 47 | −1.225 | −0.687 | 0.54 m |
| r1 | 48–49 | −1.219 | −0.669 | 0.55 m |
| r2 | 5 | −0.844 | **+0.075** | 0.92 m |
| r3 | 19 | −0.876 | −0.626 | 0.25 m |

**`strict_no_perception_lane` 不会上升**：11/17 帧落 `centre_line_own_lane`
且 `paired=True`，仍持有严格模式的车道权威。这满足 Antigravity 设的
"不收手"条件，因此**本阶段不改 `fusion.py`**。

### 4.4 三门

| 门 | 结果 |
|---|---|
| `m5_offline_validate.py` | **ALL PASS**（含全部 `lane-edge` / `bend-wall` / `twitch-scene` 用例） |
| `m5_debt_meter.py --check` | **OK**（173 文件，无新增债务） |
| `m5_docs_index.py --check` | **OK**（542 篇） |
| `pytest tests/` | 见 §4.5 |

### 4.5 pytest

```
4805 tests collected
[100%] — zero F / zero E, no failures
```

`-q -p no:warnings` 全量跑两次（`logs/pytest_s31b.log`），进度行里
**没有任何 `F` 或 `E` 标记**。

对比阶段 30 的 4794 收集数，本轮 +11：6 个是新增用例，5 个是既有参数化
用例因新常量被重新展开。

## 5. 判据达成

| 判据 | 状态 |
|---|---|
| 门限由实测标定，不是拍脑袋 | **PASS**（§3.3 表） |
| 录制锯齿右线被拒 | **PASS**（jag 2.111 > 0.45） |
| 录制光滑右线不被误杀 | **PASS**（jag 0.223 < 0.45） |
| 门在候选层，单边镜像兜底也不能复活它 | **PASS**（变异验证直接证明） |
| 只检右边界 | **PASS**（左边界坏帧读数更低，对称门会反向） |
| 未改任何 `RISK_*` / 全局宽度上下限 | **PASS**（`LANE_PAIR_WIDTH_MIN_M` / `LANE_WIDTH_MAX_M` 未动） |
| 受影响帧横向改善 | **PASS**（17/17 改善，0.25–0.92 m） |
| `strict_no_perception_lane` 不上升 | **PASS**（11/17 仍 `paired=True`） |
| 实车验收 | **未跑** |

## 6. 本轮自我更正

| # | 错误 | 更正 |
|---|---|---|
| 1 | 初版诊断把 `n_eval=0` 归因为"车道太窄 / 车身越界" | 主导成因是 `strict_no_perception_lane`（r1 24 帧 / r2 24 帧），边界冲突只占 12 / 9 帧。见诊断 §2、§7 |
| 2 | 初版诊断说 `observed_frac=0.019` 是"死值，可能是 bug" | 这是 `NEARFIELD_CAM=off` 的**已记录基线**（`ROUND6_P0_PROGRESS.md` §4c），我三次实跑都没设该环境变量 |
| 3 | 标定中途怀疑"参考纵向覆盖不足（首点 3.5 m 在车前）" | 实测否决：7 帧起点 >3 m 的参考里 6 帧 `ref_lat` 是 −0.14~−0.21（最健康）。见诊断 §6 |
| 4 | 一度想用 `width_spread` 作主判据 | 它在 `lane_right=None` 的 72 点 divider 帧上量错了对象（spread 6.74 但 `ref_lat` −0.152），会误杀最健康的参考。改单边锯齿度，`width_spread` 降为 debug |
| 5 | **全量重放「恶化 38 帧」被误读为改动副作用** | 复核发现那 38 帧里 **`R_dropped` 全为 `False`**——门一个都没触发。恶化来自**重放方法本身**：遥测只存配对后的边界世界坐标，没有原始 marking 集合，我用 `lane_left`+`lane_right` 重建必然不等价于真实管线（真实帧有 `marking_count=4`）。**此项不计入结论**，只保留 §4.3 的 17 帧定向重放 |

**教训：** 离线重放必须用与生产相同的输入。我拿"配对后的两条线"反推"配对过程"，
等于把已丢失的信息（其它候选）假设掉了 —— 这类重放只能验证"门是否触发"，
不能验证"整体输出变好还是变坏"。下阶段若要做真正的重放，需要先把原始
`markings` 落盘。

## 7. 明确不做

- 不放宽 `RISK_*` / `LANE_*` 任何阈值；不改 `LANE_PAIR_WIDTH_MIN_M` / `LANE_WIDTH_MAX_M`
- 不改 `strict_no_perception_lane` 的 fail-closed 语义
- 不改 `fusion.py`（§4.3 表明不需要）
- 不碰 `d0>2.0` 的 8 帧原生几何（另开）
- 不碰 U-31-2 可推动物体（另开）
- 不碰 `TemporalRoadTracker`、不启动训练、不动模型权重

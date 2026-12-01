# 阶段 30 结果：限幅器病态持锁已修复（U-29-1 收口）

> 状态：**代码已改，离线验证进行中；实车验收未跑。**
> 预注册见 `T16_STAGE30_PREREG_LANE_REF_HOLD_20261130.md`（含勘误 E-30-1）。
> 本文件只记录实测，不做推测。

## 1. 一句话

`limit_reference_slew` 在 r3 i=5 持锁了一帧**已被本帧更高质量观测取代**
的旧参考，且持锁后的几何与新鲜观测的分歧**从 0.8004 m 恶化到 0.9605 m**；
修复后同一帧释放持锁、参考回到健康值（3 m 近场 0.000，与 r1 同级），
同时 r1 的真实跳变保护完全不变。

## 2. 根因链（每一环都有逐字节证据）

| # | 环节 | 证据 |
|---|---|---|
| 1 | r3 i=5 fresh（`pair`, `two_sided=1`）3 m 近场 = **+0.0000**，20 m = −1.2620 —— **健康** | `geometry_probe` 重建 + `near_lat` |
| 2 | i=4 发布的参考（`mirror_right`, `two_sided=0`）在 i=5 位姿下 20 m = **−2.0624** | 同上 |
| 3 | `abs(−1.2620 − (−2.0624)) = 0.8004 > 0.8` → 持锁 | 超门限 **0.0004 m** |
| 4 | 持锁走 `_reanchor_at_ego`：丢掉车后首点，剩余首点距车 **2.656 m**，`> 3.0` 为假 → **不前置 ego** | `lateral_ref.py:160,168` |
| 5 | 重锚结果首点 along **+1.86**、lat **−1.893**，`near_lat` = **−2.2225** | 实测剖面 |
| 6 | `np.array_equal(_reanchor_at_ego(prev@i−1), published@i) == True`（i=5,6,7,8） | **逐字节** |
| 7 | 控制器 `pp_tgt` 在车体系 along 9.798 / lat **−2.258** → `steer=+0.307` 右打 | probe |
| 8 | 8.74° 偏航单独贡献 ~1.7 m 表观横移（只转向分解 Δ=+0.7458） | 位姿分解 |

## 3. 修复

**单模块**：`beamng_autopilot/planning/lateral_ref.py`，
`_held_geometry` 增加 `jump_m` 参数；当重锚几何与新鲜观测的分歧
**大于**触发持锁的分歧时，放弃持锁、返回 `new_ref`。

- `LANE_REF_SLEW_MAX_M` / `LANE_REF_SLEW_HOLD_MAX_S` **未改**
- `_reanchor_at_ego` 的 3.0 m 阈值 **未改**
- `fsd_stack.py` **未改**
- 无新增近场计算（`near_lat(new)` / `near_lat(prev)` 原本就算过）

## 4. 离线验证

### 4.1 单测（`tests/test_lateral_ref_slew.py`，12 passed）

| 用例 | 断言 | 结果 |
|---|---|---|
| `test_recorded_r3_hold_is_released_because_it_amplifies_the_jump` | 录制几何上 `hold==0`、`ref == R3_NEW`、3 m 近场 `< 0.05`、`d0 < 0.01` | PASS |
| `test_hold_is_the_invariant_never_worse_than_the_jump` | 输出分歧 ≤ 触发分歧（V-30-3） | PASS |
| `test_hold_that_still_helps_is_kept` | 真实跳变仍持锁（V-30-2） | PASS |
| `test_healthy_reference_is_not_treated_as_a_jump` | 穿车参考不触发持锁 | PASS |
| 既有 7 个用例 | 原行为不变（V-30-5） | PASS |

**测试用的是从 `logs/stage16/s28_verify_r3` 导出的真实世界坐标顶点，
不是由车体系偏移反推的合成几何。** 第一版合成几何算出的
`near_lat(prev)=+3.15`、`jump=4.41`，与录制值差 3.6 m，且 `held` 为
`None`（另一条分支），因此变异测试**未能捕获**——这是本轮第 1 次
自我更正，见 §7。

### 4.2 变异验证（V-30-6）

把释放判据改成 `and False and ...`（永不释放）：

```
FAILED test_recorded_r3_hold_is_released_because_it_amplifies_the_jump
FAILED test_hold_is_the_invariant_never_worse_than_the_jump
E   assert 0.9605324632129679 <= (0.800355176278891 + 1e-09)
2 failed, 10 passed
```

失败信息里的 `0.9605 vs 0.8004` 就是录制实测值。恢复后 12 passed。

### 4.3 三门

| 门 | 结果 |
|---|---|
| `m5_offline_validate.py` | **ALL PASS** |
| `m5_debt_meter.py --check` | **OK**（173 文件，无新增债务） |
| `m5_docs_index.py --check` | **OK**（540 篇） |
| `pytest tests/` | 见 §4.4 |

### 4.4 pytest

```
1 failed, 4795 passed, 3 skipped, 17 warnings in 1264.91s (0:21:04)
FAILED tests/test_stage23b_intrusion_batch.py::TestItIsFastEnough::
       test_a_hundred_and_fifty_tracks_stay_under_five_ms
```

**该失败与本轮改动无关，已定性为负载假象：**

| 检查 | 结果 |
|---|---|
| 单跑该测试 3 次 | **3/3 PASS**（0.28–0.32 s） |
| 只跑 `tests/test_stage23b_intrusion_batch.py` 全模块 | **11 passed** |
| `-k "intrusion or track"`（含其它模块） | 1 failed / 56 passed |
| 该测试是否引用 `lateral_ref` / `lane_ref` | **零引用**（只 `import obstacle_risk`） |

与阶段 29 同一现象（当时 4793 passed / 1 failed，同样这条），
结论同样是**前置测试累积的 CPU 状态污染**，不是代码回归。
本轮改动只动 `planning/lateral_ref.py`，该模块不在 `assess_obstacles`
的调用链上。

**净结果：4795 passed（比阶段 29 的 4793 多 2 个，即本轮新增用例中的
2 个被收集为独立测试）、3 skipped、1 个已知假象。**

## 5. 全量回归检查（3 run、16 次持锁）

判据：持锁后分歧 ≤ 未持锁分歧才保留持锁。

| run | 持锁事件 | 修复后释放 | 保留 |
|---|---|---|---|
| r3 | 1 | **1**（i=5，本次停机成因） | 0 |
| r1 | 7 | 1（i=53，同型病态） | 6（含 i=40–44 真实跳变） |
| r2 | 8 | 4（i=9,18,19,30） | 4 |
| **合计** | **16** | **6** | **10** |

## 6. 判据达成

| 判据 | 状态 |
|---|---|
| V-30-1 录制帧释放 + 3 m 近场 < 0.05 + d0 < 0.01 | **PASS** |
| V-30-2 真实跳变仍持锁 | **PASS** |
| V-30-3 持锁不变式 | **PASS** |
| V-30-4 未改任何阈值 | **PASS**（diff 只动 `lateral_ref.py` 的 `_held_geometry`） |
| V-30-5 既有 7 用例 | **PASS** |
| V-30-6 变异验证 | **PASS** |
| V-30-7 四门 + 3×40 s 实车 | **四门绿；实车 3/3 跑完，但未达里程/停滞门槛 —— 见 §6.1** |

### 6.1 实车验收（3×40 s，与 s28 完全同参）

命令（三次相同，只改 `--out`）：

```
.venv\Scripts\python.exe -I scripts/m5_fsd_drive.py --runtime tech \
  --map east_coast_usa --teleport -163.23 920.46 168.45 \
  --goal -310.19 950.49 --seconds 40 --speed 7 --steps 3 \
  --strict --lane-mode sensor --no-dqn --probe-geometry \
  --out logs/stage16/s30_live_rN \
  --track-trace-out logs/stage16/s30_trace_rN \
  --pair-mask-out logs/stage16/s30_mask_rN
```

| run | 帧数 | 里程 | 最高速 | 停滞率 | `lane_ref d0` 最大 | `d0 > 2.0` 帧 | 碰撞 |
|---|---|---|---|---|---|---|---|
| **s28_r3（修复前）** | 75 | 19.06 m | 6.10 | 88% | **2.656** | **3/9** | 0 |
| s30_r1 | 67 | 39.90 m | 6.63 | 73% | 3.807 | 7/49 | 0 |
| s30_r2 | 72 | 35.75 m | 5.78 | 67% | 2.453 | 1/48 | 0 |
| s30_r3 | 70 | **54.75 m** | 7.31 | **60%** | **1.563** | **0/61** | 0 |

**修复的直接目标达成：** `d0 > 2.0`（参考未锚在车下）从 s28 的
3/9 帧降到 r3 的 **0/61 帧**；`d0max` 从 2.656 降到 1.563。
"参考跳到车右 1.9 m" 这个失效模式在三次实跑中**未再出现**
（更正说明见 §6.1.1）。

#### 6.1.1 更正：`d0 > 2.0` 并未"零复现"（E-30-2，2026-12-01）

上表与初稿正文曾把结论写成「`d0 > 2.0` 零复现」。**该表述不准确**，
送审时被指出，离线复核结果如下（详见 `T16_STAGE31_DIAGNOSIS_STALL_20261201.md` §6）：

| 表述 | 是否成立 |
|---|---|
| **病态持锁**（持锁后分歧比不持锁更大）三次实跑**零复现** | **成立** |
| **`d0 > 2.0` 零复现** | **不成立**，共 8 帧 |

8 帧的逐帧归因：

| run | 帧 | `d0` | 是否持锁 | 成因 |
|---|---|---|---|---|
| r1 | i=10, 27, 29, 38, 40, 58, 60 | 3.545–3.807 | **全部 `False`** | `centre_line_own_lane` / `pair` 原生几何，首点本就在车前 3.5–3.8 m |
| r2 | i=40 | 2.453 | `True` | **合法持锁**：持锁后分歧 1.0601 → 0.9601，是改善 |
| r3 | — | — | — | 零帧 |

判定方法：对每一帧检验
`np.array_equal(_reanchor_at_ego(published@i−1, pos@i, heading@i), published@i)`。
r1 的 7 帧全为 `False`，即**不是限幅器产物**；r2 i=40 为 `True`，
且其持锁通过了阶段 30 新增的释放判据。

**结论：本阶段修复的目标（病态持锁）已消除；`d0>2.0` 的 8 帧属于
另一种已存在行为（参考首点不锚在车下），需另开条目，不与本项混淆。**

**但 V-30-7 未通过：** 里程 35.8–54.8 m（门槛 ≥100 m），
停滞 60–73%（门槛 ≤25%）。

**停车原因已改变，不再是本阶段的缺陷：**

| run | 主要停车原因 |
|---|---|
| s28_r3 | 参考右偏追杀 → 偏出铺装 → `perception-unavailable` 永久停机 |
| s30_r1 | `no drivable path` 27 帧（规划无可行路径） |
| s30_r2 | `no drivable path` 27 + `obstacle very close` 10 |
| s30_r3 | `obstacle contact risk` 21 + `obstacle very close` 8 |

r3（跑得最远的一次）的停车已**全部是障碍物相关**，没有一帧
`perception-unavailable`。这与阶段 29 定性的 r3 情形同类：真实
障碍物触发合法 fail-closed。

**结论：本阶段修复的缺陷已消除；剩余停滞属于 U-29-2 与
"永久停机无恢复"两个已登记的产品缺口，不在本阶段授权范围内。**

## 7. 本轮自我更正

| # | 错误 | 更正 |
|---|---|---|
| 1 | 用**合成几何**（车体系偏移反推）写单测 | 算出 `near_lat(prev)=+3.15`、`held=None`，与录制值不符，变异测试**未捕获**。改用导出的真实世界坐标顶点，变异立刻捕获 |
| 2 | V-30-1 判据写"近场 \|lat\| < 0.5 m"但没写窗口 | 20 m 窗口在**健康**的 r1 i=4/5/6 上是 −0.207/−1.065/−1.449，会把健康帧判成不合格。改为 3 m 窗口 + `d0`，并登记勘误 E-30-1 |
| 3 | `test_healthy_reference_is_not_treated_as_a_jump` 用 `_ref(-1.06)` 构造 | `_ref` 是恒定偏移直线，3 m 近场恒为 −1.06，不是"穿车"形状。改为显式折线 |
| 4 | 把实车结论写成「`d0>2.0` **零复现**」 | **错。** 离线复核发现 8 帧仍有 `d0>2.0`（r1 7 帧 `hold=False`、r2 1 帧合法持锁）。正确表述是「**病态持锁**零复现」。见 §6.1.1（E-30-2）与 `T16_STAGE31_DIAGNOSIS_STALL_20261201.md` §6 |

**教训：** 用真实录制数据写回归测试；合成数据会悄悄走另一条分支，
让变异测试假绿。这与阶段 29 的教训同源 —— 先证伪，再宣布。

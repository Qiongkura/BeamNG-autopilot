# 结果：候选门 on_road 补洞口径（预注册 T16_REALROAD_ONROAD_PREREG）

- **日期**：2026-11-19
- **判定**：**FAIL**（E1 0.647 < 0.80；E2–E4 ≈ 0）
- **性质**：单因子实现 + 119 帧离线验证；按预注册 §5 不在同批调参重试

## 1. 实现

`beamng_autopilot/vision/segmentation.py`：

| 项 | 内容 |
| --- | --- |
| 新常量 | `_LINE_CAND_ONROAD_ALIGNED_MIN = 0.35` |
| 掩码口径 | `on_road` 默认在 `fill_interior_holes + dilate(7)` 的路面上计算，与 `constrain_line_to_road` 一致 |
| 消融 | `BEAMNG_LINE_CAND_ONROAD=raw` 恢复原始掩码口径 |
| 降级 | 补洞后路面仍低于 `LINE_ROAD_MIN_MASK_FRAC` → `on_road=None`（不判） |

单测：`tests/test_semantic_line_pipeline.py` **47 passed**（含前一轮 4 条 +
本轮全部既有用例；本因子未新增用例，行为由既有"路外仍拒"用例覆盖）。

延迟（`gate_line_candidates`，120 条候选，536×403，30 次取 p50/p95）：

| 口径 | p50 | p95 |
| --- | ---: | ---: |
| `raw`（旧） | 2.63 ms | 3.47 ms |
| `aligned`（新） | 3.54 ms | 4.16 ms |

补洞 + dilate(7) 每帧约 **+0.9 ms**，相对现有后处理链（p95 ~121 ms 前）
可忽略；时间可重复（同一掩码，无随机性）。

## 2. 119 帧结果（AREA=60 + 旋转不变形状判据，均为已测必要前置）

| 格 | E1 | E2 | E3 | E4 | marks/帧 | 最大跨度中位 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B：on_road=raw（旧口径） | 0.000 | 0.000 | 0.000 | 0.000 | 1.00 | 1.29 m |
| **T：on_road=aligned（新）** | **0.647** | **0.008** | 0.008 | 0.000 | 1.92 | **31.25 m** |

**感知层从 0 提升到 64.7% 的帧有 ≥15 m 候选**，最大跨度中位从 1.3 m
升到 31.3 m。这是本轮最实质的进展。

哨兵：

| ID | 结果 |
| --- | --- |
| R1/R2 known_line | PASS（3/3/3，7.0/12.9/8.4 m 不变） |
| R6 低于 0.35 却被放行 | **0** |
| R7 达标却被拒 | 172（≈1.4/帧，均为 1.2 m 碎段被长度判据拒绝，预期行为） |

## 3. 配对层：到达了，但只有一侧

单帧配对 debug（3 帧一致）：

```
marks = [unknown 1.2 m lat +1.09] [solid 26.8–33.8 m lat +1.37..+19.0]
pair: mode=mirror_left  paired=False
cands = 1 条（solid, span 26.8 m, near_med +1.79 m）
```

- 长候选**已经进入 `_collect_candidates`**（`cands` 非空，score 0.87–0.97）；
- 只有左侧一条，`_best_single_boundary` 走 mirror 分支；
- mirror 帧按设计 `paired=False`（`fsd_drive.py:988-999` 的注释：
  单侧镜像不能证明整车在车道内，严格模式必须等**真实双侧**）；
- 所以 E2 = 0.008、E4 = 0.000 是**起步门正确拦截**，不是新缺陷。

## 4. 右边界：概率图本身没有远场

右半图像（u>cx=268）`maps.line` 逐行最大：

| 行 | 右半最大 | 位置 |
| ---: | ---: | ---: |
| 240 | 0.005 | u=518 |
| 270 | 0.003 | u=535 |
| 300 | 0.007 | u=393 |
| 330 | 0.73 | u=466 |
| 390 | **0.992** | u=332 |

`prob>=0.8` 的右半行只有 **332..402（约 3.8–4.8 m）**。

**右边界在 ~5 m 之外模型没有概率**——这与左线（0.99 覆盖到 18 m）形成
鲜明不对称。**不是后处理删的，是模型在该出生点对右边线的漏检。**

## 5. 结论与下一段

- **后处理三段（面积门 / bbox 判据 / on_road 口径）已全部定位并修复**，
  左边界从"只剩 1.3 m 碎段"恢复到"26.8–33.8 m 连续线"。
- **闭环仍不能起步，阻塞点已移到模型侧**：该出生点只有左侧边界，
  严格起步门要求真实双侧；单侧 mirror 被设计为 `paired=False`。
- 下一段二选一，都必须先预注册：
  1. **换出生点**：选一个两侧都有实漆的道路（场景级，不动模型/门限）；
  2. **补右边界能力**：查右侧漆线的外观差异（虚线/褪色/被阴影），
     走真实域数据或样本加权——这是训练侧，成本高得多。

**按预注册 §5：本批判 FAIL，不再同批调 0.35 / 面积 60 / PCA 阈值。**

> **更正（2026-11-19 晚，见 `T16_STAGE2_FIXED_SCENE_STARTUP_RESULT_20261119.md` §3）**：
> 本文原写"所有改动在生产默认 `AREA=150` 下不生效、生产行为与 2026-11-18
> 完全一致"——**这句话只对旋转不变形状判据成立，对 on_road 补洞口径是错的**。
> 同一批 119 帧、同为 `AREA=150` 的 A/B 实测：
> `BEAMNG_LINE_CAND_ONROAD=raw` → E1 0.000 / 跨度中位 1.29 m；
> 默认 `aligned` → **E1 0.647** / 跨度中位 **31.25 m**。
> 原因：learned 支撑的长候选绕过形状判据，但 on_road 对它仍生效；
> 旧口径下漆像素是路面洞（0.000），补洞后 0.387–0.531。
> **所以 on_road 这一因子自实现起就是生产行为，真路 E1 已从 0 变为 0.647。**
> 生产默认**不需要**再"默认化"这一步；需要预注册的是它是否该保留
> （E1 0.647 未达 0.80，E2 仍 0.008）。

## 6. 复现

```pwsh
.\.venv\Scripts\python.exe -X utf8 I:\projects\tmp_stage3p\verify_onroad_119.py
.\.venv\Scripts\python.exe -X utf8 I:\projects\tmp_stage3p\diag_pairing_after_onroad.py
.\.venv\Scripts\python.exe -X utf8 I:\projects\tmp_stage3p\diag_right_boundary_prob.py
```

# 亮度门候选方案对照预注册（2026-11-17）

> 预注册先于实验。本文件冻结**臂定义**、**数据口径**、**指标**与**判据方向**。
>
> 方案阶段 1 的"亮度门保持现状并进行开/关及**候选方案对照**"中的最后一项。
>
> **核心问题：`appearance_gate_rel=True` 单独开启（不经 `post_light_banding`
> 分段）是否值得替代现行默认？**

## 0. 前置披露：本预注册写于一次设计核查之后（如实）

按纪律，预注册应先于实验。本文件**不是**完全盲写的：在冻结臂定义前，作者用
**1 个模型**（`R0_s42_r1`）在 57 个有路面目录的 **174 帧**上做了一次**结构核查**，
目的是确认四个臂是否真的会改变输出（避免又一个空转实验）。核查结果：

| 对照 | 与默认逐像素不同的帧 |
| --- | ---: |
| `S1` = (banding=False, stripped, rel=True) ← **候选臂** | **0 / 174** |
| `R1` = (banding=False, raw, rel=True) | 2 / 174 |
| `S0` = (banding=False, stripped, rel=False) | 126 / 174 |
| `R0` = (banding=False, raw, rel=False) | 128 / 174 |

**候选臂在单模型上与现行默认逐像素完全相同。** 这个事实改变了本项实验的性质，
必须在预注册里说清楚，不能等结果出来再解释。

**处置**：臂定义、指标、判据**不因这次核查而修改**（否则就是事后调参）。
本预注册照原样冻结，10 模型复核照原样执行。若 10 模型上仍是 0 差异，
结论就是"**候选方案在本数据上不是独立选项**"——这是一个合法且重要的结论。

同时，这次核查暴露了**上一轮分档盘查的口径错误**（见 §1.2），必须一并更正。

## 1. 开关语义（代码事实，不靠记忆）

### 1.1 三个开关的取值与调用点

| 开关 | 默认 | 定义处 | 生效处 |
| --- | --- | --- | --- |
| `post_light_banding` | **True** | `segmentation.py:716` | `:1022-1029` |
| `appearance_gate_rel` | False | `segmentation.py:715` | `:1020`, `:1162` |
| `lowlight_new_comp_rel` | None | `segmentation.py:717` | `:1040-1043` |

分段逻辑（`segmentation.py:1019-1034`）：

```python
gate_mode = self.line_gate_road          # 默认 "stripped"
gate_rel  = self.appearance_gate_rel     # 默认 False
band = "high"
if self.post_light_banding:
    band = self._light_band(road_raw, frame_rgb)   # ← 注意：road_raw
    if band == "low":    gate_mode, gate_rel = "raw",      True
    elif band == "mid":  gate_mode, gate_rel = "stripped", True
    else:                gate_mode, gate_rel = "stripped", False
```

**两条结构性事实**（读代码即可确定，与数据无关）：

1. **`post_light_banding=True` 时，`appearance_gate_rel` 实例属性被完全覆盖**。
   `gate_rel` 在每个分支都被重新赋值，`self.appearance_gate_rel` 一次都没被读。
   → 在 banding 开启的配置下，单独设置 `appearance_gate_rel` 是**结构性 no-op**。
   实测确认：`banding=True, rel=False` vs `banding=True, rel=True` = **0/174 帧差异**。
2. **`low` 与 `mid` 两档都令 `rel=True`**。因此只要一帧落在 low 或 mid，
   默认行为**已经是**"相对外观门开启"。候选臂（banding 关 + rel 开）与默认的
   唯一可能差异，只剩 **low 档上的路面约束模式**（`raw` vs `stripped`）。

### 1.2 更正：上一轮分档盘查用错了路面掩码

`T16_LIGHT_GATE_AB_RESULT_20261117.md` §6 与 `out_light_band_audit.json` 报告
"**low 0 个、mid 53 个、high 4 个**"。该数字**错误**，原因：

- `_light_band(road_raw, frame_rgb)` 的**真实调用点传的是 `road_raw`**
  （剥土**之前**的 argmax 路面，`segmentation.py:981` 的 `road_raw = road`）；
- 上一轮盘查脚本把 `seg.predict()` 的**标线掩码**当作路面（`pred == 1`），
  且在部分目录上取到的是剥土**之后**的掩码，导致路面亮度中位被系统性抬高。

用**正确的 `road_raw`** 重测（`predict_proba` 直接返回 `raw_road`）：

| 口径 | low | mid | high | 合计 |
| --- | ---: | ---: | ---: | ---: |
| 旧（错，剥土后/标线掩码） | 0 目录 | 53 目录 | 4 目录 | 57 目录 |
| **新（正确，`road_raw`）** | **52 目录** | **5 目录** | **0 目录** | 57 目录 |
| **新（逐帧）** | **158 帧** | **16 帧** | **0 帧** | **174 帧** |

- 有 5 个目录**逐帧跨档**（`utah_expand_offset15/a3`、`utah_expand_offset20/a2`、
  `west_expand_off30/a4`、`west_expand_off40/a0`、`west_export_off20/a3`），
  所以目录级与逐帧级计数不能混用；
- **`high` 档在本数据上是 0 帧** → 高亮档行为（`stripped, rel=False`）**从未被执行**。

**这个更正的含义**：上一轮"本轮结论只适用于 mid 档、测不到低光"的边界声明
**方向反了**——本数据集的绝大多数帧（158/174，91%）恰恰落在 **low 档**，
而 low 档正是部署决策关心的低光档。上一轮的 IoU +6.82 pp 结论本身仍然成立
（它比较的是 banding 开/关，不依赖分档标签），但**机制解释必须改写**：
差异不是"只在 mid 档的相对门"，而是"low 档上同时切换了路面约束模式与相对门"。

## 2. 臂定义（冻结）

5 个臂，全部**同一批 checkpoint**，只改后处理开关：

| 臂 | `post_light_banding` | `line_gate_road` | `appearance_gate_rel` | 说明 |
| --- | :---: | :---: | :---: | --- |
| **C-DEF** | True | stripped | False | **现行默认**（部署决策 2026-11-11） |
| **C-CAND** | **False** | stripped | **True** | **候选方案**（本项要评的对象） |
| C-S0 | False | stripped | False | 因子格：无分段、无相对门 |
| C-R0 | False | raw | False | 因子格：无分段、raw 路面、无相对门 |
| C-R1 | False | raw | True | 因子格：无分段、raw 路面、相对门开 |

`C-CAND` 是方案要求的"`appearance_gate_rel` 单独开启"；`C-S0/C-R0/C-R1` 是
**2×2 因子分解**（路面约束模式 × 相对门），用来把 `C-DEF` 与 `C-CAND` 的差异
（若有）归因到具体因子，而不是笼统说"候选方案"。

`lowlight_new_comp_rel` 在全部臂上保持 `None`（不启用）——它只在 `band == "low"`
且非 None 时生效，本轮不引入第三个因子。

## 3. 数据口径（冻结）

| 项 | 值 |
| --- | --- |
| 目录 | **57** 个有路面目录（排除 14 个无路面目录，见 `T16_NO_ROAD_SURFACE_PREREG_20261117.md`） |
| 帧 | **174** 帧（`logs/experiments/<dir>/front_main/frame_*.npz`，每目录 3–4 帧） |
| 模型 | **10** 个 R0 复本（`seg_model_matbal_redesign_R0_s42_r1..r10/best.pt`） |
| 真值 | `label` 的 `class 2`（标线） |
| 统计单元 | **模型**（n=10，配对）；目录/帧只用于聚合到模型级 |
| 评测窗口 | 图像下方 `[0.55, 0.90]` 行区间（与 `T16_LIGHT_GATE_AB` 一致，保持可比） |

**为什么统计单元是模型而不是目录**：目录之间高度相关（同场景多帧、同批次同光照），
把 174 帧当独立样本会严重高估显著性。10 个模型是 10 次独立训练，配对 t 检验在
模型级做。这与 `T16_LIGHT_GATE_AB_RESULT` 的口径一致，保证两轮可比。

## 4. 指标（冻结）

| 代号 | 指标 | 定义 |
| --- | --- | --- |
| **L-A** | 标线 IoU | 窗口内 `tp/(tp+fp+fn)`，`class 2` 为真值 |
| **L-B** | precision | `tp/(tp+fp)` |
| **L-C** | recall | `tp/(tp+fn)` |
| **L-D** | 零输出率 | 窗口内标线掩码全空的帧占比 |
| **L-E** | 结构差异率 | 与 `C-DEF` **逐像素完全相同**的帧占比（新增，用于识别 no-op） |

`L-E` 是本轮新增的**一等指标**：如果候选臂与默认逐像素相同，那么 L-A..L-D 的
任何差异都只能是数值噪声，报告必须直接说"结构等价"，而不是报一个 Δ=0.00 pp
然后假装做了对照。

## 5. 判据（冻结，**每个判据写明哪个方向算好**）

设 `Δ = C-CAND − C-DEF`（候选减默认）。

| # | 判据 | 哪个方向算好 | 判定 |
| --- | --- | --- | --- |
| **J1** | 结构等价 | 若 `L-E ≥ 95%` 帧逐像素相同 → **两臂不可区分** | 记 **EQUIVALENT**，不记 PASS/FAIL |
| **J2** | 非劣（仅在 J1 不成立时评） | `Δ IoU ≥ −1.0 pp` **且** 95% CI 下界 `≥ −2.0 pp` | 满足 = 候选不劣 |
| **J3** | 替代门槛（仅在 J1 不成立时评） | `Δ IoU ≥ +1.0 pp` **且** 95% CI 下界 `> 0` | 满足 = 候选**更好**，可谈替代 |
| **J4** | 零输出不恶化 | `Δ 零输出率 ≤ +2.0 pp` | 满足 = 不恶化 |
| **J5** | 方向一致性 | 10 个模型中 `Δ IoU > 0` 的个数 | 报告计数，不设阈值 |

**判定规则（先 J1，后其余）**：

1. 若 J1 成立 → 总判定 **EQUIVALENT（候选方案不是独立选项）**。
   J2/J3 不评（对两个不可区分的臂比较 IoU 没有意义）。
2. 若 J1 不成立 → 总判定 = J2 ∧ J4 为 **"候选不劣"**；再加 J3 才为 **"候选更优"**；
   否则 **"候选更差（保留默认）"**。

**明确的替代结论方向**：只有 **J3 成立**（Δ IoU ≥ +1.0 pp 且 CI 下界 > 0）才允许
写"候选方案值得替代现行默认"。仅"不劣"**不足以**替代——替换默认值需要正向收益，
因为默认值是已部署、已过部署决策的配置，举证责任在变更方。

> 这条是针对 `T16_LIGHT_GATE_AB_PREREG` §6 符号缺陷（判据在"更好"和"更差"两个
> 方向都成立）的直接修正。本轮每个判据都写明方向。

## 6. 失败条件（预先声明）

- 若 `C-DEF` 与 `C-CAND` 在 10 个模型上**全部** 0 帧差异 → 结论为 EQUIVALENT，
  **不得**写成"候选方案通过"或"候选方案失败"；
- 若两臂有差异但 95% CI 覆盖 0 → 结论为"**测不出差异**"，不得写成"等价"；
- 若 `C-DEF` 的 L-A 与 `T16_LIGHT_GATE_AB_RESULT` 的 ON 臂不一致（>0.5 pp）
  → 说明评测口径漂移，本轮结果作废，须先查口径；
- 若某模型加载失败或帧数不足 → 该模型从配对中剔除并**逐个报告**，不得静默补齐。

## 7. 本项测不到什么（预先声明）

1. **`high` 档行为**：本数据 0 帧落在 high 档，`stripped, rel=False` 分支从未执行；
2. **真低光收益**：low 档 158 帧的亮度中位是 87–169（黄昏/阴影/阴天级），
   不是夜间；部署决策的"真低光四格 0 → 0.39–0.74"仍**不在本数据集里**；
3. **时序稳定性**：本数据每目录 3–4 帧且非连续行驶（见
   `T16_SEQUENCE_EVAL_RESULT_20261117.md`），不能测跨帧一致性；
4. **道路区域与边界**：本项只测标线（`class 2`），不测 `class 1`。

## 8. 纪律与边界

- **不降门**：晋级门全部不变。
- **不消费最终集、不新增人工标注、不晋级模型、不部署**。
- **不改默认值**：`post_light_banding` 保持 True，`appearance_gate_rel` 保持 False。
- **不重训**：复用 R0 的 10 个已训练模型。
- **坏数据保留**：14 个无路面目录原样保留，只在测量中排除。
- **不启动 BeamNG**：全部离线。
- **不修改上一轮文档的结论**：只在本文档 §1.2 记录分档口径更正，
  `T16_LIGHT_GATE_AB_RESULT` 原文保留（历史证据不重写），另加更正指引。
- **未提交、未推送**。

## 9. 复现

```powershell
python -X utf8 I:\projects\tmp_stage3p\eval_appearance_gate_rel.py
```

输出 `I:\projects\tmp_stage3p\out_appearance_gate_rel.json`。

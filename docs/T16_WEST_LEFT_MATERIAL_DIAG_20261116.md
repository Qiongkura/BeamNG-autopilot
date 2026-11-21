# west 左侧漏检诊断：材质而非位置（2026-11-16，只读）

> 承接 `T16_GAME_PAIRED_BASELINE_RESULT_20261116.md` 的发现：west 覆盖率
> left 0.33–0.40 vs right 0.75–0.77。本文定位原因。只读诊断，不训练、
> 不改默认值、不晋级、不消费最终集、不新增标注。

## 1. 起点数字（配对基线）

| 折 | 线 | 覆盖率 | 误差 p50 |
| --- | --- | ---: | ---: |
| C | left | 0.332 | 5.9 cm |
| C | right | 0.772 | 5.0 cm |
| W | left | 0.397 | 4.8 cm |
| W | right | 0.751 | 4.3 cm |

左右不对称约 2 倍，且匹配上的精度两侧都好（4–6 cm）。

## 2. 先排除两个候选原因

### 2.1 不是外观门

在真值 line 像素处采样 RGB，按左右分开（W 折，12071 / 11305 个像素）：

| 线 | 材质 | 亮度 mx p50 | 绝对白判据通过 | 漆面判据（含相对）通过 |
| --- | --- | ---: | ---: | ---: |
| left | `line_white` | 210.0 | 0.9421 | **0.9637** |
| right | `line_yellow` | 214.0 | 0.9279 | **0.9705** |

外观门对左右几乎相同（0.964 vs 0.971），且亮度中位 210 远高于
`LINE_WHITE_MIN=185`。**外观门不是原因。**

### 2.2 不是位置（左右构图）

用 C 折（含 east/west/italy）按 `(地图, 角色, 材质)` 拆开：

| 地图 | 角色 | 材质 | raw@GT | line 概率 p50 | u 偏移 |
| --- | --- | --- | ---: | ---: | ---: |
| east | **left** | `line_yellow_double` | **0.9745** | **0.9932** | −37.0 |
| east | right | `line_yellow_double` | 0.9871 | 0.9961 | +53.0 |
| west | **left** | **`line_white`** | **0.0222** | **0.0271** | −40.0 |
| west | right | `line_yellow` | 0.9603 | 0.9972 | +55.0 |
| italy | **left** | **`italy_road_markings_line_thin`** | **0.0000** | **0.0297** | −41.0 |
| italy | right | `italy_road_markings_line_thin_yellow` | 0.8739 | 0.9937 | +54.0 |

**east 的左侧也是黄线，概率 0.9932。** 所以"画面左侧"本身不是问题——
位置假设被否证。三张地图里，凡**非黄**的线（west 白、italy 细白）
概率都在 0.027–0.030，凡**黄**的线都在 0.874–0.996。

**结论：材质是判据，位置不是。**

## 3. 材质缺口有多大

### 3.1 训练集材质分布（final71.sh 注册的 71 个去重场景）

| 组 | 地图 | 材质 | 条数 |
| --- | --- | --- | ---: |
| east | east_coast_usa | `line_yellow_double` | 34 |
| utah_early | utah | `line_yellow_double` | 30 |
| utah_late | utah | `line_yellow_double` | 12 |
| west | west_coast_usa | `line_white` | **31** |
| west | west_coast_usa | `line_yellow` | 31 |
| italy | italy | `line_thin` / `line_thin_yellow` | 2 / 2 |
| **合计** | | `line_yellow_double` | **76** |
| | | `line_white` | **31** |
| | | `line_yellow` | 31 |
| | | italy 两种 | 各 2 |

**白线在训练集里存在（31 条，全在 west 组）**，不是"从未见过"。
但注意：`line_yellow_double` 是双黄线、`line_yellow` 是单黄线，
模型把两者都学得很好；白线只有 31 条且只在 west。

### 3.2 训练覆盖对白线概率的影响

| 折 | 模型训练集含 west？ | west left(white) 概率 p50 | raw@GT |
| --- | --- | ---: | ---: |
| C | **否**（west 留出） | **0.0271** | 0.0222 |
| W | **是** | **0.4319** | 0.4813 |

训练过白线后概率提升 **16 倍**（0.027 → 0.432），但仍远低于黄线的 0.997。
**白线是"学得会但学不好"**：不是分布外，是表征不足。

## 4. 后处理的作用（澄清一个易误读点）

`diag_west_left.py` 在 W 折上测到：

| 线 | raw 覆盖 | final 覆盖 | both | raw_only | neither |
| --- | ---: | ---: | ---: | ---: | ---: |
| left(white) | 0.308 | **0.3966** | 1173 | 235 | 2523 |
| right(yellow) | 0.7547 | 0.7507 | 3273 | 169 | 968 |

**left 的 final 覆盖率高于 raw**（0.397 > 0.308）。原因是
`_morph_close_line` 用 `MORPH_CLOSE`（3×3），会填补断裂、**增加**像素；
这与 `_temporal_line_gate` 只删不加不矛盾——后者默认关，前者默认开。

所以后处理对白线是**净增益**，不是删掉了白线。真正的缺口在模型侧：
`neither = 2523/4571 = 55%` 的行上，raw 和 final 都没画到白线。

## 5. 判读与边界

1. **west left 漏检的根因是模型对白色标线的表征不足**，不是外观门、
   不是位置先验、不是后处理删除。
2. 这条结论**修正**了此前"west 中带漏检"的笼统说法（见
   `T16_ROUTE3_V28_RESIDUAL_PROFILE_20261115.md` §8 的更正）：按线拆开后，
   缺口集中在**白线**，而黄线（含 east 的左侧黄线）表现良好。
3. **Stage 5a 的 W1（中带空间加权）可能不是最优干预**：如果缺口是材质
   而非深度带，按行带加权不会补上白线的表征。但本诊断**没有**否定中带
   效应——两者可能叠加，需要单独实验区分。Stage 5a 仍暂停（判据编号
   矛盾未解）。
4. **限制（如实）**：
   - 每站点仅 3 帧、同位置连续帧，帧间高度相关；
   - 材质标签来自生成器声明，未独立验证渲染后的像素外观归属；
   - italy 只有 2 个场景 / 6 帧，其 `raw@GT=0.0` 的置信度低；
   - 白线只有 west 一个来源，"白 vs 黄"与"west vs 其他地图"在训练集里
     部分共线——C/W 折对比（0.027 vs 0.432）是当前最强的分离证据，但仍
     不是受控实验；
   - 未测"把白线过采样/加权重训"能否改善；那是需要新预注册的实验。

## 6. 下一步（需预注册）

优先级最高的候选干预不再是"中带加权"，而是**材质平衡**：

- **M1**：白线像素类权重提升（只影响 CE 的 line 类，不改空间）；
- **M2**：白线场景过采样（west 组内按材质配额）；
- **M3**：白线专用外观/对比增强（训练时对白线区域做亮度抖动）。

三者都需先写预注册、冻结判据，并在 C/W 折留出上按本文口径评测
（覆盖率 + 条件误差 p90 + 左右分开报告），防止用黄线收益掩盖白线缺口。

## 7. 产物

- `I:\projects\tmp_stage3p\out_west_left_diag_W.json`
- `I:\projects\tmp_stage3p\out_west_left_appearance_W.json`
- `I:\projects\tmp_stage3p\out_west_left_matorpos_C.json`
- `I:\projects\tmp_stage3p\out_train_materials.json`

脚本在 `I:\projects\tmp_stage3p\`（临时目录，未入仓）。

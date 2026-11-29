# T16 独立物理标定 Stage 3c 预注册：可见面轮廓观测（2026-11-13）

> 状态：**预注册，先于 Stage 3c 实现与 live。** 本文只改变目标的
> **观测/残差定义**，不改变 0.55 与 0.05/0.10/2×/5%/2 px/0.05 m
> 的数值门，不改变 9 参数模型、留出结构或池/标签/模型/门禁。
>
> **数据边界**：Stage 3c 必须使用**全新 attempt**。Stage 3a
> （`attempt_0ttarst8`）与 Stage 3b（`attempt_72m_i6m1`、
> `attempt_c7wkix9l`、`attempt_l699nshj`）的帧**不得**进入 Stage 3c
> 的目标门、拟合、剖面或留出，也不得用它们补判或调参。
>
> **执行状态**：本文写定时代码尚未实现。2026-11-13 已实现
> （`2710086`、`427dd3d`）并通过合成测试；随后执行全新 S1
> `attempt_54jon60x`（`EVIDENCE_READY`，96/96 `target_present`）。
> 目标门失败：仅 `cal_low` 1/8 姿态、3 帧通过，IoU 0.5537–0.5543；
> 判 **`UNKNOWN/target_not_usable`**，未进入拟合。见
> `T16_CALIBRATION_STAGE3C_RESULT_20261113.md`。0.55 未放宽。

## 1. 为什么另立 Stage 3c

Stage 3b 的静态蓝色靶面已经解决了“目标是否可见、是否可检测”的
问题：S1 96 帧目标门 PASS，IoU 中位 0.632–0.638，8/8 姿态/视角。
但九参数单站拟合判 **`NOT_IDENTIFIED/bound`**：`fx_front_main` 和
`fx_front_narrow` 贴上界，目标边残差加权中位 0.1540 m、最大
0.3054 m。问题不在采集，而在观测模型：

1. Stage 3b 的 `predicted_bbox` 是**完整 3D AABB 八个角点的图像
   包围框**，它是一个轴对齐矩形；蓝色掩码是靶面的**可见轮廓**
   （近似六边形）。矩形与轮廓的 IoU 上限本来就明显小于 1，
   0.632–0.638 主要反映“轮廓面积/包围框面积”，不是“投影边与
   可见表面边”的毫米级一致。
2. Stage 3b 的目标残差是**包围框四条边**的误差。包围框的左右/
   上下边并不对应靶面可见表面的真实边界；AABB 的边、蓝色涂装
   的边、以及被遮挡面的投影被混在同一个矩形里，产生系统偏差，
   把 `fx` 推向边界。
3. 因此下一步不是放宽 0.55，也不是换阈值；而是把预测从
   “完整 AABB 的包围框”改为“**只投影朝向相机的可见面**”，
   并用可见轮廓的边界弧段定义残差。

对凸盒体，隐藏面的投影落在可见面并集内部；所以“只投影可见面”
不会把隐藏面从外轮廓中删掉（它们本来就不构成外轮廓）。真正的
变化是：预测从**矩形**变成**可见面并集多边形**，残差从
**包围框四边**变成**可见轮廓四段弧的对称 Chamfer 距离**。本文
不把这两件事混为一谈。

> 注：若把可见面四角点**再取轴对齐包围框**，对凸盒体与完整
> AABB 的包围框等价；那只是改名，不是新观测。Stage 3c 因此
> 使用可见面并集的多边形/轮廓，不回到包围框。

## 2. 目标与可见面定义

### 2.1 目标

沿用 Stage 3b 的静态内置靶面：

- 资产：`art/shapes/objects/modular_container/modular_01_blue.dae`；
- 局部 AABB：
  - min = `(-1.670008, -1.281938, -0.07112306)` m
  - max = `( 1.670004,  1.282496,  2.650644)` m
- 世界 8 角点由 `m5_vertical_target.panel_pose/panel_corners` 生成，
  顺序为 front/rear × left/right × bottom/top；
- 靶面静止、无车轮/后视镜，完整 AABB 来自资产网格；不使用人工
  标注或车型尺寸表。

### 2.2 六个面与角点索引

角点索引固定为：

| 索引 | 局部位置 | 含义 |
| ---: | --- | --- |
| 0 | (+x, +y, -z) | front/left/bottom |
| 1 | (+x, -y, -z) | front/right/bottom |
| 2 | (+x, +y, +z) | front/left/top |
| 3 | (+x, -y, +z) | front/right/top |
| 4 | (-x, +y, -z) | rear/left/bottom |
| 5 | (-x, -y, -z) | rear/right/bottom |
| 6 | (-x, +y, +z) | rear/left/top |
| 7 | (-x, -y, +z) | rear/right/top |

六个面按外法向定义（面顶点顺序仅用于光栅化，不参与可见性判断）：

| 面 | 外法向（局部） | 顶点索引 |
| --- | --- | --- |
| `+x` front | `(+1, 0, 0)` | `[0, 1, 3, 2]` |
| `-x` rear | `(-1, 0, 0)` | `[4, 6, 7, 5]` |
| `+y` left | `(0, +1, 0)` | `[0, 2, 6, 4]` |
| `-y` right | `(0, -1, 0)` | `[1, 5, 7, 3]` |
| `+z` top | `(0, 0, +1)` | `[2, 3, 7, 6]` |
| `-z` bottom | `(0, 0, -1)` | `[0, 4, 5, 1]` |

世界法向由靶面 yaw 旋转局部法向得到。相机中心 `C` 取该帧声明外参
（`view_axes(rec, view, {})[0]`），**不使用待拟合的** `fx/cx/gz`。

### 2.3 可见性判据

对每个面，令 `c_f` 为四角点均值（面中心），`n_f` 为世界外法向：

```
dot(C - c_f, n_f) > 1e-9   → 该面可见
|dot(C - c_f, n_f)| <= 1e-9 → 该面边缘朝向，排除
```

- 可见面集合逐帧计算并写入该帧记录；不得在拟合后按残差挑选面。
- 至少要有 1 个可见面；一个都没有 → 该帧 `invalid_visibility`。
- 若某可见面的任一角点 `depth <= 0.1 m` 或投影非有限 →
  该帧 `invalid_projection`，不进入目标门/拟合。
- 目标在标定站点前方；正常姿态下至少 1 个面可见，横向偏移时
  通常还会看到相邻侧面；顶部/底部是否可见由相机高度决定。
  可见面集合以逐帧记录为准，不按“x 向/y 向”预设，也不得在
  拟合后补选。

## 3. 每帧测量

### 3.1 观测掩码

- 对原始 RGB 用 `blue_mask`（hue 95–135、sat ≥120、val ≥30）；
- 取最大 8 连通块；面积 `< 300 px` → `no_target`；
- **不做形态学开闭、不做孔洞填充、不做轮廓平滑**；后续 IoU 和
  外轮廓都基于这个原始最大连通块；
- 记录 `observed_area_px` 和 `observed_bbox`（仅审计用，不再作为
  Stage 3c 的预测框或残差依据）。

### 3.2 预测掩码

- 对可见面的四个角点投影；
- **目标门阶段**使用声明内参（`params={}`，与 Stage 3b 相同），
  不得用待拟合值定义门；**拟合残差阶段**才使用当前拟合的
  `fx_v/cx_v`；
- 每个可见面投影为四边形，按顶点顺序用 `cv2.fillPoly` 光栅化；
- 所有可见面取并集，得到 `predicted_mask`；
- `predicted_mask` 面积 `< 300 px` → `invalid_predicted_area`；
- 记录可见面名、预测面积、光栅化图像尺寸（原生 536×403）。

### 3.3 每帧 IoU 门

```
IoU = |observed_mask ∩ predicted_mask| / |observed_mask ∪ predicted_mask|
```

- 门限仍为 **0.55**；
- 这里的 0.55 是**掩码 IoU**，不是 Stage 3b 的包围框 IoU；两者
  不可直接比较，Stage 3b 的 0.632–0.638 不得拿来给 Stage 3c 背书；
- 不满足 → 该帧拒绝并记录原因/面积/IoU；不得调 0.55、不得按
  颜色/面积重挑帧。

## 4. 目标可行性门（计数不变）

- 每姿态/视角至少 **2/3** 帧通过；
- 每视角至少 **6/8** 个姿态被接受；
- 每视角被接受帧的 IoU **中位 ≥0.55**；
- 每站至少 **24** 个目标帧；
- 全部满足 → 目标门 PASS；任一不满足 →
  **`UNKNOWN/target_not_usable`**，不进入拟合、不扩四站。

拒绝原因必须逐帧保留（`no_target`、`target_iou`、
`invalid_visibility`、`invalid_projection`、`invalid_predicted_area`、
`insufficient_target_frames` 等），不得只留汇总。

## 5. 每姿态样本与残差

### 5.1 代表帧

对一个姿态/视角，若通过帧 ≥2：

1. 取通过帧的 `observed_area_px` 中位数 `A_med`；
2. 选 `|observed_area_px - A_med|` 最小的通过帧为代表帧；
3. 平局按帧文件名字典序取最小；
4. 代表帧的相机位姿、深度、观测轮廓用于该姿态样本；
5. 目标深度仍取相机中心到 AABB 中心的欧氏距离。

代表帧只影响残差，不影响每帧 IoU 门和可行性计数。

### 5.2 观测/预测轮廓

- `C_obs`：代表帧原始最大蓝色连通块的**外轮廓**
  （`RETR_EXTERNAL`、`CHAIN_APPROX_NONE`，取面积最大轮廓）；
- `C_pred`：代表帧 `predicted_mask` 的外轮廓，方法相同；
- 两者点数均须 ≥20，否则该样本 `invalid_contour`；
- 用有符号面积统一轮廓方向；方向相反时反转点序，保证后续
  索引顺序一致。

### 5.3 四段弧

在每条轮廓上取四个对角支撑点（图像坐标 u 向右、v 向下）：

```
q0 = argmin(u + v)      # 左上
q1 = argmin(v - u)      # 右上
q2 = argmax(u + v)      # 右下
q3 = argmax(v - u)      # 左下
```

- 平局时取轮廓索引最小者；
- 四个支撑点必须互不相同，否则 `degenerate_supports`；
- 将四个支撑点按其在轮廓上的索引升序排成 `s0..s3`（`s` 只是
  排序后的序列，不再保留 `q` 的方向标签），形成四条**包含端点**
  的弧：`s0→s1`、`s1→s2`、`s2→s3`、`s3→s0`（环形）；
- 任一段弧点数 `<5` → `degenerate_arc`。

对角支撑点对矩形/旋转矩形给出四个不同的角；不用
“最左/最上/最右/最下”，因为矩形上这些极值点会重合，无法形成
四段稳定弧。

### 5.4 弧段残差

对第 k 段弧：

```
d_op = median_{p in arc_obs(k)} min_{q in C_pred} ||p - q||_2
d_po = median_{q in arc_pred(k)} min_{p in C_obs} ||p - q||_2
r_k  = 0.5 * (d_op + d_po) * depth / fx
```

- 距离为像素，`depth` 为该代表帧的 AABB 中心距离，`fx` 为当前
  拟合的该视角 `fx`（初始为声明值）；
- `r_k` 单位为米，四条残差各乘 **0.5** 权重后进入最小二乘；
- 该定义只使用可见轮廓边界，不使用包围框四边；对称 Chamfer
  避免只惩罚“观测→预测”或“预测→观测”一侧；
- 目标残差不依赖 `gz_off`（与 Stage 3b 相同）；`gz_off` 仍由地面
  线残差约束，本文不新增高度观测。

### 5.5 无效样本

投影无效、预测面积不足、轮廓退化或弧退化时，该样本贡献
**4 个固定 10 m 惩罚**（沿用 Stage 3b 的 `TARGET_INVALID_M=10.0`，
不乘 0.5 权重），使残差向量长度稳定；不得静默丢弃无效样本。

## 6. 拟合结构（不变）

- 仍是每视角 `fx_v/cx_v` + 共享 `gz_off`，共 **9 参数**；
- 地面线残差沿用 Stage 2c（米制、每样本 1 个中位数）；
- 目标只进入训练，不进入留出验证；
- 站点/姿态/视角留出结构不变；
- `fx` ±5% 剖面仍包含目标残差（与 Stage 3b 相同）；
- 单站可行性即使拟合诊断全部通过，也只判
  **`UNKNOWN/single_site_target_feasibility`**，不产生
  `CALIBRATED_STAGE3`；
- 四站确认仍按 `T16_CALIBRATION_STAGE3_PREREG_20261113.md`
  §3.2/§5.2 执行，另行启动。

## 7. 采集设计

- 站点 S1；靶面在站点前 **35 m**、横向 0、yaw 0；
- 4 视角：`front_main`、`front_narrow`、`cal_high`、`cal_low`；
- 8 姿态：站点 8/10/14/18/22/26 m × 横向 0 × yaw 0，
  加 18 m × 横向 ±2 m × yaw 0（去重后 8 个）；
- 每姿态每视角 3 帧：4 × 8 × 3 = **96 帧**；
- **全新 attempt**；单实例、TOD 12:00、帧清单 SHA-256、engine
  清理、`EVIDENCE_READY` 等门禁沿用 Stage 2b/2c/3a/3b；
- 命令只使用 `--target-kind panel --target-asset modular_01_blue`；
  目标位置/朝向与 Stage 3b 相同，便于失败对照，但**数据不复用**；
  正面姿态（横向 0）下可见面通常退化为一个矩形，残差与包围框边
  近似；
  横向 ±2 m 的姿态才真正检验可见面轮廓。本阶段先隔离“观测变化”
  这一个变量，不同时改姿态集；若因此仍不足以识别，按失败记录，
  不以增加姿态或放宽门补救；
- 天气读回若仍为 `None`，按既有边界记录为“未独立读回 clear”，
  不冒充已验证。

## 8. 判据与 verdict

数值门不变：

- 目标可行性：0.55、2/3、6/8、24 帧；
- 主拟合判据：留一站 4 折全部中位 ≤0.05 m、最大 ≤0.10 m；
  留一姿态 5 组全部中位 ≤0.05 m、最大 ≤0.10 m；每视角 ±5%
  `fx` 剖面 ≥2×；`fx` 极差 ≤5% 均值、`cx` ≤2 px、
  `gz` ≤0.05 m、无贴边；每站/视角 ≥8 姿态、≥16 线位样本；
  目标可行性门通过。

判定顺序：

1. 采集不 `EVIDENCE_READY` → `UNKNOWN`，不产生目标样本；
2. 目标门失败 → `UNKNOWN/target_not_usable`，不拟合、不扩四站；
3. 目标门通过但单站拟合任一主判据失败 → `NOT_IDENTIFIED`
   （若为贴边则记录 `NOT_IDENTIFIED/bound`）；
4. 单站拟合全部通过 → `UNKNOWN/single_site_target_feasibility`；
5. 只有另行预注册的四站确认全部通过，才允许
   `CALIBRATED_STAGE3`。

不得因为 Stage 3c 的掩码 IoU 比 Stage 3b 的包围框 IoU 高，就
把 Stage 3c 当成 Stage 3b 的“修正后通过”；也不得把单站结果写成
`CALIBRATED`。

## 9. 预期与失败解释

- **掩码 IoU 仍 <0.55**：说明可见面并集与蓝色可见表面仍对不上
  （例如蓝色涂装只覆盖部分面、AABB 与实际网格不符、可见面选择
  错误）。按 `UNKNOWN/target_not_usable` 记录；不放宽 0.55，不
  挑帧，不用 Stage 3a/3b 补判。
- **掩码 IoU 通过但 `fx` 剖面/留出不过**：结论是“该靶面/该残差
  仍不足以识别内参”，不是“相机不可标定”；按既有判据判
  `NOT_IDENTIFIED`。
- **单站全过**：只说明“S1 单站可行”，不是四站标定成功；必须
  另起四站确认。
- **采集失败/遮挡/目标不可见**：`UNKNOWN`，保留失败 attempt，
  不删除、不覆盖。

## 10. 代码状态与实现清单

本文写定时**未实现**。实现必须先于 live，且不得改变本文的
可见性规则、弧段定义、门限或数据边界。预计改动：

- `scripts/m5_vertical_target.py`：
  - `PANEL_FACES`（六面顶点索引/法向）；
  - `visible_panel_faces(corners, camera_pos, yaw_deg)`；
  - `project_visible_faces(...)` / `rasterize_visible_faces(...)`；
  - `mask_iou(...)`、`outer_contour(...)`、`contour_arc_residuals(...)`。
- `scripts/m5_calibration_multiview_fit.py`：
  - `_target_sample` 保存代表帧的观测轮廓/可见面/掩码面积；
  - `target_residuals` 改为四段弧残差；
  - 目标门改用掩码 IoU；
  - 保留原有计数、留出和单站限制。
- `tests/test_vertical_target.py` / `tests/test_calibration_live.py`：
  - 六个面的可见性（相机在六个方向）；
  - 合成盒体投影/光栅化的掩码 IoU；
  - 已知平移下的弧段 Chamfer 残差方向/单调性；
  - 退化支撑点、空弧、预测面积不足；
  - 目标门 2/3、6/8、24 帧路径；
  - Stage 3a/3b 帧不被 Stage 3c 读取的隔离测试。

**预注册时计划**：实现完成后先跑合成测试与既有 T16 回归，再另起
S1；本文写定时不执行 live。

**执行记录（2026-11-13 追加）**：可见面/掩码/弧残差与目标门已实现
（`2710086`、`427dd3d`），合成测试与 T16 regression 通过；随后
执行全新 S1 `attempt_54jon60x`（`EVIDENCE_READY`，96 帧，
96/96 `target_present`）。目标门失败（`cal_low` 1/8 姿态、3 帧，
IoU 0.5537–0.5543），判 `UNKNOWN/target_not_usable`，未拟合。
见 `T16_CALIBRATION_STAGE3C_RESULT_20261113.md`。

## 11. 边界

- 本文的“面”是**AABB 的六个面**，不是网格三角面或材质分割；
  不新增人工标注，不解析材质贴图。
- 仍是 `noon_clear` 单时段、静态靶面；鱼眼、`cal_roll`、R-5、
  标签、池、训练集、模型、门禁均不改变。
- 掩码 IoU 与 Stage 3b 的包围框 IoU 不是同一量；不得跨阶段比较
  或互相补判。
- 目标门/拟合失败均为有效证据，保留 attempt、帧清单和日志；
  不删除失败/隔离记录，不重写历史。

# T16 独立物理标定 Stage 3d 预注册：网格/材质蓝色可见面（2026-11-13）

> 状态：**预注册，先于 Stage 3d 实现与 live。** 本文只改变目标的
> **观测/残差定义**与目标朝向，不改变 0.55 与
> 0.05/0.10/2×/5%/2 px/0.05 m 的数值门，不改变 9 参数模型、
> 留出结构或池/标签/模型/门禁。
>
> **数据边界**：Stage 3d 必须使用**全新 attempt**。Stage 3a
> （`attempt_0ttarst8`）、Stage 3b（`attempt_72m_i6m1` 等）和
> Stage 3c（`attempt_54jon60x`）的帧**不得**进入 Stage 3d 的目标门、
> 拟合、剖面或留出，也不得用它们补判、调参或选择阈值。Stage 3d 的
> 96 帧必须在本文写定后重新采集。
>
> **执行状态**：本文写定时代码尚未实现、live 尚未执行。实现、合成
> 测试与采集结果只在完成后另写结果文档，不把计划当成结果。

## 1. 为什么另立 Stage 3d

Stage 3b 用完整 AABB 包围框与蓝色掩码比较，S1 目标门 PASS
（IoU 中位 0.632–0.638），但九参数拟合因 `front_main`/
`front_narrow` 的 `fx` 贴边判 **`NOT_IDENTIFIED/bound`**。Stage 3c
改为只投影 AABB 的相机可见面，并用可见面并集掩码比较；S1 目标门
失败（仅 `cal_low` 1/8 姿态、3 帧，IoU 0.5537–0.5543，总可用目标帧
3/24），判 **`UNKNOWN/target_not_usable`**。

Stage 3c 的诊断已经定位了问题：

- 观测蓝区 89%–93% 落在预测 AABB 可见面内，投影方向/可见面选择
  没有反向；
- 预测 AABB 可见面面积是观测蓝区的 **1.6–1.7 倍**，蓝色涂装只覆盖
  AABB 可见面约 **60%**；
- AABB 面包含深色框架、边缘和非蓝色部分；Stage 3b 的 0.632–0.638
  主要是矩形面积比，不是蓝面一致。

因此下一步不是继续用 AABB 面，也不是放宽 0.55，而是：

1. 从资产网格中取出**蓝色材质面片**；
2. 只把**相机看得到的蓝色材质片元**光栅化为预测掩码；
3. 目标旋转 **-90°**，让蓝色侧壁正对相机，而不是让深色正面
   占据主视野；
4. 用同一蓝色材质掩码的可见轮廓做四段弧残差。

## 2. 目标与朝向

### 2.1 目标资产

沿用 Stage 3b/3c 的静态内置靶面：

- 资产：`art/shapes/objects/modular_container/modular_01_blue.dae`
- 资产包内路径：`art/shapes/objects/modular_container/modular_01_blue.dae`
- 所在包：`content/art_shapes.zip`（BeamNG 安装目录）
- DAE SHA-256：
  `62cb911e2209027e4133c85af4a4268e9d105a23a7e056cb0a9730ca04e562ff`
- 局部 AABB（与 Stage 3b/3c 相同）：
  - min = `(-1.670008, -1.281938, -0.07112306)` m
  - max = `( 1.670004,  1.282496,  2.650644)` m

世界位姿由 `m5_vertical_target.panel_pose/panel_corners` 生成；靶面
静止、无车轮/后视镜。目标位置仍为 S1 前方 **35 m**、横向 **0 m**。

### 2.2 朝向：蓝色侧壁正对相机

Stage 3c 的 `yaw_offset_deg=0`，正面（局部 +x）朝向相机；该面以
深色框架为主，蓝色涂装只占一部分。Stage 3d 固定：

```
target_yaw_deg = -90.0
```

即 `panel_pose(..., yaw_offset_deg=-90.0)`。在该位姿下，局部 +y
侧壁朝向相机，蓝色涂装的可见面积最大；这是新的采集设计，不是
从旧帧挑出来的角度。

- 该朝向对 8 个姿态完全相同；
- 8 个姿态仍为站点 8/10/14/18/22/26 m × 横向 0 × yaw 0，
  加 18 m × 横向 ±2 m × yaw 0；
- 目标位姿不因视角/残差改变；可见性逐帧由相机中心计算，不在
  拟合后按残差选面。

## 3. 网格与蓝色材质定义

### 3.1 几何与材质

只使用容器主体的两个细节层几何，不使用碰撞/低模盒：

| 几何 ID | 说明 | 用途 |
| --- | --- | --- |
| `Mesh_3424-mesh` | `portacabin_01_blue_a50` 细节层 | 参与深度缓冲与蓝色判定 |
| `Mesh_3981-mesh` | `portacabin_01_blue_a650` 细节层 | 参与深度缓冲与蓝色判定 |
| `Mesh_3171-mesh` | `lod_vertcol` 低模盒 | **排除**（灰蓝顶点色，非蓝色涂装） |
| `Mesh_013-mesh` | `ind_metal_rust` 碰撞/锈面 | **排除** |

蓝色材质固定为：

```
BLUE_MATERIAL = "si_metal_roof-material"
```

该材质在 DAE 中使用蓝色顶点色/容器侧壁；`ind_metal_trim-material`
是深色框架，`ind_metal_plates-material` 是底板，
`ind_metal_rust-material` 是碰撞/锈面，均不作为蓝色面。

蓝色面还要求**侧壁法向**：

```
abs(world_normal_z) <= 0.5
```

即排除 `si_metal_roof` 中的顶面（roof）片元；顶面在 Stage 3c 的
图像中不是蓝色涂装。侧壁包括局部 ±x/±y 四个墙面。该规则只使用
网格法向，不使用颜色阈值或观测结果。

### 3.2 每帧预测掩码

对每一帧：

1. 用该帧 `target_bbox` 的八个世界角点恢复靶面 yaw
   （`panel_yaw_deg`），并用局部 AABB 中心求靶面原点；
   这与 Stage 3c 使用同一帧字段，不新增 schema；
2. 把上述两个几何的所有三角形变换到世界坐标；
3. 用该帧声明外参 `view_axes(rec, view, {})[0]` 得到相机中心 `C`；
4. 对每个三角形：
   - 计算世界法向 `n`（顶点叉积，单位化）；
   - 背面剔除：`dot(n, C - centroid) <= 1e-9` 的三角形不投影；
   - 三个顶点投影到图像；任一顶点 `depth <= 0.1 m` 或投影非有限
     → 该帧 `invalid_projection`；
   - 用透视深度做逐像素 z-buffer；
5. 对每个像素，取**最近片元**的材质；只有最近片元同时满足
   `material == BLUE_MATERIAL` 且 `abs(n_z) <= 0.5` 时，该像素
   记为蓝色；
6. 所有蓝色像素组成 `predicted_mask`；
7. `predicted_mask` 面积 `< 300 px` → `invalid_predicted_area`；
8. 若 DAE 无法读取、SHA 不匹配、两个几何缺失或无蓝色片元 →
   `invalid_mesh`。

目标门阶段使用声明内参（`params={}`，`fx` 由 `fov_deg` 和图像
高度推出，`cx=536/2`），与 Stage 3b/3c 相同；**拟合残差阶段**才
使用当前拟合的 `fx_v/cx_v`。不得用待拟合参数定义门。

深度缓冲必须使用**全部参与几何的片元**（包括
`ind_metal_trim` 深色框架）来决定最近片元；这样蓝色侧壁被深色
框架遮住的部分不会被误判为蓝色。不得只对蓝色材质做并集投影后
再与观测比较，否则会把框架后的蓝面算进来。

### 3.3 与 Stage 3c 的区别

| 项 | Stage 3c | Stage 3d |
| --- | --- | --- |
| 预测几何 | AABB 六个面 | 资产 DAE 的细节网格 |
| 蓝色判定 | 面并集全部算蓝 | 仅 `si_metal_roof` 侧壁片元 |
| 遮挡 | 无 | 逐像素 z-buffer，深色框架遮挡蓝面 |
| 目标朝向 | yaw 0 | yaw -90，蓝色侧壁正对相机 |
| 观测 | 最大蓝色连通区 | 同左（不新增标注/不换颜色门） |
| 目标门 | 掩码 IoU ≥0.55 | 同左 |
| 残差 | 可见面轮廓四段弧 | 蓝色材质掩码轮廓四段弧 |

不是把 Stage 3c 的 AABB 面“改名”为材质面；预测几何、遮挡和
朝向都变了。Stage 3c 的 0.5537–0.5543 不得拿来给 Stage 3d 背书。

## 4. 每帧测量与目标门

### 4.1 观测掩码

- 对原始 RGB 用 `blue_mask`（hue 95–135、sat ≥120、val ≥30）；
- 取最大 8 连通块；面积 `<300 px` → `no_target`；
- **不做形态学开闭、不做孔洞填充、不做轮廓平滑**；
- 记录 `observed_area_px`、`observed_bbox`（仅审计）；
- 不使用旧帧的观测结果调整材质、阈值或朝向。

### 4.2 每帧 IoU

```
IoU = |observed_mask ∩ predicted_mask| / |observed_mask ∪ predicted_mask|
```

- 门限仍为 **0.55**；
- 这是网格/材质掩码 IoU，不是 Stage 3b 的包围框 IoU，也不是
  Stage 3c 的 AABB 可见面掩码 IoU；三者不可直接比较；
- 不满足 → 该帧拒绝并记录 `target_iou`、面积、IoU、材质统计；
- 不得调 0.55、不得按颜色/面积重挑帧、不得用旧帧补判。

### 4.3 目标可行性门（计数不变）

- 每姿态/视角至少 **2/3** 帧通过；
- 每视角至少 **6/8** 个姿态被接受；
- 每视角被接受帧的 IoU **中位 ≥0.55**；
- 每站至少 **24** 个目标帧；
- 全部满足 → 目标门 PASS；任一不满足 →
  **`UNKNOWN/target_not_usable`**，不进入拟合、不扩四站。

拒绝原因逐帧保留：`no_target`、`target_iou`、`invalid_visibility`、
`invalid_projection`、`invalid_predicted_area`、`invalid_mesh`、
`invalid_contour`、`insufficient_target_frames` 等。

## 5. 代表帧与残差

### 5.1 代表帧

与 Stage 3c 相同：

1. 通过帧的 `observed_area_px` 中位数 `A_med`；
2. 取 `|observed_area_px - A_med|` 最小的通过帧；
3. 平局按帧文件名典序；
4. 代表帧的相机位姿、深度、观测轮廓用于该姿态样本；
5. 深度仍取相机中心到 AABB 中心的欧氏距离。

### 5.2 观测/预测轮廓

- `C_obs`：代表帧原始最大蓝色连通块的外轮廓
  （`RETR_EXTERNAL`、`CHAIN_APPROX_NONE`，面积最大轮廓）；
- `C_pred`：代表帧 `predicted_mask` 的外轮廓，方法相同；
- 点数均须 ≥20，否则 `invalid_contour`；
- 用有符号面积统一轮廓方向。

### 5.3 四段弧与残差

与 Stage 3c 完全一致：

- 四个对角支撑点：`argmin(u+v)`、`argmin(v-u)`、`argmax(u+v)`、
  `argmax(v-u)`；互不相同，否则 `degenerate_supports`；
- 按轮廓索引排序，形成四条含端点弧；任一段点数 <5 →
  `degenerate_arc`；
- 每段对称 Chamfer：

```
d_op = median_{p in arc_obs} min_{q in C_pred} ||p-q||_2
d_po = median_{q in arc_pred} min_{p in C_obs} ||p-q||_2
r_k  = 0.5 * (d_op + d_po) * depth / fx
```

- 四条残差各乘 **0.5** 权重进入最小二乘；
- 无效样本贡献 **4 个固定 10 m 惩罚**（`TARGET_INVALID_M=10.0`，
  不乘 0.5），不静默丢弃；
- 目标残差仍不依赖 `gz_off`；`gz_off` 由地面线残差约束。

## 6. 拟合结构（不变）

- 每视角 `fx_v/cx_v` + 共享 `gz_off`，共 **9 参数**；
- 地面线残差沿用 Stage 2c（米制、每样本 1 个中位数）；
- 目标只进入训练，不进入留出验证；
- 站点/姿态/视角留出结构不变；
- `fx` ±5% 剖面仍包含目标残差；
- 单站可行性即使拟合诊断全部通过，也只判
  **`UNKNOWN/single_site_target_feasibility`**，不产生
  `CALIBRATED_STAGE3`；
- 四站确认仍按 `T16_CALIBRATION_STAGE3_PREREG_20261113.md`
  §3.2/§5.2 另行启动。

## 7. 采集设计

- 站点 S1；`noon_clear`；TOD 12:00；
- 4 视角：`front_main`、`front_narrow`、`cal_high`、`cal_low`；
- 8 姿态：站点 8/10/14/18/22/26 m × 横向 0 × yaw 0，
  加 18 m × 横向 ±2 m × yaw 0（去重后 8 个）；
- 每姿态每视角 3 帧：4 × 8 × 3 = **96 帧**；
- 目标：`--target-kind panel --target-asset modular_01_blue`
  `--target-yaw -90`；
- **全新 attempt**；单实例、帧清单 SHA-256、engine 清理、
  `EVIDENCE_READY` 等门禁沿用 Stage 2b/2c/3a/3b/3c；
- 天气读回若仍为 `None`，按既有边界记录为“未独立读回 clear”，
  不冒充已验证；
- 采集前必须确认无 BeamNG 进程；采集后必须 `engine_gone=true`、
  `ownership_verified=true`。

## 8. 判据与 verdict

数值门不变：

- 目标可行性：0.55、2/3、6/8、24 帧；
- 主拟合：留一站 4 折全部中位 ≤0.05 m、最大 ≤0.10 m；
  留一姿态 5 组全部中位 ≤0.05 m、最大 ≤0.10 m；每视角 ±5%
  `fx` 剖面 ≥2×；`fx` 极差 ≤5% 均值、`cx` ≤2 px、
  `gz` ≤0.05 m、无贴边；每站/视角 ≥8 姿态、≥16 线位样本；
  目标可行性门通过。

判定顺序：

1. 采集不 `EVIDENCE_READY` → `UNKNOWN`，不产生目标样本；
2. 网格/SHA 不匹配或目标门失败 →
   **`UNKNOWN/target_not_usable`**，不拟合、不扩四站；
3. 目标门通过但单站拟合任一主判据失败 → `NOT_IDENTIFIED`
   （贴边则 `NOT_IDENTIFIED/bound`）；
4. 单站拟合全部通过 → `UNKNOWN/single_site_target_feasibility`；
5. 只有另行预注册的四站确认全部通过，才允许
   `CALIBRATED_STAGE3`。

不得因为 Stage 3d 的掩码 IoU 比 Stage 3c 高，就把 Stage 3d 当成
“Stage 3c 修正后通过”；也不得把单站结果写成 `CALIBRATED`。

## 9. 预期与失败解释

- **目标门仍失败**：说明当前网格材质/深度缓冲仍不能代表蓝色
  可见面，或目标朝向仍不合适；按 `UNKNOWN/target_not_usable`
  记录，不放宽 0.55，不挑帧，不用旧帧补判。
- **目标门通过但拟合失败**：结论是“该靶面/该残差仍不足以识别
  内参”，不是“相机不可标定”；按判据判 `NOT_IDENTIFIED`。
- **单站全过**：只说明 S1 单站可行；必须另起四站确认。
- **网格读取失败/SHA 不符**：`UNKNOWN`，保留失败 attempt，
  不删除、不覆盖。
- **采集失败/遮挡/目标不可见**：`UNKNOWN`，保留证据。

## 10. 实现清单与代码边界

本文写定时**未实现**。实现必须先于 live，且不得改变本文的
材质定义、遮挡规则、朝向、门限或数据边界。预计改动：

- `scripts/m5_vertical_target.py`：
  - `PANEL_ASSETS` 增加 DAE 包内路径与 SHA；
  - `load_panel_mesh(asset)`：读取 `art_shapes.zip` 的 DAE，
    解析 `Mesh_3424-mesh`/`Mesh_3981-mesh` 的三角形、法向、
    材质；校验 SHA；
  - `rasterize_mesh_materials(...)`：逐像素 z-buffer 与材质缓冲；
  - `mesh_blue_mask(...)`：可见蓝色片元掩码。
- `scripts/m5_calibration_multiview_fit.py`：
  - `TARGET_MEASUREMENT_MESH = "mesh_material"`；
  - `_predicted_mesh_blue_mask`；
  - `_target_sample_mesh`（逐帧 IoU、代表帧、轮廓）；
  - `target_residuals` 的 mesh 分支；
  - `load_attempt`/`fit`/`_fx_profile`/`_analyze`/CLI 传播；
  - `target_fit` 记录 `measurement="mesh_material"`、
    `material="si_metal_roof-material"`。
- `scripts/m5_calibration_capture.py` / `scripts/m5_pairing_probe.py`：
  - 新增 `--target-yaw` / `--calibration-target-yaw`，写入 target
    dict 与场景；默认 0，Stage 3d 显式传 `-90`。
- `tests/test_vertical_target.py`：
  - 合成网格的材质分类、背面剔除、z-buffer 遮挡；
  - 蓝色侧壁/顶面区分；
  - DAE SHA 校验失败路径（使用临时 fixture，不读真实游戏）。
- `tests/test_calibration_live.py`：
  - mesh 目标门 2/3、6/8、24 帧；
  - 深度缓冲下深色框架遮挡蓝面；
  - 代表帧/四段弧/无效样本；
  - `load_attempt` mesh schema；
  - 目标 yaw 透传。

合成测试与 T16 regression 通过后才执行 live；live 前检查无
BeamNG 进程，live 后检查 engine 清理。

## 11. 边界

- 本文的“蓝色可见面”是**资产网格上的 `si_metal_roof` 侧壁
  片元**，不是 AABB 面，也不是人工标注/材质贴图颜色分类；
- 不新增人工标注，不解析纹理图，不使用旧帧调参；
- 仍是 `noon_clear` 单时段、静态靶面；鱼眼、`cal_roll`、R-5、
  标签、池、训练集、模型、门禁均不改变；
- 目标门/拟合失败均为有效证据，保留 attempt、帧清单和日志；
  不删除失败/隔离记录，不重写历史。

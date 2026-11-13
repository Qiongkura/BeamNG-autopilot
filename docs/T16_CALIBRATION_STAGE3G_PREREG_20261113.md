# T16 独立物理标定 Stage 3g 预注册：可加载自带 cube 的均匀蓝色靶面（2026-11-13）

> 状态：**预注册，先于实现/采集。** 本文写定时尚未执行 Stage 3g
> live；不得用 Stage 3a–3f 的帧做参数选择、门限调整或补判。
>
> 背景：Stage 3f 用 `art/shapes/material_preview/cube_1m.dae` +
> `instanceColor`，采集 `EVIDENCE_READY`，但 96/96 帧蓝色像素为 0，
> 渲染帧中看不到目标，目标门 `UNKNOWN/target_not_usable`。失败点
> 在“材质预览资产/实例色是否可渲染”，不是投影或门限。Stage 3g
> 只把形状换为 `art/shapes/common/s_BAT_test_cube.dae`（自带、
> 位于 common 的测试立方体），保持同一均匀靶面尺寸、实例蓝色、
> 目标门与全部数值门。

## 1. 数据边界

- 必须使用**全新 attempt**；Stage 3g 的目标门、拟合、`fx` 剖面
  和留出判定只使用该 attempt 的帧；
- 不得复用 Stage 3f `attempt__upryfe4`、Stage 3e
  `attempt_2vl46zu7`、Stage 3d `attempt_mz5n_pcx`、Stage 3c
  `attempt_54jon60x`、Stage 3b `attempt_72m_i6m1`、Stage 3a
  `attempt_0ttarst8` 或更早批次的帧；
- Stage 3g 允许一个**资产 smoke attempt**（1 姿态 × 4 视角 ×
  1 帧 = 4 帧），只用于确认立方体是否渲染、是否有蓝色连通区；
  smoke 帧不进入目标门、拟合、profile 或留出。若 smoke 失败，
  判 `UNKNOWN/target_not_usable`，不跑满 96 帧；
- 失败 attempt、帧清单、日志和诊断产物全部保留，不删除、
  不覆盖、不重导出。

## 2. 资产与几何

- 形状：`art/shapes/common/s_BAT_test_cube.dae`（BeamNG 自带）；
- DAE SHA-256：
  `6f4118f1cef183e7e3a4bc3900de777d16e0a44e8f95572f6ce527c753c2d0a6`；
- 几何：`geom-s_BAT_test_cube`，12 个三角面，材质
  `m_plaster_worn_01`；DAE 局部坐标 x/y ∈ [-1, 1]，z ∈ [0, 2]；
- 场景缩放：`scale=(1.6, 0.2, 1.3)`；
- 缩放后局部 AABB：
  min `(-1.6, -0.2, 0.0)` m，
  max `(1.6, 0.2, 2.6)` m；
- 颜色：`instanceColor="0 0 1 1"`、
  `useInstanceRenderData=true`（与 Stage 3f 相同的自带实例色机制）；
- 朝向：`target_yaw_deg=0`；正面为 3.2 m × 2.6 m 的平整矩形；
- 位置：`station_m=35`、`lateral_m=0`，底面置于地面。

> Stage 3f 的 `cube_1m.dae` 是材质预览资产；本阶段换到 `common`
> 下的测试立方体，只改变形状来源与缩放，不改变靶面尺寸、朝向、
> 实例色机制、观测或门限。

## 3. 观测定义

- 网格：读取 `geom-s_BAT_test_cube` 的 12 个三角面，按
  `scale=(1.6,0.2,1.3)` 缩放；材质 `m_plaster_worn_01` 视为靶面
  （渲染侧由实例色着色）；
- 所有面均可计入蓝色（`abs(world_normal_z) <= 1.0`）；
- 每帧由 `target_bbox` 的 8 角点恢复目标位姿，将缩放后的网格变换
  到世界坐标；按声明相机中心做背面剔除；
- 逐像素最近前向深度缓冲；最近片元为靶面材质时记为蓝色；
- 预测蓝色面积 `<300 px` → `invalid_predicted_area`；
- 网格缺失、SHA 不符、解析失败 → `invalid_mesh`；
- 观测仍为最大蓝色连通区；`<300 px` → `no_target`；
- 目标门仍为每帧 **IoU ≥0.55**；每姿态/视角 **2/3** 帧通过；
  每视角 **≥6/8** 个姿态；每站 **≥24** 帧目标样本。

## 4. 残差与拟合（不变）

- 代表帧：通过帧中观测蓝色面积最接近中位数的帧；
- 四段轮廓弧的对称 Chamfer 距离，按 `r*(depth/fx)` 转米；
- 目标残差权重仍为 0.5；无效样本仍按 4 × 10 m 固定惩罚；
- 九参数结构不变：每视角 `fx/cx` + 共享 `gz_off`；
- 主拟合、站点/姿态留出、`fx` ±5% 剖面、`fx` 极差 ≤5%、
  `cx` ≤2 px、`gz` ≤0.05 m、无贴边等判据全部不变；
- 单站可行性即使全部通过，也只判
  **`UNKNOWN/single_site_target_feasibility`**，不产生
  `CALIBRATED_STAGE3`；
- 四站确认必须另行预注册。

## 5. 采集设计

### 5.1 资产 smoke（不进入门/拟合）

- 1 姿态：18 m × 横向 0 × yaw 0；
- 4 视角 × 1 帧 = **4 帧**；全新 attempt；
- 通过条件（固定、不看 IoU）：至少 **3/4** 帧的最大蓝色连通区
  ≥300 px；否则判 `UNKNOWN/target_not_usable`，不跑满 96 帧；
- smoke 帧只用于资产可见性判断，不进入任何门/拟合/留出。

### 5.2 完整 S1

- 站点 S1；`noon_clear`；TOD 12:00；
- 4 视角：`front_main`、`front_narrow`、`cal_high`、`cal_low`；
- 8 姿态：站点 8/10/14/18/22/26 m × 横向 0 × yaw 0，
  加 18 m × 横向 ±2 m × yaw 0（去重后 8 个）；
- 每姿态每视角 3 帧：4 × 8 × 3 = **96 帧**；
- 目标：`--target-kind panel`
  `--target-asset uniform_blue_panel_v2 --target-yaw 0`；
- **全新 attempt**；单实例、帧清单 SHA-256、engine 清理、
  `EVIDENCE_READY` 等门禁沿用既有协议；
- 采集前确认无 BeamNG 进程；采集后必须 `engine_gone=true`、
  `ownership_verified=true`；
- 天气读回若仍为 `null`，记录为“未独立读回 clear”。

## 6. 判据与 verdict

数值门不变：

- 目标可行性：0.55、2/3、6/8、24 帧；
- 主拟合：留一站 4 折全部中位 ≤0.05 m、最大 ≤0.10 m；
  留一姿态 5 组全部中位 ≤0.05 m、最大 ≤0.10 m；每视角 ±5%
  `fx` 剖面 ≥2×；`fx` 极差 ≤5% 均值、`cx` ≤2 px、
  `gz` ≤0.05 m、无贴边；每站/视角 ≥8 姿态、≥16 线位样本；
  目标可行性门通过。

判定顺序：

1. smoke 不通过 → `UNKNOWN/target_not_usable`，不跑满 96 帧；
2. 完整采集不 `EVIDENCE_READY` → `UNKNOWN`；
3. 网格/SHA 不匹配或目标门失败 → **`UNKNOWN/target_not_usable`**，
   不拟合、不扩四站；
4. 目标门通过但单站拟合任一主判据失败 → `NOT_IDENTIFIED`
   （贴边则 `NOT_IDENTIFIED/bound`）；
5. 单站拟合全部通过 → `UNKNOWN/single_site_target_feasibility`；
6. 只有另行预注册的四站确认全部通过，才允许
   `CALIBRATED_STAGE3`。

不得因为靶面是“为标定构造的”就称为计量级标定板；通过只说明
该均匀靶面/该批数据可行。

## 7. 失败解释

- **smoke 无蓝色连通区**：立方体仍未渲染或实例色未生效；按
  `UNKNOWN/target_not_usable` 记录。若 `s_BAT_test_cube` 仍不可见，
  说明“自带 cube + 实例蓝色”路径不可行，需要重新决定是否新增
  本地 DAE/材质（当前未授权）；
- **smoke 通过但完整目标门失败**：说明均匀立方体在该朝向/光照下
  仍不能与颜色观测达到 0.55；按 `UNKNOWN/target_not_usable` 记录；
- **目标门通过但拟合失败**：按 `NOT_IDENTIFIED`，不是“相机不可
  标定”；
- **单站全过**：只说明 S1 单站可行，必须另起四站确认。

## 8. 实现与代码边界

预计改动：

- `scripts/m5_vertical_target.py`：
  - `PANEL_ASSETS["uniform_blue_panel_v2"]`：shape、scale、min/max、
    DAE 包内路径/SHA、几何名、材质、实例色、法向上限；
- `scripts/m5_controlled_scenes.py`：沿用 Stage 3f 的 scale/
    instanceColor 传递，不需要新逻辑；
- `scripts/m5_calibration_multiview_fit.py`：沿用 Stage 3f 的
    网格元数据读取，不需要新逻辑；
- `tests/test_vertical_target.py`：新资产的 AABB/缩放断言。

若实现中发现需要改变本文的资产、缩放、朝向、观测或门限，必须
先改本文并说明理由；不得在 live 后修改。

## 9. 边界

- 形状与实例色均来自 BeamNG 自带资产/机制，不新增外部 DAE/材质，
  不是人工标注；
- 不新增人工标注，不解析纹理图，不使用旧帧调参；
- 仍是 `noon_clear` 单时段、静态靶面；鱼眼、`cal_roll`、R-5、
  标签、池、训练集、模型、门禁均不改变；
- 失败 attempt、smoke 帧和日志全部保留，不删除、不覆盖。

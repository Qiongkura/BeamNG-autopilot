# T16 独立物理标定 Stage 3j 预注册：自带实例色球体已知高度激励（2026-11-13）

> 状态：**预注册，先于 Stage 3j live。** 本文写定时尚未执行
> Stage 3j smoke/96 帧；不得用 Stage 3a–3i 的帧做参数选择、
> 门限调整或补判。

## 1. 背景

Stage 3i 已证明加载后 `setField('instanceColor', 0, '0 0 1 1')`
能让 `s_BAT_test_cube` 正常生成、缩放和定位，但对象呈深灰色：
`m_plaster_worn_01` 的材质 JSON 没有 `"instanceDiffuse": true`，
不消费实例色。Stage 3j 改用 BeamNG 自带、材质带
`instanceDiffuse` 的低多边形测试球
`art/shapes/common/s_test_sphere_oct.dae`（材质
`m_arrow_floating`），仍用加载后实例色把它染蓝。

球体的轮廓与朝向无关，且 DAE 自带已知半径；只要实例色生效，
它就是一个独立的已知高度几何激励，不依赖平面靶面的朝向或
背光面选择。

## 2. 数据边界

- 必须使用**全新 attempt**；Stage 3j 的 smoke、目标门、拟合、
  `fx` 剖面和留出判定只使用该阶段的帧；
- 不得复用 Stage 3a–3i 的任何帧做参数选择、门限调整或补判；
- 允许一个 **smoke attempt**（1 姿态 × 4 视角 × 1 帧 = 4 帧），
  只用于确认球体是否渲染、实例蓝色是否可见；smoke 帧不进入
  目标门、拟合、profile 或留出；
- smoke 失败 → `UNKNOWN/target_not_usable`，不跑满 96 帧；
- 失败 attempt、帧清单、日志和诊断产物全部保留，不删除、
  不覆盖、不重导出。

## 3. 资产与几何

- 资产名：`uniform_blue_sphere_v1`；
- 形状：`art/shapes/common/s_test_sphere_oct.dae`（BeamNG 自带）；
- DAE SHA-256：
  `e6a94cd15fd05e2940e68301f3cad0d777b260bbba832fd17241d67854ed6561`；
- 几何：`geom-s_test_sphere_oct`，48 个三角面，材质
  `m_arrow_floating`（材质定义含 `"instanceDiffuse": true`）；
- DAE 单位：厘米（`<unit meter="0.01">`），局部半径 50 cm；
  网格读取先乘 0.01，再乘场景缩放；
- 场景缩放：`scale=(2.6, 2.6, 2.6)`；
- 缩放后局部 AABB：
  min `(-1.3, -1.3, -1.3)` m，
  max `(1.3, 1.3, 1.3)` m（直径 2.6 m）；
- 朝向：`target_yaw_deg=0`（球体无朝向敏感性）；
- 位置：`station_m=35`、`lateral_m=0`，球底按 `panel_pose`
  置于地面，球心在地面上 1.3 m；
- **创建时不传** `instanceColor`/`useInstanceRenderData`；
- 场景加载后执行：
  `obj.useInstanceRenderData = true;`
  `obj:setField('instanceColor', 0, '0 0 1 1')`。

## 4. 观测定义

- 网格：读取 `geom-s_test_sphere_oct` 的 48 个三角面，按
  DAE 单位 0.01 与 `scale=(2.6,2.6,2.6)` 缩放到米；
- 材质 `m_arrow_floating` 视为靶面；所有面均可计入蓝色
  （`abs(world_normal_z) <= 1.0`）；
- 每帧由 `target_bbox` 的 8 角点恢复目标位姿，将缩放后的网格
  变换到世界坐标；按声明相机中心做背面剔除；
- 逐像素最近前向深度缓冲；最近片元为靶面材质时记为蓝色；
- 预测蓝色面积 `<300 px` → `invalid_predicted_area`；
- 网格缺失、SHA 不符、解析失败 → `invalid_mesh`；
- 观测仍为最大蓝色连通区；`<300 px` → `no_target`；
- 目标门仍为每帧 **IoU ≥0.55**；每姿态/视角 **2/3** 帧通过；
  每视角 **≥6/8** 个姿态；每站 **≥24** 帧目标样本。

> 球体是目标几何，不是“计量级标定球”；通过只说明该球体/该批
> 数据可行。

## 5. 采集设计

### 5.1 资产 smoke（不进入门/拟合）

- 1 姿态：18 m × 横向 0 × yaw 0；
- 4 视角 × 1 帧 = **4 帧**；全新 attempt；
- 通过条件（固定、不看 IoU）：至少 **3/4** 帧的最大蓝色连通区
  ≥300 px；否则判 `UNKNOWN/target_not_usable`，不跑满 96 帧；
- 必须记录 `calibration_target_post_load.applied=true` 且
  Lua 返回 `ok`；`missing`/错误/未记录均按 `UNKNOWN`；
- smoke 帧只用于可见性判断，不进入任何门/拟合/留出。

### 5.2 完整 S1（仅当 smoke 通过）

- 站点 S1；`noon_clear`；TOD 12:00；
- 4 视角：`front_main`、`front_narrow`、`cal_high`、`cal_low`；
- 8 姿态：站点 8/10/14/18/22/26 m × 横向 0 × yaw 0，
  加 18 m × 横向 ±2 m × yaw 0（去重后 8 个）；
- 每姿态每视角 3 帧：4 × 8 × 3 = **96 帧**；
- 目标：`--target-kind panel`
  `--target-asset uniform_blue_sphere_v1 --target-yaw 0`；
- **全新 attempt**；单实例、帧清单 SHA-256、engine 清理、
  `EVIDENCE_READY` 等门禁沿用既有协议；
- 采集前确认无 BeamNG 进程；采集后必须 `engine_gone=true`、
  `ownership_verified=true`；
- 天气读回若仍为 `null`，记录为“未独立读回 clear”；
- 完整采集必须同样记录
  `calibration_target_post_load.applied=true` 且 Lua 返回 `ok`。

## 6. 判据与 verdict

数值门不变：

- 目标可行性：0.55、2/3、6/8、24 帧；
- 主拟合：留一站 4 折全部中位 ≤0.05 m、最大 ≤0.10 m；
  留一姿态 5 组全部中位 ≤0.05 m、最大 ≤0.10 m；每视角 ±5%
  `fx` 剖面 ≥2×；`fx` 极差 ≤5% 均值、`cx` ≤2 px、
  `gz` ≤0.05 m、无贴边；每站/视角 ≥8 姿态、≥16 线位样本；
  目标可行性门通过。

判定顺序：

1. 后置实例色未应用/Lua 非 `ok` → `UNKNOWN`；
2. smoke 不通过 → `UNKNOWN/target_not_usable`，不跑满 96 帧；
3. 完整采集不 `EVIDENCE_READY` → `UNKNOWN`；
4. 网格/SHA 不匹配或目标门失败 → **`UNKNOWN/target_not_usable`**，
   不拟合、不扩四站；
5. 目标门通过但单站拟合任一主判据失败 → `NOT_IDENTIFIED`
   （贴边则 `NOT_IDENTIFIED/bound`）；
6. 单站拟合全部通过 → `UNKNOWN/single_site_target_feasibility`；
7. 只有另行预注册的四站确认全部通过，才允许
   `CALIBRATED_STAGE3`。

## 7. 失败解释

- **球体可见但非蓝色**：`m_arrow_floating` 的实例色仍被纹理/
  emissive 路径覆盖；按 `UNKNOWN/target_not_usable` 记录，
  停止“自带资产 + 实例色”路径；
- **球体不可见**：该几何/材质在场景中不可渲染；按
  `UNKNOWN/target_not_usable` 记录；
- **smoke 通过但完整目标门失败**：球体的高光/发光/透明
  可能让颜色观测偏离预测，按 `UNKNOWN/target_not_usable`
  记录，不降 0.55；
- **目标门通过但拟合失败**：按 `NOT_IDENTIFIED`，不是“相机
  不可标定”；
- **单站全过**：只说明 S1 单站可行，必须另起四站确认。

## 8. 实现与代码边界

已实现（预注册后、live 前）：

- `scripts/m5_vertical_target.py`：
  - `PANEL_ASSETS["uniform_blue_sphere_v1"]`；
  - `load_panel_mesh` 读取 DAE `<unit meter=...>` 并先乘单位、
    再乘场景缩放，记录 `unit_meter`；
- `scripts/m5_controlled_scenes.py`、`scripts/m5_pairing_probe.py`：
  沿用 Stage 3i 的后置实例色接线，不需要新逻辑；
- `tests/test_vertical_target.py`：球体 AABB/单位换算断言。

若 live 前发现需要改变本文的资产、缩放、姿态、观测或判据，
必须先改本文并说明理由；不得在 live 后修改。

## 9. 边界

- 形状与实例色均来自 BeamNG 自带资产/机制，不新增外部 DAE/
  材质，不是人工标注；
- 不新增人工标注，不解析纹理图，不使用旧帧调参；
- 仍是 `noon_clear` 单时段、静态球体；鱼眼、`cal_roll`、R-5、
  标签、池、训练集、模型、门禁均不改变；
- 失败 attempt、smoke 帧和日志全部保留，不删除、不覆盖。

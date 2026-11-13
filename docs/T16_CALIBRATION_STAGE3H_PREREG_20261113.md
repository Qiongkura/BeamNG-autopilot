# T16 独立物理标定 Stage 3h 预注册：实例色归因 smoke（2026-11-13）

> 状态：**预注册，先于实现/采集。** 本文写定时尚未执行 Stage 3h
> live；不得用 Stage 3a–3g 的帧做参数选择、门限调整或补判。

## 1. 要回答的问题

Stage 3g 的 `s_BAT_test_cube` 4 帧 smoke 中 4/4 帧蓝色像素为 0，
预测框内也看不到立方体，判 `UNKNOWN/target_not_usable`。Stage 3f
的 `cube_1m` 同样 96/96 帧无蓝色像素。两次失败同时引入了两个
新因素：

1. 非单位 `scale`；
2. `instanceColor="0 0 1 1"` + `useInstanceRenderData=true`。

Stage 3d/3e 的 `modular_01_blue`（单位缩放、资产自带蓝色材质、
**没有**实例色）在同一场景、同一姿态、同一光照下 96/96 帧可见。
Stage 3h 只在这个**已知可见**的资产上增加实例色选项，其他全部
保持不变，用来判断实例色路径本身是否会让 TSStatic 不可见。

## 2. 数据边界

- 必须使用**全新 attempt**；只跑 1 姿态 × 4 视角 × 1 帧 = 4 帧；
- 不得复用 Stage 3a–3g 的任何帧做可见性、参数或门限判断；
- 本阶段只做**可见性归因**，帧不进入目标门、拟合、profile 或
  留出；不跑 96 帧；
- 失败 attempt、帧清单、日志和诊断产物全部保留，不删除、
  不覆盖、不重导出。

## 3. 资产与几何

- 形状：`art/shapes/objects/modular_container/modular_01_blue.dae`
  （BeamNG 自带；与 Stage 3d/3e 同一 DAE）；
- DAE SHA-256：
  `62cb911e2209027e4133c85af4a4268e9d105a23a7e056cb0a9730ca04e562ff`；
- 几何：`Mesh_3424-mesh`、`Mesh_3981-mesh`；
- 局部 AABB（未缩放）：
  min `(-1.670008, -1.281938, -0.07112306)`，
  max `(1.670004, 1.282496, 2.650644)`；
- 缩放：**不设置**（默认 `(1,1,1)`）；
- 颜色：`instanceColor="0 0 1 1"`、
  `useInstanceRenderData=true`；
- 朝向：`target_yaw_deg=0`；
- 位置：`station_m=35`、`lateral_m=0`，底面按既有
  `panel_pose` 置于地面。

与 Stage 3d/3e 的差异只有实例色两项；形状、缩放、朝向、位置、
站点、光照、视角和观测全部相同。

## 4. 观测与判据

- 观测仍为 `blue_mask` 的最大蓝色连通区；
- smoke 通过条件（固定、不看 IoU）：至少 **3/4** 帧的最大蓝色
  连通区 ≥300 px；
- 通过只说明“实例色选项没有破坏这个已知可见资产”，不说明
  立方体/缩放可行；
- 不通过说明“实例色/`useInstanceRenderData` 在当前 TSStatic
  场景创建路径下不可用”，不得再把它当作蓝色靶面的着色手段；
- 本阶段不设 0.55、2/3、6/8、24 帧目标门，也不做拟合；这些
  门只在后续完整采集阶段适用。

## 5. 采集设计

- 站点 S1；`noon_clear`；TOD 12:00；
- 4 视角：`front_main`、`front_narrow`、`cal_high`、`cal_low`；
- 1 姿态：站点 18 m × 横向 0 × yaw 0；
- 每姿态每视角 1 帧：4 帧；**全新 attempt**；
- 目标：`--target-kind panel`
  `--target-asset modular_01_blue_instance --target-yaw 0`；
- 采集前确认无 BeamNG 进程；采集后必须 `engine_gone=true`、
  `ownership_verified=true`；
- 天气读回若仍为 `null`，记录为“未独立读回 clear”。

## 6. 判定顺序

1. 采集不完整/哈希不符 → `UNKNOWN`；
2. 至少 3/4 帧蓝色连通区 ≥300 px → 记录
   **`INSTANCE_COLOR_VISIBLE`**（仅归因结论，不是标定结论）；
3. 否则 → 记录 **`INSTANCE_COLOR_NOT_VISIBLE`**，并判
   `UNKNOWN/target_not_usable`；
4. 两种结果都不产生 `CALIBRATED_STAGE3`，不扩四站，不改
   R-5/标签/池/训练集。

## 7. 结果解释

- **通过**：实例色路径在已知可见资产上可用；Stage 3f/3g 的
  失败更可能来自立方体资产本身或其非单位缩放。下一步应另立
  预注册，先测 `s_BAT_test_cube` 在**单位缩放 + 实例色**下的
  可见性，再决定是否使用均匀缩放；
- **不通过**：同一形状/缩放/姿态下仅增加实例色就不可见，
  说明实例色/`useInstanceRenderData` 与该 TSStatic 创建路径
  不兼容；“自带 cube + 实例蓝色”方案按当前接线不可行，应停止
  该路径，改为重新决定着色机制/资产（新增本地 DAE/材质当前
  未授权），或改用不依赖实例色的已知高度几何激励；
- 无论哪种结果，都不得把“smoke 可见”当成“目标门通过”。

## 8. 实现与代码边界

预计改动：

- `scripts/m5_vertical_target.py`：新增
  `PANEL_ASSETS["modular_01_blue_instance"]`，复制
  `modular_01_blue` 的形状/SHA/几何/AABB，仅增加
  `instance_color` 与 `use_instance_render_data`，不设置 scale；
- `scripts/m5_controlled_scenes.py`：沿用既有 scale/instanceColor
  传递，不需要新逻辑；
- `tests/test_vertical_target.py`：断言新资产与
  `modular_01_blue` 的几何一致、仅实例色字段不同，且 AABB 不变。

若实现中发现需要改变本文的资产、姿态、观测或判据，必须先改
本文并说明理由；不得在 live 后修改。

## 9. 边界

- 形状与实例色均来自 BeamNG 自带资产/机制，不新增外部 DAE/
  材质，不是人工标注；
- 不新增人工标注，不解析纹理图，不使用旧帧调参；
- 仍是 `noon_clear` 单时段、静态靶面；鱼眼、`cal_roll`、R-5、
  标签、池、训练集、模型、门禁均不改变；
- 失败 attempt、smoke 帧和日志全部保留，不删除、不覆盖。

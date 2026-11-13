# T16 独立物理标定 Stage 3i 预注册：加载后设置实例色的均匀蓝色靶面（2026-11-13）

> 状态：**预注册，先于 Stage 3i live。** 本文写定时尚未执行
> Stage 3i smoke/96 帧；不得用 Stage 3a–3h 的帧做参数选择、
> 门限调整或补判。

## 1. 背景与要回答的问题

Stage 3h 把已知可见的 `modular_01_blue` 只加上
`instanceColor="0 0 1 1"` + `useInstanceRenderData=true` 的
**创建选项**，结果 4/4 帧蓝色像素为 0，预测框内也看不到对象。
同一资产、同一缩放、同一姿态/光照在 Stage 3d/3e 中 96/96 帧
可见，因此失败点是“把实例色放进 TSStatic 创建选项”，不是
资产或缩放。

游戏内既有代码（`assetBrowser.lua`、`trafficSignals.lua`）不是
在创建时传实例色，而是对象创建后：

```lua
obj.useInstanceRenderData = true
obj:setField('instanceColor', 0, '0 0 1 1')
```

Stage 3i 用同一顺序，在场景加载后对 `s_BAT_test_cube` 设置
实例蓝色，先做 4 帧 smoke，再决定是否跑满 96 帧。

## 2. 数据边界

- 必须使用**全新 attempt**；Stage 3i 的 smoke、目标门、拟合、
  `fx` 剖面和留出判定只使用该阶段的帧；
- 不得复用 Stage 3a–3h 的任何帧做参数选择、门限调整或补判；
- 允许一个 **smoke attempt**（1 姿态 × 4 视角 × 1 帧 = 4 帧），
  只用于确认加载后实例色是否产生可见蓝色目标；smoke 帧不进入
  目标门、拟合、profile 或留出；
- smoke 失败 → `UNKNOWN/target_not_usable`，不跑满 96 帧；
- 失败 attempt、帧清单、日志和诊断产物全部保留，不删除、
  不覆盖、不重导出。

## 3. 资产与几何

- 资产名：`uniform_blue_panel_v3`；
- 形状：`art/shapes/common/s_BAT_test_cube.dae`（BeamNG 自带）；
- DAE SHA-256：
  `6f4118f1cef183e7e3a4bc3900de777d16e0a44e8f95572f6ce527c753c2d0a6`；
- 几何：`geom-s_BAT_test_cube`，12 个三角面，材质
  `m_plaster_worn_01`；
- 场景缩放：`scale=(1.6, 0.2, 1.3)`；
- 缩放后局部 AABB：
  min `(-1.6, -0.2, 0.0)` m，
  max `(1.6, 0.2, 2.6)` m；
- 朝向：`target_yaw_deg=0`；
- 位置：`station_m=35`、`lateral_m=0`，底面置于地面；
- **创建时不传** `instanceColor`/`useInstanceRenderData`；
- 场景加载后执行：
  `obj.useInstanceRenderData = true;`
  `obj:setField('instanceColor', 0, '0 0 1 1')`。

> 与 Stage 3g 的唯一差异是实例色的设置时机/方式；形状、缩放、
> 尺寸、朝向、实例色值和全部门限均不变。

## 4. 观测定义

- 网格：读取 `geom-s_BAT_test_cube` 的 12 个三角面，按
  `scale=(1.6,0.2,1.3)` 缩放；材质 `m_plaster_worn_01` 视为靶面
  （渲染侧由加载后实例色着色）；
- 所有面均可计入蓝色（`abs(world_normal_z) <= 1.0`）；
- 每帧由 `target_bbox` 的 8 角点恢复目标位姿，将缩放后的网格
  变换到世界坐标；按声明相机中心做背面剔除；
- 逐像素最近前向深度缓冲；最近片元为靶面材质时记为蓝色；
- 预测蓝色面积 `<300 px` → `invalid_predicted_area`；
- 网格缺失、SHA 不符、解析失败 → `invalid_mesh`；
- 观测仍为最大蓝色连通区；`<300 px` → `no_target`；
- 目标门仍为每帧 **IoU ≥0.55**；每姿态/视角 **2/3** 帧通过；
  每视角 **≥6/8** 个姿态；每站 **≥24** 帧目标样本。

## 5. 采集设计

### 5.1 资产 smoke（不进入门/拟合）

- 1 姿态：18 m × 横向 0 × yaw 0；
- 4 视角 × 1 帧 = **4 帧**；全新 attempt；
- 通过条件（固定、不看 IoU）：至少 **3/4** 帧的最大蓝色连通区
  ≥300 px；否则判 `UNKNOWN/target_not_usable`，不跑满 96 帧；
- 必须记录 `calibration_target_post_load.applied=true` 且
  Lua 返回 `ok`；`missing`/错误/未记录均按 `UNKNOWN`，不得用
  “声明 bbox 存在”抵充；
- smoke 帧只用于可见性判断，不进入任何门/拟合/留出。

### 5.2 完整 S1（仅当 smoke 通过）

- 站点 S1；`noon_clear`；TOD 12:00；
- 4 视角：`front_main`、`front_narrow`、`cal_high`、`cal_low`；
- 8 姿态：站点 8/10/14/18/22/26 m × 横向 0 × yaw 0，
  加 18 m × 横向 ±2 m × yaw 0（去重后 8 个）；
- 每姿态每视角 3 帧：4 × 8 × 3 = **96 帧**；
- 目标：`--target-kind panel`
  `--target-asset uniform_blue_panel_v3 --target-yaw 0`；
- **全新 attempt**；单实例、帧清单 SHA-256、engine 清理、
  `EVIDENCE_READY` 等门禁沿用既有协议；
- 采集前确认无 BeamNG 进程；采集后必须 `engine_gone=true`、
  `ownership_verified=true`；
- 天气读回若仍为 `null`，记录为“未独立读回 clear”；
- 完整采集必须同样记录 `calibration_target_post_load.applied=true`
  且 Lua 返回 `ok`；否则判 `UNKNOWN`，不把帧当作有效标定证据。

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

不得因为靶面是“为标定构造的”就称为计量级标定板；通过只说明
该均匀靶面/该批数据可行。

## 7. 失败解释

- **后置设置找不到对象/返回非 `ok`**：场景对象名或加载时序与
  假设不符；按 `UNKNOWN` 记录，不跑 96 帧；
- **后置设置返回 `ok` 但 smoke 无蓝色连通区**：实例色机制在
  本场景仍不可用，或对象仍不可见；判
  `UNKNOWN/target_not_usable`，停止该路径；
- **smoke 通过但完整目标门失败**：均匀立方体在该朝向/光照下
  仍不能与颜色观测达到 0.55；按 `UNKNOWN/target_not_usable`
  记录；
- **目标门通过但拟合失败**：按 `NOT_IDENTIFIED`，不是“相机
  不可标定”；
- **单站全过**：只说明 S1 单站可行，必须另起四站确认。

## 8. 实现与代码边界

已实现（预注册后、live 前）：

- `scripts/m5_vertical_target.py`：
  `PANEL_ASSETS["uniform_blue_panel_v3"]`，与 v2 同形状/缩放/
  AABB/SHA/几何/材质，仅把实例色改为 `instance_color_post`/
  `use_instance_render_data_post`；
- `scripts/m5_controlled_scenes.py`：panel 分支把后置实例色写入
  `record["vehicles"]["cal_target"]["post_load"]`，并新增
  `panel_post_load_lua(record)`；
- `scripts/m5_pairing_probe.py`：场景加载、`scenario.start()`、
  `attach_vehicle` 之后执行后置 Lua，并把
  `calibration_target_post_load` 写入 `probe.json`；
- `tests/test_vertical_target.py`、
  `tests/test_controlled_scenes.py`：v3 资产/几何一致性与后置
  Lua 片段测试。

若 live 前发现需要改变本文的资产、缩放、姿态、观测或判据，
必须先改本文并说明理由；不得在 live 后修改。

## 9. 边界

- 形状与实例色均来自 BeamNG 自带资产/机制，不新增外部 DAE/
  材质，不是人工标注；
- 不新增人工标注，不解析纹理图，不使用旧帧调参；
- 仍是 `noon_clear` 单时段、静态靶面；鱼眼、`cal_roll`、R-5、
  标签、池、训练集、模型、门禁均不改变；
- 失败 attempt、smoke 帧和日志全部保留，不删除、不覆盖。

# T16 独立物理标定 Stage 3k 预注册：本地纯蓝靶面（2026-11-13）

> 状态：**预注册，先于 Stage 3k live。** 本文写定时尚未执行
> Stage 3k smoke/96 帧；不得用 Stage 3a–3j 的帧做参数选择、
> 门限调整或补判。
>
> 用户已于 2026-11-13 明确授权**新增本地 DAE/材质**作为标定
> 靶面（选项：授权新增本地 DAE/材质）。本阶段只新增一个最小
> 立方靶面 mod，不新增外部纹理/模型，不改游戏安装目录。

## 1. 背景与目标

Stage 3a–3j 已证明：

- 自带资产 + 创建期 `instanceColor` 会让 TSStatic 消失
  （Stage 3f/3g/3h）；
- 加载后 `setField('instanceColor')` 能让对象渲染，但
  `m_plaster_worn_01` 无 `instanceDiffuse`（灰，Stage 3i）；
- 带 `instanceDiffuse` 的 `m_arrow_floating` 球体仍被 emissive
  项覆盖为白色（Stage 3j）；
- 自带 `modular_01_blue` 的蓝色覆盖不足以稳定过 0.55
  （Stage 3c/3d/3e）。

Stage 3k 不再依赖实例色或自带材质：新建一个**本地最小 DAE +
纯蓝材质**的 3.2 m × 2.6 m 立方靶面，材质本身是均匀蓝色，
直接由场景 `shapeName` 加载。目标是把“目标是否可见/是否蓝色”
这个变量彻底固定，然后再检验目标门与九参数拟合。

## 2. 数据边界

- 必须使用**全新 attempt**；Stage 3k 的 smoke、目标门、拟合、
  `fx` 剖面和留出判定只使用该阶段的帧；
- 不得复用 Stage 3a–3j 的任何帧做参数选择、门限调整或补判；
- 允许一个 **smoke attempt**（1 姿态 × 4 视角 × 1 帧 = 4 帧），
  只用于确认本地靶面是否渲染、蓝色掩码是否可用；smoke 帧不
  进入目标门、拟合、profile 或留出；
- smoke 失败 → `UNKNOWN/target_not_usable`，不跑满 96 帧；
- 失败 attempt、帧清单、日志和诊断产物全部保留，不删除、
  不覆盖、不重导出。

## 3. 本地资产

### 3.1 mod 包

- 文件：`assets/calibration_target/m5_calibration_target.zip`；
- SHA-256：
  `f957f1b7210ac82971e6a030405aae3742a978d1bd9012158e88c41e58d41ef5`；
- 大小：1583 bytes；
- 包内文件：
  - `art/shapes/m5_calibration/panel.dae`
    （SHA-256 `3079263bd3a4f570af895d4e6ec2b69f2745ef22dcf1ee9c26cff4781005b32b`）；
  - `art/shapes/m5_calibration/main.materials.json`
    （SHA-256 `f9e95527512c29942e3618c1daf3e7527573f43e1610e212235a60801d01ac3a`）。

### 3.2 几何

- 局部坐标：x ∈ [-1.6, 1.6]，y ∈ [-0.2, 0.2]，z ∈ [0, 2.6]；
- 12 个三角面，外法向，材质 `m5_calibration_blue`；
- 单位：米；原点在底面中心；
- 场景缩放：`scale=(1.0, 1.0, 1.0)`；
- 朝向：`target_yaw_deg=0`；
- 位置：`station_m=35`、`lateral_m=0`，底面按 `panel_pose`
  置于地面。

### 3.3 材质

- `main.materials.json` 定义 `m5_calibration_blue`：
  - `class: Material`；
  - 第一 stage `baseColorFactor=[0.02, 0.08, 0.85, 1.0]`；
  - `metallicFactor=0.0`、`roughnessFactor=1.0`；
  - 不设置 `instanceDiffuse`/`instanceColor`，不依赖实例色；
- DAE 的 `<triangles material="m5_calibration_blue">` 与
  `<instance_material symbol="m5_calibration_blue">` 均指向该
  材质；
- 目标是**纯色蓝**，不是纹理/贴花/发光材质。

### 3.4 加载方式

- 采集前把 mod zip 复制到游戏当前 user 目录的
  `mods/m5_calibration_target.zip`：
  `C:\Users\Administrator\AppData\Local\BeamNG.drive\0.38\current\mods\`
  （以 `config.runtime_user()` 实际值为准）；
- 复制前核对源 SHA；目标已存在且 SHA 相同则复用；目标已存在
  但 SHA 不同则**失败**，不覆盖；
- 复制后再次核对 SHA，并把 `local_mod` 信息写入 attempt
  manifest 与 `attempt_result.json`；
- 不删除、不改写既有 mod；不修改游戏安装目录；
- 场景中的 `shapeName` 仍为
  `art/shapes/m5_calibration/panel.dae`，由 mod 提供；
- 客户端启动时 `loadDirRec("art/")` 早于 zip mod 挂载，材质文件
  在 VFS 中可见但不会自动注册；因此采集前由探针显式调用
  `loadJsonMaterialsFile`（见 §10）。mod 内文件与 SHA 不变。

## 4. 观测定义

- 网格：读取 `geom-m5_calibration_panel` 的 12 个三角面，按
  `scale=(1,1,1)` 变换；
- 材质 `m5_calibration_blue` 视为靶面；所有面均可计入蓝色
  （`abs(world_normal_z) <= 1.0`）；
- 每帧由 `target_bbox` 的 8 角点恢复目标位姿，将网格变换到
  世界坐标；按声明相机中心做背面剔除；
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
- 必须记录 `local_mod.staged=true` 且 SHA 一致；
- smoke 帧只用于可见性判断，不进入任何门/拟合/留出。

### 5.2 完整 S1（仅当 smoke 通过）

- 站点 S1；`noon_clear`；TOD 12:00；
- 4 视角：`front_main`、`front_narrow`、`cal_high`、`cal_low`；
- 8 姿态：站点 8/10/14/18/22/26 m × 横向 0 × yaw 0，
  加 18 m × 横向 ±2 m × yaw 0（去重后 8 个）；
- 每姿态每视角 3 帧：4 × 8 × 3 = **96 帧**；
- 目标：`--target-kind panel`
  `--target-asset local_blue_panel_v1 --target-yaw 0`；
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

1. `local_mod` 未 staged/SHA 不符 → `UNKNOWN`；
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
该本地靶面/该批数据可行。

## 7. 失败解释

- **smoke 无蓝色连通区**：本地 mod 未被游戏加载、材质未解析
  或对象不可见；按 `UNKNOWN/target_not_usable` 记录，检查
  `local_mod` 与场景加载，不跑 96 帧；
- **smoke 通过但完整目标门失败**：靶面在该朝向/光照下仍不能
  与颜色观测达到 0.55；按 `UNKNOWN/target_not_usable` 记录；
- **目标门通过但拟合失败**：按 `NOT_IDENTIFIED`，不是“相机
  不可标定”；
- **单站全过**：只说明 S1 单站可行，必须另起四站确认。

## 8. 实现与代码边界

预计改动：

- `scripts/m5_vertical_target.py`：
  - `PANEL_ASSETS["local_blue_panel_v1"]`；
  - `load_panel_mesh` 支持仓库相对 `mesh_zip`；
  - `ensure_local_mod(asset, user_dir)`：核对/复制/校验 mod zip；
- `scripts/m5_calibration_capture.py`：采集前调用
  `ensure_local_mod`，把 `local_mod` 写入 manifest/result；
- `tests/test_vertical_target.py`：本地资产 AABB/网格解析、
  repo 相对 zip、mod 复制/哈希不符拒绝；
- `tests/test_calibration_live.py`：capture 的 local_mod 接线
  （若可无引擎测试）。

若 live 前发现需要改变本文的资产、SHA、几何、材质、姿态、
观测或判据，必须先改本文并说明理由；不得在 live 后修改。

## 9. 边界

- 新增的是**一个最小本地 DAE + 纯色材质 mod**，已获用户授权；
  不新增外部下载资产，不修改游戏安装目录；
- mod 只包含标定靶面，不包含标签/训练数据/脚本；
- 不新增人工标注，不解析纹理图，不使用旧帧调参；
- 仍是 `noon_clear` 单时段、静态靶面；鱼眼、`cal_roll`、R-5、
  标签、池、训练集、模型、门禁均不改变；
- 失败 attempt、smoke 帧和日志全部保留，不删除、不覆盖。

## 10. 修正记录：材质未注册（live 后、复跑 smoke 前）

> 本节写于首次 smoke **之后**、任何 96 帧采集**之前**。资产 SHA、
> 几何、材质内容、姿态、观测定义和判据均**未改变**；只修正
> “材质文件何时注册”的加载顺序缺陷。

### 10.1 首次 smoke 事实

- attempt：`logs/m5_seg/calibration_live/attempt_l4i91kfn`；
- 4 帧采集、帧清单有效、`local_mod.staged=true` 且 SHA 一致；
- 按原判据：4/4 帧最大蓝色连通区为 **0**，smoke 不通过；
- 但预测框内**不是空的**：4 帧框内中位 RGB ≈ `[127, 12, 5]`
  （暗红），框外天空/路面正常；说明靶面已渲染，只是颜色不是蓝；
- `beamng.log` 对应行：
  `[NO-MATERIAL] Unable to find material mapping to:
  m5_calibration_blue in unknown`；
- 结论：失败点是 **mod 材质未注册**，不是“靶面不可见/不可用”。

### 10.2 运行时归因

在游戏主菜单（同一 mod 已 staged）用 Lua 查询：

- `FS:fileExists('/art/shapes/m5_calibration/main.materials.json')`
  → `true`；
- `FS:findFiles('art/', '*materials.json', -1, true, false)` 能找到
  该文件；
- 但 `scenetree.findObject('m5_calibration_blue')` → `nil`；
- 显式调用
  `loadJsonMaterialsFile('/art/shapes/m5_calibration/main.materials.json')`
  后，`scenetree.findObject('m5_calibration_blue')` → 非 `nil`。

原因是 `lua/ge/client/init.lua` 的 `loadDirRec("art/")` 在客户端
初始化时执行，早于 zip mod 挂载；文件在 VFS 里可见，但没有被
材质库注册。COLLADA 导入器随后找不到材质，退回使用 DAE 的
diffuse 颜色（通道顺序相反，呈暗红）。

### 10.3 修正（不改变资产/观测/判据）

- `scripts/m5_pairing_probe.py`：
  - 新增 `--calibration-target-materials`（VFS 路径）与
    `--calibration-target-material`（材质名）；
  - 在 `conn.load_scenario()` **之前**调用
    `loadJsonMaterialsFile(path)`，并检查
    `scenetree.findObject(material)`；
  - 结果写入 `probe.json` 的 `calibration_target_materials`
    （`required/applied/response/path/material`）；
- `scripts/m5_calibration_capture.py`：
  - 从 `PANEL_ASSETS[asset]["materials_vfs_path"]` 传入上述参数；
  - 把 `target_materials` 写入 `attempt_result.json`；
  - 若 `required=true` 且 `response != "ok"`，状态置 `UNKNOWN`；
- `scripts/m5_vertical_target.py`：`local_blue_panel_v1` 增加
  `materials_vfs_path`，指向
  `/art/shapes/m5_calibration/main.materials.json`；
- 测试覆盖：capture 命令携带材质参数、Lua 片段顺序、资产规格。

### 10.4 证据边界

- `attempt_l4i91kfn` 只作为“材质未注册”的诊断证据保留，**不进入**
  目标门、拟合、profile 或留出，也不据此调整任何阈值；
- 必须用**全新 attempt** 重跑 4 帧 smoke，通过条件仍为
  ≥3/4 帧最大蓝色连通区 ≥300 px；
- 若复跑 smoke 仍不通过，按 `UNKNOWN/target_not_usable` 记录，
  不跑 96 帧；若通过，才进入 §5.2 的 96 帧采集。

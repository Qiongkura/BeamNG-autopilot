# T16 开发方案剩余条目盘点（2026-11-13）

> 只读盘点，不训练/评测/改门禁/写池。目的：在 Stage 2c 失败后，
> 按证据选**最小下一步**，而不是继续堆同型数据或放宽判据。

## 1. 目标链与当前状态

开发方案的 P4 入口链是：

```
独立物理标定识别 → 真值链复核（R-5/残差协议）→ 数据资格化 → P4 训练/评测
```

第 1 步（独立物理标定）已于 Stage 3p 达成
`CALIBRATED_STAGE3/four_site_confirmation`（λ 修正观测四站
确认）；第 2 步（真值链复核 R-5）尚未开始。

| # | 条目 | 状态 | 证据 |
| --- | --- | --- | --- |
| 1 | 相机-渲染线位标定（离线） | 已执行，但 `fx/gz` 平坦脊；不能当独立识别 | `T16_CAMERA_RENDER_CALIBRATION_RESULT_20261112.md` |
| 2 | 独立物理标定 Stage 1 | `NOT_IDENTIFIED`（鱼眼/剖面） | `T16_CALIBRATION_LIVE_RESULT_20261112.md` |
| 3 | 独立物理标定 Stage 2 | `NOT_IDENTIFIED/site_holdout`（`cal_roll` +2 m） | `T16_CALIBRATION_STAGE2_RESULT_20261112.md` |
| 4 | 独立物理标定 Stage 2b | `NOT_IDENTIFIED/site_holdout`（`cal_low` +2 m 双峰） | `T16_CALIBRATION_STAGE2B_RESULT_20261113.md` |
| 5 | 独立物理标定 Stage 2c | `NOT_IDENTIFIED/site_holdout`（门修好双峰，剖面仍 <2×） | `T16_CALIBRATION_STAGE2C_RESULT_20261113.md` |
| 6 | R-5 右线偏移物理来源 | `UNKNOWN`；+0.8～+1.05 m 只是反投影值 | `T16_P4_ENTRY_ASSESSMENT_20261112.md` §3.1 |
| 7 | 残差协议 A/B/C | 未正式采用；协议未决前不得消费池 | 同上 §3.2 |
| 8 | 训练集预算 | 737/1080，差 **343 帧**；`training_qualified=false` | 同上 §2 |
| 9 | 迁移门 | 上次 P 折 +2.5pp < +5pp；结论是“需更强迁移信号” | 同上 §1 |
| 10 | 导出隔离/残差门口径 | 代码+测试已完成（`13f2bd3`），文档已补 | `T16_PROVING_EXPORT_ISOLATION_20261113.md` |
| 11 | 竖直标靶/已知高度 | Stage 3a 目标门失败；Stage 3b 静态靶面 IoU 门通过（0.632–0.638），但单站九参数 `NOT_IDENTIFIED/bound`；Stage 3c 可见面掩码 IoU 失败（`cal_low` 1/8、3 帧）；Stage 3d 网格材质在 `yaw=-90` 背光端面下 0/8、IoU 0.044–0.108；Stage 3e 受光朝向下 9 帧/4 姿态、IoU 中位 0.517–0.538；Stage 3f 均匀立方靶面 96/96 帧无蓝色像素（目标未渲染）；Stage 3g `s_BAT_test_cube` smoke 0/4 帧蓝色；Stage 3h 已知可见容器加创建期实例色即消失；Stage 3i 后置实例色使立方体可见但材质不消费颜色（灰）；Stage 3j `instanceDiffuse` 球体仍为白色 → 均为 `UNKNOWN/target_not_usable`，自带资产+实例色路径停止；Stage 3k 获授权新增本地纯蓝 DAE/材质，修正材质注册顺序后目标门 **PASS**（8/8 姿态、96/96 帧、IoU 中位 0.6517–0.6635），九参数单站拟合 `NOT_IDENTIFIED/view_holdout`（`cal_low` 中位 0.1174/最大 3.2809 m，`center` 0.1105/1.2295 m，±5% `fx` 剖面最大 1.079×）；Stage 3l 用目标尺寸/中心主约束、中心直线估计 `gz`，全新 S1 `attempt_plvrqvwt` 目标门 PASS（IoU 中位 0.6539–0.6629），宽/高残差 8/8 折过 0.05/0.10、±5% 剖面 2.24–5.97×、多起点与参数稳定性通过，但中心 u 残差 0/8 折中位过 0.05、最大 0.4066 m，判 `NOT_IDENTIFIED/target_holdout`；Stage 3m 按只读诊断在 10 参数模型加共享 `cam_dx_off`，全新 S1 `attempt_fpz2zh2p` 目标门 PASS（96/96 帧、IoU 0.6271–0.6866），8/8 折目标中位 0.0072–0.0219/最大 0.0404–0.0716 m、±5% 剖面 4.25–12.16×、`cam_dx_off=−0.3163 m` 折间极差 0.0087 m、多起点极差 0.0023 m，五类判据全过，判 `UNKNOWN/single_site_target_feasibility`（单站上限，未扩四站）；Stage 3n 四站确认已执行（S1/S2/S3/P 各 96 帧、10 参数联合 + 4 折 LOSO + 站间/折间稳定性），目标门 4/4 站 PASS（IoU 0.6263–0.6873），LOSO 中位 0.0130–0.0158 m、最大 3/4 站过 0.10；S3 `cal_low` 14 m 宽度 0.1162 m 超 0.10，判 `NOT_IDENTIFIED/site_holdout`；站间/折间参数稳定、±5% 剖面 3.986–8.050×、多起点与无贴边通过 | `T16_CALIBRATION_STAGE3K_RESULT_20261113.md`、`T16_CALIBRATION_STAGE3L_RESULT_20261113.md`、`T16_CALIBRATION_STAGE3M_RESULT_20261113.md`、`T16_CALIBRATION_STAGE3N_RESULT_20261113.md` |
| 12 | 鱼眼标定 | 未标定；120° 不是针孔 | Stage 1 |
| 13 | `cal_roll` | 未修复；Stage 2 后排除 | Stage 2 |
| 14 | P4 训练/评测 | 未进入 | P4 入口评估 |

## 2. 为什么不是“再补 343 帧”

- 数据量不是当前第一阻塞：即使补齐 1080 帧，`training_qualified`
  仍要求真值链收口；当前 R-5/残差协议未决，按 P1 约束不得消费池。
- 继续同型 `noon_clear` 地面线站点，已经被 Stage 1/2/2b/2c 证明
  不能识别 `fx`（±5% 剖面 1.2–1.6×），只会重复失败。
- 迁移门失败的原因被记录为“需要更强迁移信号，不是更多同质数据”；
  补数据不能替代这个结论。

## 3. 为什么不是先定残差协议

- 残差协议 A/B/C 的选择需要在真值对齐后重跑对照；当前右线偏移
  物理来源仍 `UNKNOWN`，先选协议会把未识别的偏差写进标签。
- 因此顺序仍是：先补独立几何激励，争取把 `fx/cx/gz` 识别出来；
  再复核 R-5/左线口径；再定协议；最后才是数据/训练。

## 4. 最小下一步：Stage 3 竖直标靶可行性探针

选择理由：

1. 现有失败共同点是**地面线只提供二维平面约束**，`fx` 与
   `gz/pitch` 退化成平坦脊；竖直目标提供独立的**高度/深度**观测。
2. 不需要改标签/门禁/池，也不需要消费最终集；只新增一个标定
   采集与拟合实验。
3. 可以先做**小规模可行性探针**（1 站、1 个已知目标、4 视角 ×
   8 姿态 × 3 帧 = 96 帧），确认目标能被稳定测量后再决定是否
   扩到四站；避免一上来又跑 576 帧。
4. 判据仍保持 0.05/0.10/2×/5%/2 px/0.05 m，不放宽。

预注册见 `T16_CALIBRATION_STAGE3_PREREG_20261113.md`。Stage 3a
S1 96 帧（`attempt_0ttarst8`）目标框 IoU 仅 0.292–0.396，判
`UNKNOWN/target_not_usable`。Stage 3b 改用静态蓝色靶面
（`modular_01_blue`，完整 AABB）并另立
`T16_CALIBRATION_STAGE3B_PREREG_20261113.md`：S1 96 帧
（`attempt_72m_i6m1`）目标门 **PASS**（IoU 中位 0.632–0.638，
96/96 目标帧），但九参数单站拟合因 `front_main`/`front_narrow`
的 `fx` 贴边判 **`NOT_IDENTIFIED/bound`**；未扩四站。见
`T16_CALIBRATION_STAGE3B_RESULT_20261113.md`。

结论：完整 AABB 的整框 IoU 已能过 0.55，但 AABB 四边与可见蓝色
表面的系统偏差仍主导拟合。Stage 3c 已按预注册实现并执行全新 S1
（`attempt_54jon60x`，96 帧 `EVIDENCE_READY`、96/96 目标可见）：
可见面掩码 IoU 仅 `cal_low` 1/8 姿态、3 帧通过（0.5537–0.5543），
其余视角 0/8，总可用目标帧 3/24，判 **`UNKNOWN/target_not_usable`**，
未进入拟合。诊断显示观测蓝区 89%–93% 落在预测可见面内，但预测
面积是观测的 1.6–1.7 倍：AABB 可见面包含深色框架/非蓝色部分，
蓝色涂装只覆盖约 60%。Stage 3b 的 0.632–0.638 是矩形面积比，
不能当作蓝面一致。0.55 未放宽，Stage 3a/3b 数据未复用。见
`T16_CALIBRATION_STAGE3C_RESULT_20261113.md`。

Stage 3d 已把观测改为**网格/材质上的蓝色可见面**（只投影
`si_metal_roof` 且侧壁法向的片元，逐像素深度遮挡），并执行全新
S1（`attempt_mz5n_pcx`，96 帧 `EVIDENCE_READY`、96/96 目标可见、
`target_yaw=-90`）。目标门仍失败：49 帧 IoU 0.044–0.108（中位
0.076），47 帧蓝色连通区 `<300 px`，每视角 0/8、总可用目标帧
0/24，判 **`UNKNOWN/target_not_usable`**，未拟合、未扩四站。
诊断显示网格预测轮廓与渲染容器端面重合，失败点是 `yaw=-90`
把背光波纹端面转向相机后，预注册 HSV 蓝色观测只捕捉到高光小块。
见 `T16_CALIBRATION_STAGE3D_RESULT_20261113.md`。

若继续，下一份预注册应保持网格蓝色材质观测与全部门限，把目标
朝向改回 Stage 3c 的受光侧面（`yaw=0`），并重新采集；不能复用
`attempt_mz5n_pcx` 或 `attempt_54jon60x` 调参，也不能降门。

Stage 3e 已按此执行（`attempt_2vl46zu7`，`target_yaw=0`，96 帧
`EVIDENCE_READY`）：96/96 帧都有蓝色连通区（无 `no_target`），
84 帧 IoU 0.486–0.566（中位 0.517–0.538），但仅 9 帧 / 4 个姿态
通过 0.55（`front_main` 3/8、`cal_low` 1/8、其余 0/8），总可用
目标帧 9/24，仍判 **`UNKNOWN/target_not_usable`**，未拟合、未扩
四站。预测蓝色面积系统性是观测的 1.25–1.42 倍：网格材质把波纹
暗部/被框架遮挡边缘也算作蓝面，颜色观测只覆盖较亮部分。同靶面
的朝向/阈值微调已到边界，继续只会变成对旧帧调参。见
`T16_CALIBRATION_STAGE3E_RESULT_20261113.md`。

若继续，需要更换**蓝色覆盖完整、表面均匀**的靶面（或独立的
已知高度几何激励），并另立预注册；不能复用任何既有 attempt 的
帧调参，也不能降 0.55 与 0.05/0.10/2×/5%/2 px/0.05 m。

Stage 3f 换用均匀蓝色立方靶面（`uniform_blue_panel_v1`，
`instanceColor="0 0 1 1"`）执行全新 S1（`attempt__upryfe4`，
96 帧 `EVIDENCE_READY`）：声明 `target_present=96/96`，但 96/96
帧无蓝色像素、渲染帧中看不到目标，判
**`UNKNOWN/target_not_usable`**；未拟合、未扩四站。证据表明
失败点在场景对象/资产渲染，不是投影或门限。见
`T16_CALIBRATION_STAGE3F_RESULT_20261113.md`。

Stage 3g 改用自带 `art/shapes/common/s_BAT_test_cube.dae`
（`uniform_blue_panel_v2`，同尺寸/实例色/朝向），先跑 4 帧资产
smoke：0/4 帧有蓝色连通区，预测框内也看不到立方体，按预注册
判 **`UNKNOWN/target_not_usable`**，不跑 96 帧、不拟合。该批
不能区分“非单位缩放”“实例色选项”与“资产朝向/剔除”三者；
继续需要新预注册，先在 smoke 层逐项隔离，或授权新增本地
DAE/材质（当前未授权）。见
`T16_CALIBRATION_STAGE3G_RESULT_20261113.md`。

Stage 3h 把已知可见的 `modular_01_blue` 只加上创建期
`instanceColor`/`useInstanceRenderData`（单位缩放），4/4 帧
蓝色像素为 0、对象消失，证明**创建期实例色选项**会让 TSStatic
不可见。Stage 3i 改为场景加载后
`obj.useInstanceRenderData=true; obj:setField('instanceColor',0,...)`：
立方体正常渲染、尺寸/位置正确，但材质 `m_plaster_worn_01` 没有
`instanceDiffuse`，仍是深灰色。Stage 3j 换用带
`instanceDiffuse` 的 `m_arrow_floating` 球体，球体可见但 emissive
项使其保持白色。三批均为 `UNKNOWN/target_not_usable`，未跑
96 帧、未拟合。见 `T16_CALIBRATION_STAGE3H_RESULT_20261113.md`、
`T16_CALIBRATION_STAGE3I_RESULT_20261113.md`、
`T16_CALIBRATION_STAGE3J_RESULT_20261113.md`。

**停止条件已触发**：自带资产 + 实例色在当前场景接线不能稳定
产生蓝色观测；继续换自带资产只会重复材质限制。Stage 3k 已按用户
授权新增本地纯蓝 DAE/材质：首次 smoke 暴露材质未注册（客户端
`loadDirRec("art/")` 早于 zip mod 挂载），修正为场景加载前显式
`loadJsonMaterialsFile` 后，smoke 4/4 帧蓝色、96 帧
`EVIDENCE_READY`、目标门 8/8 姿态全过。拟合仍判
`NOT_IDENTIFIED/view_holdout`：`cal_low` 留一视角中位 0.1174 m、
最大 3.2809 m，`center` 留一姿态 0.1105 m、最大 1.2295 m，
±5% `fx` 剖面最大 1.079×；失败点是近场/参数识别，不再是目标
不可用。0.55 与 0.05/0.10/2×/5%/2 px/0.05 m 均不放宽；下一步
必须另行预注册处理 `cal_low`/`lat_pos` 的 3.3 m 级残差与 `fx` 脊，
不能靠换靶面或复用旧帧。见
`T16_CALIBRATION_STAGE3K_RESULT_20261113.md`。

Stage 3l 按 Stage 3k 诊断改预注册为 **target-primary**：`fx/cx`
由目标宽/高/中心 u 约束，`gz_off` 只由 `front_main`、
`front_narrow`、`cal_high` 的中心直线位估计，`cal_low` 与 ±2 m
线位只作验证；全新 S1 `attempt_plvrqvwt` 96 帧
`EVIDENCE_READY`、目标门 8/8 姿态全过（IoU 中位
0.6539–0.6629）。拟合仍判 `NOT_IDENTIFIED/target_holdout`：
目标宽/高残差 8/8 折过 0.05/0.10（全体最大 0.0877/0.0752 m），
±5% `fx` 剖面 2.24–5.97×，三次多起点收敛到同一解，`fx` 相对
极差 ≤0.47%、`cx` 极差 ≤1.42 px、`gz` 极差 0.00979 m；但目标
中心 u 残差 0/8 折中位过 0.05 m、仅 2/8 折最大过 0.10 m，
最大 0.4066 m。失败点已从 `fx` 脊转移到**中心 u 的观测/模型
不一致**，不能事后删分量或调权重补判。见
`T16_CALIBRATION_STAGE3L_RESULT_20261113.md`。

Stage 3l 的只读诊断把中心 u 残差分解为 `a + b/depth`，四视角
`b/fx` 一致在 0.333–0.357 m，指向共享相机横向安装偏移；据此
预注册 Stage 3m，在 10 参数模型中加一个所有视角共享的
`cam_dx_off`。全新 S1 `attempt_fpz2zh2p` 96 帧
`EVIDENCE_READY`、目标门 96/96 帧 PASS（IoU 0.6271–0.6866）；
8/8 折目标中位 0.0072–0.0219 m、最大 0.0404–0.0716 m，
±5% `fx` 剖面 4.25–12.16×，`cam_dx_off=−0.3163 m`
（折间极差 0.0087 m、多起点极差 0.0023 m），`fx/cx/gz`
稳定且无贴边。五类判据全部通过，按预注册记为
**`UNKNOWN/single_site_target_feasibility`**（单站上限）；
不产生 `CALIBRATED_STAGE3`，四站确认须另行预注册。见
`T16_CALIBRATION_STAGE3M_RESULT_20261113.md`。

Stage 3n 四站确认已执行：S1/S2/S3/P 各一个全新 attempt、
每站 96 帧，四站联合 10 参数（每视角 `fx/cx` + 共享 `gz_off` +
共享 `cam_dx_off`），并做 4 折留一站点、每站独立拟合、
站间/折间稳定性、联合 `fx` 剖面和多起点。目标门 4/4 站 PASS
（IoU 0.6263–0.6873），LOSO 中位 0.0130–0.0158 m、最大
0.0667–0.1162 m；S3 `cal_low` 14 m 宽度 **0.1162 m > 0.10**，
判 **`NOT_IDENTIFIED/site_holdout`**；站间/折间参数稳定、
±5% 剖面 3.986–8.050×、多起点与无贴边通过；失败是单条
尾部残差，不是参数不稳。Stage 3n 只读诊断（2026-11-14）确认
失败机制是整数 bbox 跨站舍入噪声底（S3 与其他三站差 2 px =
0.119 m @18.4 m；0.10 m 门正好压在噪声底上），且 50% 连续
边缘观测不是 drop-in（会引入 pose-5 四站 −0.12 m 系统失败）；
据此冻结 Stage 3o 四站同协议复现预注册（判据逐字同 Stage 3n，
连续边缘只作诊断输出）。Stage 3o 已执行（2026-11-14，全新
`attempt_rrp0quhy`/`attempt_5w4pbc6f`/`attempt_4xu9cf2p`/
`attempt_s7tut0ly` 各 96 帧）：**失败格与 Stage 3n 逐格相同**
（S3 留出折 `cal_low` p2 宽度 0.1194 m，逐帧整数宽 S3 57/57/57
vs 其余三站 55/55/55，确定性复现），判
`NOT_IDENTIFIED/site_holdout`；其余判据（目标门、中位、
±5% 剖面 3.577–7.832×、站间/折间稳定性、多起点、无贴边）
全部通过。按冻结解释：**整数 bbox 跨站舍入噪声底绑定
0.10 m LOSO 最大门（两次独立批次证据）**；下一阶段 Stage 3p
必须预注册观测重设计（保持掩膜语义的逐行 θ*-matching 亚像素
边缘或显式模糊相关偏差模型），先在旧帧只读验证再上全新
batch；不删格、不改 0.10。Stage 3p 只读验证已执行（2026-11-14，
三候选 × 768 帧 + 两个旧 batch 完整重拟合）：**三候选全部
否决**——θ* 颜色模型（66% 语义一致）在两个 batch 重拟合
LOSO 0.0997–0.1241 m 失败且 `cam_dx_off` 漂移 −0.32/−0.33；
掩膜自锚定（768/768 语义一致）继承掩膜边界 ~1.7 px 真实跨站
闪烁；50% 物理边跨站稳定但与网格预测随距离脱钩（pose-5
四站 −0.12 m）。机理结论：失败主因是 HSV 阈值边界在抗锯齿
坡道上的真实跨站移动（~1.7 px），任何固定水平穿越都与几何边
随距离脱钩。**Stage 3p live 预注册不冻结、不申请采集**；
机理诊断确认宽度位移可用 `a + b·λ` 线性模型解释（斜率跨
batch 一致 −0.041…−0.076 m/px，λ 为 20–80% 坡道宽度）；
据此冻结 Stage 3p 观测（50% 边 + 按视角冻结 b 修正）并实现
`mesh_size_lambda`。**Stage 3p 全新四站 batch 已执行并判
`CALIBRATED_STAGE3/four_site_confirmation`**（2026-11-14，
S1/S2/S3/P 各 96 帧 `EVIDENCE_READY`；LOSO 4/4 折中位
0.0181–0.0207/最大 0.0600–0.0839 m；±5% 剖面最低 3.319×；
站间/折间参数稳定；无贴边）。这是 Stage 3 系列首次四站标定
确认。Stage 4a 真值链复核已执行（2026-11-14，全新无靶板
四站 384 帧 + 冻结 Stage 3p 相机）：渲染漆线相对声明两侧
对称外扩（左 +0.1 m、右 −0.3 m）、跨度比声明宽 +0.4 m、
四站逐站一致；右线非伪迹中位 0.30 m 超出冻结的
`constant_placement_offset` 0.20 上限，R-5 归类
**`unexplained`** → 下一步 DecalRoad 放置审计（只读）；
DecalRoad 放置审计确认偏移是每条线 DecalRoad 渲染自身属性
（放置=规格精确、双线交互被 P2 否决）；残差协议 Stage 4b
冻结为 **B′（标定相机+渲染参照，阈值不变）**，验证显示标注
偏差真实存在（保留率 56.25% 四站一致，p90 +0.24 m），处理该
偏差（修标注管线或按证据调门）需用户确认后进入池资格化预注册。
`training_qualified=false`、P4 未进入、参数未写入运行时。见
`T16_CALIBRATION_STAGE3P_PREREG_20261114.md`、
`T16_CALIBRATION_STAGE3P_VALIDATION_20261114.md`、
`T16_CALIBRATION_STAGE3P_RESULT_20261114.md`。见
`T16_CALIBRATION_STAGE3N_RESULT_20261113.md`、
`T16_CALIBRATION_STAGE3N_DIAGNOSTIC_20261114.md`、
`T16_CALIBRATION_STAGE3O_PREREG_20261114.md`、
`T16_CALIBRATION_STAGE3O_RESULT_20261114.md`、
`T16_CALIBRATION_STAGE3P_VALIDATION_20261114.md`。

## 5. 边界

- 本盘点不改变任何既有 verdict；Stage 1/2/2b/2c 的失败记录保留。
- `training_qualified=false`、P4 未进入、R-5 仍 `UNKNOWN`。
- 竖直标靶探针若失败，结论是“该目标/测量协议不可用”，不是
  “相机不可标定”；不得回头调阈值挑数据。

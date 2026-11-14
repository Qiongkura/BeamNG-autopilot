# T16 P4 入口评估：训练/评测为何尚未开始（2026-11-12）

> 状态：**P4 未进入**。本文只核对入口条件与阻塞项，不训练、不评测、
> 不写池、不改门禁/模型。P4 的定义沿用开发方案：数据资格化完成后，
> 才按预注册配方做训练与固定折评测。

## 1. 结论

P4 现在**不具备入口条件**。不是“还差一点数据”，而是三个前置条件
同时未满足：

1. **池未资格化**：训练集 737 帧 + P holdout 24 帧，低于 v2 预注册的
   1080 帧训练预算；`training_qualified=false`。
2. **真值链未收口**：相机-渲染对齐未完成独立标定。离线预注册实验
   （`T16_CAMERA_RENDER_CALIBRATION_RESULT_20261112.md`）按线位判据得到
   `CALIBRATED`，但事后检查显示 `fx/gz` 存在平坦参数脊（`fx=300–450`
   都能拟合同一批线位），且带消失点约束后残差回到 0.17–0.21 m 中位。
   Stage 1 live 独立标定（S1、3 视角、12 姿态、72 帧）已执行，按预注册
   判据 **`NOT_IDENTIFIED`**：鱼眼不是针孔，留一视角中位 0.27–1.14 m，
   `fx` 在 ±5% 剖面仅 1.40–1.63×（判据 ≥2×）。事后针孔子集
   （`front_main+front_narrow`）把 `fx` 约束到声明值 1% 内、姿态留出
   0.021–0.034 m，但 `cx`/`gz` 仍相关，且没有竖直标靶或跨站点留出。
   右线偏移的物理来源仍未识别，R-5 全矩阵仍 UNKNOWN；左线也有
   +0.16～+0.24 m 口径偏移。残差协议 A/B/C 未正式采用，按 P1 约束
   **协议未决前不得消费该池**。详见
   `T16_CAMERA_RENDER_CALIBRATION_DIAGNOSTIC_20261112.md`、
   `T16_CAMERA_RENDER_CALIBRATION_RESULT_20261112.md` 与
   `T16_CALIBRATION_LIVE_RESULT_20261112.md`。
3. **上次训练门未过**：P 折 +2.5pp < +5pp；且实验结论明确写到
   “要突破 +5pp 门，需要更强的迁移信号，不是更多同质数据”。

因此本轮不启动训练/评测，也不通过“再跑一次”掩盖入口条件缺失。

## 2. 数据盘点（只读）

| 项 | 数量 | 来源 |
| --- | ---: | --- |
| 全池 manifest | 78 格 / 2106 源帧 / **780 kept** | `logs/m5_seg/proving_pool/*/*/manifest.json` |
| v2 训练集 | **737** 帧 | `logs/m5_seg/trainset_t16v2/proving_v2` |
| P holdout | **24** 帧 | `logs/m5_seg/trainset_t16v2/holdout_p` |
| 40 格重导出批次 | 272 kept | `T16_PROVING_CAPTURE_STEP4_RESULT_20261112.md` |
| v2 预注册训练预算 | 1080 帧 | `T16_PROVING_CAPTURE_PREREG_V2_20261108.md` §1.4 |
| 差额 | **−343 帧** | 737 vs 1080 |

说明：

- 40 格的 272 帧是**重导出批次**口径，不是全池；全池还包含 S4–S9 的
  v2 五格数据（S4–S9 各 5 格，S1–S3 各 12 格，P 4 格）。
- v2 的实际训练集仍是 737 帧，step4 重导出后没有重新组装训练集；
  即使重新组装，也只是把 780 池中的增量并入，距离 1080 仍差约 300 帧。
- fog 在 S1–S3 共 324 源帧、**0 kept**；P3 live 同条件重采仍 **0/81**。
  继续用同条件 fog 补数据不会缩小差额。
- v2 产出率：dawn_clear 80.7%、noon_clear 81.5%、noon_rain 80.0%、
  night_clear 30.0%、dusk_clear 17.8%。新增站点若沿用五格矩阵，按
  57.5% 综合产出率估算，补 343 帧约需 **5 个新站**（约 675 源帧）。

## 3. 真值链阻塞（比数据量更根本）

### 3.1 右线反投影偏移（物理来源未识别）

A1 后续审计（`T16_PROVING_EXPORT_PILOT_BLOCKER_20261105.md` §2）曾用三个
平坦站点六个测量值拟合：

```
rendered_lat = -0.349 + 1.211 * node_lat   （三站残差 < 0.02 m）
```

但后续相机-渲染标定诊断
（`T16_CAMERA_RENDER_CALIBRATION_DIAGNOSTIC_20261112.md`）表明：

- 该仿射只用两个横向簇（左 +0.9、右 −2.7）拟合两个参数，残差小是
  拟合自由度的必然；角色常量模型（左 +0.2、右 +0.95）同样能解释；
- 右线在现有相机模型下的 +0.8～+1.05 m 是**反投影值**；换用同样能
  解释消失点的 `(fx, cx, ground_z)`，量级会显著变化；
- P2 live 对象分离仍证明“移除对侧线不改变本侧测量”，两线相互作用
  不被支持；但 −1.05 m 不能当作已识别的纯渲染偏移。

离线标定实验（`T16_CAMERA_RENDER_CALIBRATION_RESULT_20261112.md`）进一步
缩小了范围，但没有收口：

- 4 站留一验证下，3 参数 `(fx,cx,gz)` 把留出偏移压到
  0.003–0.011 m 中位，按预注册判据为 `CALIBRATED`；
- 但固定 `fx=300–450` 都能在补偿 `gz` 后得到 ≤0.023 m 残差，
  `fx` 不可识别；带消失点约束后残差回到 0.175–0.207 m 中位；
- 因此“纯相机内参误差”和“右线单独渲染偏移”都不被支持，二者的
  组合或外参/非针孔效应仍可能；R-5 仍 UNKNOWN。

Stage 1 live 独立标定（`T16_CALIBRATION_LIVE_RESULT_20261112.md`）
把范围进一步缩小，但仍未收口：

- 预注册三视角模型（含 120° 鱼眼）判 **`NOT_IDENTIFIED`**：鱼眼
  残差到 3.13 m、`fx` 贴边，留一视角中位 0.27–1.14 m；
- 事后针孔子集（`front_main+front_narrow`，非预注册）联合拟合中位
  0.021 m、最大 0.072 m，`fx` 落在声明值 1% 内（312.32 vs 316.29、
  635.50 vs 639.08），`gz=+0.314 m`；姿态留出中位 0.021–0.034 m；
  ±5% `fx` 剖面 1.40–1.63×、±10% 翻倍，脊明显变陡；
- 但 `cx` 仍比中心 +9/+15 px、`gz` 与 `fx/cx` 相关；没有竖直标靶、
  没有跨站点留出；预注册判据未通过，不能把“部分识别”当标定成功。
- 含义：`fx` 完全不可识别的结论被削弱，但 R-5 仍 UNKNOWN；在
  竖直目标/跨站点验证完成前，不能把偏移定为真值缺陷，也不能据此
  修标签/改门。Stage 2（4 站 × 4 视角）已执行，按预注册判
  **`NOT_IDENTIFIED/site_holdout`**（留一站中位 0.0704–0.0720 m、
  最大 2.56–2.58 m）。主因是 `cal_roll` +2 m 右线样本；排除后
  三视角留一站四折通过（中位 0.0151–0.0223 m、最大
  0.0437–0.0950 m），但留姿态最大 0.1039–0.1127 m、前视角 `fx`
  剖面 <2×，仍不通过。R-5 仍 UNKNOWN。见
  `T16_CALIBRATION_STAGE2_RESULT_20261112.md`。

### 3.2 左线口径偏移

三站反投影：左线 +0.16～+0.24 m（右/外为正）；C 中心线测量左线中位
**0.151 m**、线宽归一化 0.805。同样受相机模型不确定性影响，只能作为
相对诊断，不能直接当作通过或失败。

### 3.3 协议未决

P1 审计已量化：原像素门只保留 102/272，当前米制门保留 272/272；
两者在 5–25 m 带内不等价。C 只完成测量：左线中心线 0.151 m、
右线 0.490 m，雾天还有 PCA 线外推导致 `d_center < dmin` 的假象。
**C 不能直接立门**，因为中心线由同一批漆像素拟合，存在自证风险；
右线在 C 下 `inside_paint` 仅 0.88%。

结论：在真值链收口前，换任何残差门都只是把同一种错位换一种记法。
P1 的“协议未决前不得消费该池”仍然有效。

## 4. 上次训练门的事实

`T16_PROVING_EXPORT_PILOT_BLOCKER_20261105.md` §43：

| 指标 | 结果 |
| --- | --- |
| 原域（留出组） | 均值 +0.0pp、中位 −2.2pp、3/8 为正 |
| P 折（未见站） | 8/8 为正，中位 **+2.5pp** |
| 预注册门 | P 折 **+5pp** |
| 判定 | **未过**；`training_qualified=false` |

实验结论明确：proving 数据教的是可迁移纹理先验，但不足以对抗原域强
先验；**更多同质数据不是突破 +5pp 的主要杠杆**。这与“再采 5 个同型
站点就能过门”的假设冲突，必须在 P4 前先解决。

## 5. 决策

**P4 不进入**，保持：

- `training_qualified=false`；
- 默认门禁/阈值不变；
- 模型不训练、不评测、不晋级；
- `logs/m5_seg/seg_model/` 保持缺失（fail-closed）；
- 池不消费、不重导出、不重写历史证据。

## 6. 解阻顺序（建议）

1. **先完成独立物理标定（最高优先）**：离线预注册实验
   （`T16_CAMERA_RENDER_CALIBRATION_RESULT_20261112.md`）已经证明，
   仅用同型 `noon_clear` 站点无法识别 `fx/gz/cx`，且线位修正与消失点
   冲突。Stage 1 live 实验（`T16_CALIBRATION_LIVE_RESULT_20261112.md`）
   已执行并判 `NOT_IDENTIFIED`；针孔子集虽把 `fx` 约束到 ~1%、姿态
   留出通过，但 `cx/gz` 仍相关，鱼眼未标定、无竖直标靶/跨站点留出。
   Stage 2（4 站 × 12 姿态 × 4 视角，每站 96 帧）已执行，按预注册判
   **`NOT_IDENTIFIED/site_holdout`**：留一站中位 0.0704–0.0720 m、
   最大 2.56–2.58 m；主因是 `cal_roll` +2 m 右线测量。排除
   `cal_roll` 的三视角事后诊断让留一站四折通过（中位
   0.0151–0.0223 m、最大 0.0437–0.0950 m），但留姿态最大
   0.1039–0.1127 m、前视角 `fx` 剖面仅 1.16–1.52×，同判据下仍
   `NOT_IDENTIFIED`。Stage 2b（排除 `cal_roll`、新增 `cal_low`、
   4 站 × 576 帧）已执行：首采 `cal_low` 被车体遮挡，fail-closed 判
   `UNKNOWN/missing_roles:cal_low`；修正几何重采后按预注册判
   **`NOT_IDENTIFIED/site_holdout`**（留一站中位 0.0759–0.0879 m、
   最大 3.26–3.29 m）。主因仍是 +2 m 右线的近场双峰关联：
   `cal_low` p09–p11 近节点约 −2.3 m、远节点约 +2.7 m，四站一致；
   `cal_low` 全数据中位 0.2558 m、最大 3.2841 m，`fx` 剖面仅
   1.15–1.32×。见 `T16_CALIBRATION_STAGE2B_RESULT_20261113.md`。
   Stage 2c 已执行：先预注册“可见性/单峰性”测量门，再四站新采
   576 帧。门只拒绝 12 个 `cal_low` +2 m 右线双峰样本，3 m 级
   残差消失；但确认集仍判 **`NOT_IDENTIFIED/site_holdout`**
   （S3 留一站最大 0.1127 m、三组姿态最大 0.1015–0.1712 m、
   `cal_low`/`front_main`/`front_narrow` 的 `fx` 剖面
   1.23–1.51×）。见 `T16_CALIBRATION_STAGE2C_RESULT_20261113.md`。
   Stage 3（竖直目标）已完成场景/采集/拟合接线与合成测试；
   S1 96 帧可行性采集 `EVIDENCE_READY`、`target_present=96/96`，
   但完整 3D bbox 轮廓与蓝色车身掩码的 IoU 只有 0.292–0.396，
   0 个目标姿态通过预注册门，判
   **`UNKNOWN/target_not_usable`**；未扩四站、未进入拟合。见
   `T16_CALIBRATION_STAGE3_RESULT_20261113.md`。随后 Stage 3b 改用
   静态蓝色靶面（完整 AABB），S1 96 帧
   （`attempt_72m_i6m1`）目标门 **PASS**：8/8 姿态/视角、
   96/96 目标帧、IoU 中位 0.632–0.638；但九参数单站拟合因
   `front_main`/`front_narrow` 的 `fx` 贴边判
   **`NOT_IDENTIFIED/bound`**（目标边残差中位 0.1540 m），未扩
   四站。见 `T16_CALIBRATION_STAGE3B_RESULT_20261113.md`。Stage 3c
   把观测改为“只投影可见面”并执行全新 S1
   （`attempt_54jon60x`，96 帧 `EVIDENCE_READY`），但可见面掩码
   IoU 仅 `cal_low` 1/8 姿态、3 帧通过，判
   **`UNKNOWN/target_not_usable`**；诊断显示蓝色涂装只覆盖 AABB
   可见面约 60%，未进入拟合。见
   `T16_CALIBRATION_STAGE3C_RESULT_20261113.md`。Stage 3d 改用
   网格/材质蓝色可见面与逐像素深度遮挡，全新 S1
   （`attempt_mz5n_pcx`，96 帧 `EVIDENCE_READY`、`target_yaw=-90`）
   仍有 49 帧 IoU 0.044–0.108、47 帧无可用蓝色连通区，每视角
   0/8，判 **`UNKNOWN/target_not_usable`**；网格预测轮廓与渲染
   端面重合，失败点是背光端面上的颜色观测。Stage 3e 把朝向改回
   受光侧面（`attempt_2vl46zu7`，`target_yaw=0`，96 帧
   `EVIDENCE_READY`），96/96 帧有蓝色连通区，84 帧 IoU 中位
   0.517–0.538，但仅 9 帧/4 姿态过 0.55（`front_main` 3/8、
   `cal_low` 1/8），仍判 **`UNKNOWN/target_not_usable`**；预测
   面积系统性是观测的 1.25–1.42 倍。Stage 3f 换用均匀蓝色立方
   靶面（`attempt__upryfe4`，96 帧 `EVIDENCE_READY`）后 96/96 帧
   无蓝色像素、目标未渲染；Stage 3g 换用自带 `s_BAT_test_cube`
   并先做 4 帧 smoke，0/4 帧有蓝色连通区（预测框内也看不到
   立方体），按预注册不跑 96 帧。Stage 3h 把已知可见容器只加
   创建期实例色后对象消失；Stage 3i 改为加载后 `setField`，
   立方体可见但材质不消费实例色（灰）；Stage 3j 换带
   `instanceDiffuse` 的球体，仍为白色。五批均判
   **`UNKNOWN/target_not_usable`**，未拟合、未扩四站。Stage 3k
   经用户授权新增本地纯蓝 DAE/材质：首次 smoke 暴露材质未注册，
   修正注册顺序后 smoke 4/4 帧蓝色、96 帧 `EVIDENCE_READY`，目标门
   **PASS**（8/8 姿态/视角、IoU 中位 0.6517–0.6635）；但九参数
   单站拟合判 **`NOT_IDENTIFIED/view_holdout`**（`cal_low` 中位
   0.1174 m、最大 3.2809 m，`center` 0.1105/1.2295 m，±5% `fx`
   剖面最大 1.079×）。失败点已从“目标不可用”转到近场/参数识别，
   仍未拟合出可用参数、未扩四站。Stage 3l 改用目标尺寸/中心主
   约束、中心直线估计 `gz`：全新 96 帧 `attempt_plvrqvwt` 目标门
   PASS（IoU 中位 0.6539–0.6629），宽/高残差 8/8 折过 0.05/0.10、
   ±5% `fx` 剖面 2.24–5.97×、多起点与参数稳定性通过；但目标
   中心 u 残差 0/8 折中位过 0.05 m、最大 0.4066 m，判
   **`NOT_IDENTIFIED/target_holdout`**。失败点进一步收窄到中心 u
   的观测/模型不一致。Stage 3m 按只读诊断加入共享 `cam_dx_off`
   后，全新 96 帧 `attempt_fpz2zh2p` 目标门 PASS
   （IoU 0.6271–0.6866），8/8 折目标中位 0.0072–0.0219/最大
   0.0404–0.0716 m、±5% 剖面 4.25–12.16×、`cam_dx_off=−0.3163 m`
   折间极差 0.0087 m、多起点极差 0.0023 m，五类判据全过，判
   **`UNKNOWN/single_site_target_feasibility`**（单站上限）。这只是
   单站可识别，不是四站确认，也不是 `CALIBRATED_STAGE3`；R-5 仍
   UNKNOWN，仍未扩四站。0.55 与
   0.05/0.10/2×/5%/2 px/0.05 m 未放宽，Stage 3a–3m 帧未复用。
   Stage 3n 四站确认已执行（S1/S2/S3/P 各 96 帧、10 参数联合 +
   4 折 LOSO + 站间/折间稳定性）：目标门 4/4 站 PASS，LOSO 中位
   0.0130–0.0158 m，但 S3 `cal_low` 14 m 宽度 **0.1162 m > 0.10**，
   判 **`NOT_IDENTIFIED/site_holdout`**；站间/折间参数稳定、
   ±5% 剖面 3.986–8.050×、多起点与无贴边通过。失败是单条尾部
   残差，不是参数不稳；未删站/分量、未改 0.10，未产生
   `CALIBRATED_STAGE3`。Stage 3n 只读诊断确认失败机制是整数
   bbox 跨站舍入噪声底（2 px = 0.119 m @18.4 m），连续边缘
   观测不是 drop-in；Stage 3o 四站同协议复现已执行（2026-11-14，
   全新 4×96 帧）：**失败格与 Stage 3n 逐格相同**（S3 留出折
   `cal_low` p2 宽度 0.1194 m，逐帧整数宽 S3 57/57/57 vs 其余
   三站 55/55/55，确定性复现），判 `NOT_IDENTIFIED/site_holdout`；
   其余判据全部通过。按冻结解释：整数 bbox 跨站舍入噪声底绑定
   0.10 m LOSO 最大门（两次独立批次证据）；Stage 3p 观测重设计
   的只读验证已执行（2026-11-14，三候选 × 768 帧 + 两个旧 batch
   完整重拟合）：**三候选全部否决**（θ* 重拟合 LOSO
   0.0997–0.1241 m 失败且 dx 漂移；掩膜自锚定继承 ~1.7 px 真实
   阈值闪烁；50% 物理边与网格预测随距离脱钩）。机理诊断确认宽度位移可用 `a + b·λ` 解释（斜率跨 batch 一致）；
Stage 3p 冻结 λ 修正观测（50% 边 + 按视角 b）并实现
`mesh_size_lambda`。**Stage 3p 全新四站 batch 判
`CALIBRATED_STAGE3/four_site_confirmation`**（LOSO 4/4 折
0.0181–0.0207/0.0600–0.0839 m；剖面最低 3.319×；无贴边）。
真值链复核 Stage 4a 已执行（2026-11-14，冻结标定相机 +
全新无靶板四站 384 帧）：渲染漆线两侧对称外扩（左 +0.1、
右 −0.3 m）、跨度 +0.4 m、四站一致；右线中位 0.30 m 超出
冻结分类上限，R-5 = `unexplained` → 下一步 DecalRoad 放置
审计。`training_qualified=false`、P4 未进入、参数未写入
运行时。
   此步未完成前：

   - 右线偏移量级、C 残差、跨度/偏移阈值都只是模型相对量；
   - R-5 仍 UNKNOWN，不能修标签或改门。
2. **再复核真值链**：标定通过后重测左/右线偏移、跨度和 C 残差；
   若仍有稳定偏移，再查 DecalRoad 材质/纹理/放置，而不是先假定
   “渲染 bug”。
3. **再定残差协议**：真值对齐后重跑 A/B/C 对照，按预注册判据选择；
   不预先采用 C，也不因“C 看起来更合理”而降低证据要求。
4. **再补数据**：只有 1–3 完成后，才评估新增站点/时段。若目标仍是
   +5pp 迁移门，优先设计**多站点留出 + 域分层/域不变**实验，而不是
   单纯堆同型帧。
5. **最后才是 P4 训练/评测**：按 v2 §2–§3 冻结配方与判据执行；
   任何模型晋级仍需用户确认。

## 7. 需要用户授权的事项

| 事项 | 是否可离线 | 需要 |
| --- | --- | --- |
| 材质/纹理离线核对 | 是 | 无（只读） |
| 相机-渲染线位标定 | 是 | 已执行（预注册 + 结果） |
| 独立物理标定 Stage 1 | 否 | **已执行**（S1/3 视角/12 姿态/72 帧；`NOT_IDENTIFIED`） |
| 独立物理标定 Stage 2（cal_high/cal_roll/跨站点） | 否 | **已执行**（4 站 × 96 帧；`NOT_IDENTIFIED/site_holdout`；见结果文档） |
| 独立物理标定 Stage 2b（cal_low/排除 cal_roll） | 否 | **已执行**（4 站 × 576 帧；首采遮挡 `UNKNOWN`，重采 `NOT_IDENTIFIED/site_holdout`；见结果文档） |
| 独立物理标定 Stage 2c（近场测量门） | 否 | **已执行**（replay + 4 站 × 576 帧新采集；`NOT_IDENTIFIED/site_holdout`；见结果文档） |
| 独立物理标定 Stage 3（竖直目标） | 否 | **S1 可行性已执行**（96 帧 `EVIDENCE_READY`；目标 IoU 门失败 `UNKNOWN/target_not_usable`；未扩四站；见结果文档） |
| 独立物理标定 Stage 3b（静态蓝色靶面） | 否 | **S1 可行性已执行**（96 帧 `EVIDENCE_READY`；目标门 PASS，IoU 0.632–0.638；九参数 `NOT_IDENTIFIED/bound`；未扩四站） |
| 独立物理标定 Stage 3c（可见面轮廓） | 否 | **S1 可行性已执行**（`attempt_54jon60x`，96 帧 `EVIDENCE_READY`；仅 `cal_low` 1/8、3 帧 IoU 0.5537–0.5543；`UNKNOWN/target_not_usable`；未拟合/未扩四站） |
| 独立物理标定 Stage 3d（网格/材质蓝色可见面） | 否 | **S1 可行性已执行**（`attempt_mz5n_pcx`，96 帧 `EVIDENCE_READY`、`target_yaw=-90`；0/8 姿态、49 帧 IoU 0.044–0.108、47 帧无可用蓝区；`UNKNOWN/target_not_usable`；未拟合/未扩四站） |
| 独立物理标定 Stage 3e（受光朝向网格材质） | 否 | **S1 可行性已执行**（`attempt_2vl46zu7`，96 帧 `EVIDENCE_READY`、`target_yaw=0`；9 帧/4 姿态过 0.55，IoU 中位 0.517–0.538；`UNKNOWN/target_not_usable`；未拟合/未扩四站） |
| 独立物理标定 Stage 3f（均匀蓝色立方靶面） | 否 | **S1 可行性已执行**（`attempt__upryfe4`，96 帧 `EVIDENCE_READY`；96/96 帧无蓝色像素、目标未渲染；`UNKNOWN/target_not_usable`；未拟合/未扩四站） |
| 独立物理标定 Stage 3g（自带 `s_BAT_test_cube` smoke） | 否 | **smoke 已执行**（`attempt_r74j5mj1`，1 姿态×4 视角×1 帧；0/4 帧蓝色连通区，预测框内无立方体；`UNKNOWN/target_not_usable`；按预注册未跑 96 帧） |
| 独立物理标定 Stage 3h（创建期实例色归因） | 否 | **smoke 已执行**（`attempt_ueoxx7g_`；已知可见容器只加创建期实例色即消失，0/4 帧蓝色；`INSTANCE_COLOR_NOT_VISIBLE`/`UNKNOWN`；未跑 96 帧） |
| 独立物理标定 Stage 3i（加载后实例色） | 否 | **smoke 已执行**（`attempt_nrp0pt9m`；`applied=true`/`ok`，立方体可见但材质无 `instanceDiffuse`，呈灰色，0/4 帧蓝色；`UNKNOWN/target_not_usable`；未跑 96 帧） |
| 独立物理标定 Stage 3j（instanceDiffuse 球体） | 否 | **smoke 已执行**（`attempt_cyid7j1p`；球体可见但 emissive 致白色，0/4 帧蓝色；`UNKNOWN/target_not_usable`；未跑 96 帧） |
| 独立物理标定 Stage 3k（本地纯蓝靶面） | 否 | **已执行**（smoke `attempt_6xj9gfn7` 4/4 帧蓝色；96 帧 `attempt_qvlrff69` `EVIDENCE_READY`；目标门 PASS，IoU 0.6517–0.6635；九参数 `NOT_IDENTIFIED/view_holdout`；未扩四站） |
| 独立物理标定 Stage 3l（目标尺寸主约束） | 否 | **已执行**（96 帧 `attempt_plvrqvwt` `EVIDENCE_READY`；目标门 PASS，IoU 中位 0.6539–0.6629；宽/高 8/8 折过门、±5% 剖面 2.24–5.97×；中心 u 失败，`NOT_IDENTIFIED/target_holdout`；未扩四站） |
| 独立物理标定 Stage 3m（共享横向偏移） | 否 | **已执行**（96 帧 `attempt_fpz2zh2p` `EVIDENCE_READY`；目标门 PASS，IoU 0.6271–0.6866；8/8 折目标中位 ≤0.0219/最大 ≤0.0716 m、±5% 剖面 4.25–12.16×、`cam_dx_off=−0.3163 m` 折间极差 0.0087 m；`UNKNOWN/single_site_target_feasibility`；未扩四站） |
| 独立物理标定 Stage 3n（四站确认） | 否 | **已执行**（S1/S2/S3/P 各 96 帧 `EVIDENCE_READY`；目标门 4/4 站 PASS，IoU 0.6263–0.6873；LOSO 中位 0.0130–0.0158/最大 0.0667–0.1162 m；S3 `cal_low` 14 m 宽度 0.1162 m 超 0.10，`NOT_IDENTIFIED/site_holdout`；站间/折间稳定、±5% 剖面 3.986–8.050×） |
| 独立物理标定 Stage 3n 诊断（只读） | 是 | **已执行**（失败机制 = 整数 bbox 跨站舍入噪声底，2 px = 0.119 m @18.4 m；连续边缘观测跨站 ≤0.49 px 但非 drop-in；见 `T16_CALIBRATION_STAGE3N_DIAGNOSTIC_20261114.md`） |
| 独立物理标定 Stage 3o（四站复现） | 否 | **已执行**（全新 S1/S2/S3/P 各 96 帧 `EVIDENCE_READY`；失败格与 Stage 3n 逐格相同——S3 `cal_low` p2 宽度 0.1194 m，逐帧整数宽 S3 57/57/57 vs 其余 55/55/55；`NOT_IDENTIFIED/site_holdout`；其余判据全过；结论：整数 bbox 跨站舍入噪声底绑定 0.10 m 门，两次独立批次证据） |
| 独立物理标定 Stage 3p（观测重设计只读验证） | 是 | **已执行，三候选全部否决**（768 帧语义/跨站验证 + 两个旧 batch 完整重拟合：θ* 66% 语义一致但重拟合 LOSO 0.0997–0.1241 m 失败且 dx 漂移 −0.32/−0.33；掩膜自锚定 768/768 一致但继承 ~1.7 px 真实阈值闪烁；50% 物理边稳定但与网格预测随距离脱钩；Stage 3p live 预注册不冻结；见 `T16_CALIBRATION_STAGE3P_VALIDATION_20261114.md`） |
| 独立物理标定 Stage 3p 机理诊断 + λ 修正观测 | 是/否 | **已执行并冻结**（宽度位移 `a + b·λ` 跨 batch 斜率一致；`mesh_size_lambda` 已实现+测试；`T16_CALIBRATION_STAGE3P_PREREG_20261114.md`） |
| 独立物理标定 Stage 3p（四站确认） | 否 | **已执行，`CALIBRATED_STAGE3/four_site_confirmation`**（全新 S1/S2/S3/P 各 96 帧 `EVIDENCE_READY`；LOSO 4/4 折 0.0181–0.0207/0.0600–0.0839 m；剖面最低 3.319×；站间/折间稳定；见 `T16_CALIBRATION_STAGE3P_RESULT_20261114.md`；R-5 仍 UNKNOWN、P4 未进入、参数未写入运行时） |
| 真值链复核 Stage 4a（线偏移/跨度/C 残差） | 否 | **已执行**（全新无靶板四站 384 帧 + 冻结 Stage 3p 相机；渲染车道两侧对称外扩：左 +0.1/右 −0.3 m、跨度 +0.4 m、四站一致；右线中位 0.30 m 超冻结上限 → R-5 `unexplained` → 下一步 DecalRoad 放置审计；C 残差左 0.21/右 0.49 m 只记录；见 `T16_TRUTH_CHAIN_STAGE4A_RESULT_20261114.md`） |
| DecalRoad 放置审计 + 残差协议 Stage 4b | 是/否 | **审计已执行**（放置节点=规格精确；双线交互被 P2 否决；偏移是每条线 DecalRoad 渲染自身属性；`T16_DECAL_PLACEMENT_AUDIT_20261114.md`）；**协议 B′（标定相机+渲染参照）已预注册**（阈值不变 0.080/0.160/0.80；`T16_RESIDUAL_PROTOCOL_STAGE4B_PREREG_20261114.md`）；**验证已执行**（384 帧：保留率 56.25% 四站一致，失败集中 ±2 m 横向姿态的 coverage/corridor；标注偏差真实存在 p90 +0.24 m，如实记录未改阈值；`T16_RESIDUAL_PROTOCOL_STAGE4B_VALIDATION_20261114.md`） |
| 新增 5 站采集 | 否 | live 授权（约 5 小时） |
| 改残差门/池资格 | 否 | 新预注册 + 用户确认 |
| 训练/评测/模型晋级 | 部分 | 数据资格化 + 用户确认 |

本轮到此为止：P4 入口条件未满足，不用训练结果替代缺失的证据。

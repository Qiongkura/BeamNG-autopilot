# 虚实跨域（BeamNG + 任意真实道路照片）标线与路面感知系统：详尽设计方案与实验预注册

日期：2026-11-18  
状态：设计冻结与实施启动（遵守 `AGENTS.md` 与 `T16_CROSS_DOMAIN_LANE_DEVELOPMENT_PLAN.md` 全部工程与科学纪律）

---

## 1. 目标定位：工程落地、简历亮点与学术发表三位一体

### 1.1 解决的核心问题
现有 `beamng_autopilot/vision` 标线识别链路存在五项结构性瓶颈：
1. **小样本无预训练表征瓶颈**：`SegUNet`（~1.3M 参数）在 71 族 / 214 帧合成数据上从头训练，跨折宏平均停留在 `0.45` 平台期，且在白色标线上出现严重场景级二值塌陷（复本间 `sd = 0.166–0.218`）。
2. **硬编码 RGB/HSV 规则锁死模拟域**：`paint_appearance`（`mx >= 185`）、`yellow_line_mask`、`_classic_cv_line_masks`、`strip_soil_from_road` 强依赖 BeamNG 晴天色彩分布，导致试车场 12 格低光/雨雾条件 `10/12 FAIL`，在真实相机自动曝光（AE）、白平衡漂移（AWB）、树影、湿滑反光与车灯眩光下不可泛化。
3. **固定视角与单行扫描局限**：现有 `_row_core_points` 按水平图像行取 `median(x)`，且 `detect_lines` 强依赖全局世界位姿 `pos/heading` 与理想无畸变针孔模型，无法处理**任意拍摄角度的真实道路照片**（如手机斜拍、天桥俯视、竖屏构图、路口横向斑马线/停止线、急弯）。
4. **多源异构数据标注定义冲突（Definitional Disagreement）**：真实标线数据集（如 IEEE RLMD）精细标注 25 类路面漆画标志但不标注铺装路面；街景语义数据集（如 BDD100K）标注铺装路面与人行道/路缘但不标注标线；BeamNG 合成池中又有 14/71（19.7%）目录因未生成路面导致标线直接铺在草地上。朴素混训会把未标注前景当作负样本互相抹除。
5. **接口与配置隐患**：`Segmenter.predict()` 返回裸二元组 `(road, line)` 曾引发评测索引颠倒事故；20 余个 `BEAMNG_*` 环境变量散落在函数内部隐式读取。

### 1.2 学术与简历核心贡献点（CQ-RoadNet）
提出 **CQ-RoadNet（Channel-Qualified Multi-Task Road Perception Network）**：
1. **通道资格屏蔽多任务学习（Channel-Qualified Multi-Task Learning）**：将项目首创的真值资格审计推广至跨数据集多任务学习。每个样本携带显式通道凭证 `(q_road, q_line, q_subclass)`，未测量通道在损失与指标分母中严格置零屏蔽，首次实现 **BeamNG 引擎真值 + RLMD 细粒度标线真值 + BDD100K 铺装路缘真值** 的零冲突联合训练。
2. **可见标线证据、细粒度语义与方向场解耦**：共享预训练骨干 + 多尺度 FPN，同步输出铺装路面/路缘、可见标线掩码、7 类细粒度标线属性（白实/白虚/黄实/黄虚/斑马线停止线/箭头导流符号）及 `(\cos 2\theta, \sin 2\theta)` 倍角无向切线场，无需任何手工 RGB/HSV 阈值门，即可在 `0°–360°` 任意拍摄视角下完成实例级折线矢量化，并将横向斑马线/停止线与纵向车道边界干净分离。
3. **零标定 2D 识别与含畸变自车系 3D 投影分层契约**：
   - **Layer 1（必选，零标定）**：面向任意真实道路照片输出实例折线、属性、路面轮廓与校准不确定度（显式 `UNKNOWN` 掩码）；
   - **Layer 2（可选，有标定）**：支持畸变参数 `(k1..k3, p1, p2)` 的自车局部系 `(x_fwd, y_left)` 反投影、在线消失点（VP）动态俯仰/偏航补偿，以及基于像素雅可比传递的逐点米制不确定度截断，并无缝桥接回 BeamNG 驾驶栈。

---

## 2. 模块与目录架构设计（同仓解耦）

新增顶层独立感知包 `road_perception/`（与 `beamng_autopilot_tech/` 同级，符合 `scripts/check_commit_scope.py` 单模块边界规则，内部**零 `beamngpy` / `fsd_drive` 依赖**，零 `print`，零宽泛 `except Exception`）：

```
road_perception/
├── __init__.py          # 公共导出契约
├── contracts.py         # RoadPerceptionConfig, SampleQualification, MarkingInstance, RoadPerceptionOutput
├── camera.py            # CalibratedCamera(含畸变K/D), 自车系反投影, 雅可比米制不确定度, 在线消失点估计
├── model.py             # CQRoadNet: ConvNeXt-Tiny / ResNet34 预训练骨干 + FPN + 四任务头(Road/Line/Subclass/Tangent2θ)
├── losses.py            # ChannelQualifiedRoadLoss: 通道屏蔽 CE + Tversky + soft-clDice + 倍角切线余弦损失
├── vectorizer.py        # 任意角度骨架图构建、交点解耦、2θ 切向连续追踪与 RDP 折线矢量化
├── augmentations.py     # 任意视角透视变换、横竖屏随机裁剪、色温/阴影/眩光/低光噪声跨域增强
├── datasets.py          # BeamNGAdapter(自动隔离14个无路面目录的road监督 + 分层切分), RLMDAdapter, BDD100KAdapter
├── recognizer.py        # RoadRecognizer(保长宽比推理/FP16/TTA/不确定度门/四联学术可视化/ONNX导出)
└── beamng_bridge.py     # BeamNGRoadBridge: 转译为现有 LaneMarking 与兼容 Segmenter 接口，零侵入回哺 BeamNG
```

配套 CLI、评测与交互演示入口（位于 `scripts/`）：
- `scripts/fetch_real_road_bench.py`：并发拉取并校验开源真实数据集（IEEE RLMD MIT 许可 + BDD100K 研究许可子集）至 `data/real_datasets/`（由 `.gitignore` 忽略，绝不触碰 `logs/` 与 `weights/`）。
- `scripts/train_road_perception.py`：可复现多臂训练器（支持 `sim_only`、`real_only`、`joint_cq` 三组消融臂）。
- `scripts/eval_cross_domain.py`：跨域统一评测矩阵（对比旧版 `SegUNet v28_ssl` 与新版各臂在真实任意照片、任意角度旋转压力测试、BeamNG 留出集 71/57 分层口径、BeamNG 低光/雨雾条件帧上的表现）。
- `scripts/recognize_road.py`：面向任意道路照片 / 目录 / 视频的独立命令行工具。
- `scripts/road_perception_studio.py`：基于 FastAPI 的本地交互式网页工作台（拖拽任意道路照片实时对比识别、实例折线检视、不确定度可视化）。

---

## 3. 统一类别与通道资格契约（Taxonomy & Qualification Contract）

### 3.1 路面头（`road_logits`，3 类）
| ID | 名称 | 语义定义 |
| :---: | --- | --- |
| 0 | `background` | 天空、车辆、建筑、植被、路外非通行背景 |
| 1 | `paved_road` | 可行驶铺装路面（沥青、水泥道路主体） |
| 2 | `curb_or_sidewalk` | 路缘石、人行道、物理隔离带边缘（不可驶入但提供道路物理边界） |

### 3.2 可见标线二值头（`line_logits`，2 类）
| ID | 名称 | 语义定义 |
| :---: | --- | --- |
| 0 | `non_line` | 非标线区域 |
| 1 | `visible_marking` | 图像中真实可见的道路漆画标线像素（不含被车辆完全遮挡的脑补区域） |

### 3.3 细粒度标线属性头（`subclass_logits`，7 类）
| ID | 名称 | 对应 RLMD / BeamNG 映射 | 是否可作纵向车道边界 (`is_lane_boundary`) |
| :---: | --- | --- | :---: |
| 0 | `none` | 背景或非标线 | `False` |
| 1 | `solid_white` | RLMD `SSW(4), SDW(7)`；BeamNG 连续白线 | `True` |
| 2 | `dashed_white` | RLMD `DSW(9)`；BeamNG 虚白线 | `True` |
| 3 | `solid_yellow` | RLMD `SSY(5), SDY(8)`；BeamNG 连续黄线 | `True` |
| 4 | `dashed_yellow` | RLMD `DSY(10)`；BeamNG 虚黄线 | `True` |
| 5 | `crosswalk_or_stop` | RLMD `CW(2), SL(3), BJ(1)`；BeamNG `ZEBRA` | `False`（横向交通标志，严禁当纵向车道线配对） |
| 6 | `arrow_or_symbol` | RLMD `11..24, SSR(6)`（导向箭头、导流线、地面图标等） | `False` |

### 3.4 数据源通道资格表（杜绝假负例污染）
| 数据源 | `q_road` | `q_line` | `q_subclass` | 依据 |
| --- | :---: | :---: | :---: | --- |
| BeamNG 有铺装目录（57 个） | `measured` | `measured` | `measured` | 引擎标注含路面与标线，RGB `R-B` 区分白/黄且间隔带像素标 ignore |
| BeamNG 无铺装草地目录（14 个） | `unknown`（屏蔽） | `measured` | `measured` | 遵循 `T16_NO_ROAD_SURFACE_PREREG`，草地不进路面监督，保留标线监督 |
| RLMD 真实道路标线集 | `unknown`（屏蔽） | `measured` | `measured` | 人工精标 25 类标线，未标路面（`id=0` 含大量真实沥青路面） |
| BDD100K 真实街景分割集 | `measured` | `unknown`（屏蔽） | `unknown`（屏蔽） | 人工精标 `road(0)` 与 `sidewalk(1)`，未标路面上的漆线 |

---

## 4. 预注册实验与验收协议（Pre-Registration）

在启动训练前冻结以下四组对比实验与判据：

### 4.1 对比模型臂
1. **`Legacy-SegUNet`**：仓库现有最高水位单模型 `logs/m5_seg/seg_model_v28_sslC/best.pt`（在 C 折留出集及真实图像上未见过目标样本，测试其带默认后处理与 raw argmax 的表现）。
2. **`CQ-SimOnly`**：`CQRoadNet (resnet34 预训练)` 仅在 BeamNG C 折训练集训练（隔离“预训练骨干 + 新架构”的单独贡献）。
3. **`CQ-RealOnly`**：`CQRoadNet (resnet34 预训练)` 仅在真实数据集（RLMD train + BDD100K train）训练（测量 Real-to-Sim 零样本迁移能力）。
4. **`CQ-Joint`（主模型）**：`CQRoadNet (resnet34 预训练)` 在真实数据集 + BeamNG C 折训练集上通过通道资格屏蔽联合训练。

### 4.2 冻结评测集（严格训练外留出）
- **真实域留出集 `Real-Holdout`**：RLMD 独立测试划分（含白天、阴影、夜间、路口、多车道、斜向构图）+ BDD100K 独立 `val` 子集（评测真实路面与路缘 IoU）。
- **任意视角压力测试集 `Real-ArbitraryView`**：对 `Real-Holdout` 施加 `±18°` 随机滚转/透视倾角与 `9:16` 竖屏裁剪，检验非车载固定视角鲁棒性。
- **游戏域留出集 `Sim-FoldC`**：BeamNG 冻结 C 折留出集（50 个目录 / 150 帧，涵盖 east + west + italy，按预注册同时报告全留出集与剔除无路面坏目录后的有路面子集）。
- **游戏域极端光照/雨雾集 `Sim-Conditions`**：`proving_conditions_recheck_final_20261112` 中的黎明/雨/雾实采帧（检验低照度“0 标线”死锁是否解除）。

### 4.3 验收硬门槛
1. **工程纪律门**：`pytest` 新增及关联单元测试 100% 通过；`scripts/m5_debt_meter.py --check` 零新增债务；不修改任何既有 `logs/`、`weights/` 或用户未提交改动。
2. **真实域突破门**：`CQ-Joint` 在 `Real-Holdout` 上的标线 IoU 相比 `Legacy-SegUNet` 提升 `>= +25.0 pp`，在 `BDD100K-val` 路面 IoU `>= 0.80`，且在 `Real-ArbitraryView` 视角扰动下退化 `< 8.0 pp`。
3. **游戏域双向增益门**：`CQ-Joint` 在 `Sim-FoldC` 留出集上的标线 IoU 显著优于 `Legacy-SegUNet`（`0.4136`），白色标线不发生整段塌陷，且在黎明/雨/雾帧上恢复有效标线检出。
4. **交付完整性门**：提供可一键运行的单图 CLI（`recognize_road.py`）、ONNX 导出验证与本地交互式网页 Demo。

---

## 5. V2 架构升级：针对手机竖屏夜拍与复杂城市街景的系统级根治方案

首版（V1 `ResNet-34`）在真实手机 `9:16` 竖屏电瓶车夜间街拍实测中暴露出四项严重工程缺陷：
1. **路外强边缘大面积虚警**：RLMD 以白天高速/干道行车记录仪为主，而 V1 中 BDD100K 的 `q_line=False` 全局屏蔽了所有像素，导致模型在训练期从未见过「夜间发光窗户、路灯杆、背光树枝、店招霓虹、车把/后视镜 = 非标线（`line=0`）」的硬负样本监督；
2. **缺少物理路面包含门控**：路面头已正确排除上半幅建筑与树冠，但标线头未受可行驶面拓扑约束，允许路外伪激活直接进入矢量化；
3. **高召回偏置损失（`pos_weight=3.0, Tversky β=0.7`）**：放大了夜间快门运动模糊导致的湿滑沥青纵向反光拖影误检；
4. **全局主轴切片矢量化跨空地拉弦**：V1 对 `>= 400 px` 的连通域使用全局 PCA 主轴切片，将 L 形黄线框与分叉标线直接连成横跨空路面的对角折线，并叠加了密集重叠的文字标签。

### V2 五维根治方案
1. **位置编码无关街景预训练骨干 `SegFormer-B2`**：引入 Cityscapes 预训练 `SegFormer MiT-B2`（Mix-FFN 无固定分辨率位置编码插值失真）配合 `1/2` 分辨率边缘细节跳连，并采用 `1:1` 等比例无拉伸裁剪（`448×448`），彻底消除 `9:16` 手机竖屏几何压扁。
2. **像素级选择性通道资格与夜间全景数据扩充**：
   - 新增 MIT 许可 **`Comma10K`**（`260` 训练 + `60` 留出验证，约 `50%` 真实夜间/眩光场景，同时标注路面 `#402020`、标线 `#ff0000`、路外不可行驶背景 `#808060` 及自车车头/支架遮挡 `#cc00ff`）；
   - 升级 **`BDD100K` 硬负例解码**：仅将未标油漆的 `road(0)` 与 `sidewalk(1)` 置为 `IGNORE_INDEX`，而将物理上绝不可能是地面标线的 `building/wall/fence/pole/traffic light/vegetation/sky/rider/vehicle (train_id 2..18)` 显式监督为 `line=0, subclass=0`；
   - 扩充 `RLMD` 至 `650` 训练对 + `100` 验证对，并在光度增强中加入方向性快门运动模糊与高压钠灯暖黄偏色。
3. **OHEM 难负例挖掘损失**：引入前 `20%` 最难像素在线难例挖掘（OHEM CE）+ 精确率优先 `Tversky(α=0.55, β=0.45)` + 无标线帧显式假阳性压制项。
4. **物理路面包含门控（Road-Surface Containment Gate）**：对预测铺装路面执行内部空洞闭合与 `1.2%` 窄带膨胀，剔除落在路面包络外的树木、灯杆、窗户、招牌与电瓶车后视镜伪连通域。
5. **Zhang-Suen 保拓扑去阶梯细化 + Rutovitz 交叉数拆交点 + 掩码内验证 RDP 矢量化**：彻底废除 PCA 全局拉弦，先做两阶段安全 L-elbow 去阶梯细化，按交叉数 `CN >= 3` 拆解 T/X 分叉点后沿 8 邻域逐像素追踪，且仅当候选弦上内点全部位于预测漆面掩码内时才允许简化合并，数学上 `100%` 杜绝跨空路面拉弦。

---

## 6. V3 全向闭环扩展：虚线串联、实时师生蒸馏 (`CQ-Fast-KD`) 与 BeamNG FSD 原生桥接

为同时满足「任意街拍/视频流产品化（方向 A）」、「BeamNG 高频实时闭环驾驶（方向 B）」与「多随机种子严谨学术发表（方向 C）」，新增四项核心机制：
1. **连通笔划多数投票 + 共线虚线拓扑串联（`group_dashed_lane_segments`）**：纵向标线先按完整连通笔划提取骨架再由概率加权多数投票定类（消除雾/夜局部光影导致的单线中途黄/白跳变碎裂），并将同车道满足切向夹角 `<= 22°` 与双向法向残差约束的离散虚线段自动串联为整条车道曲线。
2. **原生分辨率极速解码与跨模态师生知识蒸馏（`CQ-Fast-KD`）**：将像素门控与拓扑矢量化前移至网络原生推理尺度，并冻结 `SegFormer-B2` 教师指导轻量 `ResNet-18` 学生（`3` 独立随机种子 `s42, s43, s44`），在未标注通道（如 RLMD 路面、BDD100K 标线）上提供全像素软伪标协同监督，将静默单帧 `p50` 压至 `~15.6 ms`（`> 62 FPS`）。
3. **原生 HydraNet 语义头 `CQRoadSemanticHead` 与实车闭环入口 `m5_cq_fsd_drive.py`**：折线加密重采样 + 同侧近邻合并无缝喂入 `painted_line_lane_center`（入道放置解锁）与 `pair_lane_markings`（双侧/单侧车道配对）及 `LaneTopologyHead`（实线禁越/虚线可变道）。
4. **完整英文学术手稿**：见 `docs/paper/paper_cq_roadnet.md`。

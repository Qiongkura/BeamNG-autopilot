# 虚实跨域道路标线与路面感知系统（CQ-RoadNet）AI 接力开发全景转接指南

> **文档性质**：本文档为接替开发本仓库的 AI 助手（如 Claude、GPT-4o、DeepSeek 等）或新研发人员编写的系统级技术交接文档。  
> **核心原则**：**实事求是、直面缺陷、规范严明、开箱即用**。不夸大模型能力，详细剖析真实失败样例成因，明确仓内代码边界与纪律红线。

---

## 1. 项目全貌与定位 (Project Overview)

本项目位于代码仓库根目录 `I:\projects\beamng-autopilot`。当前代码库实现了**“双核同仓、虚实双向赋能”**的架构演进：

```
                +--------------------------------------------------------+
                |           I:\projects\beamng-autopilot                 |
                +--------------------------------------------------------+
                               /                          \
                              /                            \
       [核 1: 独立跨域感知底座]                  [核 2: BeamNG.tech 闭环自动驾驶]
       road_perception/                          beamng_autopilot/
       * 纯 PyTorch 实现，零模拟器依赖            * 基于 BeamNGpy 与真传感器
       * 面向任意角度实拍、手机竖拍、雨夜          * 纯感知横向基准 (PLC)，禁止中线偏移
       * 输出：路面掩码 + 7 类标线矢量折线         * FSD 全栈规划控制与决策
                              \                            /
                               \                          /
                         +--------------------------------------+
                         | road_perception/beamng_bridge.py     |
                         | 双向转换桥：标线折线 -> BeamNG 控制器  |
                         +--------------------------------------+
```

- **核 1：独立通用道路感知包 (`road_perception/`)**
  - **定位**：脱离任何仿真游戏依赖，作为一个独立的 Python 计算机视觉包运行。
  - **任务**：输入任意自然道路图像（包括手机 `9:16` 竖拍、行车记录仪、倾斜路口视角、夜间强眩光、雨水倒影、彩色非机动车道），端到端输出铺装路面、路缘石、7 类细粒度标线掩码及其严格保拓扑的连续矢量折线。
- **核 2：BeamNG.tech 闭环自动驾驶系统 (`beamng_autopilot/`)**
  - **定位**：基于 BeamNG.tech 的高保真物理车辆全自动驾驶系统（FSD 栈）。
  - **接入方式**：通过 `road_perception/beamng_bridge.py` 中的适配层（`RoadPerceptionSegmenterAdapter` 与 `CQRoadSemanticHead`）将新感知结果注入闭环控制，彻底解决白线场景级塌陷与恶劣天气（黎明、雨雾）感知死锁。
- **成果衍生：学术论文与个人简历**
  - 仓内归档英文顶会/SCI 论文草稿：`docs/paper/paper_cq_roadnet.md`；
  - 核心贡献：跨域通道资格学习（Channel-Qualified Learning）、骨架连通感知损失、无畸变折线矢量化算法及 BeamNG 闭环验证。

---

## 2. 真实缺陷与翻车案例剖析 (Critical Failure Analysis)

接手 AI **绝不能盲信历史评估报告中的高 IoU 指标**，必须首先正视用户实测中暴露出的严重模型缺陷。

### 2.1 翻车实况（用户实拍夜景非机动车道）
在本地交互工作台（`scripts/road_perception_studio.py`）中，用户上传了一张**夜间骑行/电瓶车视角拍摄的城市街道照片**（含绿色漆面非机动车道、街景建筑物高光窗户、路灯及行道树）：
- **失败现象**：模型在大楼立面、明暗交替的百叶窗、远处天空树冠、路灯光晕处以及近处地面上**画出了数十条密集的虚假标线折线**（误报为黄实线、黄虚线、白实线、停止线）。
- **用户评价**：“这他妈是啥 这么垃圾好意思拿出来”。

### 2.2 根本技术成因 (Root Causes)
1. **彩色铺装（绿色/红色非机动车道）语义认知断裂**：
   - 现有的训练集（BDD100K、RLMD、BeamNG 沥青）绝大多数均为黑色沥青或灰色混凝土路面；
   - 模型把大面积刷绿漆的非机动车道地面误判为“非道路（Off-Road）”；
   - 推理模块原先设计的“路面包含门控（`road_inclusion_gate`）”依赖路面置信掩码，当绿色地面本身被漏检为非道路时，门控机制彻底失效或无法提供有效空间约束。
2. **夜间建筑周期性点光源与条带卷积共振**：
   - 商业街建筑立面存在大量规则排列的方形发光窗户、广告灯箱；
   - 模型网络结构中的各向异性条带卷积（用于捕捉细长车道线）在遇到横向或纵向规则排列的高对比度灯窗纹理时，高频激活被错误聚合，导致高置信度（$p > 0.8$）误检为虚线或斑马线。
3. **真实域背景硬负例（Hard Negative）覆盖不足**：
   - 当前在 `data/real_datasets/` 中预拉取的快速验证子集规模较小（仅几百张 RLMD + Comma10K + BDD100K）；
   - 尽管已在 BDD100K 标签中将建筑、电杆、树木映射为 `line=0`，但夜间密集反光、店铺霓虹灯等强干扰模式的样本数仍极度匮乏。
4. **后处理矢量化过度依赖局部概率峰值**：
   - `vectorizer.py` 在连通域提取前虽然有阈值门限，但在整图存在漫反射噪点时，零碎的高响应连通块依然被骨架化并输出了短折线。

---

## 3. 仓内资产清单与技术现状 (Repository Assets)

### 3.1 核心源代码模块 (`road_perception/`)
所有新感知代码均在独立包 `road_perception/` 下，已全部通过 16 项回归测试：

| 文件路径 | 核心类 / 函数 | 职责与技术要点 |
| :--- | :--- | :--- |
| `contracts.py` | `RoadPerceptionConfig`, `RoadPerceptionOutput`, `MarkingInstance` | 强类型数据契约，杜绝裸元组索引混乱；定义 7 类标线与 2 类路面语义。 |
| `model.py` | `CQRoadNet` | 混合架构骨干：支持 `segformer_b2`（位置无关，`9:16` 竖屏无畸变）、`resnet18`、`convnext_tiny` + FPN + 条带卷积。 |
| `losses.py` | `ChannelQualifiedRoadLoss`, `DistillationRoadLoss` | 通道资格掩码（根据数据集标签动态屏蔽未标注通道）、前 20% OHEM 难负例挖掘、soft-clDice 拓扑损失、师生蒸馏损失。 |
| `vectorizer.py` | `vectorize_markings`, `group_dashed_lane_segments` | Zhang-Suen 骨架细化、L-elbow 阶梯剪枝、Rutovitz 交叉数分叉拆除、5 点路面验证 RDP 折线化。 |
| `camera.py` | `CalibratedCamera` | 车载及手持相机外参畸变校正、地面逆透视变换（IPM）与米制不确定度截断。 |
| `datasets.py` | `RLMDDataset`, `Comma10KDataset`, `BDD100KSegDataset`, `BeamNGSegDataset` | 统一抽象的多数据集混采加载器；处理各数据集通道定义差异与硬负例映射。 |
| `recognizer.py` | `RoadRecognizer` | 生产级推理引擎：原生尺寸极速解码（15ms/帧）、欧氏距离路面包含包络门、TTA 对称推理、ONNX/TorchScript 导出。 |
| `beamng_bridge.py` | `CQRoadSemanticHead`, `RoadPerceptionSegmenterAdapter` | 与 BeamNG.tech 原生规划器双向转换；将离散矢量重采样为固定密度控制点。 |

### 3.2 训练产物与权重文件 (`data/road_perception_models/`)
- `cq_joint/best.pt`：旗舰教师模型（`SegFormer-B2` 骨干，输入长边 768，综合性能最强，适合学术汇报与静态单图高精分析）；
- `cq_joint/cq_roadnet_joint.ts`：生产部署级 TorchScript 动态输入模型；
- `cq_fast_s42/best.pt`、`s43`、`s44`：实时轻量学生模型（`ResNet-18` 骨干，输入长边 512，RTX 5070 实测单帧时延 **$15.6\text{ ms}$ (64 FPS)**，适合 BeamNG 在线闭环运行）；
- `cq_sim_only/best.pt`、`cq_real_only/best.pt`：用于论文消融实验的对照模型。

### 3.3 运行入口脚本 (`scripts/`)
- `scripts/road_perception_studio.py`：FastAPI + 现代 Web 前端工作台（端口 7866），支持拖拽图片、动态调参、新旧模型对比；
- `scripts/recognize_road.py`：CLI 推理工具，支持图片目录批量推理或 `.mp4` 视频流离线标线矢量化转码；
- `scripts/train_road_perception.py`：完整的感知模型多任务/跨域/蒸馏训练入口；
- `scripts/eval_cross_domain.py`：六大冻结基准跨域自动化评测套件；
- `scripts/eval_beamng_lane_pairing.py`：BeamNG 真实道路实采 1,685 帧离线回放评测脚本；
- `scripts/m5_cq_fsd_drive.py`：接入新感知的 BeamNG.tech 闭环 FSD 自动驾驶启动入口。

---

## 4. 铁律与红线约束 (Hard Constraints - 绝不可违反)

接任 AI 必须严格遵守 `AGENTS.md` 中的开发纪律，违反任何一条均会导致代码被撤销或测试爆红：

1. **绝对严禁宽范围递归扫描仓库**：
   - Windows PowerShell 下严禁运行 `Get-ChildItem -Recurse` 遍历仓库根目录或用户主目录！仓库根下包含巨大的 `logs/` 与 `.venv/`，全盘扫描会导致命令行彻底挂死或耗尽内存。只能使用 `-Depth 0` 或 `-Depth 1` 查询明确指定的目录。
2. **严禁修改或覆盖用户既有的未提交改动**：
   - 工作区中以下文件属于用户的未提交研究成果，**绝对禁止还原、修改或覆盖**：
     - `beamng_autopilot/vision/seg_losses.py`
     - `scripts/m5_train_seg.py`
     - `tests/test_seg_loss_band_weight.py`
     - `docs/T16_*.md` 系列文档
3. **零新增技术债门禁（`m5_debt_meter.py`）**：
   - 任何改动之后，必须在虚拟环境中执行：
     ```pwsh
     .\.venv\Scripts\python.exe scripts\m5_debt_meter.py --check
     ```
   - 必须保持 `RESULT: OK`。严禁引入裸 `except Exception:`、严禁静默吞掉异常（`pass` 空块），新库函数严禁写出超长单体函数。
4. **感知模块独立性约束**：
   - `road_perception/` 作为一个独立的通用 CV 库，其核心代码中**严禁 `import beamngpy`** 或引用任何游戏专有逻辑；与 BeamNG 的接口只能单向收敛在 `road_perception/beamng_bridge.py` 中。
5. **BeamNG 自动驾驶横向控制铁律**：
   - **禁止使用「导航线/地图中线 + 固定横向偏移」作为自动驾驶的横向落点或转向基准**！横向居中参考必须且只能来自**真正感知到的道路漆线（`painted_line_lane_center`）或铺装路面物理边界**。感知不可用时的唯一合法降级是刹停或保持航向直行，绝不可拿地图中线硬算。

---

## 5. 环境配置与开发验证工作流 (Environment & Workflow)

- **系统与硬件**：Windows 11, RTX 5070 (12GB 显存), CUDA 12.8。
- **解释器环境**：虚拟环境位于仓库根目录 `.\.venv\`（Python 3.10.11）。
- **Shell 环境**：必须使用 **PowerShell 7 (`pwsh`)**。

### 常用验证与回归测试命令清单
在仓库根目录 `I:\projects\beamng-autopilot` 下运行：

```pwsh
# 1. 运行技术债门禁检查（必须全通过）
.\.venv\Scripts\python.exe scripts\m5_debt_meter.py --check

# 2. 运行感知模块单元测试（当前为 16/16 全部 PASS）
.\.venv\Scripts\python.exe -m pytest tests/test_road_perception.py tests/test_road_perception_tools.py -v

# 3. 启动交互式可视化 Web 工作台（浏览器访问 http://localhost:7866）
.\.venv\Scripts\python.exe scripts\road_perception_studio.py --port 7866

# 4. 对任意单张外部照片运行标线识别并输出诊断图
.\.venv\Scripts\python.exe scripts\recognize_road.py --input "path/to/image.jpg" --output "data/output_vis.png"

# 5. 跨域 6 大基准矩阵复测评测
.\.venv\Scripts\python.exe scripts\eval_cross_domain.py --checkpoint data/road_perception_models/cq_joint/best.pt
```

---

## 6. 接替开发优先行动指南 (Next Steps / Action Items)

请接手的 AI 助手根据优先级推进以下工作：

### 任务 P0（最高优先级）：彻底解决夜间城市与非机动车道满屏虚警
- **目标**：让用户输入实拍夜间街道与彩色非机动车道照片时，输出干净、准确、无路外漂浮线段的结果。
- **改动落点**：
  1. `road_perception/recognizer.py`：
     - **增强路面物理门控（Envelope Gate）**：不要把路面仅局限在黑色沥青，若检测到路面整体处于未知（UNKNOWN），允许根据透视消失点先验构建自车前方下半部可行视锥区域；
     - **强光百叶窗/立面高频纹理抑制**：在几何后处理中，检测标线所在区域的图像纹理梯度方差。建筑窗户在高频区域的各向同性方差极大，而真实地面车道线周围沥青质地均匀，增加**局部背景方差门禁**；
     - **高空悬浮线过滤**：真实标线必须存在于地面或紧贴地面消失点以下，对于图像上部 $y < 0.4 H$ 且不在道路下倾视线内的孤立连通线段，做物理合理性仰角截断。
  2. `road_perception/datasets.py` 与数据增强：
     - 拉取包含彩色路面、非机动车道及夜间街景的样本进行针对性 Fine-tuning；
     - 增加强光点曝光、霓虹灯色彩漂移与窗户反光的数据合成增强。

### 任务 P1：BeamNG.tech 实车在环闭环行驶验证
- **目标**：验证在真实的 BeamNG 物理游戏中，新感知模型与底层整车 FSD 控制器的闭环效果。
- **执行方式**：
  1. 启动 BeamNG.tech 游戏实例；
  2. 运行闭环自动驾驶脚本：
     ```pwsh
     .\.venv\Scripts\python.exe scripts\m5_cq_fsd_drive.py --runtime tech --attach --goal 500 600 --speed 7 --seconds 60
     ```
  3. 观察 `CQRoadSemanticHead` 是否成功接管前视感知，`painted_line_lane_center` 是否毫秒级解算横向偏差，确保车辆在弯道与白线地图（West Coast）中不压线、不掉线。

### 任务 P2：黄虚线细粒度分类增强与长周期全量集训练
- **目标**：当前轻量集微调中黄虚线真实样本极少（$<0.02\%$），导致模型偶尔将黄虚线归为黄实线。
- **执行方式**：
  1. 运行数据拉取脚本拉取全量样本：
     ```pwsh
     .\.venv\Scripts\python.exe scripts\fetch_real_road_bench.py --all --workers 8
     ```
  2. 在 `losses.py` 中为低频类别（黄虚线、导向箭头）增加类平衡 Focal 权重系数。

### 任务 P3：学术论文与投稿交付准备
- **目标**：完善现有论文手稿 `docs/paper/paper_cq_roadnet.md`。
- **执行方式**：
  1. 将跨域 6 大基准矩阵实验数据与 3-Seed 消融均值/方差表转换为 LaTeX 表格；
  2. 补齐 `references.bib`，并使用 Pandoc 生成符合 IEEE 投稿标准的 PDF 文档。

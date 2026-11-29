# CQ-RoadNet (`road_perception`) — 虚实跨域（Sim+Real）任意视角道路标线与可行驶面感知引擎

`road_perception` 是一个**零模拟器耦合（Zero-Simulator-Dependency）**的结构化道路感知 Python 核心包，同时服务于**任意角度真实世界道路照片/视频流**（手机 `9:16` 竖屏街拍、夜间眩光、路口斜拍、行车记录仪）与 **BeamNG.tech FSD 闭环自动驾驶栈**。

---

## 核心技术特性

1. **像素级选择性通道资格对齐（Selective Pixel-Level Channel Qualification）**  
   针对公开细粒度标线集（IEEE RLMD，25 类油漆无路面标注）、全景夜拍集（Comma10K）、复杂城市街景集（BDD100K，有路面无油漆标注）与 BeamNG 引擎真值（含 14 个无铺装目录）之间的标注定义冲突，通过样本通道资格屏蔽 + 街景互斥类（建筑/灯杆/植被/骑手）确定性硬负例挖掘 + 前 20% OHEM 损失，在同一网络内实现零冲突协同收敛，将夜间路外假阳性率压低至 `1.24 × 10⁻⁴`。
2. **双档位师生跨模态蒸馏架构（Flagship Teacher & Real-Time KD Student）**  
   - **`CQ-Joint`（旗舰高精度，`SegFormer-B2`）**：无固定位置编码插值失真，原生适配 `9:16` 竖屏与 `16:9` 宽屏任意长宽比图像；
   - **`CQ-Fast-KD`（车载实时轻量，`ResNet-18`）**：由冻结的 `SegFormer-B2` 教师在缺失标签通道上提供全像素跨模态软蒸馏，兼顾毫秒级车载闭环控制频率与跨域泛化。
3. **保拓扑去阶梯骨架细化与共线虚线串联矢量化**  
   采用两阶段安全 L-elbow 去阶梯 Zhang-Suen 细化 + Rutovitz 交叉数（`CN >= 3`）拆交点 + 掩码内 5 点验证 RDP 简化（数学保证绝不跨空路面拉弦），并支持将同一车道边界上的多段共线虚线（`dashed_white / dashed_yellow`）自动串联为连续车道级折线。
4. **双层几何输出与原生 HydraNet 闭环桥接**  
   - **Layer 1（零标定，面向任意照片/视频）**：输出 `RoadPerceptionOutput` 具名结构（铺装路面、邻接路缘、7 类标线语义、校准不确定度 `unknown_mask`、矢量化折线实例、透视消失点）；
   - **Layer 2（有标定，面向车载/模拟器）**：支持畸变内参 `CalibratedCamera` 自车米制反投影、消失点动态俯仰/偏航补偿、雅可比不确定度截断，并提供原生 `CQRoadSemanticHead` 无侵入接入 BeamNG `FSDStack`。

---

## 快速上手（Quick Start）

### 1. Python API（3 行代码识别任意道路照片）

```python
import cv2
from road_perception import RoadRecognizer, render_perception_overlay

rec = RoadRecognizer("data/road_perception_models/cq_joint/best.pt")
rgb = cv2.cvtColor(cv2.imread("your_street_photo.jpg"), cv2.COLOR_BGR2RGB)
out = rec.recognize(rgb)  # 返回具名 RoadPerceptionOutput，绝不返回裸元组
vis = render_perception_overlay(rgb, out, draw_road_fill=True, draw_paint_fill=True)
```

### 2. 命令行单图 / 批量文件夹 / 视频流识别

```pwsh
# 识别单张手机照片或整个照片目录
.\.venv\Scripts\python.exe scripts\recognize_road.py --input path\to\photos --out data\demo_out

# 识别行车视频流 (.mp4/.mov/.avi) 并输出仅带清爽矢量中心线的标注视频
.\.venv\Scripts\python.exe scripts\recognize_road.py --input drive.mp4 --no-paint-fill --out data\video_out
```

### 3. 本地交互式科研与演示工作台（FastAPI Web Studio）

```pwsh
.\.venv\Scripts\python.exe scripts\road_perception_studio.py --open-browser
```

支持实时切换 **SegFormer-B2 高精度旗舰** / **CQ-Fast-KD 实时轻量**、开关半透明油漆像素底色、开关共线虚线自动串联、调节概率阈值并查看四联科研诊断图。

### 4. 挂载进 BeamNG.tech FSD 严格感知自动驾驶闭环

```pwsh
.\.venv\Scripts\python.exe scripts\m5_cq_fsd_drive.py --runtime tech --attach --goal X Y --speed 7 --seconds 60
```

---

## 模块结构

| 文件 | 职责 |
| --- | --- |
| `contracts.py` | 不可变配置 `RoadPerceptionConfig`、通道凭证 `SampleQualification`、具名输出 `RoadPerceptionOutput` |
| `model.py` | `CQRoadNet`（`segformer_b2 / convnext_tiny / resnet34 / resnet18` + FPN + `1/2` 边缘细节分支 + 十字条带卷积） |
| `losses.py` | `ChannelQualifiedRoadLoss`（通道屏蔽 + OHEM + Tversky + soft-clDice）与 `DistillationRoadLoss`（师生跨模态蒸馏） |
| `vectorizer.py` | Zhang-Suen 去阶梯细化、Rutovitz 交叉数拆交点、掩码内验证简化与 `group_dashed_lane_segments` 虚线串联 |
| `camera.py` | 含畸变 `CalibratedCamera`、自车系投影、雅可比不确定度传递与消失点动态外参估计 |
| `datasets.py` | `RLMDDataset`、`Comma10KDataset`、`BDD100KSegDataset`（含互斥硬负例）、`BeamNGSegDataset`（含分层切分） |
| `recognizer.py` | 原生分辨率极速解码器、TTA 对称融合、可视化渲染器与 TorchScript/ONNX 导出 |
| `beamng_bridge.py` | `RoadPerceptionSegmenterAdapter` 与原生 HydraNet `CQRoadSemanticHead` |

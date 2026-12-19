# 基于语义分割的车道线检测与评估

本文研究单帧分割能否分辨车道漆线与相邻的铺装边缘。核心问题有两个。加上无漆的浅色路肩后，同一位置多出多少误报。保留漆线时，真实标线损失多少。两个问题使用同一组相机与道路条件。这里记录实验进度，保留原有两篇稿件及其历史结果。

## 已完成的受控实验

记录日期为 2026-12-19。原始模型为三个不同随机种子的带方向卷积 U-Net，均采用历史初始化和末次检查点。只统计原始分割掩码。无漆时，在距离同一条几何参考边缘不超过 10 像素的有效负像素内计算误报密度。有漆时，计算有效标线像素召回和实例命中。下表给出加入浅色路肩相对连续沥青的变化，单位为百分点。

| 仿真开发面板 | 可配对机位 | 站点 | 无漆误报密度变化 | 真线像素召回变化 |
|---|---:|---:|---:|---:|
| 主装置 | 117 | 20 | +15.28 [14.89, 15.64] | −6.33 [−9.19, −3.47] |
| 改变铺装纹理尺度 | 32 | 8 | +16.15 [15.70, 16.57] | −3.86 [−6.54, −1.70] |

同一机位先配对，再在站点内对机位、种子取平均。站点等权，按整站重采样 10,000 次得到描述性 95% 区间。主装置 120 组中，两组有裸场残留，一组可跟踪点不足。模型只读 RGB。受控开关同时影响材质与几何，站点可共享地图。未据此认定真实道路因果效应、训练收益或驾驶安全。独立人工复核仍待完成。

## 跨网络对照和实拍验证

### 同一训练预算下的模型排名

两套主要实拍样本的排名都与仿真开发集相反。三种子分别计算也有同样的反转。差值为 B0 减 U-Net，单位为百分点。方括号内是按采集单位有放回抽样 10,000 次的描述性 95% 区间，条件限于给定种子。两个实拍来源不合并。

| 输入 | 帧 | U-Net 标线 IoU | SegFormer-B0 标线 IoU | 差值与区间 |
| --- | ---: | ---: | ---: | ---: |
| 仿真开发集 | 161 | 44.10% | 52.78% | +8.68 [6.35, 10.31] |
| RLMD 主集，38 个编号块 | 700 | 12.67% | 8.56% | −4.11 [−5.21, −3.19] |
| A2D2，22 个场景 | 528 | 30.56% | 20.86% | −9.70 [−11.47, −7.12] |
| RLMD 追加 | 1,387 | 12.67% | 8.35% | −4.32 [−5.51, −3.36] |
| RLMD 日期组 | 40 | 9.15% | 11.43% | +2.28 [−0.25, 5.27] |

实拍共读取 2,673 对文件，18 对只检查流程，正式计分 2,655 对。去掉灰度近邻筛查标出的 27 张图后，两个主要实拍对照的 IoU 差为 −4.12 和 −9.50 个百分点。小样本日期组有另一方向的点估计，不能断言某一网络在所有道路上都更好。

### 路肩干扰与路缘覆盖

在主装置的 117 组严格配对样本上，两个随机初始化的模型组均在全部 20 个站点观察到无漆误报升高。U-Net 和 B0 的平均变化分别为 +22.39 与 +22.59 个百分点，真线像素召回变化为 −3.78 和 −7.21 个百分点。跨网络的误报变化之差为 +0.21 [−0.45, 0.90] 个百分点，种子之间方向不一。历史模型的半精度结果仍保留在上表。

A2D2 只在标注为普通街道且远离标线的位置计算路缘配对。近带减内带误报差由场景等权得到。每个近带位置在并集中只算一次，重合位置对应的两个内带结果各占一半。

| 原图半径 | 竖扫独有位置 / 并集 | 竖扫独有比 | U-Net 横扫 → 并集 | B0 横扫 → 并集 |
| --- | ---: | ---: | ---: | ---: |
| 36 像素，主分析 | 2,032,224 / 4,137,420 | 49.12% | +3.91 → +2.82 | +3.17 → +2.39 |
| 10 像素，事后单位复核 | 1,118,824 / 1,958,602 | 57.12% | +1.28 → +1.49 | +0.52 → +0.48 |

表中最后两列单位为百分点。主半径来自 round(10 × 1920 / 536)。并集减横扫在同一批 21 个可测场景上的变化分别为 −1.09 [−2.13, −0.17]、−0.78 [−2.12, 0.38] 个百分点。覆盖比例不能直接换算成误报率。原图半径 10 像素时，双侧路缘间距恰为 40 像素的特例仅增加 40 对，按全池配对差汇总的影响上界为 0.0096 个百分点。

### 复核记录

新增 12 次训练和 3 份历史模型统一采用 FP32 计分。训练时仓库为 `c6234366`，评分时为 `fa460eca` 加本轮实验脚本。历史权重单列。480 轮训练的顺序、增强与学习率按种子逐一核对。仿真和实拍共 438,570 条计数。独立方法复核 46,840 个数值，数值包在新目录解压后重建的 40 张表逐字节相同。

全量解码期间识别到追加组唯一的全不透明四通道标注，确认颜色与透明度后重跑。首轮计分在汇总 416 批仿真计数时发现写表函数未导入，按原始文件摘要核对后仅补足该导入。另修正独立检查器的双后缀定位和逐场景统计的分母索引。以上处理均保留相同的样本、指标、模型和预测。

### 如何理解这些数字

- 原模型是三份历史权重。新主对照从随机初始化开始，U-Net 与 SegFormer-B0 在同一随机种子下逐轮核对输入顺序、增强后的 RGB 与标签摘要。每份 40 轮、12,000 次参数更新、96,000 次图像输入。仿真训练池 2,397 帧，开发池 161 帧。[训练约定](../../../scripts/t16_lane_study/TRAIN.md)与[初始化敏感性](../../../scripts/t16_lane_study/SENSITIVITY.md)记录了两类比较的区别。
- [实拍取样](../../../scripts/t16_lane_study/SAMPLE.md)保留无目标帧。RLMD 主集按文件编号分块，编号块不能等同独立路线。A2D2 使用具名的前向中央相机场景。两组标签按各自类别计分。原始三类分数先去补边、双线性映回原图，再取最大值。整图像素 IoU 每种子先累加 TP、FP、FN 后求比，再对种子等权。见[评分约定](../../../scripts/t16_lane_study/SCORING.md)和[标签适配器](../../../beamng_autopilot/experiments/labels.py)。
- 路缘配对只描述选定区域内的关联。实拍路缘石与仿真路肩在材质、几何和光照上均有差异。取样方向的外部观察在离线推理前已经知晓，按[补充方案](../../../scripts/t16_lane_study/DIRECTION.md)单列复核。主结果沿用原始横扫定义。项目未据此部署新权重、放宽驾驶验收或变更控制参数。
- 研究问题聚焦检测评估。实拍不做逐实例匹配，不用于训练、选模和调参。本文没有验证新损失带来的改进。开发样本和真实场景仍需要独立人工核查。

## 复现入口

### 只核查公开标注

[导出器](../../../scripts/t16_lane_study/export.py)将脚本和协议复制至仓库外的新目录。先设置本机项目位置。以下步骤无需游戏、仿真训练数据、模型权重或 GPU。使用 Python 3.10、NumPy、OpenCV 和 requests。请先阅读下方数据来源与使用条件。

```pwsh
$python = '.\.venv\Scripts\python.exe'
$env:T16_REPO = (Get-Location).Path
$run = Join-Path (Split-Path $env:T16_REPO) 'BeamNG\t16_cross_reproduction'
& $python scripts/t16_lane_study/export.py $run
& $python "$run/inventory_audi.py"
& $python "$run/public_sample.py" audi --fetch-labels
& $python "$run/public_sample.py" audi --original-10
```

该命令先核对 23 个场景的 31,448 条前视标注目录，再读取正式入选的 528 份语义图。仅有本地缓存时省略 `--fetch-labels`。输出 `standalone/axes.csv` 和 `standalone/axes10px.csv`，后者对应原图直接取 10 像素。它只使用真值，不计算模型误报。正式 528 个对象键的 SHA-256 为 `977cfe39a06f0159b38f6d1a3d1d2b99d8ed6bb818083ef2cda9c7c26c681cfc`，按采集顺序、每行一键、末尾换行计算。

如需复核 RLMD 的抽样名单，执行以下两条命令。前一条会下载约 1.36 GB 的固定归档。按项目下载器的种子 42 重建原先的 650 个 train 文件和 100 个 val 文件。去掉本批格式样本和另分的日期组，得到 700 张主验证图。文件夹名称指原数据分区。

```pwsh
& $python "$run/fetch_full.py"
& $python "$run/public_sample.py" rlmd
```

### 复跑完整训练和推理

完整复现还需本机 P0、P3、P4 的受控采集、栅格、普通道路记录、对应的历史权重、初始权重和部署文件，以及原 RLMD 的 750 对本地文件。训练池与验证池合并清单 SHA-256 为 `d7507cc9765b8016c349809dd2e1581adb03814c12d6cea5d2a6482f1b3aff46`。实测环境为 Python 3.10.11、PyTorch 2.12.0.dev20260408+cu128、Transformers 5.20.2、OpenCV 5.0.0、NumPy 2.2.6、pandas 2.3.3 和支持 BF16 的 CUDA 显卡。

在上文导出并完成公开标注核查后，按顺序运行。启用 Python 断言，关闭模拟器，把训练、推理、时延测量与回归分开。每一步出现异常时先检查原始文件与哈希，再决定是否可以继续。

```pwsh
& $python "$run/cross_train.py" --smoke 32
& $python "$run/lock_train.py"
& $python "$run/cross_train.py"
& $python "$run/archive_inventory.py"
& $python "$run/fetch_audi.py"
& $python "$run/fetch_encoder.py"
& $python "$run/audit_inputs.py"
& $python "$run/curb_audit.py" coverage
& $python "$run/check_stages.py"
& $python "$run/extra_train.py"
& $python "$run/study_models.py"
& $python "$run/predict_transfer.py" pilot
& $python "$run/freeze_eval.py"
& $python "$run/predict_transfer.py" complete
& $python "$run/score_transfer.py" sim real
& $python "$run/verify_planes.py"
& $python "$run/curb_audit.py" scores
& $python "$run/runtime_check.py"
& $python "$run/analyse_sim.py"
& $python "$run/analyse_real.py"
& $python "$run/analyse_axes.py" scores
& $python "$run/verify_tables.py"
```

[单元测试](../../../tests/test_lane_transfer.py)覆盖标签、图像还原和配对。[方向测试](../../../tests/test_lane_axis_study.py)覆盖同向去重、竖扫索引、交集控制权重和统计复算。数值包中的 `reproduce.py` 另需逐帧整数文件及表格，用于无 GPU 复核。项目 Git 仓库只分发源代码、实验规则及摘要。

## 来源

SegFormer 的结构见 [Xie 等，NeurIPS 2021](https://arxiv.org/abs/2105.15203)。额外初始化来自 [NVIDIA MiT-B0](https://huggingface.co/nvidia/mit-b0)。RLMD 的类别定义见 [Hsiao 等，ICCE-Taiwan 2023](https://github.com/stu9113611/RLMD)，固定文件见 [RLMD 镜像](https://huggingface.co/datasets/veetinator/Road_Line_Marking_Dataset/tree/a1f0fdbcb3f56c0a6cc999c7dbf860d67246bbb0)。Audi A2D2 于 2026-12-19 通过 [AWS 开放数据目录](https://registry.opendata.aws/aev-a2d2/)访问，原始数据由 Audi 以 [CC BY-ND 4.0](https://creativecommons.org/licenses/by-nd/4.0/) 发布。

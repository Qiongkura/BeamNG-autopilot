# 基于语义分割的车道线检测与评估

本文研究单帧分割能否分辨车道漆线与相邻的铺装边缘。核心问题有两个。加上无漆的浅色路肩后，同一位置多出多少误报。保留漆线时，真实标线损失多少。两个问题使用同一组相机与道路条件。这里记录实验进度，保留原有两篇稿件及其历史结果。

## 已完成的受控实验

记录日期为 2026-12-19。原始模型为三个不同随机种子的带方向卷积 U-Net，均采用历史初始化和末次检查点。只统计原始分割掩码。无漆时，在距离同一条几何参考边缘不超过 10 像素的有效负像素内计算误报密度。有漆时，计算有效标线像素召回和实例命中。下表给出加入浅色路肩相对连续沥青的变化，单位为百分点。

| 仿真开发面板 | 可配对机位 | 站点 | 无漆误报密度变化 | 真线像素召回变化 |
|---|---:|---:|---:|---:|
| 主装置 | 117 | 20 | +15.28 [14.89, 15.64] | −6.33 [−9.19, −3.47] |
| 改变铺装纹理尺度 | 32 | 8 | +16.15 [15.70, 16.57] | −3.86 [−6.54, −1.70] |

同一机位先配对，再在站点内对机位、种子取平均。站点等权，按整站重采样 10,000 次得到描述性 95% 区间。主装置 120 组中，两组有裸场残留，一组可跟踪点不足。模型只读 RGB。受控开关同时影响材质与几何，站点可共享地图。未据此认定真实道路因果效应、训练收益或驾驶安全。独立人工复核仍待完成。

## 跨网络和实拍实验

- [训练约定](../../../scripts/t16_lane_study/TRAIN.md)规定两种网络从随机初始化开始，按种子共享图像顺序和增强后的字节。每个模型 40 轮、12,000 次更新、96,000 次图像输入。训练池 2,397 帧，开发池 161 帧。完整清单校验值为 `d7507cc9765b8016c349809dd2e1581adb03814c12d6cea5d2a6482f1b3aff46`。
- [实拍取样](../../../scripts/t16_lane_study/SAMPLE.md)预先分开 RLMD 主样本、扩充与带日期前缀的补充样本。A2D2 按采集场景取样。实拍仅用于验证，保留无目标帧。两个数据库的标注类别和统计单位分别定义。另见[标注、补边和路缘配对实现](../../../beamng_autopilot/experiments/labels.py)与[合成测试](../../../tests/test_lane_transfer.py)。
- [初始化敏感性](../../../scripts/t16_lane_study/SENSITIVITY.md)在各自架构内另做比较。预训练来源和归一化有别，不能据此单独归因于架构。
- 训练启动时的仓库版本为 `c6234366e0c98866b2b022c3aef64e14bb75aab4`。首个 SegFormer-B0 随机初始化运行已完成 12,000 次更新，种子 42，末次检查点 SHA-256 为 `758af7088303cf6d708d0d145623a28851afa4c83c2098055c1e4d72cce5326e`。此处只登记运行状态，跨网络结论和实拍指标待完整评估及回归后更新。

## 复现入口

[实验源文件](../../../scripts/t16_lane_study)需导出到仓库以外的新目录。命令面向已有本项目仿真素材的 Windows 研究环境。训练依赖冻结的训练目录、原清单脚本、对应的初始及部署文件完整性校验。运行使用 Python 3.10.11、PyTorch 2.12.0.dev20260408+cu128、Transformers 5.20.2、OpenCV 5.0.0、NumPy 2.2.6 和支持 BF16 的 CUDA 显卡。调用时保留断言。运行前关闭模拟器，回归和测量串行进行。

```powershell
$python = '.\.venv\Scripts\python.exe'
$env:T16_REPO = (Get-Location).Path
$run = Join-Path (Split-Path $env:T16_REPO) 'BeamNG\t16_cross_reproduction'
& $python scripts/t16_lane_study/export.py $run
& $python "$run/cross_train.py" --smoke 32
& $python "$run/lock_train.py"
& $python "$run/cross_train.py"
```

采集目录和实拍库不随代码分发。独立复核的取样依赖本机最初 750 对 RLMD 图片及标签的清单。按下列顺序下载指定版本的公开研究数据和编码器，并单独运行敏感性训练。数据文件留在导出目录。脚本使用环境变量 `T16_REPO` 定位仓库。

```powershell
& $python "$run/archive_inventory.py"
& $python "$run/fetch_full.py"
& $python "$run/inventory_audi.py"
& $python "$run/fetch_audi.py"
& $python "$run/fetch_encoder.py"
& $python "$run/extra_train.py"
```

运行脚本不修改部署模型。受控装置复现还需本地 P0、P3 和 P4 的原始采集、人工核查材料与栅格。完整实验目录不纳入 Git。请按原始发布方的授权使用各数据和模型。

## 来源

SegFormer 的结构见 [Xie 等，NeurIPS 2021](https://arxiv.org/abs/2105.15203)。额外初始化来自 [NVIDIA MiT-B0](https://huggingface.co/nvidia/mit-b0)。RLMD 的类别定义见 [Hsiao 等，ICCE-Taiwan 2023](https://github.com/stu9113611/RLMD)，固定文件见 [RLMD 镜像](https://huggingface.co/datasets/veetinator/Road_Line_Marking_Dataset/tree/a1f0fdbcb3f56c0a6cc999c7dbf860d67246bbb0)。Audi A2D2 于 2026-12-19 通过 [AWS 开放数据目录](https://registry.opendata.aws/aev-a2d2/)访问，原始数据由 Audi 以 [CC BY-ND 4.0](https://creativecommons.org/licenses/by-nd/4.0/) 发布。

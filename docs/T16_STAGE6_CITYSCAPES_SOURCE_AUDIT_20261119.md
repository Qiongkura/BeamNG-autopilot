# 阶段 6：Cityscapes MiT-B2 来源、许可与可比性核验

日期：2026-11-19。性质：来源审计及离线权重核验；未训练、未评测阶段 6，不构成法律意见。对应 ImageNet 审计 `T16_STAGE6_IMAGENET_SOURCE_AUDIT_20261119.md`。

## 结论

- 固定候选：[NVIDIA / Hugging Face Cityscapes 模型](https://huggingface.co/nvidia/segformer-b2-finetuned-cityscapes-1024-1024/tree/d633b2072669ca68d8f8e309de9b52bfdbf6bf72)，revision `d633b2072669ca68d8f8e309de9b52bfdbf6bf72`。下载 PyTorch 权重的 SHA-256 与固定版 LFS 声明一致。
- 固定版模型经 Transformers 离线转换得到的 **364 个 encoder tensor 与项目本地 Cityscapes 候选逐项完全相等**；这核实 encoder 数值一致，**不证明原始 safetensors 文件与上游 PyTorch 文件逐字节一致**，也不独立证明本地文件的实际下载历史。
- 固定版 encoder 对项目 scratch encoder 严格加载成功：364 键、missing/extra/shape mismatch 均 0。与 ImageNet 候选一样，能匹配 encoder 并不等于完整配置或训练过程相同。
- 模型卡声明 encoder 先在 ImageNet-1K 预训练；上游 Cityscapes B2 配置指定 `pretrained/mit_b2.pth`。但没有找到该具体 HF 文件的完整训练日志、初始化文件哈希或与已下载 `nvidia/mit-b2` 权重的逐字节对应证明。Cityscapes−ImageNet 是**候选预训练流水线比较**，不能声称只改变 Cityscapes 数据或对同一 ImageNet 文件的严格增量因果效应。
- 模型卡标记 `license: other` 并链接 NVIDIA SegFormer 许可；该许可含研究或评估限制。没有发现单独明确覆盖此权重和本项目用途的许可条款，**具体许可适用性仍 UNKNOWN**；不用于部署、商用或再分发。Cityscapes 数据及权重本身的许可需分别核验。

## 1. 固定来源和文件

- [固定修订模型卡](https://huggingface.co/nvidia/segformer-b2-finetuned-cityscapes-1024-1024/raw/d633b2072669ca68d8f8e309de9b52bfdbf6bf72/README.md)写明“SegFormer model fine-tuned on CityScapes at resolution 1024x1024”，并称“first pre-trained on ImageNet-1k”。模型卡由 Hugging Face 团队编写，属于发布者/维护者的来源声明。
- [固定版 PyTorch LFS 指针](https://huggingface.co/nvidia/segformer-b2-finetuned-cityscapes-1024-1024/raw/d633b2072669ca68d8f8e309de9b52bfdbf6bf72/pytorch_model.bin)声明 size `109597961`、SHA-256 `584d72ace8c17c5683c198e1a4c3eda2e1026bafc02711ac5e5a4dc097bd05fe`。
- 从固定 revision 下载至独立目录 `I:\projects\tmp_stage3p\stage6_cityscapes_source_d633b207\`；实算 SHA-256 为 `584d72ace8c17c5683c198e1a4c3eda2e1026bafc02711ac5e5a4dc097bd05fe`，与声明匹配。匹配只证明文件与发布元数据相符。
- 项目原本地候选 `data/real_datasets/pretrained_segformer_b2/model.safetensors` SHA-256 为 `1e593b388b9a6be5a23c8aca460c4613f1984adcc5a811bfb98ac4e0be84c72e`；其文件格式和哈希不同，不能直接与原始 `.bin` 整文件比较。

## 2. 许可和训练历史

- [固定版模型卡](https://huggingface.co/nvidia/segformer-b2-finetuned-cityscapes-1024-1024/raw/d633b2072669ca68d8f8e309de9b52bfdbf6bf72/README.md)许可元数据为 `other`，链接 [NVIDIA Source Code License for SegFormer](https://github.com/NVlabs/SegFormer/blob/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32/LICENSE)。该许可 §3.3 含“research or evaluation purposes only”，并有 NVIDIA/关联方例外及其他约束。**代码许可、模型权重许可和 Cityscapes 数据许可不应混为一谈。**
- [固定上游 B2 Cityscapes 配置](https://github.com/NVlabs/SegFormer/blob/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32/local_configs/segformer/B2/segformer.b2.1024x1024.city.160k.py)显式指定 `pretrained='pretrained/mit_b2.pth'`；[上游 README](https://github.com/NVlabs/SegFormer/blob/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32/README.md)将其预训练权重描述为 ImageNet-1K。
- 这些资料支持既定训练路线，但未证明 HF 转换所用 Cityscapes 成品、原始 `mit_b2.pth` 与上一份 ImageNet 审计中 `nvidia/mit-b2` 固定文件是同一条完整可复现链。不得把未知部分写成已证实。

## 3. 本地兼容与和 ImageNet 的可比性

验证脚本 `I:\projects\tmp_stage3p\stage6_verify_cityscapes.py` 在数据目录外，Python 3.10 项目 `.venv` 使用 `-I`、离线变量和 `local_files_only=True`；结果在 `I:\projects\tmp_stage3p\stage6_cityscapes_compatibility.json`。来源文件 SHA 首先与固定 LFS 哈希比较。PyTorch `2.12.0.dev20260408+cu128`，Transformers `5.20.2`。

| 检查 | 结果 |
| --- | --- |
| 固定 Cityscapes encoder vs scratch 目标 | 364/364 键，missing=0、extra=0、形状不符=0；`strict=True` 成功 |
| 固定 Cityscapes encoder vs 既有本地候选 | 转换后 364 键，missing=0、extra=0，逐 tensor shape/dtype/value 差异 0 |
| 原始固定版加载报告 | 无 missing/mismatched；16 个 unexpected 均为 `decode_head.*`，未用于 encoder |
| ImageNet encoder vs scratch 目标 | 上游审计：364/364 键及形状匹配，严格加载；分类头两键排除 |

ImageNet 与 Cityscapes 的核心 encoder 配置一致；完整配置仍有模型路径、标签、分类/分割元数据等差异，而两者与 scratch 还存在 decoder 配置等差异。项目另有 detail stem、FPN 和任务头；本次未证明其初始化或完整训练流程在三臂间已配对。阶段 6 实施前须冻结统一完整配置，明确只载入 encoder，并持久化逐键加载报告、环境、来源和文件哈希。不能从 Cityscapes 标签集存在 road 类推断 road 分类头被转移：本实验明确不加载分割头。

## 4. 状态和后续门槛

1. 固定文件及 encoder 数值对比 **完成**；ImageNet 起点与 Cityscapes 训练历史链条 **部分支持，具体权重同一性 UNKNOWN**。
2. 两份模型权重的许可对项目具体用途的明确适用性 **UNKNOWN**，保持研究用途约束，不因“全部授权”替代权利人许可。
3. 三臂统一配置、来源选择实现/回归测试、五种子配对训练和独立 holdout 均未完成；阶段 6 实验 **尚未执行**。

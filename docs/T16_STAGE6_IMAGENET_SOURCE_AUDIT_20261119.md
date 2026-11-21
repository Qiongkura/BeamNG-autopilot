# 阶段 6：ImageNet MiT-B2 来源、许可与兼容性核验

日期：2026-11-19。性质：来源审计及离线加载核验；**没有训练或评测阶段 6**。

## 结论

候选 `nvidia/mit-b2` 固定修订 `3bb39e8739149c3777d0325349b2a6c32c6413db`；模型卡声明 ImageNet-1K 预训练。下载的 PyTorch 文件 SHA-256 与 Hugging Face LFS 声明一致。按当前环境加载并转换后，**MiT encoder 364/364 参数键及形状与项目 scratch encoder 一致，严格加载成功**；分类头两个多余键预期被排除。该结论只覆盖当前版本和 encoder 权重可加载性，不证明三臂完整训练配置已统一或来源历史经独立验证。

**许可仍为条件性 UNKNOWN**：模型卡标记 `license: other` 并链接 NVIDIA SegFormer 许可，该文本含研究或评估限制；未找到单独明确授予本模型权重许可的条款。仅限审慎的内部研究审计，不据此声称可商用、部署或再分发；阶段 6 训练前须核验权重许可对具体用途的适用性。ImageNet 权重来源证据与加载验证已具备，但许可门及其他预注册门未完成，不能声称整个实验可执行或通过。

## 来源与版本

- NVIDIA 模型卡（固定修订）：<https://huggingface.co/nvidia/mit-b2/blob/3bb39e8739149c3777d0325349b2a6c32c6413db/README.md>。其声明在 ImageNet-1K 训练；这是发布者声明，不是独立重训证明。
- 固定配置：<https://huggingface.co/nvidia/mit-b2/blob/3bb39e8739149c3777d0325349b2a6c32c6413db/config.json>；分类架构 `SegformerForImageClassification`。
- 固定权重：<https://huggingface.co/nvidia/mit-b2/resolve/3bb39e8739149c3777d0325349b2a6c32c6413db/pytorch_model.bin>，本地路径 `I:\projects\tmp_stage3p\stage6_imagenet_source_3bb39e\pytorch_model.bin`；大小 98,978,917 字节，实算 SHA-256 `4500b5665471b593e6757e15bcca5034f433fe3902fe8ec2b7230774a57f264f`，与远端 LFS 声明相同。哈希证明下载内容匹配发布元数据，不证明原始训练过程。
- NVIDIA 官方代码与预训练权重集合：<https://github.com/NVlabs/SegFormer/tree/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32>。不能仅凭模型名声称 Hugging Face 权重与官方原始 `.pth` 逐字节一致。
- [固定版许可证全文](https://github.com/NVlabs/SegFormer/blob/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32/LICENSE)：NVIDIA Source Code License，§3.3 对研究/评估使用及 NVIDIA 例外有规定。代码许可及模型权重许可不能不加区分；以上为技术审计而非法律意见。

## 可复现加载核验

脚本 `I:\projects\tmp_stage3p\stage6_verify_imagenet.py` 在数据目录之外，Python `-I`、`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`local_files_only=True`；验证报告 `I:\projects\tmp_stage3p\stage6_imagenet_compatibility.json`。环境为项目 `.venv` Python 3.10.11、PyTorch `2.12.0.dev20260408+cu128`、Transformers `5.20.2`。

- `SegformerModel.from_pretrained` 转换加载时 encoder missing=0、shape mismatch=0；unexpected 恰为分类头 `classifier.weight`、`classifier.bias`，未用于 encoder。
- 转换后的 `state_dict` 与 `CQRoadNet(... pretrained=False).encoder.mit` 比对：源/目标均 364 键，missing=0、extra=0、shape mismatch=0；`load_state_dict(strict=True)` 返回 `All keys matched successfully`。该核验不把项目独立 detail stem、FPN 和任务头当作预训练权重。
- 两份完整配置仍有差异，包括 `decoder_hidden_size`（768 vs 256）、`downsampling_rates`、分类标签和元数据；键形状一致不意味着完整配置一致。执行前须按预注册构造统一冻结配置并再次验证。分类任务头不加载。
- 对本地 Cityscapes 候选另有只读离线检查：转换后 364 键严格匹配 scratch encoder；其本地权重与配置哈希分别为 `1e593b388b9a6be5a23c8aca460c4613f1984adcc5a811bfb98ac4e0be84c72e`、`f29d4378a09ed6cc0c1f812222b7305e33807b98a446ff6a04c30b73bc341ae7`。该哈希不证明下载来源、训练历史或许可；Cityscapes 微调是否从 ImageNet 初始化也尚未核实。

## 剩余阻塞

1. 取得适用于 ImageNet 和 Cityscapes 权重的明确许可与可追溯版本/预训练历史；否则各相关臂及对比 BLOCKED。
2. 统一并冻结三臂完整模型配置、初始化与训练划分，补齐来源/键校验自动测试；当前训练器尚无三来源完整实现。
3. 建立符合阶段 6 预注册的未开封、合法 holdout 并核验场景独立性；不足或无法证明之处标 UNKNOWN。不得复用已开封 holdout 作为新鲜集。
4. 按预注册训练、评测、记录 15 个 checkpoint 和种子级效应量；**尚未执行**。

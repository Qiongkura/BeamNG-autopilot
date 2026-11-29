# 阶段 6 权重许可：权利人公开资料补查

日期：2026-11-19。范围为固定的 `nvidia/mit-b2` revision `3bb39e8739149c3777d0325349b2a6c32c6413db` 和 `nvidia/segformer-b2-finetuned-cityscapes-1024-1024` revision `d633b2072669ca68d8f8e309de9b52bfdbf6bf72`，计划用途为非商业内部研究中的加载、微调、评估和保存派生 checkpoint。本文为证据记录而非法律意见；上游 `T16_STAGE6_WEIGHT_LICENSE_AUDIT_20261119.md` 的阻塞结论保留。

## 公开证据与条件性解释

1. 两份固定版本模型卡（[ImageNet](https://huggingface.co/nvidia/mit-b2/blob/3bb39e8739149c3777d0325349b2a6c32c6413db/README.md)、[Cityscapes](https://huggingface.co/nvidia/segformer-b2-finetuned-cityscapes-1024-1024/blob/d633b2072669ca68d8f8e309de9b52bfdbf6bf72/README.md)）均以“the license for this model”指向 [SegFormer LICENSE](https://github.com/NVlabs/SegFormer/blob/master/LICENSE)，这是许可与模型之间的直接公开链接；ImageNet 卡亦描述模型可用于微调。两卡由 Hugging Face 团队编写，不能将其直接当作 NVIDIA 针对本项目的个别确认。
2. [NVlabs 官方 README 固定版](https://github.com/NVlabs/SegFormer/blob/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32/README.md)将预训练模型与训练评测代码一起描述，并声明 SegFormer 仅限非商业研究或评估使用。此证据支持原始模型发布范围包括权重，但没有逐一确认两个 Hugging Face 转换文件的法律身份。
3. [NVlabs LICENSE 固定版](https://github.com/NVlabs/SegFormer/blob/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32/LICENSE)第 2.1 节给予受覆盖 Work 的复制与制作衍生作品等许可；第 3.3 节将 Work 及其衍生作品的非商业用途定义为研究或评估，并有 NVIDIA 及关联方例外。第 3.1/3.2 节另规定分发、通知和衍生作品条款。文本没有逐项写出权重、微调或保存 checkpoint。
4. **条件性解释**：如果这两份转换模型权重及其派生 checkpoint 属于该许可覆盖的 Work 或衍生作品，则上述复制、制作衍生作品与研究/评估条款为计划用途提供较强依据。模型卡的“模型许可”链接也支持此适用性，但它不等于找到逐项写明这两个固定版本微调和保存产物的权利人确认。“内部”不自动等于非商业研究；是否符合具体机构和使用背景仍需判断。
5. [Cityscapes 数据许可](https://www.cityscapes-dataset.com/license/)是独立的一层：非商业研究有条件允许，模型等抽象衍生物须满足相关条件；它既不替代模型权重许可，也不能由权重许可替代。ImageNet 数据和其他测试数据的许可也须分别审查。

## 结论与下一步

公开证据相比先前审计更强：模型卡明确说其链接是**模型的许可**，官方 README 也将预训练模型纳入发布描述；不应把它说成仅有一个无关的代码许可证链接。但尚未找到直接、无歧义地覆盖这两个固定转换文件及内部微调和保存派生 checkpoint 的权利人说明。按照阶段 6 当前预注册的保守门槛，**权重授权适用性仍为 UNKNOWN，预训练臂及相关对比 BLOCKED**；不凭未经确认的法律解释更改门槛或开始训练。

若取得权利人答复或项目有权作出许可审查决定的人员确认，应保存原文、固定版本、具体用途、条件和日期，再独立检查其他数据许可及技术门槛。此轮仅查公开资料，**未联系权利人、未发送邮件或公开 issue**；未训练、未评测、未读取最终集。

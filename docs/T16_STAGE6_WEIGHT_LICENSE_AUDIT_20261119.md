# 阶段 6：ImageNet 与 Cityscapes 权重许可核验

- 日期：2026-11-19；范围：预注册阶段 6 所述**内部非商业研究**，包括加载 encoder、sim-only 训练、内部评估和保存派生 checkpoint；不含商用、部署、再分发或对外发布。
- **许可门结论：BLOCKED / 权重授权范围 UNKNOWN。** 两份模型卡都把模型许可链接至 NVIDIA SegFormer 许可；该许可明确限制受覆盖作品及衍生作品用于研究或评估，但文本没有明确点名模型权重，未找到权利人针对这两个具体权重、其微调与保存产物的单独明确授权。内部研究符合已见用途方向，**不等于**已证明许可适用于所下载权重或所有拟议行为。依照阶段 6 预注册的许可门，ImageNet / Cityscapes 臂及涉及它们的对比暂不执行；Scratch 亦不得被当作完成三臂实验。
- 这是一项证据和项目门槛判断，不是法律意见；用户对项目执行的授权不能代替权利人的许可。

## 1. 模型权重和许可文本

| 权重 | 固定版本 | 已核对的发布者声明 | 内部研究判断 |
| --- | --- | --- | --- |
| ImageNet `nvidia/mit-b2` | `3bb39e8739149c3777d0325349b2a6c32c6413db` | [模型卡](https://huggingface.co/nvidia/mit-b2/blob/3bb39e8739149c3777d0325349b2a6c32c6413db/README.md)标 `license: other`，称可用于微调，并将模型许可链接至 SegFormer LICENSE | 微调是模型卡描述的预期用途；但权重是否属于许可文本所定义的受覆盖材料、派生 checkpoint 条件未被单独明确，**UNKNOWN** |
| Cityscapes `nvidia/segformer-b2-finetuned-cityscapes-1024-1024` | `d633b2072669ca68d8f8e309de9b52bfdbf6bf72` | [模型卡](https://huggingface.co/nvidia/segformer-b2-finetuned-cityscapes-1024-1024/blob/d633b2072669ca68d8f8e309de9b52bfdbf6bf72/README.md)标 `license: other` 并链接同一 LICENSE | 同上，另需考虑其训练数据相关条款；对阶段 6 的完整许可链 **UNKNOWN** |

两份卡均指向浮动的上游 LICENSE。核查的[固定版本 NVIDIA Source Code License for SegFormer](https://github.com/NVlabs/SegFormer/blob/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32/LICENSE)第 2 节对许可覆盖作品规定复制、修改等授权；第 3.3 节限制作品及衍生作品的使用或意图使用为“research or evaluation purposes only”，并为 NVIDIA 及其关联方规定例外；另有保留许可及通知、专利和终止等条件。文本未明确点名模型权重。固定版与模型卡浮动链接在各历史时间点的精确对应也未独立证明。

模型卡与该许可之间的链接是**支持适用性的线索**，不是单独的权利人确认；不能将 `other` 当作无限制许可，也不应仅因文件公开可下载而推定商用或分发获准。ImageNet 数据许可不自动等同于 ImageNet 预训练模型许可；没有建立具体训练数据到模型权利的完整链条。

## 2. Cityscapes 数据与其他数据

[Cityscapes 数据集许可](https://www.cityscapes-dataset.com/license/)面向非商业活动，包括研究，规定注册及访问条件，并禁止数据集及衍生物用于商业用途；符合条件的抽象衍生物可包含训练模型，前提包括不直接包含数据、不能恢复数据集或实质类似材料。使用数据的作品有引用要求。**该数据许可不能代替 NVIDIA 或其他权利人对权重的授权**；项目是否满足平台注册/机构条件以及派生模型是否满足不能恢复数据的条件尚未核实。

阶段 6 的 RLMD、comma10k、BDD 留出集还须各自核验来源、版本及许可；本审计不把 Cityscapes 条款套用于它们，也不授权对外发布图片、帧、指标或模型文件。

## 3. 解阻需要的证据和边界

1. 获取权利人或明确适用的权威许可说明，分别确认两个固定版本权重允许本项目拟议的内部非商业加载、微调、评估和保存派生 checkpoint，以及附带条件。保存来源、版本、日期和原文证据。若条件不能满足，保持 BLOCKED；不能仅凭用户授权或技术可加载性放行。
2. 分别核验 Cityscapes 数据及其他评测数据使用条件。涉及真实数据的发布或任何对外联系、分发、部署须另行评估并按适用授权办理。
3. 许可之外，阶段 6 仍有统一完整配置、来源选择实现和测试、5 个配对种子、独立 holdout 等未完成门。Cityscapes 模型卡描述的 ImageNet 预训练不证明起点与固定 ImageNet 文件完全相同。

此前来源与技术证据分别见 `T16_STAGE6_IMAGENET_SOURCE_AUDIT_20261119.md`、`T16_STAGE6_CITYSCAPES_SOURCE_AUDIT_20261119.md`；本次未训练、未评测或修改既有权重，不读取最终集。阶段 5 历史研究不因本审计自动获得权利或改变结果证据等级。

# 阶段 6 训练与数据准备状态（非最终评测结果）

- 日期：2026-11-19；预注册 `T16_STAGE6_PRETRAIN_SOURCES_PREREG_20261119.md`，许可门修订 `T16_STAGE6_LICENSE_AMENDMENT_20261119.md`。**状态：15 次训练完成；真实域 holdout 和评测未执行。**
- 修订记录模型卡链接模型许可与研究用途的条件性解释，并保留权重许可适用性不确定，不商用、不部署、不分发；不能称已获得权利人单独授权。

## 训练

三臂 scratch / ImageNet / Cityscapes × seed 42–46 均完成。每臂按预注册 sim-only、fold C、20 epoch × 50 step、batch 8、lr 3.5e-4、448×448；不使用真实域 holdout 选模。每个 seed 的三臂 `segformer_config`、非 MiT 初始化哈希、train/val 帧及目录、折哈希、代码哈希、环境、训练随机数重置种子、其他训练参数经脚本比较均 PASS；15 个 best checkpoint 已生成 SHA-256 清单 `I:\projects\tmp_stage3p\stage6_checkpoint_hashes_20261119.json`。配对校验文件和训练日志保存在 `data/road_perception_models/stage6_control_20261119/`。核验只证明记录中这些字段一致，不证明所有硬件计算逐步确定。

训练器通过显式 `--stage6-source` 实现相同 scratch 配置后只替换 encoder，预训练权重使用固定 SHA-256 验证与严格键/形状匹配；原默认路径保留。权重头部不载入。实际三个来源的本地兼容核验详见阶段 6 来源审计；Cityscapes 相对 ImageNet 不可解释为已证明仅改变一项数据的纯因果效应。

## 未完成的数据和评测门

- RLMD 镜像卡标 MIT，但尚未找到覆盖原始图像和标签的权利人独立许可声明；标 **UNKNOWN**。
- BDD 官方许可提供研究用途条件，但所用第三方镜像来源链与通知条件尚未独立核实；标 **UNKNOWN**。comma10k 官方许可信息已找到，但全部历史报告数据、视频组排除清单尚未形成经独立复核的输入包。
- 两批已开封留出集和本地 train/val 文件名已盘点，但不能据此证明所有历史暴露都已覆盖。RLMD/BDD 缺少可验证组映射，comma 的 ±10 秒不证明场景独立；场景独立性 **UNKNOWN**。
- 抽样器和统计工具仅通过合成测试；没有形成或冻结真实新抽样清单、没有下载新帧、没有对阶段 6 新模型作真实域推理。按预注册，不用配额不足或许可未核验的数据代替；**效果量、CI、UP/DOWN 和对级结论均 UNKNOWN**。不得以 sim 内部验证分代替真实域结果。

## 验证

`tests/test_stage6_initialization.py`、`tests/test_road_perception.py`、`tests/test_road_loss_timer.py` 共 31 项通过（pytest 输出 31 个通过标记；TorchScript 弃用警告）；`m5_debt_meter.py --check` OK；BeamNG 进程 0，训练进程 0。未提交、未推送；未创建适用提交，单提交范围检查不适用。未读取最终集。原有用户修改及历史证据未删除。

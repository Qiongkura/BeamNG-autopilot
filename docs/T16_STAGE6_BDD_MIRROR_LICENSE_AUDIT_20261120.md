# 阶段 6：BDD 固定镜像来源及许可通知链

日期：2026-11-20；性质：只读核查公开模型/数据说明和目录元数据，不是法律意见。未下载图片或标签、未读取最终集帧。结论：**固定镜像附有数据许可通知，但其数据实际来源和与官方发布物的内容一致性尚未独立证实；阶段 6 数据资格不能仅凭本审计放行。**

## 1. 固定来源与发布者自述

候选为 Hugging Face 第三方镜像 [`dronefreak/BDD100K-Semantic-Segmentation`](https://huggingface.co/datasets/dronefreak/BDD100K-Semantic-Segmentation/tree/ad52fb95eaace2df06774e81e37eba2ea1f83519)，固定 revision `ad52fb95eaace2df06774e81e37eba2ea1f83519`；[固定版本 API](https://huggingface.co/api/datasets/dronefreak/BDD100K-Semantic-Segmentation/revision/ad52fb95eaace2df06774e81e37eba2ea1f83519)标识该 revision 与发布者 `dronefreak`，不是 BDD 官方发布的身份。

[镜像固定版 README](https://huggingface.co/datasets/dronefreak/BDD100K-Semantic-Segmentation/raw/ad52fb95eaace2df06774e81e37eba2ea1f83519/README.md)自称为非官方再分发、来源于官方注册下载、未改变原始图像和掩码像素，且不主张数据所有权。这些是**维护者自述**；本次没有取得官方原包或对照文件内容，不能证明实际来源和逐文件一致，也不能从目录名证明再分发合规。

README 称不含 test 集并描述旧分片布局；但[固定版本目录元数据](https://huggingface.co/api/datasets/dronefreak/BDD100K-Semantic-Segmentation/tree/ad52fb95eaace2df06774e81e37eba2ea1f83519/data/images_10k/10k)列有 `test`、`train`、`val` 目录，实际布局与 README 不一致。因此 README 不能被当作该修订的可靠完整文件清单。本次没有读取 test 帧内容。历史一次查询返回 test 路径的事件已登记在 `T16_STAGE6_HOLDOUT_SOURCE_AUDIT_20261120.md`。

## 2. 官方数据许可与镜像通知

[BDD100K 官方固定版数据及标签许可](https://github.com/bdd100k/bdd100k/blob/6144873b651486cb89ab86e6229f5316f96107e6/doc/source/license.rst)注明版权人为 **The Regents of the University of California**，允许教育、研究和非营利用途下使用、复制、修改及分发，条件包括在副本、修改和分发物中保留 Regents 版权声明、许可授权段落以及其后的两段责任与无担保免责声明。商业权限只针对条款明确列出的主体及条件，不能推定一般商业使用获准。BDD 代码仓库的 BSD 许可不能代替数据和标签许可。

固定镜像 README 的许可部分转载 Regents 版权、授权段落及两段免责声明，同时链接官方数据许可；根目录没有单独 LICENSE 文件。因此**README 层面已找到通知文本**，但尚不能证明每个具体副本、修改或分发环节都满足官方许可的通知要求；镜像自己的非官方免责声明与 Regents 的许可免责声明也应区分。本项目若使用合格的副本，需保存完整指定通知并核验具体用途和适用条件，不仅写论文引用或链接。

[官方固定版下载说明](https://github.com/bdd100k/bdd100k/blob/9ac17c6c7c51d2fc83065fccd707cd5b1882a293/doc/source/download.rst)指向 ETH 数据目录并说明下载即接受许可；其中部分官方包列有 MD5，可在取得相同版本完整包时作为一致性线索，但 MD5、来源身份及再分发权利属于不同问题，不能互相替代。之前查询该目录连接失败，不能声称永久不可访问。

## 3. 已核路径范围与尚未证实事项

先前固定版本分页文件树已按图像 stem 和去除 `_train_id` 的标签 stem 核得 train 7000、val 1000 路径对，见 `T16_STAGE6_HOLDOUT_SOURCE_AUDIT_20261120.md` 及其 `upstream_metadata_20261120_audit_04` 证据。这是元数据层存在性与命名配对，**不是**图像/标签内容、标注质量、合法来源或场景独立性的证明。

仍为 UNKNOWN：镜像实际文件与官方发行物逐文件对应；上传者取得数据的方式和各分发环节的通知合规；具体拟用子集和历史暴露/场景分组的独立性。镜像声明、官方许可与文件树匹配提供研究用途的相关依据，但不能单凭三者证明完整来源链或满足阶段 6 预注册的全部资格门。

## 4. 影响与后续

- 为每套拟用数据保留固定 revision、原始元数据哈希、官方完整许可/版权/免责声明、来源与排除清单；核实许可实际适用及通知要求，再与图像标签路径和历史排除证据一起做独立复核。
- 若不能验证来源或授权范围，BDD 格标 UNKNOWN / INSUFFICIENT，不拿历史 holdout 充当新鲜数据；其他 RLMD、comma 数据源分别处理。
- 本次未训练或评测；阶段 6 效果量仍 UNKNOWN，不晋级、不部署、不重新导出历史数据。

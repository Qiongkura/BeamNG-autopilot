# 阶段 6：固定版 RLMD ZIP 配对及许可依据

日期：2026-11-20。只核验上游元数据及许可材料，未下载或解压图片、标签，也未读取最终集帧。结论：**固定版中央目录路径配对通过；许可及内容资格尚为 UNKNOWN，阶段 6 正式抽样仍不可放行。**

## 1. 固定来源与读取方法

固定 revision `a1f0fdbcb3f56c0a6cc999c7dbf860d67246bbb0` 的 [RLMD 1080p ZIP](https://huggingface.co/datasets/veetinator/Road_Line_Marking_Dataset/resolve/a1f0fdbcb3f56c0a6cc999c7dbf860d67246bbb0/RLMD_1080p-20250613T030116Z-1-001.zip)，重定向响应的 `X-Repo-Commit` 与指定修订一致。仅以 HTTP Range 取 ZIP 末尾 22 字节与中央目录 704,158 字节，两次均返回 206，`Content-Range` 与长度符合请求；档案总长 1,356,808,912 字节。中央目录 SHA-256 `414aac7063fb0ecd90511be1a7e35d390e9176fdaa70fbb37086c787d24804dc`。

发布方声明完整 ZIP SHA-256 `1269c85675a04fbb0f48cb48517d2fd8e8f8614b7364146f28355b19dee845c4`，**未下载完整 ZIP，未独立验证此哈希**。详细 HTTP 响应、字节与脚本证据在 `I:\projects\tmp_stage3p\rlmd_range_audit_20261120_01\` 及 `rlmd_range_audit_20261120_analyze.py`；目录及配对分析以 `rlmd_range_audit_20261120_02\evidence.json`、`pairs.csv` 为准，`pairs.csv` SHA-256 `109702703fa4d3ff67c7e5ab51142dc37081f867648e93bab4738f7b961a31d4`。`_01` 中有错误扩展名规则的初版分析，保留但不作为结果。

## 2. 图片和标签路径配对

配对规则：同 split 内大小写敏感的 filename stem，`RLMD_1080p/images/{split}/<stem>.jpg` 对 `RLMD_1080p/labels/{split}/<stem>.png`，不做额外名称归一化。

| split | 图片 | 标签 | 一对一匹配 | 缺图片 | 缺标签 | 重复 stem |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 1737 | 1737 | 1737 | 0 | 0 | 0 |
| val | 400 | 400 | 400 | 0 | 0 | 0 |

中央目录 4275 条，除图片/标签外有 `RLMD_1080p/rlmd.csv` 一条；完全重复路径为 0，train 与 val 共有 stem 为 0。这证明中央目录中按规则的路径配对，**不证明**压缩包本地文件头与目录一致、CRC、文件可解码、图像/标注像素对齐、语义质量、历史污染或场景独立。

## 3. 许可依据与未知范围

- [固定版镜像数据卡](https://huggingface.co/datasets/veetinator/Road_Line_Marking_Dataset/raw/a1f0fdbcb3f56c0a6cc999c7dbf860d67246bbb0/README.md)声明 `license: mit`，描述 2137 张驾驶图像、25 类人工多边形标注，引用原始论文。这是镜像发布方对许可的声明。
- [原作者仓库固定版 README](https://github.com/stu9113611/RLMD/blob/e4b694f0b08a5f1de88eb322830c124799a39afe/README.md)描述数据并提供下载链接和论文引用要求；[根目录](https://github.com/stu9113611/RLMD/tree/e4b694f0b08a5f1de88eb322830c124799a39afe)未见 LICENSE。未检查作者下载目录内容，不能断言其中不存在许可。
- 未找到原始权利人明确针对全部图像与标签的许可文本，也未独立核验镜像与原始发布逐文件一致或上传者的转授权。镜像 MIT 标签不能自行证明全部第三方权利；本项目暂以**许可适用范围 UNKNOWN**记录，不推断不能研究，也不声称已通过权利人授权核验。

## 4. 对阶段 6 的影响

来源文件树的配对缺口已补齐，相关证据可作为日后 source manifest 的输入；但正式抽样仍受许可依据、其他数据源和历史排除覆盖等门槛制约。不得把路径匹配标为标签质量通过或场景独立通过。没有生成新候选清单、没有训练/评测新模型或消费最终集。详见 `T16_STAGE6_HOLDOUT_SOURCE_AUDIT_20261120.md`。

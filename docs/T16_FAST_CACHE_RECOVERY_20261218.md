# T16 快速缓存误删事故与重建取证（2026-12-18）

> 状态：**已恢复**。`G:\fast_cache_768_v2` 由 `scripts/prepare_fast_cache.py`
> 按冻结口径全量重建，`G:\fast_cache_768_v4` 的三个 NTFS junction 重新可解析，
> 文件数/字节数与预注册记录逐项吻合，750 个幸存旧缓存文件逐字节哈希一致。
> 本文是运维取证记录：`diagnostic_only=true`、`promotion_eligible=false`、
> `human_line_signoff=false`。未修改任何阈值/模型/训练数据/冻结预注册/评估
> 产物；未训练、未部署、未连接游戏、未实车。

## 1. 事故

另一个代理在 G: 盘清理时删除了 `G:\fast_cache_768_v2`（24.36 GiB），判断依据是
"v4 与 v2 的对应目录体积相同，因此 v2 是冗余副本"。该比较是错的：

- `G:\fast_cache_768_v4\{bdd100k_seg,comma10k,rlmd}` 不是副本，而是指向
  `G:\fast_cache_768_v2\{...}` 的 **NTFS junction**（`dir /AL` 显示
  `<JUNCTION> ... [\??\G:\fast_cache_768_v2\...]`）。
- 通过 junction 量 v4 的目录，量到的就是 v2 自己；"两边一样大"恰恰是
  reparse point 生效的证据，不是冗余的证据。`os.walk`/`Path.rglob`/
  `shutil.disk_usage` 类比较同样不会自动揭穿这一点。
- 删除 v2 后三个 junction 全部悬空；`ceymo`（2887 个 npz，6.25 GiB）是真实
  目录，未受影响。`G:\fast_cache_768_v4$d` 是另一条指向
  `G:\fast_cache_768_v2$d` 的悬空 junction，二者均未在代码/文档/训练命令中
  被引用，属遗留垃圾，本次不动。

**教训（已写入操作纪律）**：删除前先查 reparse 属性
（`FILE_ATTRIBUTE_REPARSE_POINT = 0x400`、`os.readlink`），把"路径"当"数据"
之前先确认它是不是链接。仓库侧复核：`logs/`、`data/`、`assets/`、`docs/` 下
**无任何 reparse point**（`logs/_scan_reparse.py` 扫描结果为空），因此本会话
早些时候的冷归档（`logs/cold_archive/cold_20261218_113742/`，只动仓库
`logs/`）没有移动任何 junction 目标，与本次事故无关。

## 2. 为什么必须重建而不是降级链接

另一个代理给出的 B 方案是让 v4 链到 `data/fast_cache_768`（3.62 GB 小缓存：
bdd 500 / comma 320 / rlmd 750 npz）。不可接受：该池子缺少 Stage 8 大镜像的
7,340 BDD 与 2,400 comma 样本，会把 CN-Road-V1/V2 对照的基础池从 10,484
降到 1,570，冻结的 V2/V3c/V4 结果将无法在同一数据口径下复核。

## 3. 重建口径与可复现性

| 项 | 值 |
| --- | --- |
| 命令 | `prepare_fast_cache.py --datasets rlmd,bdd100k_seg,comma10k --real-root data/real_datasets/stage8_realfull --out-dir G:/fast_cache_768_v2 --max-long-side 768 --workers 8` |
| 计划样本 | 10,490（`collect_tasks` 干跑：bdd 6580+760、comma 2400、rlmd 650+100） |
| 实际写入 | **10,484**，failed=6 |
| 失败样本 | 6 个 BDD 横竖转置坏对（图 1280×720 / 标注 720×1280），与预注册 §D8-c 记录完全一致；解码器 fail-closed，未写半成品 |
| 耗时 | 168.8 s（workers=8，G: NVMe） |

**复现性证据（先验证再全量）**：

1. 四个底层解码函数 `decode_rlmd_mask_rgb`、`decode_comma10k_mask_rgb`、
   `decode_bdd100k_train_id`、`decode_bdd100k_offroad_negatives` 自缓存构建
   提交 `4d01d4a`（2026-11-21）起与 HEAD 逐行相同；`prepare_fast_cache.py`
   自入仓提交 `ae029dd` 起无改动。
2. 2 样本冒烟（`--limit 2 --datasets rlmd`）重建后与幸存的 V1 缓存
   `data/fast_cache_768/rlmd/{train,val}` 比对：5 个数组
   (`rgb/road/lane/symbol/sub`) 逐值相等，且 **npz 容器整体 SHA256 相同**
   （`4a9e0262...`、`706a529e...`、`0119885f...`、`6be6e544...`）。npz 为
   `ZIP_STORED` 且条目时间戳固定，所以重建是逐字节可复现的，不只是逐数组
   等价。
3. 全量重建完成后，对全部 750 个幸存 rlmd 文件做逐文件 SHA256 比对：
   **750/750 byte_identical，0 差异，0 缺失**。这是"重建内容 == 原缓存内容"
   的直接证据；其余 9,734 个文件无幸存副本可比，但其解码/缩放/写盘路径与
   这 750 个完全相同，且计划清单与 §D8-f 逐域吻合。

## 4. 恢复后核验

| 检查 | 结果 |
| --- | --- |
| `G:\fast_cache_768_v4\{bdd,comma,rlmd}\train` 可解析 | OK（6576 / 2400 / 650 npz） |
| 逐域计数 | bdd 6576+758、comma 2400+0、rlmd 650+100 = **10,484** |
| 总字节 | 26,158,750,904 B = **26.16 GB / 24.36 GiB**，与预注册 §D8-f、§10.10 记录的 "10,484 files, 26.16 GB" 一致 |
| 零字节 / `.part` 残留 | 0 / 0 |
| `FastCacheDataset("G:/fast_cache_768_v4", ...)` | train len=**11,725**（9,626 + ceymo 2,099）、val len=**858**；`image (3,640,640)`、`road/line/lane/symbol (640,640)`、`qual_mask (4,)` |
| `ceymo` | 2887 npz / 6.25 GiB，未动 |

train 池 11,725 与预注册 §V4 "ceymo train 2099 + 9,626" 的描述一致；val 858
与 §D8-f 一致（ceymo test 788 缓存存在但按规则排除在训练池外）。

## 5. 证据文件

目录 `logs/experiments/fast_cache_rebuild_20261218/`（不随 git 提交，按仓库
惯例留在 `logs/`）：

| 文件 | SHA256 |
| --- | --- |
| `prestate.txt` | `08344cec2b0c5addc03c9159b1604eff40235365ee737e25d0be81805a5f1b77` |
| `rebuild.log` | `8b352179c2e2942e3121ce86068431228aa4bcfae491b9d9cf69dd47efe45bb5` |
| `smoke/rlmd/train/1010.npz` | `4a9e026246cf6b7f353e7a41421a7e0598bf50136d1bd434f678dae79b3d61ef` |
| `smoke/rlmd/train/1030.npz` | `706a529eca9a8aa1a2aae740bdbda60ee1bfdaa3d0d5f26c16aa58d619f85143` |
| `smoke/rlmd/val/12610.npz` | `0119885f85d9df27062c1ba33cd93c6ec11a6dd896b9c3b05f7fba56bcabb0ab` |
| `smoke/rlmd/val/12710.npz` | `6be6e544c519bd60cb2af52f21794cd0d8215693d353dca76b4b3dccfbf2ac70` |

## 6. 未做与边界

- 未训练、未启动任何 CN-Road/V5 运行，未改动 `ceymo` 或 junction 结构，
  未删除 G: 上任何内容。
- `G:\fast_cache_768_v4$d` / `G:\fast_cache_768_v2$d` 两条悬空遗留 junction
  保持原样；需删除时应先确认无引用再处理，不在本次范围。
- 本记录不改变任何冻结结论：V2/V3c/V4 的评估数字、`promotion_pass=false`、
  Round-2 状态均不变。缓存恢复只是让既有命令在同一数据口径下重新可跑。
- `human_line_signoff=false`；本文不是人工签认，也不构成部署/训练授权。

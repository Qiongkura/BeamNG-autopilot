# 原生 536×403 分割训练集采集预注册（2026-12-11）

> 状态：**已预注册，未执行**。本文件先冻结口径，再开始采集；采集后只按本
> 文件验收，不按结果回调阈值。
> 驱动脚本：`scripts/m5_collect_seg.py`（1076×806 Tech 相机渲染，落盘
> 536×403）；审计脚本：`scripts/m5_seg_dataset_audit.py`。
> 背景：现行训练池只有 164 帧、单一 east_coast_usa；审阅要求把有效去重
> 训练帧扩到 ≥1000（≥10×），并覆盖 ≥3 张地图与晴天/强斑驳阴影两类路段。

## 0. 硬约束（缺一不可）

1. **100% 原生 536×403**：每帧 `colour.shape == (403, 536, 3)`、
   `label.shape == (403, 536)`、`annotation_raw.shape == (806, 1076, 3)`。
   禁止 192×144 上采样帧、禁止把旧低分辨率帧混入。审计脚本不查分辨率，
   因此另做逐帧形状断言（见 §5），断言输出随审计一起留档。
2. **≥3 张地图**：本预注册用 4 张：`west_coast_usa`、`east_coast_usa`
   （训练）；`italy`、`utah`（验证）。每张地图的第一条运行用
   `--launch --map <map>` 由采集器启动并加载目标地图；第二条去掉
   `--launch`，attach 复用会话。落盘地图一律从运行会话读取
   （`meta.map_name` 必须等于 `bng.scenario.get_current().level`），
   不靠 `--map` 猜。
3. **有效去重训练帧 ≥1000**，验证帧 150–200；有效帧定义与去重见 §2。
4. **零泄漏切分**：按地图切——训练只含 west/east，验证只含 italy/utah；
   不共享任何地图。若将来改为同图切分，段起点间距必须 ≥500 m 且道路 id
   不重叠；本预注册不使用同图切分。
5. **冻结判据不变**：s57 的三条判据、`s57_async2v2_prereg.json` 的趟次/
   顺序/2.0 Hz/阈值/模型都不动；部署权重在训练与三 seed 通过前保持
   `fb643d5af3d5967e61a623df9265344567ea933fa0b89c1635307dc463d47e22`；
   至少 3 个 seed 通过后才谈替换。
6. **训练前先修边角**：`--aug-dappled-shadow` / `--aug-scale` 预设、
   `reanchor_checkpoint_pair` 的无 val 覆盖/非幂等/空帧 BN 重置必须先修；
   本预注册**不授权**训练。

## 1. 采集配置（数字先定死）

| 用途 | 地图 | 运行名 | seed | 段数×每段帧 | 原始帧 |
|---|---|---|---:|---|---:|
| 训练 | west_coast_usa | `native536_pool_west_a` | 20261212 | 3×300 | 900 |
| 训练 | west_coast_usa | `native536_pool_west_b` | 20261213 | 3×300 | 900 |
| 训练 | east_coast_usa | `native536_pool_east_a` | 20261214 | 3×300 | 900 |
| 训练 | east_coast_usa | `native536_pool_east_b` | 20261215 | 3×300 | 900 |
| 验证 | italy | `native536_pool_italy_a` | 20261216 | 2×300 | 600 |
| 验证 | italy | `native536_pool_italy_b` | 20261217 | 2×300 | 600 |
| 验证 | utah | `native536_pool_utah_a` | 20261218 | 2×300 | 600 |
| 验证 | utah | `native536_pool_utah_b` | 20261219 | 2×300 | 600 |

合计原始 6000 帧。每段 = 4.0 Hz × 300 帧 = 75 s，8 m/s 约 600 m；段起点由
路网随机节点给出，同一次运行内相邻段起点 ≥200 m（脚本默认
`MIN_SEGMENT_DIST_M`）。地图切换由操作者把 Tech 会话加载到目标地图后，
采集器 attach 并读取会话地图；**不通过修改 key/时钟绕过许可**。

统一命令（每条一次运行；每个地图的第一条带 `--launch --map`，第二条
去掉 `--launch` attach 到同一会话）：

```
.venv\Scripts\python.exe scripts\m5_collect_seg.py --runtime tech ^
  --map west_coast_usa --launch ^
  --segments 3 --frames-per-seg 300 --rate 4.0 --speed 8.0 ^
  --seed 20261212 --run native536_pool_west_a
```

验证图的两条运行把 `--segments` 改为 2。运行前必须确认：
`meta.json` 含 `map_name`（会话值，不是 `"italy"` 兜底）、
`map_name_source`、`segments`、`frames_per_seg`、`rate`、`speed`、`seed`、
`source_id`。`--map` 在 attach 模式下只做期望值校验；实际地图以会话为准。

## 2. 有效帧与去重（先定口径，再看数据）

- **有效帧**：`road_pixels >= 21600`（536×403 = 216008 的 10%）；`colour`/
  `label`/`annotation_raw` 形状合规；`annotation` 与 `label` 同源；通过
  `m5_seg_dataset_audit.py` 的路面真值质量检查。
  `road_pixels` 只计 `ASPHALT`/`STREET`/`RESTRICTED_STREET`/`COBBLESTONE`
  四类，土路/沙/草不计入——这是剔除“随机点落在土路”的硬筛。
- **无标线负帧上限**：`line_pixels == 0` 的保留帧不得超过该 split 的 20%；
  负帧是合法样本，但不得让训练集退化成“全无标线”。
- **精确去重**：对 `colour.tobytes() + label.tobytes()` 取 SHA-256，按
  `t_wall` 保留首次出现。
- **位姿去重**：`(x, y)` 量化到 0.5 m、`heading` 量化到 2°，同桶保留首次；
  防止 4 Hz 连拍在停车/堵车时堆近似帧。
- **漏斗必须报告**：每运行 `原始 → 形状合规 → 有效 → 精确去重 → 位姿去重`，
  以及按地图/段/类别的保留数。训练池 ≥1000 以**位姿去重后**计数。

## 3. 晴天 / 强斑驳阴影配额（分类器先冻结）

只在 `label == 1` 的路面像素上算亮度：
`luma = 0.299R + 0.587G + 0.114B`；`dark_frac` = 路面像素中 `luma < 70`
的比例；`p10` = 路面 `luma` 的 10 百分位。

- 单帧：**sunny** = `dark_frac <= 0.10` 且 `p10 >= 80`；
  **shadow** = `dark_frac >= 0.35` 或 `p10 <= 60`；其余为 mixed。
- 单段：该段 ≥60% 帧为 sunny → sunny 段；≥40% 帧为 shadow → shadow 段；
  其余 mixed。段长 300 帧，分类看整段，不看单帧。
- 配额：
  - 训练：≥12 段，其中 ≥4 sunny、≥4 shadow；去重后 sunny/shadow 帧各
    ≥250。
  - 验证：150–200 帧，覆盖 ≥2 张地图（italy+utah），其中 ≥60 sunny、
    ≥60 shadow；按段分层抽，不按帧随机抽。

标定依据（现有 270 张 east_coast 原生 536 帧，仅用于证明阈值有区分度）：
`dark_frac` 的 p25/p50/p75/p90 = 0.0/0.1/0.3/0.5；`p10` 的
p25/p50/p75/p90 = 63.4/70.8/108.6/124.3；`dark_frac>=0.2` 的有 86 帧，
`>=0.35` 43 帧，`p10<=60` 37 帧。若新地图凑不满某类 4 段，**补采**，
不移动上述阈值。阴影分类只做数据分层，永不作为模型输入或标签。

## 4. 切分与泄漏规则

- 训练：`west_coast_usa` + `east_coast_usa` 的全部 4 次运行。
- 验证：`italy` + `utah` 的全部 4 次运行，按 §3 配额抽 150–200 帧。
- 地图级零重叠；训练/验证不共享地图、不共享段起点、不共享帧内容。
- **排除**现有 `run_native536_shadow_20261209e/f/g`（270 帧，east coast）：
  它们是同地图旧批次、meta 缺 `segments/rate`，且可能与新 east 运行路线
  重叠；本预注册不把它们计入 ≥1000，也不放进验证。
- 不做帧级随机切分；不把同一段的前后帧分到两边。

## 5. 审计门（采集后、训练前）

```
.venv\Scripts\python.exe scripts\m5_seg_dataset_audit.py ^
  --runs logs\m5_seg\run_native536_pool_west_a ^
         logs\m5_seg\run_native536_pool_west_b ^
         logs\m5_seg\run_native536_pool_east_a ^
         logs\m5_seg\run_native536_pool_east_b ^
         logs\m5_seg\run_native536_pool_italy_a ^
         logs\m5_seg\run_native536_pool_italy_b ^
         logs\m5_seg\run_native536_pool_utah_a ^
         logs\m5_seg\run_native536_pool_utah_b ^
  --digest-scan
```

分辨率断言（审计不查，逐帧硬断言，输出留档）：

```
.venv\Scripts\python.exe -c "import glob,numpy as np,sys; \
bad=[p for p in glob.glob('logs/m5_seg/run_native536_pool_*/frame_*.npz') \
if (lambda z:(z['colour'].shape!=(403,536,3) or z['label'].shape!=(403,536) \
or z['annotation_raw'].shape!=(806,1076,3)))(np.load(p))]; \
print('frames',len(glob.glob('logs/m5_seg/run_native536_pool_*/frame_*.npz')), \
'bad',len(bad)); sys.exit(1 if bad else 0)"
```

通过条件：审计无泄漏组、各通道覆盖达标、路面真值质量达标、分辨率断言
`bad=0`、§2 漏斗与 §3 配额达标。任一不达标 → 停止并报告，不进入训练。

## 6. 本预注册不授权的事项

- 不启动训练、不跑 3 seed、不替换部署权重。
- 不改 s57 预注册文件、三条判据、趟次/顺序/2.0 Hz/阈值/模型。
- 不把 164 帧旧池用于调参，不因配额不足放宽阈值。
- 不使用 192×144/上采样帧，不把旧 270 帧混入新池。
- 不修改/伪造 `tech.key`、不回拨时钟、不绕许可。

## 7. 风险与停止条件

1. 路网随机点落在土路/建筑（Stage 8 已在 east/utah 实测）：`road_pixels`
   硬筛剔除；单次运行有效率 <30% → 停止并报告，不硬凑。
2. AI span 模式卡死/碰撞导致某段实际帧数不足：以落盘实际帧计，漏斗里
   如实报告；不足则补采。
3. 游戏崩溃或许可异常：停止采集，按官方续期/支持流程处理，不碰 key。
4. 任一 split 凑不满 §3 配额：停止并报告，不移动分类阈值、不换判据。

## 8.  provenance

- 采集日：2026-12-12 起；操作者：本项目自动代理；工具提交：采集前记录
  `git rev-parse HEAD`。
- 部署权重：`fb643d5af3d5967e61a623df9265344567ea933fa0b89c1635307dc463d47e22`。
- 旧池：164 帧；s57 冻结读数见 `s57_async2v2_prereg.json` /
  `s57_async2v2_summary.json`。

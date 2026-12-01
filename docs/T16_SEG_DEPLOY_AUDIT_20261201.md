# 审计：部署分割权重缺失与「静默退经典 CV」

> 日期：2026-12-01。承接 `T16_STAGE34_R3_CORRECTION_20261201.md` §5 第 2 步。
> 只审计，不改代码。以下每条都标注**已验证**或**未验证**。

## 1. 事实

### 1.1 默认部署路径没有权重（已验证）

```
$ ls logs/m5_seg/seg_model/best.pt
No such file or directory
```

`logs/m5_seg/` 下确实有已训练的 checkpoint：

```
seg_model_v14_utah_line/best.pt
seg_model_v15_foldA/best.pt
seg_model_v15_foldB/best.pt
seg_model_v15_foldC/best.pt
seg_ablation_A1/best.pt
...
```

但 `default_model_path()` 只认两个位置（`segmentation.py:469-482`）：

1. `logs/m5_seg/seg_model/by_map/<map>/best.pt`
2. `logs/m5_seg/seg_model/best.pt`

**两个都不存在。** 研究 checkpoint 不在这两个位置，且代码明确拒绝回退到它们：

> 不静默回退到任何研究 checkpoint：部署权重缺失必须 fail-closed
> （Segmenter 抛 FileNotFoundError → 感知禁用），否则一次文件丢失就会
> 让全部默认路径悄悄换成一个未过晋级门的模型（2026-11-05 复核）。

**这条设计是对的**，不该改。

### 1.2 四趟实车全部退到经典 CV（已验证）

| 检查 | 结果 |
|---|---|
| `s33_live_r1/r2/r3`、`s34_live_r1/r2/r3` 的 `session.json` `config.seg_model` | 全部 `null` |
| `config.line_seg_model` | 全部 `null` |
| `logs/stage16/s34_mask_r3/*_line.npy` | 14/14 全零（`sum=0, max=0`）|

### 1.3 实车的降级路径是「打印一行，然后继续」（已验证代码）

`fsd_drive.py:1857-1863`：

```python
try:
    from beamng_autopilot.vision.segmentation import Segmenter
    _seg = Segmenter(post_norm_width=_post_norm)
    print("[fsd-drive] segmentation model (UNPINNED default): "
          f"{_seg.model_path}")
except Exception as _seg_e:
    print(f"[fsd-drive] segmentation model disabled: {_seg_e}")
```

`Segmenter()` 无参构造 → `default_model_path()` 返回 `None` → 抛
`FileNotFoundError` → 捕获 → 打印 → `_seg = None` → `SemanticHead`
只用经典 CV。

**没有异常上抛，没有非零退出码，没有结构化记录。** 实车继续跑完整 40 s，
产出看起来完全正常的 telemetry，只是所有感知都是经典 CV 的成绩。

### 1.4 报告里读不出这件事（已验证）

`session.json` 的 `config` 块只记录 CLI 参数：

```json
{"seg_model": null, "seg_model2": null, "line_seg_model": null,
 "seg_post_norm_width": null}
```

`seg_model: null` 的语义是「用户没指定」，**不是**「模型没加载成功」。
两者在报告里长得一模一样。任何读这份 session 的人（包括我上一轮）都会
默认「null = 用默认部署权重」，而实际是**没有任何模型**。

## 2. 为什么这是问题

AGENTS.md 与预注册都要求「实车验收结果必须可归因」。当前状态下：

- 一份写着 `seg_model: null` 的 session，无法区分「跑的是默认部署模型」
  和「根本没有模型、全程经典 CV」；
- 本次审计前，**s33 和 s34 共六趟实车（将近 4 分钟的驾驶数据）被我当作
  「带学习分割的 FSD 结果」分析**，实际全是经典 CV；
- 上一轮我把 r3 的 49% PU 归因为「融合层自锁」，部分正是建立在这个
  错误前提上（以为 `conf 0.29` 是模型输出质量，实际是 `_cap_mirror_conf`
  对经典 CV 检出的钳位）。

**这不是安全门问题，是可观测性问题**：fail-closed 的设计是对的，
但降级事实没有被记进任何可机器读取的地方。

## 3. 建议的修法（尚未实施）

**只加可观测性，不动任何门限与降级策略。**

1. `fsd_drive.py` 在 `_seg is None` 时，把原因写进 `_run_record`，
   例如 `seg_status = {"loaded": false, "reason": "...", "kind": "classic_cv"}`；
   成功时记 `{"loaded": true, "path": "..."}`。
2. `session.json` 的 `config` 块保留 CLI 原值不动，新增独立的
   `resolved` 块记录**实际生效**的路径/降级原因。
3. 报告模板（`docs/REPORT_FORMAT.md`）增加一行强制项：
   「本轮感知来源：学习分割（路径）/ 经典 CV（原因）」。
4. **不**把 `seg_model: null` 当成「用默认权重」——语义要在字段名或
   文档里说清。

这些都是纯记录改动，不触碰 `RISK_*`、不碰跟踪器、不改任何阈值。

## 4. 明确不做

- **不动** `default_model_path()` 的 fail-closed 语义，不把研究 checkpoint
  加进回退链。当前的拒绝是正确的。
- **不擅自**把某个 `seg_model_v1x/best.pt` 部署成 `seg_model/best.pt`。
  部署哪个 checkpoint 需要看晋级门结论（§5.1），不是我能拍板的。
- **不**因为没有模型就调任何配对阈值。

## 5. 待决

### 5.1 哪个 checkpoint 应承担 `--seg-model`？（未决，但有了关键线索）

`logs/m5_seg/` 下有 v14_utah_line、v15_foldA/B/C、ablation_A1、
`seg_model_matbal_*` 等多个 `best.pt`。**没有一个是「部署位」**。

三条相关事实（已验证）：

1. `beamng_autopilot/pinned_weights.json` 把 `logs/m5_seg/seg_model/best.pt`
   标为 `"multi-map joint fallback (current deployed default)"`——
   **但该文件不存在**。pin 清单与磁盘实际状态不一致。
2. `logs/` 整个在 `.gitignore` 里（`.gitignore:22`），权重从不在版本库，
   所以「文件不在」不能靠 git 历史判断它是「曾经有、被删」还是「从未部署」。
3. `docs/ROADMAP_20261104.md:53` 的晋级门槛是
   **「固定折 + 新留出族 + 配对种子，宏平均 +≥2pp 且无单折退步 >0.5pp；
   随后走部署审计（时延/显存/fail-closed）。任何不满足门槛的方案只作为
   研究资产，不晋级。」**

而最近一轮训练 `docs/T16_MATERIAL_BALANCE_REDESIGN_RESULT_20261116.md`
的结论是 **「按预注册 §5，总判定 FAIL」**（4 条判据 1 PASS / 3 FAIL，
且属于「测不出」而非「无效应」）。

**所以「部署位为空」很可能是正确状态，不是疏忽。** 如果没有任何 checkpoint
过了晋级门，把它空着并让实车退到经典 CV，严格来说符合「不晋级」的纪律。

**但这暴露了一个更根本的问题**：在这种状态下跑实车验收，并把这些结果当作
「FSD 感知能力」的证据来评价，是无效的——评价对象（学习分割）根本不在场。
需要明确：**在没有任何 checkpoint 过门之前，实车 PU/出铺装指标只能归因于
经典 CV 兜底，不得写成模型成绩。**

### 5.1b 结论：没有任何 checkpoint 过门，部署位为空是**正确的**

先查了 v15 三个 fold 的出处。`docs/T16_LINE_SEG_MULTIFAMILY_RESULT_20261102.md`：

| 折 | 留出族 line IoU（近场）| mIoU |
|---|---|---|
| A | 0.3225 | 0.4903 |
| B | 0.2319 | 0.5523 |
| C | 0.2832 | 0.3940 |
| **宏平均** | **0.2792** | 0.4789 |

该文档的结论原文：

> 距"顶尖"仍远：三折留出仍有 0.68–0.77 的线 IoU 缺口；折间方差大
> （0.232–0.323），池仍偏小。**模型不晋级**（预注册即声明），作为研究臂留档。

而 `T16_MATERIAL_BALANCE_REDESIGN_RESULT_20261116.md`（更晚的一轮）总判定
同样是 **FAIL**。

**所以：**
- `logs/m5_seg/seg_model/best.pt` 不存在 **不是疏忽，是正确状态**——
  没有任何候选通过晋级门，把它空着符合「不满足门槛只作为研究资产，不晋级」的纪律。
- `pinned_weights.json` 把该路径标为 "current deployed default" 是**过时的
  pin 记录**（`"updated": "2026-09-14"`），与实际部署状态脱节。可以单独修，
  但这不是感知缺陷。
- **我此前（以及 Antigravity 的 Step 2 建议里）说「装回已过门的分割模型做
  对照」是不成立的**——没有已过门的模型可装。做「带模型 vs 经典 CV」对照
  只能用研究臂 checkpoint，那必须明确标注「研究臂，非部署」，且结果不得
  用于验收。

### 5.1c 仍需回答（未决）

- `by_map/east_coast_usa/best.pt` 是**设计上预留、从未有过**，还是曾经有过？
  代码里 `_ACTIVE_MAP` 由 connector 构造时登记，说明这个机制是活的，只是
  没有地图专家被产出。需要确认这是否符合预期。
- 若要用研究臂做对照，选哪个 fold？依据是什么？（建议 A，因为它 line IoU
  最高，但需在预注册里写明「研究臂、不比晋级、不得用于验收」。）

### 5.2 装回模型后 PU 会降吗？（未知，且前提不成立）

**没有任何一次实车带过 `--seg-model`。** 所以「模型能解决 r3 的 49% PU」
是一个**未经验证的假设**。

而且 §5.1b 已经把「装回已过门模型」这条路排除了：**没有已过门模型**。
要做对照只能用研究臂 checkpoint，这必须先有一份预注册，明确：
1. 用哪个 fold、为什么；
2. 明确标注「研究臂，非部署，结果不得用于验收」；
3. 判定指标与不达预期的处理方式。

在预注册写好之前**不做**这个对照，也不据此改任何感知代码。

§2.2 的证据（同一条线检出 white 成功、yellow 失败）指向**色度分类**问题，
而色度分类在经典 CV 与分割路径下**都可能存在**——所以即使以后有了模型，
这条线索也值得单独查。但它目前只有 telemetry 层面的颜色标签差异，
**没有像素级证据**（见 §4）。

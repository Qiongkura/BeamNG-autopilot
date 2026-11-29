# T16 P3 离线失败分类结果（2026-11-12）

> 预注册：`T16_P3_OFFLINE_FAILURE_PREREG_20261112.md`。本轮只读分类
> 40 格 pilot 池现有 1080 帧的拒帧原因；未启动 BeamNG，未重采/
> 重导出，未读写训练池，未改变门禁/阈值/池状态/模型，未训练/评测/
> 晋级。分类是描述性审计，不是“补数据”授权。

## 1. 结论摘要

- **审计完整**：40/40 格、1080/1080 帧处理完成；
  `complete=true`，`manifest_mismatch_frames=0`，`unknown=0`。
- 重算门禁与 40 份池 manifest 的 kept/rejected 归属、原因类别
  **逐帧一致**；manifest 的 `frames_source` / `built_source` /
  `capture_source.sha256` 均指向当前 attempt，无来源不符。
- 1080 帧中 **kept 272、rejected 808**（与池记录一致）。
- 808 个拒帧的主因：**组件不可用 714（88.4%）**、残差 72（8.9%）、
  偏移 19（2.4%）、覆盖 3（0.4%）；无冗余、无“仅走廊”、无其他。
- 多门禁共失败很普遍：1 个标志 178、2 个 83、3 个 17、
  **4 个 117、5 个 413**；413/808（51.1%）同时命中 5 类标志。
  因此“主因”只能用于排序，不能把同时出现的偏移/走廊/覆盖/残差
  当作独立根因。
- 组件类失败的子原因：**无组件 405、左线跨度不足 160、仅右侧
  不可用 147、左线厚度全拒 2**。
- 分天气：
  - **fog 324/324 全拒**，全部为组件类：无组件 243、左线跨度不足
    81；0 帧 kept。
  - **rain 271/351 拒**，组件类 243（无组件 162、仅右侧不可用 44、
    左线跨度不足 37），残差 14、偏移 13、覆盖 1；kept 80。
  - **clear 213/405 拒**，组件类 147（仅右侧不可用 103、左线跨度
    不足 42、左线厚度 2），残差 58、偏移 6、覆盖 2；kept 192。
- 分 TOD：noon 最好（kept 164/297，55.2%）；dawn 65/243（26.7%）；
  night 29/270（10.7%）；dusk 14/270（5.2%）。
- 分站点：S1 61/324、S2 95/324、S3 89/324、P 27/108 kept。
- **不把 component 解释为“物理无漆”**：它只表示当前漆掩码/组件
  分配/厚度/跨度门下没有可用组件；可能来自低光、雨雾、遮挡、材质
  或实现。也不把 residual 自动解释为几何错误（P1 协议仍待决）。
- **数据补全未执行**。fog 在当前管线无可用帧；rain/clear 的可用帧与
  失败帧并存。任何重采/改协议都需要新的 live 授权或新的预注册。

## 2. 数据与运行

- 40 格矩阵：S1/S2/S3 各 12 格 + P 4 格，27 帧/格，共 1080 帧。
- 输入：当前 `capture.json.attempt` 的 `probe.frames`、`probe.built.json`、
  `probe.json`、`attempt_result.json`、`capture.json`；40 份
  `proving_pool/<site>/<cell>/manifest.json`。
- 工具：`scripts/m5_p3_failure_classify.py`（只读；拒绝把 `--out`
  写入 `proving_pool` / `proving_capture`）。
- 命令：

  ```
  .venv/Scripts/python.exe scripts/m5_p3_failure_classify.py --all \
      --out logs/m5_seg/proving_diagnostics/p3_failure_classify_20261112_v1.json
  ```

- 正式产物：`p3_failure_classify_20261112_v1.json`（gitignored）；
  `script_sha256` 与当前工具一致。

## 3. 一致性核对

| 项 | 结果 |
| --- | --- |
| 格数 | 40/40 |
| 帧数 | 1080/1080 |
| kept / rejected | 272 / 808 |
| 重算 gate 与 manifest 归属一致 | 1080/1080 |
| 原因类别集合一致 | 1080/1080 |
| frames/built/capture 来源身份 | 40/40 一致 |
| `manifest_mismatch` 帧 / 格 | 0 / 0 |
| UNKNOWN | 0 |

重算使用与导出器相同的 `label_and_gate_frame`；这只证明“manifest
与当前代码/当前帧一致”，不证明 `probe.built.json` 的引擎侧真实性，
也不重新裁决残差协议。

## 4. 总体分类

### 4.1 主因（每帧一个，按冻结优先级）

| 主因 | 帧数 | 占拒帧 808 |
| --- | ---: | ---: |
| `component` 组件不可用 | 714 | 88.4% |
| `residual` 残差 | 72 | 8.9% |
| `offset` 偏移 | 19 | 2.4% |
| `coverage` 覆盖 | 3 | 0.4% |
| `redundant` / `corridor` / `other` | 0 | 0% |

### 4.2 全部失败标志（可多选）

| 标志 | 帧数 | 占拒帧 808 |
| --- | ---: | ---: |
| `component` | 714 | 88.4% |
| `residual` | 692 | 85.6% |
| `corridor` | 548 | 67.8% |
| `coverage` | 505 | 62.5% |
| `offset` | 469 | 58.0% |

### 4.3 组件子原因

| 子原因 | 帧数 | 说明 |
| --- | ---: | --- |
| `no_component` | 405 | 左右都没有可用组件 |
| `left_span_short` | 160 | 左组件存在但跨度 <10 m |
| `right_only` | 147 | 左组件可用，仅右组件不可用 |
| `left_thickness` | 2 | 左组件存在但全被厚度门拒 |
| 其他 | 0 | — |

### 4.4 多门禁共失败

| 标志数 | 拒帧数 | 占 808 |
| ---: | ---: | ---: |
| 1 | 178 | 22.0% |
| 2 | 83 | 10.3% |
| 3 | 17 | 2.1% |
| 4 | 117 | 14.5% |
| 5 | 413 | 51.1% |

5 类标志同时命中的 413 帧里，组件不可用会连带产生偏移/走廊/覆盖/
残差记录；这些下游标志不能单独当作“几何坏”或“协议坏”的证据。

## 5. 分天气

| 天气 | 帧数 | kept | rejected | 主因（component/residual/offset/coverage） | 组件子原因 |
| --- | ---: | ---: | ---: | --- | --- |
| clear | 405 | 192 | 213 | 147 / 58 / 6 / 2 | right_only 103、left_span_short 42、left_thickness 2 |
| rain | 351 | 80 | 271 | 243 / 14 / 13 / 1 | no_component 162、right_only 44、left_span_short 37 |
| fog | 324 | 0 | 324 | 324 / 0 / 0 / 0 | no_component 243、left_span_short 81 |

判读：

1. **fog 是当前管线的硬失败区**：324/324 拒，全部组件类；没有一帧
   在现有门禁下可用。分类不能区分“雾中真的没有可测漆”与“漆掩码/
   组件实现失效”，但两者都指向“需要 live 重采或新协议”，不是
   离线改阈值能证明的。
2. **rain 介于两者之间**：80 帧可用；拒帧里 162 帧无组件、81 帧
   有左组件但跨度/右侧不可用。存在可用子集，但不能把“有可用帧”
   扩大为“rain 数据足够”。
3. **clear 的失败形态不同**：只有 2 帧左线厚度全拒；主要是
   `right_only`（103）和`left_span_short`（42），另有 58 帧残差。
   这说明 clear 的拒帧不能统一归因于“低光看不见”，右侧组件与
   残差协议是更值得单独核查的方向。
4. **右侧组件不可用 147 帧**（clear 103、rain 44）不是右线真值
   定义错误：P2 已核实右线位置/节点/真值与生成函数一致；这里只
   说明当前帧里右侧没有可用漆组件，不能据此推断渲染偏移成因。

## 6. 分 TOD 与站点

| TOD | 帧数 | kept | rejected | 主因（component/residual/offset/coverage） |
| --- | ---: | ---: | ---: | --- |
| dawn | 243 | 65 | 178 | 170 / 8 / 0 / 0 |
| noon | 297 | 164 | 133 | 81 / 31 / 18 / 3 |
| dusk | 270 | 14 | 256 | 244 / 12 / 0 / 0 |
| night | 270 | 29 | 241 | 219 / 21 / 1 / 0 |

| 站点 | 帧数 | kept | rejected | 主因（component/residual/offset/coverage） | 组件子原因 |
| --- | ---: | ---: | ---: | --- | --- |
| S1 | 324 | 61 | 263 | 226 / 35 / 2 / 0 | no_component 135、right_only 46、left_span_short 45 |
| S2 | 324 | 95 | 229 | 222 / 5 / 2 / 0 | no_component 135、right_only 41、left_span_short 46 |
| S3 | 324 | 89 | 235 | 221 / 14 / 0 / 0 | no_component 135、left_span_short 53、right_only 31、left_thickness 2 |
| P | 108 | 27 | 81 | 45 / 18 / 15 / 3 | right_only 29、left_span_short 16 |

- noon 的可用率明显最高；dusk 最低（14/270）。但 dusk/night 的
  主因几乎全是组件类，不能只靠“增加训练轮次”解决。
- P 是 holdout：27/108 kept；拒帧里偏移 15、残差 18、覆盖 3，
  组件类 45。P 的偏移/残差占比高于训练站，说明 holdout 的
  失败构成与训练站不同；不能把训练站通过率当 P 的预期。

## 7. 逐格摘要

下表每格 27 帧；“主因”按 component/residual/offset/coverage 顺序
简写，组件子原因列只列非零项。

| 格 | kept | rejected | 主因 | 组件子原因 |
| --- | ---: | ---: | --- | --- |
| S1/dawn_clear | 18 | 9 | residual 8、component 1 | left_span_short 1 |
| S1/dawn_rain | 0 | 27 | component 27 | right_only 15、left_span_short 12 |
| S1/dawn_fog | 0 | 27 | component 27 | no_component 27 |
| S1/noon_clear | 18 | 9 | residual 9 | — |
| S1/noon_rain | 16 | 11 | residual 9、offset 2 | — |
| S1/noon_fog | 0 | 27 | component 27 | left_span_short 27 |
| S1/dusk_clear | 1 | 26 | component 25、residual 1 | right_only 22、left_span_short 3 |
| S1/dusk_rain | 0 | 27 | component 27 | no_component 27 |
| S1/dusk_fog | 0 | 27 | component 27 | no_component 27 |
| S1/night_clear | 8 | 19 | component 11、residual 8 | right_only 9、left_span_short 2 |
| S1/night_rain | 0 | 27 | component 27 | no_component 27 |
| S1/night_fog | 0 | 27 | component 27 | no_component 27 |
| S2/dawn_clear | 25 | 2 | component 2 | left_span_short 2 |
| S2/dawn_rain | 0 | 27 | component 27 | right_only 16、left_span_short 11 |
| S2/dawn_fog | 0 | 27 | component 27 | no_component 27 |
| S2/noon_clear | 27 | 0 | — | — |
| S2/noon_rain | 25 | 2 | offset 2 | — |
| S2/noon_fog | 0 | 27 | component 27 | left_span_short 27 |
| S2/dusk_clear | 8 | 19 | component 16、residual 3 | right_only 13、left_span_short 3 |
| S2/dusk_rain | 0 | 27 | component 27 | no_component 27 |
| S2/dusk_fog | 0 | 27 | component 27 | no_component 27 |
| S2/night_clear | 10 | 17 | component 15、residual 2 | right_only 12、left_span_short 3 |
| S2/night_rain | 0 | 27 | component 27 | no_component 27 |
| S2/night_fog | 0 | 27 | component 27 | no_component 27 |
| S3/dawn_clear | 22 | 5 | component 5 | left_thickness 2、left_span_short 3 |
| S3/dawn_rain | 0 | 27 | component 27 | right_only 13、left_span_short 14 |
| S3/dawn_fog | 0 | 27 | component 27 | no_component 27 |
| S3/noon_clear | 27 | 0 | — | — |
| S3/noon_rain | 27 | 0 | — | — |
| S3/noon_fog | 0 | 27 | component 27 | left_span_short 27 |
| S3/dusk_clear | 5 | 22 | component 14、residual 8 | right_only 10、left_span_short 4 |
| S3/dusk_rain | 0 | 27 | component 27 | no_component 27 |
| S3/dusk_fog | 0 | 27 | component 27 | no_component 27 |
| S3/night_clear | 8 | 19 | residual 6、component 13 | right_only 8、left_span_short 5 |
| S3/night_rain | 0 | 27 | component 27 | no_component 27 |
| S3/night_fog | 0 | 27 | component 27 | no_component 27 |
| P/noon_clear | 12 | 15 | offset 5、residual 8、coverage 2 | — |
| P/noon_rain | 12 | 15 | offset 9、residual 5、coverage 1 | — |
| P/dusk_clear | 0 | 27 | component 27 | right_only 19、left_span_short 8 |
| P/night_clear | 3 | 24 | residual 5、component 18、offset 1 | right_only 10、left_span_short 8 |

## 8. 判读与数据补全边界

1. **失败不是单一原因**。88.4% 的拒帧主因是组件不可用，但 51.1%
   同时命中 5 类标志；下游偏移/走廊/覆盖/残差不能脱离组件可用性
   单独解释。
2. **fog 在当前管线没有可用帧**。324/324 拒、0 kept；无组件 243、
   左跨度不足 81。要把 fog 变成可用数据，必须改变采集可见性/
   成像条件或重新定义协议；本轮没有做，也不授权改阈值。
3. **rain 有可用子集，但失败仍以组件为主**。80/351 kept；无组件
   162、右侧不可用 44、左跨度不足 37。不能把 noon 的可用率
   外推到其他 TOD。
4. **clear 的主要问题是右侧组件与残差**。213 拒帧中 right_only
   103、left_span_short 42、residual 58；与 fog 的“无组件”形态
   不同。右线真值定义已由 P2 核实，故 right_only 不是真值位置
   错误；具体是渲染/可见性/掩码哪一层，离线无法定因。
5. **P holdout 的构成不同**。P 的 27/108 kept；拒帧中偏移 15、
   残差 18、覆盖 3，组件类 45；不能把训练站可用率当 P 的预期。
6. **本轮没有补数据**。所有 808 个拒帧和隔离证据保留；没有重采、
   重导出、改池状态或训练。P3 的“分类”完成，“数据补全”仍待
   live 授权/新预注册；`training_qualified` 保持 false。
7. **不改变 P1/P2 结论**：残差协议仍待 A/B/C；右线渲染偏移仍为
   UNKNOWN；P2 的 14 格 S-5 超界仍未解决。

## 9. 产物与复现

- 工具：`scripts/m5_p3_failure_classify.py`
- 测试：`tests/test_p3_failure_classify.py`（25 项）
- 预注册：`docs/T16_P3_OFFLINE_FAILURE_PREREG_20261112.md`
- 正式诊断：`logs/m5_seg/proving_diagnostics/p3_failure_classify_20261112_v1.json`
- 复现：

  ```
  .venv/Scripts/python.exe scripts/m5_p3_failure_classify.py --all
  ```

  默认写到 `logs/m5_seg/proving_diagnostics/p3_failure_classify_*.json`；
  `--out` 指向池或采集目录会被拒绝。


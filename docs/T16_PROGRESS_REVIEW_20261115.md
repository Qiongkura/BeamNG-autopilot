# T16 开发方案进展与方向复核（2026-11-15）

> 只读复核 + 如实记录，不训练/不部署/不改门禁。接续
> `T16_REMAINING_PLAN_INVENTORY_20261113.md`，记录 Stage 3n–4i 的
> 实际结果与当前阻塞。

## 1. 已完成（有证据）

| 阶段 | 结论 | 关键证据 |
| --- | --- | --- |
| Stage 3n | 四站联合标定 `NOT_IDENTIFIED/site_holdout`（S3 cal_low 14 m 宽度 0.1162 m > 0.10） | `T16_CALIBRATION_STAGE3N_RESULT_20261113.md` |
| Stage 3o | 观测重设计预注册 + 机制诊断（50% 边 vs 网格角预测随深度/λ 的位移） | `T16_CALIBRATION_STAGE3O_*` |
| Stage 3p | **`CALIBRATED_STAGE3/four_site_confirmation`**：λ 修正观测（`w_corr = w50 − b_role·λ_w·fx/d`）四站确认，十项判据全过 | `T16_CALIBRATION_STAGE3P_RESULT_20261114.md` |
| Stage 4a | 真值链复核：渲染线相对声明线**对称外扩**（左 +0.1 / 右 −0.3 m，四站一致），span +0.4 m；R-5 判 `unexplained` → 转 DecalRoad 审计 | `T16_TRUTH_CHAIN_STAGE4A_RESULT_20261114.md` |
| DecalRoad 审计 | 构建节点 = 规格；两线交互被 P2 对象分离否定；剩余偏移是单线 DecalRoad 渲染属性（材质 UV 铺满路宽：声明 0.15 → 渲染 0.225） | `T16_DECAL_PLACEMENT_AUDIT_20261114.md` |
| Stage 4b | 残差协议 B′ 冻结（渲染位置参照，阈值不变）并验证 | `T16_RESIDUAL_PROTOCOL_STAGE4B_*` |
| Stage 4c | 池重导出 + 资格化：train 791 ≥ 710 → **`training_qualified=true`**；P holdout 79 | `T16_POOL_REEXPORT_STAGE4C_RESULT_20261114.md` |
| Stage 4d | 8 臂（4 折 × 2 seed）：**P 门 8/8 过**（+17.7~+20.8 pp），但 B/C/W 折回归 −2.3~−23.2 pp → **不晋级** | `T16_P4_TRAINING_STAGE4D_RESULT_20261114.md` |
| Stage 4e | 混练比例 1:2 / 1:3 扫描：P 门均过，回归几乎不随比例变化 → 路线判负 | `T16_P4_TRAINING_STAGE4E_RESULT_20261114.md` |
| Stage 4f | 机制诊断：**BN 统计漂移是主因**（W 回收 10.6 pp、C 回收 8.4 pp）；权重互换证明 P 增益与原域回归**都在共享编码器**，按域分头作废 | `T16_P4_TRAINING_STAGE4F_RESULT_20261114.md` |
| Stage 4g | 换参照系（同折纯原池对照臂）重判：P 门 8/8 过，净原域效应 **4/8**（A 折两 seed 反向、B 折稳定 −3.6/−4.3 pp）→ **不晋级** | `T16_P4_TRAINING_STAGE4G_RESULT_20261115.md` |
| Stage 4h | 三方案全判负：A 旁路 −23.4 pp、B 分层 lr −7.5 pp、C 不可行（proving 线宽 4–17 px vs 原域 27.5 px，**零重叠**） | `T16_P4_TRAINING_STAGE4H_RESULT_20261115.md` |
| Stage 4i | 部署域限定机制验证 **9/9**（临时目录）；部署动作**未执行**（待用户确认） | `T16_P4_TRAINING_STAGE4I_RESULT_20261115.md` |

## 2. 有效成果（不是失败）

1. **相机-渲染标定收口**：Stage 3p 的 λ 修正是本方案的关键突破——
   把"整数 bbox 抖动"从几何问题变成可建模的观测问题，四站十项
   判据全过；
2. **真值链收口**：渲染线外扩 0.4 m 的来源定位到 DecalRoad 材质 UV
   铺满路宽（不是相机、不是两线交互），残差协议 B′ 据此冻结；
3. **池资格化达成**：`training_qualified=true`（791 ≥ 710）；
4. **proving 域能力是真实的**：P 折 0.50–0.60 vs 基线 0.3474
   （+15.3~+25.7 pp），8/8 臂稳定，两 seed 同向；
5. **BN 锚定是有效修复**：`--bn-anchor-orig` 把 W 折净回归从
   −17.8 pp 修到 +0.5/+2.6 pp（C 折 +3.4/+6.4 pp）；
6. **判据口径缺陷已修正**：v28 基线混入了与 proving 无关的重训
   代价（C −10.5/−7.5 pp、W −5.5/−6.8 pp，两 seed 稳定），
   Stage 4g 以同折对照臂为参照（门限数值未动）。

## 3. 当前阻塞（根因）

**proving 与原域在标注尺度上是不同目标**：

| 量 | proving 池 | 原域 utah_late |
| --- | ---: | ---: |
| 线宽最小 | 4.0 px | — |
| 线宽中位 | 11.0 px | **27.5 px** |
| 线宽最大 | **17.0 px** | — |

分布**零重叠**（proving 无一帧 ≥20 px）。这不是训练技巧能调和的
域差异，而是标注定义差异——所有训练侧隔离方案（比例、BN、旁路、
分层 lr、子集筛选）都因此失败。

### 3.1 幅度修正（2026-11-15 追加，只读）

上表的"每帧行游程中位数"会被**距离构成**混淆（真实道路帧的线从画面
底部延伸到地平线，中位数自然偏大）。按固定图像行带（同带≈同深度）
重算（`stage4j_width_band_check.json`）：

| 行带 | proving 中位 | utah_late 中位 | 比值 |
| --- | ---: | ---: | ---: |
| mid（140–240 行） | 5.0 px | 8.0 px | **1.60×** |
| near（240–360 行） | 15.5 px | 29.0 px | **1.87×** |

- 差异真实存在，但幅度是 **1.6–1.9×**，不是 2.3×——先前数字含
  距离构成偏差；
- 近带仍**无重叠**（proving p75 16.0 px < utah p25 25.0 px），
  中带略有重叠（proving p75 6.0 / utah p25 6.0）；
- 注：另一次"反投影成米"的尝试（`stage4j_width_metric_check.json`）
  用了错误的地平线假设（把主点当水平线），结果无效，**不采用**。

## 4. 三条待决策路线（需用户选择）

1. **部署域限定**（机制已验证 9/9）：把 proving 模型放到
   `by_map/gridmap_v2/best.pt`，只在合成标定图生效；原域保持
   fail-closed。零代码改动、可逆、不晋级。**代价**：gridmap_v2 是
   合成图，不是真实道路；
2. **统一标注尺度后重训**：把 proving 池线宽重标到与原域一致
   （或反之），再跑混练。**这是做出单一跨域模型的唯一路径**，但
   需重新生成标签、工作量大；
3. **暂停 P4 混练**：承认两域是不同目标，把资源投回原域基线
   （v28）的继续改进。

## 5. 未做的事（如实）

- **未晋级**：默认模型仍缺失（`default_model_path()` → None），
  感知链 fail-closed；
- **未部署**：Stage 4i 只验证机制，未写 `by_map/`；
- **未执行 12 格矩阵**：晋级流程的前置（8 臂全过）未满足；
- **未消费最终集**、未新增人工标注、未改任何门限。

## 6. 技术债与纪律状态

- `m5_debt_meter.py --check`：**OK，无新增债务**；
- 所有新功能默认关闭：`--bn-anchor-orig`、`--proving-adapters`、
  `--encoder-lr-scale`（默认 1.0）、`--adapter-scale`；
- 每个提交单模块（`check_commit_scope.py` 全过）；
- 失败/隔离证据全部保留（未删任何 failure log / quarantine）。

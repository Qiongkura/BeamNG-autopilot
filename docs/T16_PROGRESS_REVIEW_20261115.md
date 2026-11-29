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

**proving 与原域的物理线宽不同**（不是标注规范不同，见 §3.2）：

| 量 | proving 池 | 原域 utah_late |
| --- | ---: | ---: |
| 线宽最小 | 4.0 px | — |
| 线宽中位 | 11.0 px | **27.5 px** |
| 线宽最大 | **17.0 px** | — |

分布**零重叠**（proving 无一帧 ≥20 px）。所有训练侧隔离方案
（比例、BN、旁路、分层 lr、子集筛选）都因此失败。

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

### 3.2 定因：物理线宽不同，不是标注规范差异（2026-11-15 追加，只读）

§3.1 只给出幅度，未定因。本轮补做三项只读检查，结论是
**差异来自两域物理线宽规格不同**，因此路线 2（重标）会篡改真值。

**证据 1：两域标签同源，都是"渲染后的漆面像素"，不存在规范差异。**

- utah_late：`label==2` 由引擎语义标注 `SOLID_LINE (255,196,128)`
  直出，实测该色像素数 1868 与 `label==2` 像素数**完全相等**
  （无膨胀/腐蚀）；
- proving：`label==2` 由 `paint_mask` 连通组件像素直写
  （`scripts/m5_proving_export.py:475` `label_and_gate_frame`，
  `line[component_pixels] = 2`）。

**证据 2：`line_width_m` 只影响 road 掩码，不影响 line 标签。**
`scripts/m5_controlled_scenes.py:271-285` 实测记录：同帧 0.15 vs
0.225 声明下 line 掩码 3210 px **完全相同**，road 掩码仅 +1%。
所以"改标注宽度"这个动作在代码层面**不改变 line 标签**——路线 2
的技术前提不成立。

**证据 3：两域线宽规格本身不同，且比值与实测吻合。**

| 域 | 声明/渲染线宽 | 双线间距 S | w/S |
| --- | ---: | ---: | ---: |
| proving（`probe.built.json`） | **0.225 m** | 3.6 m | 0.0625 |
| utah_late（`scene_known_line_*.json`） | **0.40 m** | 3.6 m | 0.1111 |

- 规格比值 0.40/0.225 = **1.78×**，落在实测 1.60–1.87× 区间内；
- `w/S` 与相机参数**完全无关**（同一行上 fx、相机高度、俯仰全部
  约掉），实测 proving 0.0611/0.0597 与规格 0.0625 吻合到 98%，
  utah 0.1165/0.1519 明显偏高——方向与幅度均支持"物理宽度不同"；
- utah 的 0.40 m 是**因该地图标注可写性被迫加宽**：`MAP_PROFILES`
  note 记录 0.15 m 时 annotation 写不进（alphaRef=255 全剔），
  0.40 m 才全写。proving 的 0.225 是材质 `default_width` 渲染值。

**结论**：两域是**不同物理目标**（0.225 m vs 0.40 m 线宽），不是
同一目标的不同标注口径。重标 proving 到 0.40 m 等于伪造真值，
路线 2 **判负**。

**不采用的两次尝试（如实记录）**：

1. `stage4j_width_metric_check.json`：用主点当水平线反投影，
   `px_per_m` 算出 3×10⁸ 量级，无效；
2. `stage4j_label_vs_visible.json`：用"亮度显著高于路面"判可见漆面，
   近带给出 0 px、utah 中带给出 14 px，判据本身失效，无效。

两次都未用于任何结论。

## 4. 三条待决策路线（需用户选择）

依据 §3.2 的定因（两域物理线宽 0.225 m vs 0.40 m，**不是**标注
规范差异），三条路线的可行性重排如下：

1. **部署域限定**（机制已验证 9/9）——**唯一不需要伪造真值的路线**。
   把 proving 模型放到 `by_map/gridmap_v2/best.pt`，只在合成标定图
   生效；原域保持 fail-closed。零代码改动、可逆、不晋级。
   **代价**：gridmap_v2 是合成图，不是真实道路；
2. **统一标注尺度后重训**——**判负（§3.2）**。理由不是工作量大，
   而是：line 标签由漆面像素直写，`line_width_m` 改不动它
   （证据 2）；要改就得改物理线宽重新采集，那是新数据不是重标；
   而把 proving 重标到 0.40 m 等于伪造真值；
3. **暂停 P4 混练**——**保守但诚实的选项**。承认两域是不同物理
   目标，把资源投回原域基线（v28）的继续改进。

**推荐**：1 与 3 并行——用路线 1 把已验证的 proving 能力以
"按图路由"的形式落地（零风险、可逆、不晋级），同时按路线 3 把
主线资源投回原域。路线 2 不再考虑。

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

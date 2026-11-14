# T16 P4 训练/评测 Stage 4d 预注册：v2 冻结配方 × stage4b 池代（2026-11-14）

> 状态：**预注册，先于训练执行；执行需用户确认**。配方逐项沿用
> v1 §4–§6 + v2 §2–§3 冻结口径（经 `T16_PROVING_EXPORT_PILOT_BLOCKER_20261105.md`
> §33–§36 的实现核对），**唯一变化是数据代**：池为 Stage 4b 协议
> （stage4b）资格化代（train 791 / holdout 79）。门全部不变；
> 模型晋级需用户确认。

## 1. 数据（冻结）

- 训练集再生成：`m5_proving_trainset.py --purpose train --out
  logs/m5_seg/trainset_t16v2/proving_v2_s4b` 与
  `--purpose eval --out logs/m5_seg/trainset_t16v2/holdout_p_s4b`
  （从 stage4b 池代 manifest 逐帧哈希核对；**新目录**，旧
  `proving_v2/`、`holdout_p/` 原样保留）；
- 已知数据质量项（记录，不处理）：
  1. 池协议代 = stage4b（标定相机 + 渲染位置参照门）；
  2. 标注管线右向尾部偏差 p90 = +0.24 m（Stage 4b 验证）；
  3. 右线渲染外扩 −0.3 m（Stage 4a，材质属性）。

## 2. 训练配方（冻结，无调参）

- 驱动：`scripts/m5_seg_t16v2_run.py --fold {A,B,C,W} --seed {42,43}
  --proving logs/m5_seg/trainset_t16v2/proving_v2_s4b`；
- 折组从 `logs/final71.sh:80-83` 读取（原 71 族的 A/B/C/W），
  与上一轮逐字一致；
- init：`logs/m5_seg/seg_model_v28_sslA/best.pt`；
- 域等量 1:1：`--run-weights` 原池各 1.0、proving 池 = 原池 run 数；
- epoch 40 / batch 8 / lr 1e-3 / line-weight 2.0；
- `--split per-run`；无任何调参开关；
- 8 臂：4 折 × 2 seed，串行（每臂 3–4 h，总计 ~28 h，后台）。

## 3. 评测与门（冻结）

1. **每臂评测**：`scripts/m5_seg_t16v2_eval.py --model <臂> --fold X
   --p-holdout logs/m5_seg/trainset_t16v2/holdout_p_s4b
   --p-cells noon_clear dusk_clear night_clear`；
   同折基线 `v28_sslA`（既有产物 0.2643/…）作同折对照；
2. **P 折门（晋级阻断门）**：P 折 line IoU（noon_clear +
   dusk_clear + night_clear 子集）相对**同折基线**提升
   **≥ +0.05**；上一轮 +0.025 判负的口径原样沿用；
3. **折回归检查**：每折相对基线退步 >0.5pp 记录为回归；
4. **宏平均阈值 0.539246 维持搁置**（上一轮已核对该阈值与
   基线产物对不上；只报逐折 delta，不引用该阈值下结论）；
5. **12 格条件矩阵**（v1 §5.1：PASS ≥8/12、低照度 ≥5/9、
   noon_clear/noon_fog 保持 PASS）：**仅在折+P 全部通过后**
   用新模型在评测场 live 执行（`m5_proving_conditions.py`）；
   折+P 判负则矩阵不执行（与上一轮先例一致）；
6. **部署门 D1–D4**：仅当矩阵通过才执行。

## 4. 判定（冻结，不降门）

- P 折 < +0.05 → **判负**（未证明泛化），不晋级，12 格矩阵
  不执行；结论如实记录（上一轮 +0.025 的对照：本轮数据代
  stage4b、池 kept 791）；
- 折回归 >0.5pp → 回归记录；
- 折+P 全过 → 执行 12 格矩阵；矩阵 <8/12 → 判负；
  全过 → 报告晋级建议，**晋级动作需用户单独确认**
  （含默认模型替换与 D1–D4）。

## 5. 产物

- 8 臂模型：`logs/m5_seg/seg_model_t16v2_s4b_fold{A..W}_s{42,43}/`；
- 每臂评测 JSON + 12 格矩阵表（若执行）；
- 结果文档：`T16_P4_TRAINING_STAGE4D_RESULT_20261114.md`。

## 6. 纪束（不变）

不新增人工标注；不消费 P 留出调参；不降门；失败/隔离帧全保留；
模型未过全部门前不晋级、不改默认；训练/评测只写
`logs/m5_seg/`与 `proving_diagnostics/`。

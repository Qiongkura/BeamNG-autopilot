# T16 P4 训练 Stage 4i 结果：部署域限定机制已验证，部署动作待用户确认（2026-11-15）

> 状态：**机制验证通过（9/9 判据），但部署动作未执行。**
> 按"晋级/部署需用户单独确认"的纪律，问询未获答复 → 保持
> fail-closed 现状（`default_model_path()` 返回 None，感知链禁用），
> 不写 `logs/m5_seg/seg_model/by_map/`。
>
> 本阶段**不晋级、不改默认模型、不声称解决跨域泛化**。

## 1. 前置核对（§5）

`stage4i_map_names.json`（逐站读 `probe.json`）：

| 站 | 地图 |
| --- | --- |
| P / S1–S9 | **`gridmap_v2`** |

- 全部 proving 站同一张地图；原域是 utah_early / utah_late / east /
  west / italy 等真实地图；
- 因此 `by_map/gridmap_v2/best.pt` 可以只在该图生效，原域地图无专家
  → 回退（当前全局默认缺失 → None，fail-closed 不变）。

## 2. 判据验证（只读，临时目录）

`stage4i_deploy_verify.json`：用 `monkeypatch` 的 `LOGS_DIR` 指向临时
目录，**不触碰真实 `logs/`**，逐条验证预注册 §3：

| # | 判据 | 结果 |
| --- | --- | --- |
| 1 | 部署前原域 `default_model_path()` 为 None | ✅ true |
| 2 | 部署前 utah_late 为 None | ✅ true |
| 3 | `gridmap_v2` 下指向 `by_map/gridmap_v2/best.pt` | ✅ true |
| 3 | 该文件 sha256 与评测过的 `best.pt` 一致 | ✅ true |
| 2 | 部署后 utah_late / west / east 仍为 None | ✅ true ×3 |
| 5 | `seg_model/best.pt` 仍缺失（不晋级） | ✅ true |
| 4 | 删除 `by_map/gridmap_v2` 后恢复 None | ✅ true |

**9/9 全部通过，`all_pass=true`。**

候选 checkpoint：`seg_model_t16v2_s4f_bnanchor2_foldB_s42/best.pt`，
sha256 `9089c105...c562d8c`（P 折 0.5957，原域净 −3.6 pp）。

## 3. 为什么没有执行部署

1. 部署改变对外行为（感知链从"禁用"变为"在 gridmap_v2 上启用"），
   属预注册 §2 明确的"需用户单独确认"动作；
2. `gridmap_v2` 是**合成标定网格图**，不是真实道路——把模型部署到
   它上面的实际用途是"在合成/标定场景跑感知"，价值判断需用户做；
3. 问询未获答复，按纪律**不代替用户决定**，保持 fail-closed。

## 4. 当前项目状态（如实）

- **P4 混练路线判负**：Stage 4d/4e/4f/4g/4h 全部未通过冻结判据，
  根因是 proving 与原域**标注线宽零重叠**（4–17 px vs 27.5 px）；
- **有效成果**：
  - BN 锚定（`--bn-anchor-orig`）把 W 折净回归从 −17.8 pp 修到
    +0.5/+2.6 pp，P 门 8/8 稳定通过（+15.3~+25.7 pp）；
  - proving 域本身的能力是真实的（P 折 0.50–0.60 vs 基线 0.3474）；
  - 判据口径缺陷已修正（同折对照臂为参照，Stage 4g 预注册）；
- **未晋级、未部署**：默认模型仍缺失，感知链 fail-closed；
- **技术债棘轮干净**，所有新功能默认关闭、单测覆盖。

## 5. 若后续要推进，需要用户决定

1. **是否部署到 gridmap_v2**（机制已验证，一条命令即可）；
2. **是否投入数据侧**：统一 proving 与原域的线宽标注规范后重训
   ——这是做出单一跨域模型的唯一路径，但工作量大；
3. **是否暂停 P4**：把资源投回原域基线（v28）的继续改进。

## 6. 产物

- 地图核对：`logs/m5_seg/proving_diagnostics/stage4i_map_names.json`；
- 判据验证：`stage4i_deploy_verify.json`（9/9，临时目录）；
- 预注册：`T16_P4_TRAINING_STAGE4I_PREREG_20261115.md`；
- 候选 checkpoint：`seg_model_t16v2_s4f_bnanchor2_foldB_s42/best.pt`。

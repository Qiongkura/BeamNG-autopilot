# -*- coding: utf-8 -*-
"""只读诊断（修正版）：RLMD val 上类 6 的 FP 与 FN **分别**按来源分解。

## 为什么有修正版

第一版的 ``diag_rlmd_class6_errors.py`` 里，per-source 表算的是
"GT 源 X 有多少**没有**被预测成类 6"，然后把这个数当成失分。这是错的：
斑马线的 GT 子类是 5，它**本来就不该**被预测成 6，于是"没被预测成 6"
是正确行为。把 29.6 万正确行为当成 FN，方向完全反了。

本文件按误差的两种方向分开统计，两个方向不能混：

* **FP 分解**：被预测成 6、但 GT 不是 6 的像素，按 **GT 的真实子类** 分组。
  这回答"模型把什么误当成了箭头"。
* **FN 分解**：GT 是 6、但没被预测成 6 的像素，按 **RLMD 原始色** 分组。
  这回答"哪一类真符号被漏得最多"。

只有这两张表才是改动方向的依据。
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import eval_cross_domain as E  # noqa: E402
from road_perception.contracts import (  # noqa: E402
    SUB_ARROW_SYMBOL,
    SUB_CROSSWALK_STOP,
    SUBCLASS_NAMES,
)
from road_perception.datasets import (  # noqa: E402
    RLMD_RGB_TO_SUBCLASS,
    decode_rlmd_mask_rgb,
)

RLMD_NAMES = {
    (237, 28, 36): "4 solid white", (136, 0, 21): "7 double white",
    (181, 230, 29): "9 dashed white", (163, 73, 164): "5 solid yellow",
    (112, 146, 190): "8 double yellow", (153, 217, 234): "10 dashed yellow",
    (255, 242, 0): "1 box junction", (34, 117, 76): "2 crosswalk",
    (61, 72, 204): "3 stop line",
    (185, 122, 87): "6 solid red", (158, 159, 76): "11 left arrow",
    (121, 138, 134): "12 straight arrow", (41, 64, 96): "13 right arrow",
    (7, 102, 146): "14 left+straight", (247, 153, 255): "15 right+straight",
    (255, 204, 153): "16 channelizing", (155, 255, 153): "17 motor prohibited",
    (255, 153, 173): "18 slow", (230, 224, 147): "19 motor priority",
    (35, 27, 87): "20 waiting zone", (193, 158, 155): "21 left turn box",
    (109, 29, 78): "22 motor icon", (3, 164, 204): "23 bike icon",
    (175, 157, 185): "24 parking lot",
}
# 哪些 RLMD 原始色在 decode 后属于类 6
ARROW_SOURCES = {name for (rgb), name in RLMD_NAMES.items()
                 if dict(RLMD_RGB_TO_SUBCLASS).get(rgb) == SUB_ARROW_SYMBOL}


def main() -> int:
    argv = sys.argv[1:]
    arm = argv[0] if argv else "cn_road_v4_s43"
    ckpt = ROOT / "data" / "road_perception_models" / arm / "best.pt"
    if not ckpt.is_file():
        print(f"缺 checkpoint: {ckpt}")
        return 2
    rlmd = ROOT / "data" / "real_datasets" / "rlmd"
    img_dir, lab_dir = rlmd / "images" / "val", rlmd / "labels" / "val"
    stems = sorted({p.stem for p in img_dir.glob("*.*")}
                   & {p.stem for p in lab_dir.glob("*.png")})
    imgs_map = {p.stem: p for p in img_dir.glob("*.*")}

    runner = E._CQRunner(ckpt, use_tta=False, infer_long_side=768)
    print(f"[diag] ckpt={arm} frames={len(stems)}", flush=True)

    # FP：pred==6 且 gt_sub!=6，按 gt 子类分组
    fp_by_gt_sub: dict[int, int] = {}
    # FP：pred==6 且 gt_sub!=6，按 gt 原始色分组
    fp_by_gt_colour: dict[str, int] = {}
    # FN：gt==6 且 pred!=6，按 gt 原始色分组
    fn_by_colour: dict[str, int] = {}
    # FN：gt==6 且 pred!=6，按“被预测成了什么子类”分组
    fn_by_pred: dict[int, int] = {}
    tp6 = fp6 = fn6 = 0

    for stem in stems:
        rgb = cv2.cvtColor(cv2.imread(str(imgs_map[stem])), cv2.COLOR_BGR2RGB)
        lab_rgb = cv2.cvtColor(cv2.imread(str(lab_dir / f"{stem}.png")), cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (960, 540), interpolation=cv2.INTER_AREA)
        lab_rgb = cv2.resize(lab_rgb, (960, 540), interpolation=cv2.INTER_NEAREST)
        _gt_line, gt_sub = decode_rlmd_mask_rgb(lab_rgb)
        _r, _c, _pl, p_sub = runner.predict_masks(rgb)

        g6 = gt_sub == SUB_ARROW_SYMBOL
        p6 = p_sub == SUB_ARROW_SYMBOL
        tp6 += int(np.logical_and(p6, g6).sum())
        fp_mask = np.logical_and(p6, ~g6)
        fn_mask = np.logical_and(~p6, g6)
        fp6 += int(fp_mask.sum())
        fn6 += int(fn_mask.sum())

        for cid in np.unique(gt_sub[fp_mask]):
            fp_by_gt_sub[int(cid)] = fp_by_gt_sub.get(int(cid), 0) + int(
                (gt_sub[fp_mask] == cid).sum())
        for cid in np.unique(p_sub[fn_mask]):
            fn_by_pred[int(cid)] = fn_by_pred.get(int(cid), 0) + int(
                (p_sub[fn_mask] == cid).sum())

        codes = (lab_rgb[:, :, 0].astype(np.int32) << 16) \
              | (lab_rgb[:, :, 1].astype(np.int32) << 8) | lab_rgb[:, :, 2].astype(np.int32)
        for (r, g, b), name in RLMD_NAMES.items():
            code = (r << 16) | (g << 8) | b
            m = codes == code
            if not m.any():
                continue
            if name in ARROW_SOURCES:
                n = int(np.logical_and(m, fn_mask).sum())
                if n:
                    fn_by_colour[name] = fn_by_colour.get(name, 0) + n
            else:
                n = int(np.logical_and(m, fp_mask).sum())
                if n:
                    fp_by_gt_colour[name] = fp_by_gt_colour.get(name, 0) + n

    iou = tp6 / max(1, tp6 + fp6 + fn6)
    print(f"\n=== class 6 error budget (IoU={iou:.4f}) ===")
    print(f"  TP={tp6:8d}  FP={fp6:8d}  FN={fn6:8d}")
    print(f"  precision={tp6/max(1,tp6+fp6):.4f}  recall={tp6/max(1,tp6+fn6):.4f}")
    print(f"  FP share of errors = {fp6/max(1,fp6+fn6):.2%}")

    print("\n--- FP: what the model wrongly calls 'arrow_or_symbol' ---")
    print(f"  {'GT subclass it actually is':28s} {'px':>9s} {'% of FP':>8s}")
    for cid, n in sorted(fp_by_gt_sub.items(), key=lambda kv: -kv[1]):
        label = SUBCLASS_NAMES[cid] if cid < len(SUBCLASS_NAMES) else str(cid)
        print(f"  {label:28s} {n:9d} {100*n/max(1,fp6):7.1f}%")

    print("\n--- FP: same, by RLMD raw class ---")
    for name, n in sorted(fp_by_gt_colour.items(), key=lambda kv: -kv[1]):
        if n < 500:
            continue
        print(f"  {name:28s} {n:9d} {100*n/max(1,fp6):7.1f}%")

    print("\n--- FN: which real symbols are missed ---")
    print(f"  {'GT raw class':28s} {'missed':>9s} {'% of FN':>8s}")
    for name, n in sorted(fn_by_colour.items(), key=lambda kv: -kv[1]):
        print(f"  {name:28s} {n:9d} {100*n/max(1,fn6):7.1f}%")

    print("\n--- FN: what the model predicted instead (where missed px went) ---")
    for cid, n in sorted(fn_by_pred.items(), key=lambda kv: -kv[1]):
        label = SUBCLASS_NAMES[cid] if cid < len(SUBCLASS_NAMES) else str(cid)
        print(f"  {label:28s} {n:9d} {100*n/max(1,fn6):7.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

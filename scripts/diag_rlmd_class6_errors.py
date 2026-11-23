# -*- coding: utf-8 -*-
"""只读诊断：RLMD val 上类 5 / 类 6 的误差结构（TP / FP / FN）与 GT 来源分解。

为什么需要它：V4 的 ``arrow_or_symbol`` = 0.2062，但只看 IoU 无法判断
该往哪个方向改。如果 FN 占主导（模型压根不敢预测符号），那么任何
**减少**符号训练信号的改动（例如把 CeyMo 的 Slow/Bus/Cycle 移出类 6）
都只会让它更差；如果是 FP 占主导，才轮到"减少误导性正样本"的思路。

同时按 RLMD 原始子类统计"哪些符号被漏得最多"，直接把靶子指出来。

不写任何训练池、不修改产物，只打印。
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
    IGNORE_INDEX,
    SUB_ARROW_SYMBOL,
    SUB_CROSSWALK_STOP,
    SUBCLASS_NAMES,
)
from road_perception.datasets import decode_rlmd_mask_rgb  # noqa: E402

# RLMD 原始 25 类色 -> 人读名（只为打印，不参与判定）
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


def main() -> int:
    ckpt = ROOT / "data" / "road_perception_models" / "cn_road_v4_s43" / "best.pt"
    if not ckpt.is_file():
        print(f"缺 checkpoint: {ckpt}")
        return 2
    rlmd = ROOT / "data" / "real_datasets" / "rlmd"
    img_dir, lab_dir = rlmd / "images" / "val", rlmd / "labels" / "val"
    stems = sorted({p.stem for p in img_dir.glob("*.*")}
                   & {p.stem for p in lab_dir.glob("*.png")})
    # 图像扩展名不统一（同一目录里 png/jpg 混放），按 stem 建映射而不是拼 .png。
    imgs_map = {p.stem: p for p in img_dir.glob("*.*")}

    runner = E._CQRunner(ckpt, use_tta=False, infer_long_side=768)
    print(f"[diag] ckpt={ckpt.parent.name} frames={len(stems)}", flush=True)

    # 类 5/6 的 TP/FP/FN
    stats = {cid: {"tp": 0, "fp": 0, "fn": 0} for cid in (5, 6)}
    # 每个 RLMD 原始类的：GT 像素数、被正确覆盖数
    per_source: dict[str, dict[str, int]] = {}

    for stem in stems:
        rgb = cv2.cvtColor(cv2.imread(str(imgs_map[stem])), cv2.COLOR_BGR2RGB)
        lab_rgb = cv2.cvtColor(cv2.imread(str(lab_dir / f"{stem}.png")), cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (960, 540), interpolation=cv2.INTER_AREA)
        lab_rgb = cv2.resize(lab_rgb, (960, 540), interpolation=cv2.INTER_NEAREST)
        gt_line, gt_sub = decode_rlmd_mask_rgb(lab_rgb)
        _r, _c, _pl, p_sub = runner.predict_masks(rgb)

        for cid in (5, 6):
            g = gt_sub == cid
            p = p_sub == cid
            stats[cid]["tp"] += int(np.logical_and(p, g).sum())
            stats[cid]["fp"] += int(np.logical_and(p, ~g).sum())
            stats[cid]["fn"] += int(np.logical_and(~p, g).sum())

        # GT 来源分解：某原始色像素有多少被类 6 预测覆盖
        codes = (lab_rgb[:, :, 0].astype(np.int32) << 16) \
              | (lab_rgb[:, :, 1].astype(np.int32) << 8) | lab_rgb[:, :, 2].astype(np.int32)
        p6 = p_sub == 6
        for (r, g_, b), name in RLMD_NAMES.items():
            code = (r << 16) | (g_ << 8) | b
            m = codes == code
            n = int(m.sum())
            if not n:
                continue
            rec = per_source.setdefault(name, {"gt": 0, "hit6": 0})
            rec["gt"] += n
            rec["hit6"] += int(np.logical_and(m, p6).sum())

    print("\n[diag] class-6 (arrow_or_symbol) error structure")
    s6 = stats[6]
    tot6 = s6["tp"] + s6["fp"] + s6["fn"]
    print(f"  TP={s6['tp']:8d}  FP={s6['fp']:8d}  FN={s6['fn']:8d}")
    print(f"  IoU = TP/(TP+FP+FN) = {s6['tp']/max(1,tot6):.4f}")
    print(f"  precision = {s6['tp']/max(1,s6['tp']+s6['fp']):.4f}   "
          f"recall = {s6['tp']/max(1,s6['tp']+s6['fn']):.4f}")
    fp_share = s6["fp"] / max(1, s6["fp"] + s6["fn"])
    print(f"  -> FP share of all errors = {fp_share:.2%}  "
          f"({'FP-dominated' if fp_share > 0.5 else 'FN-dominated'})")

    print("\n[diag] class-5 (crosswalk_or_stop) error structure")
    s5 = stats[5]
    tot5 = s5["tp"] + s5["fp"] + s5["fn"]
    print(f"  TP={s5['tp']:8d}  FP={s5['fp']:8d}  FN={s5['fn']:8d}")
    print(f"  IoU = {s5['tp']/max(1,tot5):.4f}   "
          f"precision = {s5['tp']/max(1,s5['tp']+s5['fp']):.4f}   "
          f"recall = {s5['tp']/max(1,s5['tp']+s5['fn']):.4f}")

    print("\n[diag] per-RLMD-source recall into class 6 (sorted by missed px)")
    rows = []
    for name, rec in per_source.items():
        missed = rec["gt"] - rec["hit6"]
        rows.append((missed, name, rec["gt"], rec["hit6"]))
    rows.sort(reverse=True)
    print(f"  {'source':22s} {'gt_px':>9s} {'hit6':>9s} {'missed':>9s} {'recall':>7s}")
    for missed, name, gt, hit in rows:
        if gt < 200:
            continue
        print(f"  {name:22s} {gt:9d} {hit:9d} {missed:9d} {hit/gt:7.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

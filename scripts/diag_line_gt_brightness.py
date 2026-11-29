# -*- coding: utf-8 -*-
"""只读诊断：有**标线真值**时，V4 的标线召回是否随亮度系统性下降。

为什么需要这个脚本
------------------
阶段 17 §3.2 用 ``line_mask`` 像素数（``px``）做分层，那只是"检出了多少"，
**没有真值**。图上本来就没有标线的帧，``px=0`` 是正确行为，却被算成
"零检出"。同一个错误在 BDD100K 上又犯了一次（该数据集根本没有
lane-marking 类别）。

本脚本改用像素级 GT：``decode_comma10k_mask_rgb`` 解出 ``gt_line``，
只在 ``gt_line 为正`` 的帧上算 IoU / precision / recall，并单列
``empty_line_rate``（真值有标线、预测为空）。这一口径与生产评测
``eval_cross_domain.eval_comma10k_suite`` 一致，可直接对账。

亮度口径
--------
用**模型自己预测的路面掩码**（``road_mask``）取灰度均值，而不是固定
下半幅。固定下半幅会被车内黑中控台/引擎盖的黑边污染——阶段 17 的分箱
表就是被这个口径带偏的。掩码过小时回退下半幅，并逐条标注用了哪一个。

分箱冻结
--------
``BINS`` 在跑之前写死，不允许看完结果再调。另按文件名时刻切出
``night`` / ``day`` 两个真子集（与 ``eval_cross_domain`` 同一判据）。

只读：不写训练池、不加载优化器、不改任何模型产物。

用法::

    .venv\\Scripts\\python.exe scripts/diag_line_gt_brightness.py \\
        --comma data/real_datasets/stage8_realfull/comma10k_holdout \\
        --out data/road_perception_eval/diag_line_gt_brightness.json
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from road_perception import RoadPerceptionConfig, RoadRecognizer
from road_perception.contracts import IGNORE_INDEX

sys.path.insert(0, str(ROOT / "scripts"))
from eval_cross_domain import decode_comma10k_mask_rgb  # noqa: E402

#: 冻结分箱：路面灰度均值区间上界。跑之前定死。
BINS = [(0.0, 30.0), (30.0, 46.0), (46.0, 70.0), (70.0, 110.0), (110.0, 256.0)]

#: 与 ``eval_cross_domain.eval_comma10k_suite`` 完全相同的夜间判定。
_NIGHT_HOURS = (18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6)
_HOUR_RE = re.compile(r"--(\d{2})-")


def _is_night(stem: str) -> bool:
    return any(f"--{h:02d}-" in stem for h in _NIGHT_HOURS)


def _roi_lower_half(gray: np.ndarray) -> tuple[slice, slice]:
    h = gray.shape[0]
    return slice(int(h * 0.55), h), slice(0, gray.shape[1])


def _bin_label(mean: float) -> str:
    for lo, hi in BINS:
        if lo <= mean < hi:
            return f"[{lo:.0f},{hi:.0f})"
    return f"[{BINS[-1][1]:.0f},inf)"


def _ratio(tp: int, fp: int, fn: int) -> dict:
    return {
        "iou": round(tp / max(1, tp + fp + fn), 4),
        "precision": round(tp / max(1, tp + fp), 4),
        "recall": round(tp / max(1, tp + fn), 4),
        "tp": tp, "fp": fp, "fn": fn,
    }


def _agg(rows: list[dict]) -> dict:
    """把一个子集的逐帧像素账汇总。"""
    if not rows:
        return {"n": 0}
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    n_gt = sum(1 for r in rows if r["gt_line_px"] > 0)
    n_empty = sum(1 for r in rows if r["gt_line_px"] > 0 and r["pred_px"] == 0)
    n_fp_only = sum(1 for r in rows if r["gt_line_px"] == 0 and r["pred_px"] > 0)
    return {
        "n": len(rows),
        "n_gt_line_frames": n_gt,
        "n_empty_line_frames": n_empty,
        "empty_line_rate": round(n_empty / max(1, n_gt), 4),
        "n_fp_only_frames": n_fp_only,
        **_ratio(tp, fp, fn),
        "line_px_median": statistics.median([r["pred_px"] for r in rows]),
        "gray_median": round(statistics.median([r["gray_mean"] for r in rows]), 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comma", default=str(
        ROOT / "data/real_datasets/stage8_realfull/comma10k_holdout"))
    ap.add_argument("--ckpt", default=str(
        ROOT / "data/road_perception_models/cn_road_v4_s43/best.pt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--line-thresh", type=float, default=0.54)
    args = ap.parse_args()

    root = Path(args.comma)
    img_dir, lab_dir = root / "images" / "val", root / "labels" / "val"
    if not img_dir.is_dir() or not lab_dir.is_dir():
        print(f"目录不全: {img_dir} / {lab_dir}", file=sys.stderr)
        return 2
    stems = sorted({p.stem for p in img_dir.glob("*.png")}
                   & {p.stem for p in lab_dir.glob("*.png")})
    if not stems:
        print("没有配对样本", file=sys.stderr)
        return 2

    rec = RoadRecognizer(args.ckpt, config=RoadPerceptionConfig(
        infer_long_side=768, line_prob_threshold=float(args.line_thresh)))
    print(f"[diag] {len(stems)} 对样本, ckpt={Path(args.ckpt).parent.name}")

    rows: list[dict] = []
    t0 = time.perf_counter()
    for i, stem in enumerate(stems):
        bgr = cv2.imread(str(img_dir / f"{stem}.png"), cv2.IMREAD_COLOR)
        mbgr = cv2.imread(str(lab_dir / f"{stem}.png"), cv2.IMREAD_COLOR)
        if bgr is None or mbgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mrgb = cv2.cvtColor(mbgr, cv2.COLOR_BGR2RGB)
        gt_road, gt_line, _gt_sub = decode_comma10k_mask_rgb(rgb, mrgb)

        out = rec.recognize(rgb)
        pred = np.asarray(getattr(out, "line_mask", None), dtype=np.uint8) > 0
        road_m = np.asarray(getattr(out, "road_mask", None), dtype=np.uint8) > 0

        # GT 与预测同尺寸（recognize 输出回到原图分辨率）
        v_l = gt_line != IGNORE_INDEX
        gl = (gt_line == 1) & v_l
        pl = pred & v_l
        tp = int(np.logical_and(pl, gl).sum())
        fp = int(np.logical_and(pl, ~gl & v_l).sum())
        fn = int(np.logical_and(~pl, gl).sum())

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if road_m.shape == gray.shape and float(road_m.mean()) >= 0.02:
            brightness = float(gray[road_m].mean())
            basis = "road_mask"
        else:
            roi = _roi_lower_half(gray)
            sub = gray[roi]
            brightness = float(sub.mean()) if sub.size else 0.0
            basis = "lower_half_fallback"

        rows.append({
            "stem": stem,
            "night": _is_night(stem),
            "gray_mean": round(brightness, 2),
            "brightness_basis": basis,
            "bin": _bin_label(brightness),
            "gt_line_px": int(gl.sum()),
            "pred_px": int(pred.sum()),
            "tp": tp, "fp": fp, "fn": fn,
        })
        if (i + 1) % 50 == 0:
            print(f"  ..{i + 1}/{len(stems)}", flush=True)

    elapsed = time.perf_counter() - t0

    # 分箱汇总（全部帧；IoU/precision/recall 只在 valid GT 像素上累计）
    by_bin = {}
    for r in rows:
        by_bin.setdefault(r["bin"], []).append(r)
    bins_out = []
    for lo, hi in BINS:
        b = f"[{lo:.0f},{hi:.0f})"
        g = by_bin.get(b)
        entry = {"bin": b}
        entry.update(_agg(g) if g else {"n": 0})
        bins_out.append(entry)

    # 夜间 / 白天对照（与生产 eval 同判据）
    night_rows = [r for r in rows if r["night"]]
    day_rows = [r for r in rows if not r["night"]]

    # 只在**真值确有标线**的帧上看零检出——这才排除"图上本来没标线"
    gt_rows = [r for r in rows if r["gt_line_px"] > 0]
    night_gt = [r for r in gt_rows if r["night"]]
    day_gt = [r for r in gt_rows if not r["night"]]

    payload = {
        "schema": "diag-line-gt-brightness-v1",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "comma_root": str(root),
        "ckpt": str(Path(args.ckpt).parent.name),
        "line_thresh": float(args.line_thresh),
        "bins_frozen_in_code": [[lo, hi] for lo, hi in BINS],
        "night_hours": list(_NIGHT_HOURS),
        "elapsed_sec": round(elapsed, 1),
        "n_frames": len(rows),
        "by_bin": bins_out,
        "night_vs_day": {"night": _agg(night_rows), "day": _agg(day_rows)},
        "gt_line_only": {"night": _agg(night_gt), "day": _agg(day_gt),
                         "all": _agg(gt_rows)},
        "frames": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                              encoding="utf-8")

    hdr = (f"{'bin':>12} {'n':>4} {'gt_fr':>6} {'iou':>7} {'prec':>7} "
           f"{'rec':>7} {'empty%':>7} {'px_med':>8} {'gray':>6}")
    print("\n" + hdr)
    for s in bins_out:
        if s["n"] == 0:
            print(f"{s['bin']:>12} {0:>4}  (empty)")
            continue
        print(f"{s['bin']:>12} {s['n']:>4} {s['n_gt_line_frames']:>6} "
              f"{s['iou']:>7.4f} {s['precision']:>7.4f} {s['recall']:>7.4f} "
              f"{s['empty_line_rate'] * 100:>6.1f}% "
              f"{s['line_px_median']:>8.0f} {s['gray_median']:>6.1f}")

    print("\n夜间 vs 白天（全部帧）")
    for k in ("night", "day"):
        s = payload["night_vs_day"][k]
        print(f"  {k:>5}: n={s['n']:>3} iou={s['iou']:.4f} "
              f"prec={s['precision']:.4f} rec={s['recall']:.4f} "
              f"empty%={s['empty_line_rate'] * 100:.1f}%")
    print("\n仅在真值有标线的帧上（排除『图上本来没标线』）")
    for k in ("night", "day", "all"):
        s = payload["gt_line_only"][k]
        print(f"  {k:>5}: n={s['n']:>3} iou={s['iou']:.4f} "
              f"prec={s['precision']:.4f} rec={s['recall']:.4f} "
              f"empty%={s['empty_line_rate'] * 100:.1f}%")
    print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

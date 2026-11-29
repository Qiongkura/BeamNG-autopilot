# -*- coding: utf-8 -*-
"""只读诊断：V4 的标线检出率是否随场景亮度系统性下降。

背景
----
``docs/T16_STAGE16_NO_DQN_CONTROL_PREREG_20261127.md`` 收官后，用户提供
一段夜间高架行车视频。``scripts/mine_hard_frames.py`` 在其上挖出
57/237 难帧，其中 11 帧标线像素 **恰好为 0**，而路面平均亮度仅 28-36、
边缘强度 5.9-6.7（说明结构可见）。肉眼复核叠加图确认：白色虚线清晰，
模型一条未检出。

单段视频不足以支撑结论，本脚本在**从未参与训练的 holdout** 上做分层
量化，回答两个问题：

1. 标线检出量是否随路面亮度单调下降？
2. 低亮度分箱中「零检出帧」占比是否显著高于高亮度分箱？

设计约束（照抄 ``mine_hard_frames.py`` 的教训）
----------------------------------------------
* 判据用**相对**亮度分箱，不用绝对阈值——否则整片暗场景会全部落进
  同一档，分不出差异。
* **不写训练池、不加载优化器、不改任何模型产物**，全部结果落在
  ``--out`` 指定目录。
* 分箱边界在跑之前写死（见 ``BINS``），不允许看完结果再调。

用法::

    .venv\\Scripts\\python.exe scripts/diag_v4_night_recall.py \\
        --out data/road_perception_eval/diag_v4_night_recall.json
"""
from __future__ import annotations

import argparse
import glob
import json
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

#: 冻结分箱：路面 ROI 平均灰度的区间上界。跑之前定，不看结果再改。
BINS = [(0.0, 30.0), (30.0, 46.0), (46.0, 70.0), (70.0, 110.0), (110.0, 256.0)]


def road_roi(gray: np.ndarray) -> tuple[slice, slice]:
    """画面下半幅。与 ``mine_hard_frames._road_roi`` 同一定义。"""
    h = gray.shape[0]
    return slice(int(h * 0.55), h), slice(0, gray.shape[1])


def bin_label(mean: float) -> str:
    for lo, hi in BINS:
        if lo <= mean < hi:
            return f"[{lo:.0f},{hi:.0f})"
    return f"[{BINS[-1][1]:.0f},inf)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default=str(
        ROOT / "data/real_datasets/stage8_realfull/comma10k_holdout/images"))
    ap.add_argument("--ckpt", default=str(
        ROOT / "data/road_perception_models/cn_road_v4_s43/best.pt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-images", type=int, default=0, help="0=全部")
    ap.add_argument("--line-thresh", type=float, default=0.54)
    args = ap.parse_args()

    # The holdout keeps one extra split level (images/val/*.png), so a bare
    # glob misses everything.  Recurse, and keep only files.
    paths = sorted(p for p in glob.glob(str(Path(args.images) / "**" / "*"),
                                        recursive=True)
                   if Path(p).is_file()
                   and Path(p).suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
    if args.max_images > 0:
        paths = paths[:args.max_images]
    if not paths:
        print(f"no images under {args.images}", file=sys.stderr)
        return 2

    rec = RoadRecognizer(args.ckpt, config=RoadPerceptionConfig(
        infer_long_side=768, line_prob_threshold=float(args.line_thresh)))
    print(f"[diag] {len(paths)} images, ckpt={Path(args.ckpt).parent.name}")

    recs: list[dict] = []
    t0 = time.perf_counter()
    for i, p in enumerate(paths):
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        out = rec.recognize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        # ``line_mask`` 是最终二值标线掩码；像素数即"检出了多少标线"。
        lm = np.asarray(getattr(out, "line_mask", None), dtype=np.uint8)
        px = int((lm > 0).sum()) if lm.size else 0
        rm = np.asarray(getattr(out, "road_mask", None), dtype=np.uint8)
        road_px = int((rm > 0).sum()) if rm.size else 0

        # 亮度口径：优先用模型预测的路面掩码，而不是固定下半幅。
        # 固定 0.55*H..H 会被车内中控台/引擎盖的黑边污染，把白天帧的
        # 均值也拉到低亮度档——阶段 17 用那个口径得出的分箱结果是错的。
        # 掩码为空或过小时回退到下半幅，并在记录里标注用了哪一个。
        #
        # ``edge`` 只在 fallback 分支才算：它量的是"下半幅这块固定区域"
        # 的纹理强度，用于解释"亮度低但这个区域确实有结构"。走了
        # ``road_mask`` 时区域是不规则的路面掩码，与下半幅的 edge 不同源，
        # 放在一起会误导，所以该分支下写 0.0 表示"不适用"（不是"没有边缘"）。
        roi = road_roi(gray)
        sub = gray[roi]
        if rm.size and road_px >= 500 and rm.shape == gray.shape:
            brightness = float(gray[rm > 0].mean())
            basis = "road_mask"
        else:
            brightness = float(sub.mean()) if sub.size else 0.0
            basis = "lower_half_fallback"

        recs.append({
            "path": str(Path(p).name),
            "gray_mean": round(brightness, 2),
            "brightness_basis": basis,
            "edge": (round(float(np.abs(cv2.Laplacian(sub, cv2.CV_32F)).mean()), 2)
                     if basis == "lower_half_fallback" and sub.size else 0.0),
            "line_px": px,
            "road_px": road_px,
        })
        if (i + 1) % 50 == 0:
            print(f"  ..{i + 1}/{len(paths)}")

    elapsed = time.perf_counter() - t0

    # 分箱统计
    by_bin: dict[str, dict] = {}
    for r in recs:
        b = bin_label(r["gray_mean"])
        d = by_bin.setdefault(b, {"n": 0, "zero": 0, "low": 0,
                                  "px": [], "road_px": []})
        d["n"] += 1
        if r["line_px"] == 0:
            d["zero"] += 1
        if r["line_px"] <= 24:
            d["low"] += 1
        d["px"].append(r["line_px"])
        d["road_px"].append(r["road_px"])

    summary = []
    for lo, hi in BINS:
        b = f"[{lo:.0f},{hi:.0f})"
        d = by_bin.get(b)
        if not d or d["n"] == 0:
            summary.append({"bin": b, "n": 0})
            continue
        px = sorted(d["px"])
        summary.append({
            "bin": b,
            "n": d["n"],
            "line_px_median": statistics.median(px),
            "line_px_p90": px[int(len(px) * 0.9)],
            "zero_detect": d["zero"],
            "zero_share": round(d["zero"] / d["n"], 4),
            "low_detect_le24": d["low"],
            "low_share": round(d["low"] / d["n"], 4),
            "road_px_median": statistics.median(d["road_px"]),
        })

    out = {
        "schema": "diag-v4-night-recall-v1",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ckpt": str(Path(args.ckpt).parent.name),
        "images": str(Path(args.images)),
        "n_images": len(recs),
        "line_thresh": float(args.line_thresh),
        "bins_frozen_in_code": [[lo, hi] for lo, hi in BINS],
        "elapsed_sec": round(elapsed, 1),
        "summary": summary,
        "frames": recs,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                              encoding="utf-8")

    print(f"\n{'bin':>14} {'n':>4} {'px_med':>8} {'zero':>5} {'zero%':>7} "
          f"{'<=24':>5} {'low%':>7} {'road_med':>9}")
    for s in summary:
        if s["n"] == 0:
            print(f"{s['bin']:>14} {0:>4}  (empty)")
            continue
        print(f"{s['bin']:>14} {s['n']:>4} {s['line_px_median']:>8.0f} "
              f"{s['zero_detect']:>5} {s['zero_share'] * 100:>6.1f}% "
              f"{s['low_detect_le24']:>5} {s['low_share'] * 100:>6.1f}% "
              f"{s['road_px_median']:>9.0f}")
    print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

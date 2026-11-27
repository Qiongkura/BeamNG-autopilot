# -*- coding: utf-8 -*-
"""阶段 20：后处理二级子步骤打点。

目的
----
阶段 19 的剖析只到"函数"粒度（`4_decode_pixel_masks` 16.39 ms、
`5_extract_instances` 14.88 ms），但端到端有 ±2 ms 抖动。要在这种噪声下
决定一个改动值不值得做，必须知道**子步骤**各自的毫秒数。

做法
----
在真实模型输出上（V4-fast @768，真实 holdout 图），复刻
`_decode_pixel_masks` 与 `extract_marking_instances` 的内部步骤，逐步计时。
复刻而非改生产代码：打点逻辑不能进生产路径。

用法::

    .venv\\Scripts\\python.exe scripts/profile_postproc_substeps.py --out <json>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from road_perception import RoadPerceptionConfig, RoadRecognizer
from road_perception.contracts import (
    LONGITUDINAL_SUBCLASS_IDS,
    ROAD_CURB_SIDEWALK,
    ROAD_PAVED,
)
from road_perception.recognizer import (
    _constrain_markings_to_road,
    _road_class_masks,
    _smooth_subclass_components,
)


def _p50(vals: list[float]) -> float:
    return float(np.median(vals)) if vals else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(
        ROOT / "data/road_perception_models/cn_road_v4_fast_s43/best.pt"))
    ap.add_argument("--images", default=str(
        ROOT / "data/real_datasets/stage8_realfull/comma10k_holdout/images/val"))
    ap.add_argument("--long-side", type=int, default=768)
    ap.add_argument("--n", type=int, default=60, help="计时帧数")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    d = Path(args.images)
    paths = sorted(p for p in d.glob("**/*")
                   if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"))
    if not paths:
        print("没有输入图像", file=sys.stderr)
        return 2
    paths = paths[: args.warmup + args.n]

    cfg = RoadPerceptionConfig(infer_long_side=args.long_side)
    rec = RoadRecognizer(args.ckpt, config=cfg)

    names = [
        "gray+blur(extreme_blind)", "road_class_masks", "road_cc_stats",
        "curb_branch_total", "  curb_distanceTransform", "  curb_cc+touch",
        "line_threshold", "constrain_to_road", "subclass_smooth",
        "lane_line_isin",
        "inst:isin_group", "inst:distTransform+dilate", "inst:cc_stats",
        "inst:thinning", "inst:n_thinned",
    ]
    acc: dict[str, list[float]] = {k: [] for k in names}

    for i, p in enumerate(paths):
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out = rec.recognize(rgb)
        if i < args.warmup:
            continue

        # 用 recognize 的输出反推中间量做隔离计时：这里只用它们的形状/内容，
        # 不参与任何判定，所以打点结果不影响生产行为。
        h, w = out.road_mask.shape
        r_prob = np.stack([
            out.road_prob,                            # 已经是 [1] 通道
            out.road_mask.astype(np.float32),
            out.curb_mask.astype(np.float32),
        ]).astype(np.float32)
        l_prob = np.stack([
            1.0 - out.line_prob, out.line_prob,
        ]).astype(np.float32)
        s_cls = out.subclass_map
        unc = out.uncertainty_map

        # --- _decode_pixel_masks 内部 ---
        t = time.perf_counter()
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        extreme_blind = (gray <= 4) | (
            (gray >= 253) & (cv2.blur((gray >= 250).astype(np.float32), (15, 15)) > 0.85))
        acc["gray+blur(extreme_blind)"].append((time.perf_counter() - t) * 1e3)

        t = time.perf_counter()
        is_paved, is_curb = _road_class_masks(r_prob)
        acc["road_class_masks"].append((time.perf_counter() - t) * 1e3)

        road_raw = is_paved & (r_prob[ROAD_PAVED] >= float(cfg.road_prob_threshold)) & ~extreme_blind
        t = time.perf_counter()
        n_rc, r_labels, r_stats, _ = cv2.connectedComponentsWithStats(
            road_raw.astype(np.uint8), connectivity=8)
        acc["road_cc_stats"].append((time.perf_counter() - t) * 1e3)

        # 路缘分支整体
        curb_cand = is_curb & (r_prob[ROAD_CURB_SIDEWALK] >= 0.76) & ~extreme_blind
        t = time.perf_counter()
        if curb_cand.any() and road_raw.any():
            ry = np.flatnonzero(road_raw.any(axis=1))
            y_top = max(0, int(ry[0]) - int(round(0.035 * h)))
            y_bot = int(ry[-1]) + 2 if int(ry[-1]) < int(0.96 * h) else h - 1
            valid_y = np.zeros((h, 1), dtype=bool)
            valid_y[y_top:y_bot + 1, 0] = True
            touch_rad = max(5, int(round(0.018 * max(h, w))))
            max_band = max(14, int(round(0.055 * max(h, w))))
            acc["curb_branch_total"].append((time.perf_counter() - t) * 1e3)

            t2 = time.perf_counter()
            dist = cv2.distanceTransform((~road_raw).astype(np.uint8), cv2.DIST_L2, 3)
            acc["  curb_distanceTransform"].append((time.perf_counter() - t2) * 1e3)

            t2 = time.perf_counter()
            cc = curb_cand & (dist <= float(max_band)) & valid_y
            n_cc, c_lab, _, _ = cv2.connectedComponentsWithStats(
                cc.astype(np.uint8), connectivity=8)
            touch = np.bincount(c_lab[(dist <= float(touch_rad))].ravel(), minlength=n_cc) > 0
            touch[0] = False
            _ = touch[c_lab]
            acc["  curb_cc+touch"].append((time.perf_counter() - t2) * 1e3)

        t = time.perf_counter()
        vis = l_prob[1]
        line_mask = (vis >= float(cfg.line_prob_threshold)) & ~unc.astype(bool)
        acc["line_threshold"].append((time.perf_counter() - t) * 1e3)

        if cfg.constrain_to_road:
            t = time.perf_counter()
            _constrain_markings_to_road(line_mask, road_raw, vis,
                                        min_on_road_frac=cfg.road_contain_min_frac)
            acc["constrain_to_road"].append((time.perf_counter() - t) * 1e3)

        sub_map = np.where(line_mask, s_cls, 0).astype(np.uint8)
        if getattr(cfg, "smooth_component_subclass", False):
            t = time.perf_counter()
            _smooth_subclass_components(sub_map, line_mask, vis)
            acc["subclass_smooth"].append((time.perf_counter() - t) * 1e3)

        t = time.perf_counter()
        _ = line_mask & np.isin(sub_map, tuple(LONGITUDINAL_SUBCLASS_IDS))
        acc["lane_line_isin"].append((time.perf_counter() - t) * 1e3)

        # --- vectorizer 内部（**必须在 work 尺度上测**） ---
        # 生产里 extract_marking_instances 先把掩码缩到 work_scale（640/max(h,w)）
        # 再提取。我第一版直接在全分辨率上打点，把细化测成 19 ms —— 虚高约 5 倍。
        lm_orig = out.line_mask
        smap_orig = out.subclass_map
        prob_orig = out.line_prob
        oh, ow = lm_orig.shape[:2]
        ws = min(1.0, 640.0 / float(max(oh, ow)))
        if ws < 0.999:
            wh = max(32, int(round(oh * ws)))
            ww = max(32, int(round(ow * ws)))
            lm = cv2.resize(lm_orig.astype(np.uint8), (ww, wh),
                            interpolation=cv2.INTER_NEAREST) > 0
            smap = cv2.resize(smap_orig, (ww, wh), interpolation=cv2.INTER_NEAREST)
            prob_w = cv2.resize(prob_orig, (ww, wh), interpolation=cv2.INTER_LINEAR)
        else:
            wh, ww = oh, ow
            lm, smap, prob_w = lm_orig, smap_orig, prob_orig
        work_min_px = max(10, int(round(24 * ws * ws)))
        min_conf = 0.58

        grp = tuple(sorted(LONGITUDINAL_SUBCLASS_IDS))
        t = time.perf_counter()
        in_grp = np.isin(smap, grp)
        acc["inst:isin_group"].append((time.perf_counter() - t) * 1e3)

        proc = (lm & in_grp).astype(np.uint8)
        if proc.any():
            k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            t = time.perf_counter()
            _ = cv2.distanceTransform(proc, cv2.DIST_L2, 3)
            _ = cv2.dilate(proc, k3, iterations=1) > 0
            acc["inst:distTransform+dilate"].append((time.perf_counter() - t) * 1e3)

            t = time.perf_counter()
            n_c, labels, stats, _ = cv2.connectedComponentsWithStats(proc, connectivity=8)
            acc["inst:cc_stats"].append((time.perf_counter() - t) * 1e3)

            # 逐个连通域细化（与生产一致：传 bbox 裁剪，门槛 work_min_px）
            from road_perception.vectorizer import _zhang_suen_thinning

            t = time.perf_counter()
            n_thinned = 0
            for cid in range(1, n_c):
                x, y, cw, ch, area = (int(v) for v in stats[cid])
                if area < work_min_px:
                    continue
                comp = labels[y:y + ch, x:x + cw] == cid
                roi_prob = prob_w[y:y + ch, x:x + cw]
                if float(np.mean(roi_prob[comp])) < min_conf:
                    continue
                _zhang_suen_thinning(comp)
                n_thinned += 1
            acc["inst:thinning"].append((time.perf_counter() - t) * 1e3)
            acc.setdefault("inst:n_thinned", []).append(float(n_thinned))

        if (i + 1) % 10 == 0:
            print(f"  ..{i + 1}/{len(paths)}", flush=True)

    print(f"\n{'sub-step':32s} {'n':>4s} {'p50':>8s} {'mean':>8s}")
    rows = {}
    for k in names:
        v = acc[k]
        if not v:
            continue
        rows[k] = {"n": len(v), "p50": round(_p50(v), 3),
                   "mean": round(float(np.mean(v)), 3)}
        print(f"{k:32s} {len(v):4d} {_p50(v):8.3f} {np.mean(v):8.3f}")

    if args.out:
        Path(args.out).write_text(json.dumps({
            "schema": "postproc-substeps-v1", "ckpt": Path(args.ckpt).parent.name,
            "long_side": args.long_side, "n": args.n, "steps": rows,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

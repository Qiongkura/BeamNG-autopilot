# -*- coding: utf-8 -*-
"""只读剖析：``recognize()`` 端到端耗时的逐阶段拆解。

背景
----
``RoadPerceptionOutput.meta["timing_ms"]`` 只有三段（pre/forward/post），
后处理占 ~30 ms 却不知道具体花在哪个函数。本脚本按
``_finalize_from_probs`` 的调用顺序**逐函数**计时，定位真正的瓶颈。

只做一层拆解，不递归进 ``extract_marking_instances`` 内部——先把
"哪个顶层函数贵"钉死，再决定要不要往下钻。

口径
----
* **预热后**计时：前 ``--warmup`` 帧不计，避免首次 cuDNN/内存分配污染。
* 用 ``time.perf_counter``，每阶段取中位数（不是均值——首帧偶发长尾）。
* 跑在**真实图像**上（默认取 comma holdout 前 N 张），不用随机噪声：
  后处理耗时依赖掩码复杂度，随机图会给出不具代表性的数字。

只读：不改权重、不写训练池、不加载优化器。

用法::

    .venv\\Scripts\\python.exe scripts/profile_v4_stages.py \\
        --out data/road_perception_eval/profile_v4_fast_stages.json
"""
from __future__ import annotations

import argparse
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
from road_perception.contracts import ROAD_PAVED
from road_perception.recognizer import (
    _compute_infer_hw,
    _decode_pixel_masks,
    _upsample_decoded_outputs,
)
from road_perception.vectorizer import (
    extract_marking_instances,
    extract_road_contours,
)


def _pct(vals: list[float]) -> dict:
    a = sorted(vals)
    if not a:
        return {"n": 0}
    return {
        "n": len(a),
        "p50": round(float(statistics.median(a)), 3),
        "mean": round(float(statistics.fmean(a)), 3),
        "p90": round(float(a[min(len(a) - 1, int(len(a) * 0.9))]), 3),
        "max": round(float(a[-1]), 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=str(
        ROOT / "data/road_perception_models/cn_road_v4_fast_s43/best.pt"))
    ap.add_argument("--images", default=str(
        ROOT / "data/real_datasets/stage8_realfull/comma10k_holdout/images/val"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--long-side", type=int, default=768)
    ap.add_argument("--n", type=int, default=30, help="计时的帧数")
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()

    paths = sorted(Path(args.images).glob("*.png")) or sorted(
        Path(args.images).glob("*.*"))
    paths = [p for p in paths if p.suffix.lower() in (".png", ".jpg", ".jpeg")][
        : args.n + args.warmup]
    if len(paths) <= args.warmup:
        print(f"图像不够: {args.images}", file=sys.stderr)
        return 2

    rec = RoadRecognizer(args.ckpt, config=RoadPerceptionConfig(
        infer_long_side=args.long_side))
    cfg = rec.config
    print(f"[prof] ckpt={Path(args.ckpt).parent.name} n={len(paths)} "
          f"warmup={args.warmup} long_side={args.long_side}")

    stages: dict[str, list[float]] = {}

    def _mark(name: str, t_a: float, t_b: float) -> None:
        stages.setdefault(name, []).append((t_b - t_a) * 1000.0)

    end_to_end: list[float] = []
    t_all0 = time.perf_counter()
    for idx, p in enumerate(paths):
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        orig_h, orig_w = rgb.shape[:2]

        # ---- 整体（含预热帧，但只在预热后记录）----
        e0 = time.perf_counter()
        rec.recognize(rgb)
        e1 = time.perf_counter()
        if idx >= args.warmup:
            end_to_end.append((e1 - e0) * 1000.0)

        # ---- 逐阶段重跑一遍（与 recognize 内部完全同序）----
        t0 = time.perf_counter()
        inf_h, inf_w = _compute_infer_hw(orig_h, orig_w, cfg.infer_long_side)
        rgb_in = (rgb if (inf_h == orig_h and inf_w == orig_w)
                  else cv2.resize(rgb, (inf_w, inf_h),
                                  interpolation=cv2.INTER_AREA))
        t_pre = time.perf_counter()

        r_s, l_s, s_s, unc_s, _lane, sym_s = rec._forward_probs(rgb_in)
        t_net = time.perf_counter()

        fused_symbol, symbol_frac, symbol_saturated = rec._fuse_symbol_head(
            l_s, sym_s)
        if fused_symbol:
            # 与生产 ``_finalize_from_probs`` 保持一致：只保留前景 2D 图，不再拼
            # 那个没人读的 ``1 - fg`` 通道（阶段 20 已删掉）。剖析脚本若继续
            # 走旧写法，测的就不是生产代码，`3_symbol_fuse` 会永远停在旧值。
            l_s = np.maximum(l_s[1], sym_s[1]).astype(np.float32, copy=False)
        t_fuse = time.perf_counter()

        area_scale = float(inf_h * inf_w) / float(max(1, orig_h * orig_w))
        len_scale = float(np.sqrt(area_scale))
        road_s, curb_s, line_s, lane_s, sub_s, unk_s = _decode_pixel_masks(
            rgb_in, r_s, l_s, s_s, unc_s, cfg)
        t_decode = time.perf_counter()

        vis_line_s = l_s[1] if l_s.ndim == 3 else l_s
        instances = extract_marking_instances(
            line_s, sub_s, vis_line_s,
            min_pixels=max(8, int(round(cfg.min_instance_pixels * area_scale))),
            min_span_px=max(8.0, cfg.min_polyline_span_px * len_scale),
            simplify_eps_px=max(1.2, cfg.polyline_simplify_eps_px * len_scale),
            min_confidence=cfg.min_instance_confidence,
            group_dashed=cfg.group_dashed_lanes,
            polygon_symbols=bool(getattr(cfg, "polygon_symbol_instances", False)),
        )
        t_inst = time.perf_counter()

        contours_s = extract_road_contours(
            road_s, min_area_px=max(120, int(round(400 * area_scale))))
        t_cont = time.perf_counter()

        _upsample_decoded_outputs(
            orig_h, orig_w, road_s, curb_s, line_s, lane_s, sub_s, unk_s,
            r_s[ROAD_PAVED].astype(np.float32),
            vis_line_s.astype(np.float32),
            unc_s[1].astype(np.float32) if unc_s.ndim == 3 else unc_s,
            instances,
            contours_s,
        )
        t_up = time.perf_counter()

        if idx >= args.warmup:
            _mark("1_resize", t0, t_pre)
            _mark("2_forward", t_pre, t_net)
            _mark("3_symbol_fuse", t_net, t_fuse)
            _mark("4_decode_pixel_masks", t_fuse, t_decode)
            _mark("5_extract_instances", t_decode, t_inst)
            _mark("6_extract_contours", t_inst, t_cont)
            _mark("7_upsample_outputs", t_cont, t_up)
        if (idx + 1) % 10 == 0:
            print(f"  ..{idx + 1}/{len(paths)}", flush=True)

    total_elapsed = time.perf_counter() - t_all0

    summary = {k: _pct(v) for k, v in stages.items()}
    e2e = _pct(end_to_end)
    staged_sum = round(sum(v["p50"] for v in summary.values()), 3)

    payload = {
        "schema": "profile-v4-stages-v1",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ckpt": str(Path(args.ckpt).parent.name),
        "images": str(args.images),
        "n_timed": len(end_to_end),
        "warmup": args.warmup,
        "long_side": args.long_side,
        "end_to_end_ms": e2e,
        "stages_p50_sum_ms": staged_sum,
        "post_process_p50_ms": round(
            sum(v["p50"] for k, v in summary.items() if not k.startswith(("1_", "2_"))), 3),
        "stages": summary,
        "wall_sec": round(total_elapsed, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                              encoding="utf-8")

    print(f"\n{'stage':>22} {'p50':>8} {'mean':>8} {'p90':>8} {'max':>8}")
    for k in sorted(summary):
        v = summary[k]
        print(f"{k:>22} {v['p50']:>8.2f} {v['mean']:>8.2f} "
              f"{v['p90']:>8.2f} {v['max']:>8.2f}")
    print(f"{'-> staged sum':>22} {staged_sum:>8.2f}")
    print(f"{'-> end_to_end':>22} {e2e['p50']:>8.2f}")
    print(f"{'-> post_process':>22} "
          f"{payload['post_process_p50_ms']:>8.2f}")
    print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

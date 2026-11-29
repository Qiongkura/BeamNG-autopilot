"""只读诊断：熔断线逐帧影响 + 低照度自适应 ``line_prob_threshold`` 扫描。

两件事，都不改任何模型、不写训练池、不落盘产物（除非 --json）。

**诊断 B1：熔断线 0.35 vs 0.05 的逐帧差**
汇总数字说 V2 的 line IoU 从 0.2558 跳到 0.4791，全部来自 precision
（recall 几乎不变）。在 200 帧里，这意味着极少数帧贡献了巨量假阳性。
这个脚本逐帧打印 ``symbol_frac ∈ (0.05, 0.35]`` 的那些"漏网帧"，
以及它们各自的 line TP/FP/FN，让"3 帧改变全表"这件事可核对，
而不是只能相信一个总数。

**诊断 B2：低照度下把 ``line_prob_threshold`` 降下来能救回多少**
严格只读：对每个候选阈值，在内存里重算 line_mask 并累计 TP/FP/FN。
不改 config 的默认值，不碰任何文件。

分母有两个，必须分开看：

* comma10k 封存集夜间 100 帧 —— 有真值，能算 IoU/precision；
* ``photo01_cropped.png`` —— **没有真值**，只能算"有多少像素超过阈值"。
  它只能作为"后处理能不能把黄线点亮"的存在性证据，不能当作精度证据。

用法::

    .venv\\Scripts\\python.exe scripts/diag_breaker_and_lowlight.py \\
        --ckpt CN-Road-V2=data/road_perception_models/cn_road_v2_s43/best.pt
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

import eval_cross_domain as E
from road_perception import RoadPerceptionConfig, RoadRecognizer
from road_perception.contracts import IGNORE_INDEX
from road_perception.recognizer import _compute_infer_hw

CANDIDATE_THRESHOLDS = (0.54, 0.45, 0.35, 0.25, 0.15, 0.10)


def _night(stem: str) -> bool:
    return any(f"--{h:02d}-" in stem for h in
               (18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6))


def _forward(rec: RoadRecognizer, rgb: np.ndarray):
    cfg = rec.config
    h, w = rgb.shape[:2]
    ih, iw = _compute_infer_hw(h, w, cfg.infer_long_side)
    small = rgb if (ih == h and iw == w) else cv2.resize(
        rgb, (iw, ih), interpolation=cv2.INTER_AREA)
    r, l, s, u, lane, sym = rec._forward_probs(small)
    return small, r, l, s, u, sym


def _fused_line_prob(l_prob: np.ndarray, sym: np.ndarray | None,
                     frac_limit: float) -> tuple[np.ndarray, float]:
    """按给定熔断线做一次融合判定，返回 (line_fg_prob, symbol_frac)。"""
    if sym is None:
        return l_prob[1], 0.0
    frac = float(np.count_nonzero(sym[1] >= 0.54)) / float(max(1, sym[1].size))
    if frac > frac_limit:
        return l_prob[1], frac
    return np.maximum(l_prob[1], sym[1]), frac


def diag_breaker(rec: RoadRecognizer, comma_root: Path) -> dict:
    """逐帧找出 ``symbol_frac`` 落在 (0.05, 0.35] 的漏网帧，并给出其像素账。"""
    img_dir = comma_root / "images" / "val"
    lab_dir = comma_root / "labels" / "val"
    stems = sorted({p.stem for p in img_dir.glob("*.png")}
                   & {p.stem for p in lab_dir.glob("*.png")})
    rows = []
    for stem in stems:
        rgb = cv2.cvtColor(cv2.imread(str(img_dir / f"{stem}.png")), cv2.COLOR_BGR2RGB)
        mrgb = cv2.cvtColor(cv2.imread(str(lab_dir / f"{stem}.png")), cv2.COLOR_BGR2RGB)
        gt_road, gt_line, _ = E.decode_comma10k_mask_rgb(rgb, mrgb)
        small, _r, l, _s, _u, sym = _forward(rec, rgb)
        if sym is None:
            continue
        frac = float(np.count_nonzero(sym[1] >= 0.54)) / float(max(1, sym[1].size))
        if not (0.05 < frac <= 0.35):
            continue
        # 在推理分辨率上算像素账（与 eval 的 predict_masks 不同：这里是诊断，
        # 只要相对量，避免把两种分辨率混在一个表里）。
        v = gt_line != IGNORE_INDEX
        gl = gt_line == 1
        # 真值在 small 上最近邻缩放
        gl_s = cv2.resize(gl.astype(np.uint8), (small.shape[1], small.shape[0]),
                          interpolation=cv2.INTER_NEAREST) > 0
        v_s = cv2.resize(v.astype(np.uint8), (small.shape[1], small.shape[0]),
                         interpolation=cv2.INTER_NEAREST) > 0
        fused = np.maximum(l[1], sym[1])
        px = {}
        for tag, prob, limit in (("sat_0.35", l[1], 0.35), ("sat_0.05", l[1], 0.05)):
            pl = (prob >= 0.54) & v_s
            px[tag] = {
                "tp": int(np.logical_and(pl, gl_s).sum()),
                "fp": int(np.logical_and(pl, ~gl_s & v_s).sum()),
                "fn": int(np.logical_and(~pl, gl_s).sum()),
            }
        # 融合臂：0.35 线漏网 → 融了；0.05 线 → 熔断
        pl_f = (fused >= 0.54) & v_s
        px["fused_at_0.35"] = {
            "tp": int(np.logical_and(pl_f, gl_s).sum()),
            "fp": int(np.logical_and(pl_f, ~gl_s & v_s).sum()),
        }
        rows.append({"stem": stem, "night": _night(stem),
                     "symbol_frac": round(frac, 5), **px})
    rows.sort(key=lambda r: -(r["fused_at_0.35"]["fp"]))
    return {"n_leaked_frames": len(rows), "frames": rows}


def diag_lowlight(rec: RoadRecognizer, comma_root: Path) -> dict:
    """夜间帧上扫描 line_prob_threshold，量化"降阈值能救回多少"。"""
    img_dir = comma_root / "images" / "val"
    lab_dir = comma_root / "labels" / "val"
    stems = [s for s in sorted({p.stem for p in img_dir.glob("*.png")}
                               & {p.stem for p in lab_dir.glob("*.png")})
             if _night(s)]
    per_thr = {t: {"tp": 0, "fp": 0, "fn": 0, "n_frames": 0, "n_empty": 0}
               for t in CANDIDATE_THRESHOLDS}
    for stem in stems:
        rgb = cv2.cvtColor(cv2.imread(str(img_dir / f"{stem}.png")), cv2.COLOR_BGR2RGB)
        mrgb = cv2.cvtColor(cv2.imread(str(lab_dir / f"{stem}.png")), cv2.COLOR_BGR2RGB)
        _gr, gt_line, _ = E.decode_comma10k_mask_rgb(rgb, mrgb)
        small, _r, l, _s, _u, sym = _forward(rec, rgb)
        # 用熔断后的 line 概率：这里测的是"阈值"，不该同时换掉熔断策略。
        fg, _frac = _fused_line_prob(l, sym, 0.05)
        v = gt_line != IGNORE_INDEX
        gl = gt_line == 1
        v_s = cv2.resize(v.astype(np.uint8), (small.shape[1], small.shape[0]),
                         interpolation=cv2.INTER_NEAREST) > 0
        gl_s = cv2.resize(gl.astype(np.uint8), (small.shape[1], small.shape[0]),
                          interpolation=cv2.INTER_NEAREST) > 0
        for t in CANDIDATE_THRESHOLDS:
            pl = (fg >= t) & v_s
            d = per_thr[t]
            d["tp"] += int(np.logical_and(pl, gl_s).sum())
            d["fp"] += int(np.logical_and(pl, ~gl_s & v_s).sum())
            d["fn"] += int(np.logical_and(~pl, gl_s).sum())
            d["n_frames"] += 1
            if int(pl.sum()) == 0 and int(gl_s.sum()) > 0:
                d["n_empty"] += 1
    out = {}
    for t, d in per_thr.items():
        tp, fp, fn = d["tp"], d["fp"], d["fn"]
        out[f"{t:.2f}"] = {
            "iou": round(tp / max(1, tp + fp + fn), 4),
            "precision": round(tp / max(1, tp + fp), 4),
            "recall": round(tp / max(1, tp + fn), 4),
            "empty_line_rate": round(d["n_empty"] / max(1, d["n_frames"]), 4),
            "n_frames": d["n_frames"],
        }
    return out


def _exists_only(rec: RoadRecognizer, imgs: list[Path]) -> dict:
    """无真值图：只报"超过各阈值的前景像素数"，作为存在性证据。"""
    out = {}
    for p in imgs:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        small, _r, l, _s, _u, sym = _forward(rec, rgb)
        fg, frac = _fused_line_prob(l, sym, 0.05)
        out[p.name] = {
            "size": [int(rgb.shape[1]), int(rgb.shape[0])],
            "symbol_frac": round(frac, 5),
            "line_prob_max": round(float(fg.max()), 4),
            "px_over": {f"{t:.2f}": int(np.count_nonzero(fg >= t))
                        for t in CANDIDATE_THRESHOLDS},
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--comma-root", default=str(
        ROOT / "data" / "real_datasets" / "stage8_realfull" / "comma10k_holdout"))
    ap.add_argument("--photo", action="append", default=[],
                    help="无真值实拍图，可重复")
    ap.add_argument("--eval-long-side", type=int, default=768)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    if not args.ckpt:
        ap.error("至少给一个 --ckpt NAME=PATH")
    arms = []
    for spec in args.ckpt:
        name, _, path = spec.partition("=")
        arms.append((name.strip(), Path(path)))

    default_photos = [
        ROOT / "data" / "training_viz" / "cn_road_v2_samples" / "photo01_cropped.png",
    ]
    photos = [Path(p) for p in args.photo] or default_photos

    cfg = RoadPerceptionConfig(infer_long_side=args.eval_long_side, use_half=True)
    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "eval_long_side": args.eval_long_side,
        "candidate_thresholds": list(CANDIDATE_THRESHOLDS),
        "note": "只读诊断：不改默认配置、不写训练池、photo 无真值只作存在性证据",
        "arms": {},
    }
    for name, ckpt in arms:
        if not ckpt.is_file():
            print(f"[diag] 跳过 {ckpt}", flush=True)
            continue
        rec = RoadRecognizer(checkpoint_path=ckpt, config=cfg)
        print(f"[diag] === {name} (symbol head={rec._has_symbol_head}) ===", flush=True)
        t0 = time.perf_counter()
        br = diag_breaker(rec, Path(args.comma_root)) if rec._has_symbol_head else {
            "n_leaked_frames": 0, "frames": [], "note": "无符号头"}
        print(f"[diag] 漏网帧 (0.05,0.35]: {br['n_leaked_frames']} 帧", flush=True)
        for f in br["frames"][:10]:
            print(f"   {f['stem']} night={f['night']} frac={f['symbol_frac']} "
                  f"fused_at_0.35 fp={f['fused_at_0.35']['fp']} "
                  f"tp={f['fused_at_0.35']['tp']} | line_only fp={f['sat_0.05']['fp']} "
                  f"tp={f['sat_0.05']['tp']}", flush=True)
        lw = diag_lowlight(rec, Path(args.comma_root))
        print("[diag] 夜间 100 帧阈值扫描（熔断 0.05，推理分辨率）:", flush=True)
        for t, m in lw.items():
            print(f"   thr={t}: iou={m['iou']} prec={m['precision']} "
                  f"rec={m['recall']} empty={m['empty_line_rate']}", flush=True)
        ex = _exists_only(rec, photos)
        print("[diag] 无真值实拍图（存在性证据）:", flush=True)
        for fn, m in ex.items():
            print(f"   {fn}: max={m['line_prob_max']} "
                  f"px>=0.54:{m['px_over']['0.54']} px>=0.25:{m['px_over']['0.25']} "
                  f"px>=0.10:{m['px_over']['0.10']}", flush=True)
        report["arms"][name] = {"ckpt": str(ckpt), "breaker": br,
                                "lowlight_sweep": lw, "photos_existence": ex}
        print(f"[diag] {name} done in {time.perf_counter()-t0:.0f}s", flush=True)

    if args.json:
        out = Path(args.json)
        if not out.is_absolute():
            out = ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[diag] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

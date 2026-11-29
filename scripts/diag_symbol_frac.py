"""只读诊断：``symbol_frac`` 在各域的分布，用来判断熔断线该定在哪。

背景（2026-11-22 裁决 3）：C5-Rev 的熔断线初值 0.35，但 comma 封存集上
``00013_f`` 这类帧的 ``symbol_frac`` 只有 0.266，漏过了熔断，符号头仍被
并入 line 通道。裁决要求收紧到 0.05。

但 0.05 不是一个可以拍脑袋的数字：斑马线离自车很近时会占画面很大比例，
**合法**的符号帧完全可能超过 5%。如果收紧后把 RLMD/BDD 上本应检出的
斑马线也熔断掉，那就等于用"修域外饱和"换"杀掉域内符号"。

所以先量：

* comma10k 封存集 200 帧 —— 符号头**没有**监督过（symbol=IGNORE），域外
* BDD100K val —— 符号头在 train 上学过，域内
* RLMD val —— 符号头在 train 上学过，域内

对每域统计 ``symbol_frac`` 的分位数，以及在不同候选熔断线下会被判为
饱和的帧数。这决定 0.05 是"只砍域外"还是"连域内一起砍"。

不写任何训练池、不读最终集、不修改任何产物；只输出一个 JSON 打印到
stdout（或用 --json 落盘到 data/road_perception_eval/）。

用法::

    .venv\\Scripts\\python.exe scripts/diag_symbol_frac.py \\
        --ckpt Stage-8=data/road_perception_models/stage8_realfull_s43/best.pt \\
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

from road_perception import RoadPerceptionConfig, RoadRecognizer
from road_perception.recognizer import _compute_infer_hw

#: 候选熔断线。0.35 = 旧值，0.05 = 裁决新值；其余用于看分布形状。
CANDIDATE_LINES = (0.35, 0.20, 0.10, 0.05, 0.02)


def _iter_frames(root: Path, limit: int):
    """遍历 ``images/*`` 下的图（本诊断不需要真值）。"""
    for sub in ("images/val", "images", "."):
        d = root / sub
        if d.is_dir():
            files = sorted(
                p for p in d.iterdir()
                if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
            )
            if files:
                for p in files[:limit]:
                    yield p
                return
    return


def _symbol_frac(rec: RoadRecognizer, rgb: np.ndarray) -> tuple[float, float]:
    """返回 ``(symbol_frac, mean_luma)``；两者都在推理分辨率上量。"""
    cfg = rec.config
    h, w = rgb.shape[:2]
    ih, iw = _compute_infer_hw(h, w, cfg.infer_long_side)
    small = rgb if (ih == h and iw == w) else cv2.resize(
        rgb, (iw, ih), interpolation=cv2.INTER_AREA)
    _r, _l, _s, _u, _lane, sym = rec._forward_probs(small)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    luma = float(gray.mean())
    if sym is None:
        return float("nan"), luma
    thr = float(cfg.line_prob_threshold)
    return float(np.count_nonzero(sym[1] >= thr)) / float(max(1, sym[1].size)), luma


def _percentiles(vals: np.ndarray) -> dict:
    if vals.size == 0:
        return {}
    qs = (50, 75, 90, 95, 99)
    return {f"p{q}": round(float(np.percentile(vals, q)), 5) for q in qs}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--comma-root", default=str(
        ROOT / "data" / "real_datasets" / "stage8_realfull" / "comma10k_holdout"))
    ap.add_argument("--bdd-root", default=str(
        ROOT / "data" / "real_datasets" / "stage8_realfull" / "bdd100k_seg"))
    ap.add_argument("--rlmd-root", default=str(
        ROOT / "data" / "real_datasets" / "rlmd"))
    ap.add_argument("--bdd-limit", type=int, default=200,
                    help="BDD val 抽前 N 帧（域内符号分布足够看形状）")
    ap.add_argument("--eval-long-side", type=int, default=768)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    if not args.ckpt:
        ap.error("至少给一个 --ckpt NAME=PATH")

    arms: list[tuple[str, Path]] = []
    for spec in args.ckpt:
        if "=" not in spec:
            ap.error(f"--ckpt 格式应为 NAME=PATH，收到 {spec!r}")
        name, _, path = spec.partition("=")
        arms.append((name.strip(), Path(path)))

    cfg = RoadPerceptionConfig(infer_long_side=args.eval_long_side, use_half=True)
    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "eval_long_side": args.eval_long_side,
        "line_prob_threshold": cfg.line_prob_threshold,
        "candidate_lines": list(CANDIDATE_LINES),
        "note": "只读诊断；不写训练池、不读最终集",
        "arms": {},
    }

    for name, ckpt in arms:
        if not ckpt.is_file():
            print(f"[diag] 跳过不存在的 ckpt: {ckpt}", flush=True)
            continue
        rec = RoadRecognizer(checkpoint_path=ckpt, config=cfg)
        arm = {"ckpt": str(ckpt), "has_symbol_head": bool(rec._has_symbol_head),
               "domains": {}}
        if not rec._has_symbol_head:
            print(f"[diag] {name}: 无符号头，跳过", flush=True)
            report["arms"][name] = arm
            continue

        domains = {
            "comma10k_holdout_OOD": list(_iter_frames(Path(args.comma_root), 10_000)),
            "bdd100k_val_ID": list(_iter_frames(Path(args.bdd_root), args.bdd_limit)),
            "rlmd_val_ID": list(_iter_frames(Path(args.rlmd_root), 10_000)),
        }
        for dom, files in domains.items():
            if not files:
                arm["domains"][dom] = {"status": "UNKNOWN_NO_FRAMES"}
                print(f"[diag] {name} {dom}: 没有帧", flush=True)
                continue
            fracs: list[float] = []
            lumas: list[float] = []
            t0 = time.perf_counter()
            for p in files:
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frac, luma = _symbol_frac(rec, rgb)
                if np.isfinite(frac):
                    fracs.append(frac)
                    lumas.append(luma)
            arr = np.asarray(fracs, dtype=np.float64)
            if arr.size == 0:
                arm["domains"][dom] = {"status": "UNKNOWN_NO_SYMBOL_PROB"}
                continue
            entry = {
                "n_frames": int(arr.size),
                "symbol_frac_percentiles": _percentiles(arr),
                "symbol_frac_max": round(float(arr.max()), 5),
                "luma_mean": round(float(np.mean(lumas)), 2),
                "luma_p10": round(float(np.percentile(lumas, 10)), 2),
                "cut_by_line": {
                    f"{ln:g}": int(np.count_nonzero(arr > ln)) for ln in CANDIDATE_LINES
                },
            }
            arm["domains"][dom] = entry
            cuts = " ".join(
                f">{ln:g}:{entry['cut_by_line'][f'{ln:g}']}/{arr.size}"
                for ln in CANDIDATE_LINES
            )
            print(f"[diag] {name} {dom}: n={arr.size} "
                  f"p50={entry['symbol_frac_percentiles'].get('p50')} "
                  f"p95={entry['symbol_frac_percentiles'].get('p95')} "
                  f"max={entry['symbol_frac_max']} | {cuts} "
                  f"[{time.perf_counter()-t0:.0f}s]", flush=True)
        report["arms"][name] = arm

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

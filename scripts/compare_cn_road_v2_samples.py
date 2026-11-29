"""实拍图对比：Stage 8 vs CN-Road-V2，并输出 line_prob / symbol_prob 热图。

用途（2026-11-22 用户裁决）：先看清 line_head 与 symbol_head 在真实照片上的
各自表现，再决定是否要训 V3。所以这个脚本**不做任何融合判断**，只把两个头
的原始概率分别画出来 —— 看到什么就是什么。

每个输入图输出一张 2×3 拼图：

    原图(带 line 叠加) | Stage-8 line_prob | Stage-8 symbol_prob
    CN-Road-V2 同帧     | V2 line_prob       | V2 symbol_prob

概率图统一用 0..1 → 灰度 + 0.35 阈值线着色，两张模型**同一标尺**，避免
"看起来差别大"其实是各自归一化造成的。

用法::

    .venv\\Scripts\\python.exe scripts/compare_cn_road_v2_samples.py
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
from road_perception.contracts import IGNORE_INDEX

DEFAULT_PHOTOS = (
    "C:/Users/Administrator/.gemini/antigravity/brain/"
    "e7de37d6-dd28-4934-98bb-5d51541d56ac/.user_uploaded/"
    "media_1795250700196_b0748097.jpg",
    "C:/Users/Administrator/.gemini/antigravity/brain/"
    "e7de37d6-dd28-4934-98bb-5d51541d56ac/.user_uploaded/"
    "media_1795250794270_9b14c46c.jpg",
    "C:/Users/Administrator/.gemini/antigravity/brain/"
    "e7de37d6-dd28-4934-98bb-5d51541d56ac/.user_uploaded/"
    "media_1795250813723_4cc12061.jpg",
)

PANEL_H = 420


def _load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"读不到图片: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _resize_to_h(rgb: np.ndarray, h: int) -> np.ndarray:
    hh, ww = rgb.shape[:2]
    w = max(1, int(round(ww * h / hh)))
    return cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)


def _prob_heat(prob: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    """概率 → 伪彩热图（同一标尺：0 蓝 / 1 红）。无符号头时返回灰底并标注。"""
    if prob is None:
        out = np.full(shape + (3,), 40, np.uint8)
        cv2.putText(out, "no symbol head", (10, shape[0] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
        return out
    p = np.clip(prob.astype(np.float32), 0.0, 1.0)
    u8 = (p * 255.0).astype(np.uint8)
    return cv2.applyColorMap(u8, cv2.COLORMAP_JET)[:, :, ::-1].copy()


def _overlay_line(rgb: np.ndarray, line_mask: np.ndarray, color=(255, 60, 60)) -> np.ndarray:
    out = rgb.copy()
    out[line_mask] = (0.35 * out[line_mask] + 0.65 * np.array(color)).astype(np.uint8)
    return out


def _label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _infer_one(rec: RoadRecognizer, rgb: np.ndarray) -> dict:
    """一次前向，取 line 头、symbol 头与最终输出。

    直接调 ``_forward_probs`` 拿两个头的**原始**概率：``recognize`` 输出的
    ``line_prob`` 在 C5-Rev 下已经过熔断融合，看不出 line 头自己的判断。
    """
    cfg = rec.config
    h, w = rgb.shape[:2]
    # 与 recognize() 相同缩放规则，避免两处分辨率不一致。
    from road_perception.recognizer import _compute_infer_hw

    ih, iw = _compute_infer_hw(h, w, cfg.infer_long_side)
    small = rgb if (ih == h and iw == w) else cv2.resize(rgb, (iw, ih), interpolation=cv2.INTER_AREA)
    _r, l_prob, _s, _u, _lane, sym_prob = rec._forward_probs(small)
    out = rec.recognize(rgb)
    return {
        "line_prob_small": l_prob[1],
        "symbol_prob_small": None if sym_prob is None else sym_prob[1],
        "out": out,
        "infer_hw": (ih, iw),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--photo", action="append", default=[], help="可重复；默认用用户给的 3 张")
    ap.add_argument("--stage8", default=str(
        ROOT / "data" / "road_perception_models" / "stage8_realfull_s43" / "best.pt"))
    ap.add_argument("--v2", default=str(
        ROOT / "data" / "road_perception_models" / "cn_road_v2_s43" / "best.pt"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "training_viz" / "cn_road_v2_samples"))
    ap.add_argument("--infer-long-side", type=int, default=768)
    args = ap.parse_args()

    photos = [Path(p) for p in (args.photo or DEFAULT_PHOTOS)]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = RoadPerceptionConfig(infer_long_side=args.infer_long_side, use_half=True)
    arms = {
        "Stage-8": RoadRecognizer(checkpoint_path=args.stage8, config=cfg),
        "CN-Road-V2": RoadRecognizer(checkpoint_path=args.v2, config=cfg),
    }

    summary = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "infer_long_side": args.infer_long_side,
        "thresholds": {
            "line_prob_threshold": cfg.line_prob_threshold,
            "symbol_saturation_frac": cfg.symbol_saturation_frac,
        },
        "photos": [],
    }

    for i, p in enumerate(photos, 1):
        if not p.is_file():
            print(f"[cmp] 跳过不存在的图: {p}", flush=True)
            continue
        rgb = _load_rgb(p)
        row_imgs: list[np.ndarray] = []
        rec_row: dict = {"photo": str(p), "size": [int(rgb.shape[0]), int(rgb.shape[1])], "arms": {}}

        for name, rec in arms.items():
            t0 = time.perf_counter()
            r = _infer_one(rec, rgb)
            out = r["out"]
            ms = (time.perf_counter() - t0) * 1000.0

            lp = r["line_prob_small"]
            sp = r["symbol_prob_small"]
            thr = cfg.line_prob_threshold
            line_frac = float((lp >= thr).mean())
            sym_frac = None if sp is None else float((sp >= thr).mean())

            # 概率图按原图尺寸显示：小图上采样只为可视化，不影响统计值。
            hp = _resize_to_h(_prob_heat(lp, lp.shape), PANEL_H)
            base = _resize_to_h(rgb, PANEL_H)
            base = _overlay_line(base, cv2.resize(
                out.line_mask.astype(np.uint8), (base.shape[1], base.shape[0]),
                interpolation=cv2.INTER_NEAREST).astype(bool))

            if sp is not None:
                hs = _resize_to_h(_prob_heat(sp, sp.shape), PANEL_H)
            else:
                hs = np.full((PANEL_H, base.shape[1], 3), 40, np.uint8)
                cv2.putText(hs, "no symbol head", (10, PANEL_H // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)

            row_imgs.append(_label(base, f"{name} | line_px={int(out.line_mask.sum())}"))
            row_imgs.append(_label(hp, f"{name} line_head  >{thr:.2f}: {line_frac*100:.1f}%"))
            row_imgs.append(_label(
                hs,
                f"{name} symbol_head  >{thr:.2f}: "
                + ("n/a" if sym_frac is None else f"{sym_frac*100:.1f}%")
                + ("  [BREAKER]" if out.meta.get("symbol_saturated") else "")))

            rec_row["arms"][name] = {
                "line_head_frac": round(line_frac, 5),
                "symbol_head_frac": None if sym_frac is None else round(sym_frac, 5),
                "symbol_fused": bool(out.meta.get("symbol_fused")),
                "symbol_saturated": bool(out.meta.get("symbol_saturated")),
                "line_mask_px": int(out.line_mask.sum()),
                "road_mask_px": int(out.road_mask.sum()),
                "unknown_frac": round(float(out.unknown_mask.mean()), 5),
                "has_symbol_head": bool(out.meta.get("dual_head")),
                "instances": len(out.instances),
                "ms": round(ms, 1),
            }
            print(f"[cmp] {p.name} {name}: line_head={line_frac:.4f} "
                  f"symbol_head={'n/a' if sym_frac is None else f'{sym_frac:.4f}'} "
                  f"breaker={out.meta.get('symbol_saturated')} ({ms:.0f}ms)", flush=True)

        # 两行三列；同列等宽（用第一行的宽度对齐）。
        widths = [im.shape[1] for im in row_imgs[:3]]
        grid_rows = []
        for r0 in range(0, 6, 3):
            row = row_imgs[r0:r0 + 3]
            row = [cv2.resize(im, (widths[j], PANEL_H), interpolation=cv2.INTER_AREA)
                   if im.shape[1] != widths[j] else im for j, im in enumerate(row)]
            grid_rows.append(np.concatenate(row, axis=1))
        grid = np.concatenate(grid_rows, axis=0)

        out_png = out_dir / f"cmp_{i:02d}_{p.stem}.png"
        cv2.imwrite(str(out_png), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        rec_row["out_png"] = str(out_png)
        summary["photos"].append(rec_row)
        print(f"[cmp] wrote {out_png}", flush=True)

    json_path = out_dir / "compare_summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[cmp] wrote {json_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

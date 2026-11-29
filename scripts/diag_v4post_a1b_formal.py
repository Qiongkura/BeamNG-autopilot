# -*- coding: utf-8 -*-
"""A1b 正式口径复验（正确实现版）：完整 ``eval_cross_domain`` 路径 + 5↔6 概率仲裁。

## 与上一版草稿的区别

上一版试图在 ``_decode_pixel_masks`` 入口打补丁，但那里只拿到 ``s_cls_fg``
（argmax 结果），**原始子类概率已经被丢弃**，因此无法做真正的概率裕度仲裁。
本版改为绕过 ``recognize()``，自行复现它的完整后处理链（unknown_mask、
road constrain、符号融合、尺寸上采样），并在中途保留 ``s_prob`` 全量，
这样：

1. 仲裁用的是真正的 ``p5`` / ``p6`` 概率差；
2. 其余每一步都与生产路径逐字一致，基线数字可与正式评测对齐（须为 0.2062）。

如果本脚本算出的基线不是 0.2062 左右，说明复现不完整，**结论不可用**。

## A1b 规则

像素被判为类 6，但 ``p6 - p5 < margin`` 且 ``p5 >= 0.5 * p6`` → 改判类 5。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from road_perception import RoadRecognizer, RoadPerceptionConfig  # noqa: E402
from road_perception.contracts import (  # noqa: E402
    SUB_ARROW_SYMBOL,
    SUB_CROSSWALK_STOP,
)
from road_perception.datasets import decode_rlmd_mask_rgb  # noqa: E402
from road_perception.recognizer import (  # noqa: E402
    _compute_infer_hw,
    _constrain_markings_to_road,
    LONGITUDINAL_SUBCLASS_IDS,
)

CKPT = ROOT / "data" / "road_perception_models" / "cn_road_v4_s43" / "best.pt"
REAL_PHOTOS = {
    "night_big_arrow": r"C:\Users\Administrator\.zcode\cli\image-cache\sess_c2d7f1fc-3b18-4af6-90a2-7a114cafc62b\image-9be80f0e5e96851651a1567f20106861.png",
    "under_overpass": r"C:\Users\Administrator\.zcode\cli\image-cache\sess_c2d7f1fc-3b18-4af6-90a2-7a114cafc62b\image-83765a81c4afc1856188dc51e41dd763.png",
    "night_rural_green": r"C:\Users\Administrator\.zcode\cli\image-cache\sess_c2d7f1fc-3b18-4af6-90a2-7a114cafc62b\image-e11a0e682ac46b80c763567b399af4b1.png",
    "night_interchange": r"C:\Users\Administrator\.zcode\cli\image-cache\sess_c2d7f1fc-3b18-4af6-90a2-7a114cafc62b\image-420c4011fa15750e74b7fe5cf33da080.png",
}


def decode_with_a1b(rec, rgb: np.ndarray, margin: float):
    """复现 ``recognize()`` 的解码链，但在中途保留子类概率并施加 A1b。

    与生产路径对齐的步骤：
      infer 尺寸 -> road/line/subclass softmax -> 符号熔断与融合 ->
      road 连通域面积过滤 -> line 阈值 -> road constrain -> subclass_map
    不同之处仅在最后一步：用完整概率做 5↔6 仲裁。
    """
    cfg = rec.config
    h, w = rgb.shape[:2]
    inf_h, inf_w = _compute_infer_hw(h, w, cfg.infer_long_side)
    rgb_in = rgb if (inf_h, inf_w) == (h, w) else cv2.resize(
        rgb, (inf_w, inf_h), interpolation=cv2.INTER_AREA)

    x = torch.from_numpy(rgb_in).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
    x = x.to(rec.device)
    if rec.use_half:
        x = x.half()
    with torch.no_grad():
        out = rec.model(x)
        r_prob = F.softmax(out["road_logits"].float(), dim=1)[0].cpu().numpy()
        l_prob = F.softmax(out["line_logits"].float(), dim=1)[0].cpu().numpy()
        s_prob = F.softmax(out["subclass_logits"].float(), dim=1)[0].cpu().numpy()
        sym_prob = None
        if rec._has_symbol_head:
            sym_prob = F.softmax(out["symbol_logits"].float(), dim=1)[0].cpu().numpy()

    # 符号熔断 + 融合（与 _fuse_symbol_head 同规则）
    l1 = l_prob[1]
    if sym_prob is not None:
        thr = float(cfg.line_prob_threshold)
        frac = float((sym_prob[1] >= thr).sum()) / float(max(1, sym_prob[1].size))
        if frac <= float(cfg.symbol_saturation_frac):
            l1 = np.maximum(l1, sym_prob[1])

    # unknown_mask（与 _decode_pixel_masks 同规则）
    gray = cv2.cvtColor(rgb_in, cv2.COLOR_RGB2GRAY)
    extreme_blind = (gray <= 4) | (
        (gray >= 253) & (cv2.blur((gray >= 250).astype(np.float32), (15, 15)) > 0.85))
    ent_r = -(np.clip(r_prob, 1e-7, 1) * np.log(np.clip(r_prob, 1e-7, 1))).sum(0) / np.log(r_prob.shape[0])
    ent_l = -(np.clip(l_prob, 1e-7, 1) * np.log(np.clip(l_prob, 1e-7, 1))).sum(0) / np.log(l_prob.shape[0])
    unc = np.clip(0.55 * ent_l + 0.45 * ent_r, 0, 1)
    unknown = (unc >= float(cfg.uncertainty_gate)) | extreme_blind

    hh, ww = rgb_in.shape[:2]
    road_cls = np.argmax(r_prob, axis=0)
    road_raw = ((road_cls == 1) & (r_prob[1] >= float(cfg.road_prob_threshold))
                & ~extreme_blind)
    min_road_area = max(64, int(round(0.004 * hh * ww)))
    n_rc, r_labels, r_stats, _ = cv2.connectedComponentsWithStats(
        road_raw.astype(np.uint8), connectivity=8)
    keep = np.zeros(n_rc, dtype=bool)
    if n_rc > 1:
        keep[1:] = r_stats[1:, cv2.CC_STAT_AREA] >= min_road_area
    road_mask = keep[r_labels]

    line = (l1 >= float(cfg.line_prob_threshold)) & ~unknown
    if cfg.constrain_to_road:
        line = _constrain_markings_to_road(
            line, road_mask, l1, min_on_road_frac=cfg.road_contain_min_frac)

    cls = np.argmax(s_prob, axis=0).astype(np.uint8)
    cls = np.where(line, cls, 0).astype(np.uint8)

    if margin > 0.0:
        p5 = s_prob[SUB_CROSSWALK_STOP]
        p6 = s_prob[SUB_ARROW_SYMBOL]
        to5 = ((cls == SUB_ARROW_SYMBOL) & ((p6 - p5) < float(margin))
               & (p5 >= 0.5 * p6))
        cls[to5] = SUB_CROSSWALK_STOP
    # 与生产路径对齐：recognize() 会把 subclass_map 最近邻上采样回**原图**分辨率
    # 再交给评测。这里必须做同样的事，否则是在推理分辨率上算 IoU，
    # 与正式口径相差约 0.01（实测 c5 0.5011 vs 0.4885），不能用于门槛判定。
    if cls.shape != rgb.shape[:2]:
        cls = cv2.resize(cls, (rgb.shape[1], rgb.shape[0]),
                         interpolation=cv2.INTER_NEAREST)
    return cls


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--margins", default="0.20,0.30")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    margins = [float(m) for m in args.margins.split(",") if m.strip()]

    ckpt = Path(CKPT)
    if not ckpt.is_file():
        print(f"缺 checkpoint: {ckpt}")
        return 2
    cfg = RoadPerceptionConfig(infer_long_side=768, use_tta_flip=False, use_half=True)
    rec = RoadRecognizer(checkpoint_path=ckpt, config=cfg)
    print(f"[a1b] ckpt={ckpt.parent.name} margins={margins}", flush=True)

    rlmd = ROOT / "data" / "real_datasets" / "rlmd"
    img_dir, lab_dir = rlmd / "images" / "val", rlmd / "labels" / "val"
    stems = sorted({p.stem for p in img_dir.glob("*.*")}
                   & {p.stem for p in lab_dir.glob("*.png")})
    imgs_map = {p.stem: p for p in img_dir.glob("*.*")}

    # 预缓存：每帧只前向一次，多组 margin 复用
    cache = []
    for i, stem in enumerate(stems):
        rgb = cv2.cvtColor(cv2.imread(str(imgs_map[stem])), cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (960, 540), interpolation=cv2.INTER_AREA)
        lab_rgb = cv2.cvtColor(cv2.imread(str(lab_dir / f"{stem}.png")), cv2.COLOR_BGR2RGB)
        lab_rgb = cv2.resize(lab_rgb, (960, 540), interpolation=cv2.INTER_NEAREST)
        _gl, gt_sub = decode_rlmd_mask_rgb(lab_rgb)
        cache.append((rgb, gt_sub))
        if (i + 1) % 25 == 0:
            print(f"[a1b]   queued {i+1}/{len(stems)}", flush=True)

    photos = {}
    for name, path in REAL_PHOTOS.items():
        if Path(path).is_file():
            photos[name] = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        else:
            print(f"[a1b] 缺照片 {name}", flush=True)

    results = {}
    for margin in [0.0] + margins:
        label = "baseline" if margin == 0.0 else f"A1b={margin:.2f}"
        st = {5: [0, 0, 0], 6: [0, 0, 0]}
        for rgb, gt_sub in cache:
            cls = decode_with_a1b(rec, rgb, margin)
            if cls.shape != gt_sub.shape:
                gt_sub_r = cv2.resize(gt_sub, (cls.shape[1], cls.shape[0]),
                                      interpolation=cv2.INTER_NEAREST)
            else:
                gt_sub_r = gt_sub
            for cid in (5, 6):
                g = gt_sub_r == cid
                p = cls == cid
                st[cid][0] += int(np.logical_and(p, g).sum())
                st[cid][1] += int(np.logical_and(p, ~g).sum())
                st[cid][2] += int(np.logical_and(~p, g).sum())
        row = {}
        for cid in (5, 6):
            tp, fp, fn = st[cid]
            row[cid] = {
                "iou": round(tp / max(1, tp + fp + fn), 4),
                "precision": round(tp / max(1, tp + fp), 4),
                "recall": round(tp / max(1, tp + fn), 4),
            }
        prow = {}
        for name, rgb in photos.items():
            cls = decode_with_a1b(rec, rgb, margin)
            prow[name] = {"c6_px": int((cls == 6).sum()), "c5_px": int((cls == 5).sum())}
        results[label] = {"rlmd": row, "photos": prow}
        print(f"[a1b] {label:14s} c6 IoU={row[6]['iou']:.4f} "
              f"(p={row[6]['precision']:.3f} r={row[6]['recall']:.3f})  "
              f"c5 IoU={row[5]['iou']:.4f} "
              f"(p={row[5]['precision']:.3f} r={row[5]['recall']:.3f})", flush=True)

    base = results["baseline"]["photos"]
    print("\n[a1b] 实拍图红线（相对 baseline 的像素保留率）", flush=True)
    print(f"  {'photo':20s} {'config':14s} {'c6 px':>8s} {'c6 keep':>8s} "
          f"{'c5 px':>8s} {'c5 keep':>8s}", flush=True)
    for label, payload in results.items():
        for name, d in payload["photos"].items():
            b = base[name]
            k6 = 100.0 * d["c6_px"] / b["c6_px"] if b["c6_px"] else 100.0
            k5 = 100.0 * d["c5_px"] / b["c5_px"] if b["c5_px"] else 100.0
            print(f"  {name:20s} {label:14s} {d['c6_px']:8d} {k6:7.1f}% "
                  f"{d['c5_px']:8d} {k5:7.1f}%", flush=True)

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[a1b] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""V4-post A1 只读验证：在**概率层**给类 6 加两道规则，看能否在不伤实拍的前提下
把 ``arrow_or_symbol`` 从 0.2062 推到 ≥0.25、``crosswalk_or_stop`` 从 0.4885 推到 ≥0.50。

## 为什么不用形态学

用户红线：绝不允许为了凑指标把真实近处大箭头砍掉。形态学规则（面积/长宽比/
是否伴生纵向线）会正好砍掉"单独出现的大箭头"，那是实拍图里最关键的场景。
所以本脚本只在概率层动手，两条候选规则：

* **A1a 类 6 独立置信度门槛**：现在类 6 的像素只要求 ``l_prob[1] >= line_thr``，
  没有任何子类概率约束。裸路面上的空响应（占类 6 FP 的 51.2%）正是
  line 头被抬高、但 subclass 头并不确信的像素。加一道
  ``s_prob[6] >= a1a_thr`` 应该只砍掉这类低置信度噪声，而近处大箭头的
  子类概率通常很高。
* **A1b 5↔6 概率裕度仲裁**：把斑马线误判成箭头（占 FP 的 41.8%）本质是
  ``argmax`` 在 5 和 6 之间摇摆。规则：像素若同时满足两个类的概率下限，
  就归概率更高者；只有当 6 比 5 高出 ``a1b_margin`` 时才判 6。

两条规则都只看概率，不看几何，因此对"大箭头"与"小噪声"一视同仁地按置信度处理。

## 输出

对每个 (a1a, a1b) 组合，打印 RLMD val 的类 6 / 类 5 的 TP/FP/FN/IoU，
以及 4 张实拍图上类 6 / 类 5 的像素数与实例数变化——**后者是红线**，
任何组合砍掉实拍大箭头即判为不可用。

只读：不写训练池、不改生产代码、不改任何已落盘产物。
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

from road_perception import RoadRecognizer  # noqa: E402
from road_perception.contracts import (  # noqa: E402
    SUB_ARROW_SYMBOL,
    SUB_CROSSWALK_STOP,
    SUBCLASS_NAMES,
)
from road_perception.datasets import decode_rlmd_mask_rgb  # noqa: E402

CKPT = ROOT / "data" / "road_perception_models" / "cn_road_v4_s43" / "best.pt"

# 4 张实拍图（用户指定）。名字写死，避免"复测的到底是哪张"变成口头约定。
REAL_PHOTOS = {
    "night_big_arrow": r"C:\Users\Administrator\.zcode\cli\image-cache\sess_c2d7f1fc-3b18-4af6-90a2-7a114cafc62b\image-9be80f0e5e96851651a1567f20106861.png",
    "under_overpass": r"C:\Users\Administrator\.zcode\cli\image-cache\sess_c2d7f1fc-3b18-4af6-90a2-7a114cafc62b\image-83765a81c4afc1856188dc51e41dd763.png",
    "night_rural_green": r"C:\Users\Administrator\.zcode\cli\image-cache\sess_c2d7f1fc-3b18-4af6-90a2-7a114cafc62b\image-e10e682ac46b80c763567b399af4b1.png",
    "night_interchange": r"C:\Users\Administrator\.zcode\cli\image-cache\sess_c2d7f1fc-3b18-4af6-90a2-7a114cafc62b\image-420c4011fa15750e74b7fe5cf33da080.png",
}
# 修正常见的路径笔误：上面第三个是原文件名
REAL_PHOTOS["night_rural_green"] = (
    r"C:\Users\Administrator\.zcode\cli\image-cache\sess_c2d7f1fc-3b18-4af6-90a2-7a114cafc62b\image-e11a0e682ac46b80c763567b399af4b1.png"
)


def _probs(rec: RoadRecognizer, rgb: np.ndarray):
    """跑一次前向，返回 (l_prob, s_prob) 的 [1] 通道与完整子类分布。

    刻意复制 ``_forward_probs`` 的预处理（resize 到推理分辨率），但额外把
    ``s_prob`` 全量留下——生产代码在 ``recognizer.py:403`` 只保留了 argmax。
    """
    orig_h, orig_w = rgb.shape[:2]
    from road_perception.recognizer import _compute_infer_hw
    inf_h, inf_w = _compute_infer_hw(orig_h, orig_w, rec.config.infer_long_side)
    rgb_in = (rgb if (inf_h == orig_h and inf_w == orig_w)
              else cv2.resize(rgb, (inf_w, inf_h), interpolation=cv2.INTER_AREA))
    x = torch.from_numpy(rgb_in).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
    x = x.to(rec.device)
    if rec.use_half:
        x = x.half()
    with torch.no_grad():
        out = rec.model(x)
        l_prob = F.softmax(out["line_logits"].float(), dim=1)[0].cpu().numpy()
        s_prob = F.softmax(out["subclass_logits"].float(), dim=1)[0].cpu().numpy()
        sym_prob = None
        if rec._has_symbol_head:
            sym_prob = F.softmax(out["symbol_logits"].float(), dim=1)[0].cpu().numpy()
    return rgb_in, l_prob, s_prob, sym_prob


def _apply_rules(l_prob, s_prob, sym_prob, *, line_thr, a1a_thr, a1b_margin):
    """按 A1a / A1b 规则重算 line 与 subclass 掩码。

    与生产路径保持一致：先做符号头融合（若是可信帧），再按阈值取 line，
    最后用规则裁类 6 / 仲裁 5↔6。
    """
    l1 = l_prob[1]
    if sym_prob is not None:
        thr = float(line_thr)
        frac = float(np.count_nonzero(sym_prob[1] >= thr)) / float(max(1, sym_prob[1].size))
        if frac <= 0.05:  # symbol_saturation_frac 默认值，超限则不融合
            l1 = np.maximum(l1, sym_prob[1])

    line = l1 >= float(line_thr)
    cls = np.argmax(s_prob, axis=0).astype(np.uint8)
    cls = np.where(line, cls, 0).astype(np.uint8)

    p5 = s_prob[SUB_CROSSWALK_STOP]
    p6 = s_prob[SUB_ARROW_SYMBOL]

    # A1a：类 6 需要自己的子类置信度，而不是只靠 line 概率
    if a1a_thr > 0.0:
        kill6 = (cls == SUB_ARROW_SYMBOL) & (p6 < float(a1a_thr))
        cls[kill6] = 0

    # A1b：5↔6 仲裁——6 必须比 5 高出 margin 才算 6
    if a1b_margin > 0.0:
        to5 = ((cls == SUB_ARROW_SYMBOL)
               & ((p6 - p5) < float(a1b_margin))
               & (p5 >= p6 * 0.5))
        cls[to5] = SUB_CROSSWALK_STOP

    return cls


def _iou(tp, fp, fn):
    return tp / max(1, tp + fp + fn)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(CKPT))
    ap.add_argument("--line-thr", type=float, default=0.54)
    ap.add_argument("--long-side", type=int, default=768)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    if not ckpt.is_file():
        print(f"缺 checkpoint: {ckpt}")
        return 2

    rec = RoadRecognizer(checkpoint_path=ckpt)
    rec.config = type(rec.config)(
        backbone=rec.model.backbone_name,
        fpn_channels=rec.model.fpn_channels,
        infer_long_side=args.long_side,
        line_prob_threshold=args.line_thr,
        use_half=rec.use_half,
    )
    print(f"[a1] ckpt={ckpt.parent.name} has_symbol_head={rec._has_symbol_head}", flush=True)

    # 预加载 RLMD val（100 帧），一次前向反复评估多组参数
    rlmd = ROOT / "data" / "real_datasets" / "rlmd"
    img_dir, lab_dir = rlmd / "images" / "val", rlmd / "labels" / "val"
    stems = sorted({p.stem for p in img_dir.glob("*.*")}
                   & {p.stem for p in lab_dir.glob("*.png")})
    imgs_map = {p.stem: p for p in img_dir.glob("*.*")}
    cache = []
    for i, stem in enumerate(stems):
        rgb = cv2.cvtColor(cv2.imread(str(imgs_map[stem])), cv2.COLOR_BGR2RGB)
        lab_rgb = cv2.cvtColor(cv2.imread(str(lab_dir / f"{stem}.png")), cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (960, 540), interpolation=cv2.INTER_AREA)
        lab_rgb = cv2.resize(lab_rgb, (960, 540), interpolation=cv2.INTER_NEAREST)
        _gl, gt_sub = decode_rlmd_mask_rgb(lab_rgb)
        rgb_in, l_prob, s_prob, sym_prob = _probs(rec, rgb)
        # GT 与推理图尺寸对齐（s_prob 是 (C,H,W)，取最后两维）
        hh, ww = s_prob.shape[-2:]
        if gt_sub.shape != (hh, ww):
            gt_sub = cv2.resize(gt_sub, (ww, hh), interpolation=cv2.INTER_NEAREST)
        cache.append((gt_sub, l_prob, s_prob, sym_prob))
        if (i + 1) % 25 == 0:
            print(f"[a1]   cached {i+1}/{len(stems)}", flush=True)

    # 实拍图也预加载
    photos = {}
    for name, path in REAL_PHOTOS.items():
        if not Path(path).is_file():
            print(f"[a1] 缺照片 {name}: {path}", flush=True)
            continue
        rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        rgb_in, l_prob, s_prob, sym_prob = _probs(rec, rgb)
        photos[name] = (l_prob, s_prob, sym_prob)

    grids = [
        (0.00, 0.00, "baseline(V4)"),
        (0.60, 0.00, "A1a=0.60"),
        (0.70, 0.00, "A1a=0.70"),
        (0.80, 0.00, "A1a=0.80"),
        (0.00, 0.15, "A1b=0.15"),
        (0.00, 0.30, "A1b=0.30"),
        (0.70, 0.15, "A1a=0.70+A1b=0.15"),
        (0.70, 0.30, "A1a=0.70+A1b=0.30"),
        (0.80, 0.30, "A1a=0.80+A1b=0.30"),
    ]

    report = {"ckpt": str(ckpt), "line_thr": args.line_thr, "grids": {}}
    print(f"\n{'config':22s} {'c6 IoU':>8s} {'c6 prec':>8s} {'c6 rec':>8s} "
          f"{'c5 IoU':>8s} {'c5 prec':>8s} {'c5 rec':>8s}", flush=True)
    for a1a, a1b, label in grids:
        st = {5: [0, 0, 0], 6: [0, 0, 0]}
        for gt_sub, l_prob, s_prob, sym_prob in cache:
            cls = _apply_rules(l_prob, s_prob, sym_prob, line_thr=args.line_thr,
                               a1a_thr=a1a, a1b_margin=a1b)
            for cid in (5, 6):
                g = gt_sub == cid
                p = cls == cid
                st[cid][0] += int(np.logical_and(p, g).sum())
                st[cid][1] += int(np.logical_and(p, ~g).sum())
                st[cid][2] += int(np.logical_and(~p, g).sum())
        row = {}
        for cid in (5, 6):
            tp, fp, fn = st[cid]
            row[cid] = {"tp": tp, "fp": fp, "fn": fn,
                        "iou": round(_iou(tp, fp, fn), 4),
                        "precision": round(tp / max(1, tp + fp), 4),
                        "recall": round(tp / max(1, tp + fn), 4)}
        report["grids"][label] = row
        print(f"{label:22s} {row[6]['iou']:8.4f} {row[6]['precision']:8.4f} "
              f"{row[6]['recall']:8.4f} {row[5]['iou']:8.4f} "
              f"{row[5]['precision']:8.4f} {row[5]['recall']:8.4f}", flush=True)

    # 实拍图红线检查
    print(f"\n=== 实拍图红线（类6/类5 像素数，基线与各规则对比）===", flush=True)
    print(f"{'photo':20s} {'config':22s} {'c6 px':>8s} {'c6 %':>7s} {'c5 px':>8s}", flush=True)
    photo_rows = {}
    for name, (l_prob, s_prob, sym_prob) in photos.items():
        base6 = base5 = None
        for a1a, a1b, label in grids:
            cls = _apply_rules(l_prob, s_prob, sym_prob, line_thr=args.line_thr,
                               a1a_thr=a1a, a1b_margin=a1b)
            n6 = int((cls == 6).sum())
            n5 = int((cls == 5).sum())
            tot = cls.size
            if base6 is None:
                base6, base5 = n6, n5
            pct = 100.0 * n6 / max(1, base6) if base6 else 0.0
            print(f"{name:20s} {label:22s} {n6:8d} {pct:6.1f}% {n5:8d}", flush=True)
            photo_rows.setdefault(name, {})[label] = {"c6_px": n6, "c5_px": n5,
                                                     "c6_vs_base_pct": round(pct, 1)}
        print(f"{name:20s} {'':22s} base c6={base6} c5={base5}", flush=True)
        print("", flush=True)
    report["photos"] = photo_rows

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
        print(f"[a1] wrote {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""只读诊断：实拍图上的路面连通域分布，用来定"悬空碎片"的相对面积阈值。

背景：`_decode_pixel_masks` 现在只做**绝对**面积过滤
（``min_road_area = 0.4% * H * W``）。在夜间立交那张图上，左上天空暗区
与右下仪表台的两块绿色碎片都大于这个绝对阈值，因此被保留。

本脚本打印每张实拍图上各路面连通域的绝对面积与**相对主路面**的占比，
让阈值有据可依，而不是拍脑袋。
"""
from __future__ import annotations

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
from road_perception.recognizer import _compute_infer_hw  # noqa: E402

CKPT = ROOT / "data" / "road_perception_models" / "cn_road_v4_s43" / "best.pt"
PHOTOS = {
    "night_big_arrow": r"C:\Users\Administrator\.zcode\cli\image-cache\sess_c2d7f1fc-3b18-4af6-90a2-7a114cafc62b\image-9be80f0e5e96851651a1567f20106861.png",
    "under_overpass": r"C:\Users\Administrator\.zcode\cli\image-cache\sess_c2d7f1fc-3b18-4af6-90a2-7a114cafc62b\image-83765a81c4afc1856188dc51e41dd763.png",
    "night_rural_green": r"C:\Users\Administrator\.zcode\cli\image-cache\sess_c2d7f1fc-3b18-4af6-90a2-7a114cafc62b\image-e11a0e682ac46b80c763567b399af4b1.png",
    "night_interchange": r"C:\Users\Administrator\.zcode\cli\image-cache\sess_c2d7f1fc-3b18-4af6-90a2-7a114cafc62b\image-420c4011fa15750e74b7fe5cf33da080.png",
}


def main() -> int:
    cfg = RoadPerceptionConfig(infer_long_side=768, use_tta_flip=False, use_half=True)
    rec = RoadRecognizer(checkpoint_path=CKPT, config=cfg)

    for name, path in PHOTOS.items():
        if not Path(path).is_file():
            print(f"缺照片 {name}")
            continue
        rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        inf_h, inf_w = _compute_infer_hw(h, w, cfg.infer_long_side)
        small = cv2.resize(rgb, (inf_w, inf_h), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(small).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(rec.device)
        if rec.use_half:
            x = x.half()
        with torch.no_grad():
            r_prob = F.softmax(rec.model(x)["road_logits"].float(), dim=1)[0].cpu().numpy()

        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        blind = (gray <= 4) | ((gray >= 253)
                               & (cv2.blur((gray >= 250).astype(np.float32), (15, 15)) > 0.85))
        road_cls = np.argmax(r_prob, axis=0)
        raw = (road_cls == 1) & (r_prob[1] >= cfg.road_prob_threshold) & ~blind
        n, labels, stats, cents = cv2.connectedComponentsWithStats(
            raw.astype(np.uint8), connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([0])
        order = np.argsort(-areas)[:8]
        main = int(areas.max()) if len(areas) else 0
        min_abs = max(64, int(round(0.004 * inf_h * inf_w)))
        print(f"\n=== {name}  {inf_w}x{inf_h}  comps={n-1}  "
              f"min_abs={min_abs}  main={main} ===")
        print(f"  {'rank':>4s} {'area':>8s} {'%main':>7s} {'x':>5s} {'y':>5s} "
              f"{'w':>5s} {'h':>5s} {'keep?':>6s}")
        for rank, idx in enumerate(order, 1):
            if idx >= len(areas):
                continue
            i = idx + 1
            a = int(areas[idx])
            x0, y0 = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
            ww, hh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
            keep = "yes" if a >= min_abs else "no"
            print(f"  {rank:4d} {a:8d} {100*a/max(1,main):6.2f}% {x0:5d} {y0:5d} "
                  f"{ww:5d} {hh:5d} {keep:>6s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

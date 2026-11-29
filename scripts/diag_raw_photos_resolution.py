"""判据 4：六张裸原图在 640 / 768 / 1024 三档推理分辨率下的对比。

三个臂（V3a / V2 / Stage-8）在同一批裸原图上跑只读推理，逐分辨率报告：
`line_head` 前景像素数、`line_mask` 像素数、符号头占比与熔断状态。

裸原图**不进训练池**，只作存在性/稳定性证据。它们没有真值，所以这里没有
IoU——只有"点亮了多少"和"跨分辨率是否稳定"，后者是 §10.1 要求的判据。
"""
from __future__ import annotations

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

PHOTOS = {
    "A_yellow_night": r"C:\Users\Administrator\Desktop\e0671a4ee5047990218a01e73823a76e.jpg",
    "B_intersection": r"C:\Users\Administrator\.zcode\cli\image-cache\sess_c2d7f1fc-3b18-4af6-90a2-7a114cafc62b\image-83765a81c4afc1856188dc51e41dd763.png",
    "C_highway_night": r"C:\Users\Administrator\.zcode\cli\image-cache\sess_c2d7f1fc-3b18-4af6-90a2-7a114cafc62b\image-a024d14d6d342c3dd8f7d1295585401b.png",
    "D_overpass": r"C:\Users\Administrator\.zcode\cli\image-cache\sess_c2d7f1fc-3b18-4af6-90a2-7a114cafc62b\image-e11a0e682ac46b80c763567b399af4b1.png",
    "E_night_arrows": r"C:\Users\Administrator\.zcode\cli\image-cache\sess_c2d7f1fc-3b18-4af6-90a2-7a114cafc62b\image-9be80f0e5e96851651a1567f20106861.png",
    "F_motion_blur": r"D:\xwechat_files\wxid_mmb9g3koqib622_855c\temp\RWTemp\2026-11\bbda46cf9cac53e23bfdbe9c0687b5a5\d7a844674d2cd457a94ef3eadb086d7d.jpg",
}
SIDES = (640, 768, 1024)
ARMS = {
    "CN-Road-V3a": "cn_road_v3a_s43",
    "CN-Road-V3c": "cn_road_v3c_s43",
    "CN-Road-V2": "cn_road_v2_s43",
    "Stage-8": "stage8_realfull_s43",
}


def main() -> int:
    out: dict = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "note": "裸原图无真值，只有检出量与跨分辨率稳定性；不进训练池",
                 "sides": list(SIDES), "photos": {}}

    for side in SIDES:
        cfg = RoadPerceptionConfig(infer_long_side=side, use_half=True)
        recs = {n: RoadRecognizer(
            checkpoint_path=ROOT / f"data/road_perception_models/{d}/best.pt",
            config=cfg) for n, d in ARMS.items()}
        for tag, path in PHOTOS.items():
            p = Path(path)
            if not p.is_file():
                continue
            rgb = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            entry = out["photos"].setdefault(tag, {"size": [int(rgb.shape[1]), int(rgb.shape[0])],
                                                  "arms": {}})
            for name, rec in recs.items():
                o = rec.recognize(rgb)
                ih, iw = o.meta.get("infer_hw", [0, 0])
                entry["arms"].setdefault(name, {})[str(side)] = {
                    "infer_hw": [int(iw), int(ih)],
                    "line_px": int(o.line_mask.sum()),
                    "lane_instances": len(o.lane_instances),
                    "symbol_frac": o.meta.get("symbol_frac"),
                    "symbol_saturated": bool(o.meta.get("symbol_saturated")),
                    "symbol_fused": bool(o.meta.get("symbol_fused")),
                }

    print(f"{'photo':18s}{'arm':13s}" + "".join(f"{str(s):>22s}" for s in SIDES))
    for tag, e in out["photos"].items():
        for name, per in e["arms"].items():
            cells = []
            for s in SIDES:
                v = per.get(str(s), {})
                cells.append(f"{v.get('line_px', 0):>10d}px {v.get('lane_instances', 0):>3d}i")
            print(f"{tag:18s}{name:13s}" + "".join(f"{c:>22s}" for c in cells), flush=True)

    dest = ROOT / "data/road_perception_eval/diag_raw_photos_resolution_sweep.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {dest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

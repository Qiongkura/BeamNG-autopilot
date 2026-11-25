"""离线诊断：用实车 probe 帧重放 perception → markings → pairing 的每一道门。

只读。不训练、不改仓库、不写池。

针对实车日志中同时出现的两个现象：
  canon=[solid/white/-2.96/n32; -0.38/n9; +4.28/n40]
  pair_rejects={'one_near_far_start': 1}

问题：两侧都有充足近场点（n32 / n40），为何 _near_stats 仍把某一侧判为
"无近场"，从而落进 one_near_far_start？

输出每帧每个候选的 (_near_stats.点数, 中位 lat, proj[0,0], kind)，
以及 _near_stats 归零的具体原因（点数不足 or |lat| 超 LANE_PAIR_NEAR_MAX_M）。

用法::

    .venv\\Scripts\\python.exe scripts/m5_diag_pairing_offline.py \\
        logs\\stage10_probe\\frames --stride 1 --limit 8
"""
from __future__ import annotations

import argparse
import collections
import glob
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from beamng_autopilot.lane.constants import (
    LANE_PAIR_NEAR_MAX_M, LANE_SINGLE_NEAR_REQUIRE_M,
)
from beamng_autopilot.lane.pairing import pair_lane_markings


def near_stats_explain(c) -> str:
    """复算 _near_stats 并说明归零原因。"""
    near = c.proj[c.proj[:, 0] <= LANE_SINGLE_NEAR_REQUIRE_M]
    if len(near) < 2:
        return f"n={len(near)}<2 -> NONE"
    worst = float(np.max(np.abs(near[:, 1])))
    if not bool(np.all(np.abs(near[:, 1]) <= LANE_PAIR_NEAR_MAX_M)):
        return (f"n={len(near)} |lat|max={worst:.2f}>"
                f"{LANE_PAIR_NEAR_MAX_M} -> NONE")
    return f"n={len(near)} med={float(np.median(near[:, 1])):+.2f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir")
    ap.add_argument("--ckpt", default=str(
        ROOT / "data" / "road_perception_models" / "cq_fast_s42" / "best.pt"))
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--stride", type=int, default=60)
    args = ap.parse_args()

    from road_perception.beamng_bridge import (
        RoadPerceptionSegmenterAdapter, to_beamng_lane_markings)

    rec = RoadPerceptionSegmenterAdapter(Path(args.ckpt))
    files = sorted(glob.glob(str(Path(args.frames_dir) / "frame_*.npz")))
    print(f"frames found: {len(files)}  stride={args.stride} limit={args.limit}")

    reason_hist: collections.Counter = collections.Counter()
    paired_hist: collections.Counter = collections.Counter()
    seeds = files[:: max(1, args.stride)][: args.limit]

    for p in seeds:
        d = np.load(p, allow_pickle=True)
        frame = d["frame"]
        pos = np.asarray(d["pos"], dtype=float)
        heading = float(d["heading"])
        cam = d["cam"][0]

        perc = rec.recognize_structured(frame, cam_model=cam)
        marks = to_beamng_lane_markings(perc, cam, pos, heading)
        if not marks:
            print(f"{Path(p).name}: no marks")
            continue

        dbg: dict = {}
        lane = pair_lane_markings(marks, pos, heading, debug=dbg)
        rejects = dbg.get("pair_rejects") or {}
        if rejects:
            reason_hist.update(rejects.keys())
        paired_hist[bool(lane is not None)] += 1

        cand = dbg.get("pair_candidates") or []
        print(f"\n{Path(p).name} marks={len(marks)} "
              f"paired={lane is not None} rejects={rejects} "
              f"cand={len(cand)}")
        for c in cand:
            print(f"   kind={getattr(c,'kind','?'):7s} "
                  f"near[{near_stats_explain(c)}] "
                  f"proj0=(lon{float(c.proj[0,0]):+6.2f},"
                  f"lat{float(c.proj[0,1]):+6.2f}) n_pts={len(c.proj)}")
        if not cand:
            print(f"   (dbg keys: {sorted(dbg.keys())})")

    print("\n=== reject reason histogram ===")
    for k, v in reason_hist.most_common():
        print(f"  {k}: {v}")
    print(f"=== paired: {dict(paired_hist)} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

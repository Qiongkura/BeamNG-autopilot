# -*- coding: utf-8 -*-
"""自然路段单帧辨线探针：传送 → 拍一帧 → 跑生产检测链 → 报 paired。

闭环实跑一轮 30 s 只回答"这个点行不行"，代价 3–5 分钟。要在一批候选里
挑出能跑的那些，先做**单帧辨线**便宜得多：同样一次启动，可以测十几个点。

判据用的是**生产链**而不是另写一套：``CQRoadSemanticHead`` 出 mask →
``to_beamng_lane_markings`` → ``pair_lane_markings``。任何绕过生产链的
"判别式"都会在实测里失效（阶段 9 §6.2）。

阶段 11 的第一个自然路段候选（``east_coast_usa`` node 25906，spawn_gate
``roadlike=0.827``）实跑结果是 51 帧停车、全程 ``perception-unavailable``
——**spawn_gate 的"像路"评分与"有可配对漆线"不是一回事**。本探针就是为了
在花 30 s 实跑之前把这两件事分开。

用法::

    .venv\\Scripts\\python.exe scripts/m5_natural_lane_probe.py \\
        --map east_coast_usa --nodes 25906,13298,8060,20796,8841
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from beamng_autopilot import config  # noqa: E402


def _lat_of(poly, pos, heading) -> float | None:
    """折线起点在自车左正坐标系里的横向偏移（米）。"""
    if poly is None or len(poly) < 1:
        return None
    p = np.asarray(poly[0], dtype=float)[:2]
    f = np.array([np.cos(heading), np.sin(heading)])
    l = np.array([-f[1], f[0]])
    return float((p - np.asarray(pos, dtype=float)[:2]) @ l)


def _assess(head, rgb, cam, pos, heading) -> dict:
    """生产链：mask -> markings -> pair。返回可直接判读的字典。"""
    from road_perception.beamng_bridge import to_beamng_lane_markings
    from beamng_autopilot.lane.pairing import pair_lane_markings

    t0 = time.time()
    perc = head.adapter.recognize_structured(rgb, cam_model=cam)
    lms = to_beamng_lane_markings(perc, cam, pos, heading,
                                  ground_z=float(pos[2]))
    dbg: dict = {}
    lane = pair_lane_markings(lms, tuple(np.asarray(pos, float)[:2]),
                              float(heading), debug=dbg)
    out = {
        "ms": round((time.time() - t0) * 1000.0, 1),
        "n_markings": len(lms),
        "markings": [
            {"lat": None if (v := _lat_of(m.world, pos, heading)) is None
             else round(v, 3),
             "kind": m.kind, "conf": round(float(m.confidence), 2),
             "n_pts": int(len(m.world))}
            for m in lms
        ],
        "paired": bool(lane is not None and lane.paired),
        "width": None if lane is None else round(float(lane.width), 3),
        "left_lat": None if lane is None else _lat_of(lane.left, pos, heading),
        "right_lat": None if lane is None else _lat_of(lane.right, pos, heading),
        "rejects": dict(dbg.get("pair_rejects") or {}),
    }
    for k in ("left_lat", "right_lat"):
        if out[k] is not None:
            out[k] = round(out[k], 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runtime", choices=("auto", "steam", "tech"),
                    default="tech")
    ap.add_argument("--map", required=True)
    ap.add_argument("--vehicle", default="etk800")
    ap.add_argument("--nodes", default=None,
                    help="节点下标，逗号分隔；坐标从 roadnet 取。"
                         "注意 node 索引在路网重建后不稳定，历史扫描表的节点号"
                         "与当前 build 不对应——跨会话复用请用 --xyh")
    ap.add_argument("--xyh", default=None,
                    help="显式机位 'x,y,heading_deg'，分号分隔多组；"
                         "优先级高于 --nodes，可直接喂 spawn 扫描表的坐标")
    ap.add_argument("--settle-steps", type=int, default=15)
    ap.add_argument("--ckpt", default=None,
                    help="CQ 权重；缺省用 cq_fast_s42")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    node_ids = ([int(s) for s in str(args.nodes).split(",") if s.strip()]
                if args.nodes else [])
    spots: list[dict] = []
    if args.xyh:
        for chunk in str(args.xyh).split(";"):
            parts = [p for p in chunk.replace(",", " ").split() if p]
            if len(parts) < 3:
                continue
            spots.append({"tag": f"xy{len(spots)}",
                          "x": float(parts[0]), "y": float(parts[1]),
                          "heading_deg": float(parts[2])})
    if not spots and not node_ids:
        print("[lane-probe] 需要 --nodes 或 --xyh", flush=True)
        return 2

    from beamng_autopilot.connector import BeamNGConnector
    from beamng_autopilot.roadnet import RoadNetwork
    from beamng_autopilot.runtime import build_camera_ring_provider
    from beamng_autopilot.watchdog import disarm as wd_disarm
    from road_perception import CQRoadSemanticHead

    ckpt = Path(args.ckpt) if args.ckpt else (
        ROOT / "data" / "road_perception_models" / "cq_fast_s42" / "best.pt")
    head = CQRoadSemanticHead(checkpoint_path=str(ckpt))
    print(f"[lane-probe] CQ head: {ckpt.name}", flush=True)

    out_dir = (Path(args.out) if args.out
               else config.LOGS_DIR / f"natural_lane_probe_{args.map}")
    out_dir.mkdir(parents=True, exist_ok=True)

    conn = BeamNGConnector(args.map, args.vehicle,
                           port=config.runtime_port(args.runtime),
                           home=config.runtime_home(args.runtime))
    print(f"[lane-probe] connecting map={args.map} -> {out_dir}", flush=True)
    conn.open(launch=True)
    try:
        conn.attach_vehicle(already_open=True)
    except Exception:                                        # noqa: BLE001
        conn.load_scenario()
    try:
        wd_disarm(conn)
        conn.control(throttle=0.0, brake=0.0, steering=0.0, parkingbrake=0.0)
    except Exception as exc:                                 # noqa: BLE001
        print(f"[lane-probe] watchdog disarm skipped: {exc}", flush=True)

    net = None
    if node_ids:
        net = RoadNetwork()
        if not net.build(conn.bng) or net.node_count == 0:
            print("[lane-probe] roadnet build failed", flush=True)
            conn.close()
            return 1
        print(f"[lane-probe] roadnet {net.node_count} nodes", flush=True)
        for i in node_ids:
            if i < 0 or i >= net.node_count:
                print(f"[lane-probe] node {i} out of range", flush=True)
                continue
            x, y = float(net.nodes[i][0]), float(net.nodes[i][1])
            h = net.road_heading_at((x, y))
            if h is None:
                print(f"[lane-probe] node {i} has no road heading", flush=True)
                continue
            spots.append({"tag": f"node{i}", "x": x, "y": y,
                          "heading_deg": float(h)})

    ring, _ = build_camera_ring_provider(conn, args.runtime, 536, 403,
                                         roles=("front_main",))
    rows: list[dict] = []
    for spot in spots:
        x, y, h = spot["x"], spot["y"], spot["heading_deg"]
        try:
            conn.safe_teleport(x, y, heading_deg=h)
            conn.step(args.settle_steps)
            snap = ring.grab_ring()
            role = "front_main" if "front_main" in snap else next(iter(snap))
            rgb, cam = snap[role][0], snap[role][1]
            st = conn.get_state()
            pos = np.asarray(st.pos, dtype=float)
            row = {"tag": spot["tag"], "x": round(x, 2), "y": round(y, 2),
                   "heading_deg": round(h, 3), "pos": [round(float(v), 3)
                                                       for v in pos]}
            row.update(_assess(head, rgb, cam, pos, float(st.heading)))
            fp = out_dir / f"{spot['tag']}.png"
            cv2.imwrite(str(fp), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            row["frame"] = fp.name
            rows.append(row)
            print(f"[lane-probe] {spot['tag']}: paired={row['paired']} "
                  f"markings={row['n_markings']} w={row['width']} "
                  f"rejects={row['rejects']}", flush=True)
        except Exception as exc:                             # noqa: BLE001
            print(f"[lane-probe] {spot['tag']} failed: {exc}", flush=True)
            rows.append({"tag": spot["tag"],
                         "error": f"{type(exc).__name__}: {exc}"})

    out = out_dir / "probe.json"
    out.write_text(json.dumps({"map": str(args.map), "rows": rows},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    n_ok = sum(1 for r in rows if r.get("paired"))
    print(f"[lane-probe] {n_ok}/{len(rows)} 点配出 paired 车道 -> {out}",
          flush=True)
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""地形平坦度探测（只读，不产出训练产物）。

启动一个 Tech 引擎，在给定矩形区域内按网格 cast ray 采地面高度，输出
每块的 z 跨度。用于给试车场站点选平地——S3 原站点 (500,900) 有 2.87m
土丘，坡道帧几何退化、平地帧可见跨度不足，12 格 324 帧全废。

用法::

    python scripts/m5_terrain_probe.py --x 400 800 --y 600 1000 --step 25
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beamng_autopilot import config  # noqa: E402
from beamng_autopilot.connector import BeamNGConnector  # noqa: E402

OUT_DIR = ROOT / "logs" / "m5_seg" / "terrain"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--x", nargs=2, type=float, required=True,
                    help="x 范围 lo hi")
    ap.add_argument("--y", nargs=2, type=float, required=True,
                    help="y 范围 lo hi")
    ap.add_argument("--step", type=float, default=25.0)
    ap.add_argument("--span", type=float, default=36.0,
                    help="沿候选方向的采样跨度（与建线跨度一致）")
    ap.add_argument("--map", default="gridmap_v2")
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()

    conn = BeamNGConnector(port=(args.port or config.runtime_port("tech")),
                           home=config.runtime_home("tech"),
                           map_name=str(args.map))
    conn.open(launch=True)
    pid = getattr(getattr(conn.bng, "process", None), "pid", None)
    print(f"[terrain] engine pid={pid}", flush=True)
    try:
        conn.load_scenario()
        time.sleep(3.0)
        xs = np.arange(args.x[0], args.x[1] + 1e-9, args.step)
        ys = np.arange(args.y[0], args.y[1] + 1e-9, args.step)
        # 4 个方向各采一条 36m 剖面（与建线跨度一致）
        dirs = {"+y": (0.0, 1.0), "-y": (0.0, -1.0),
                "+x": (1.0, 0.0), "-x": (-1.0, 0.0)}
        rows = []
        for x in xs:
            for y in ys:
                rec = {"x": float(x), "y": float(y), "dirs": {}}
                for name, (dx, dy) in dirs.items():
                    zs = []
                    for s in np.arange(0.0, args.span + 1e-9, 2.0):
                        try:
                            gz = conn.ground_z_at(float(x + dx * s),
                                                  float(y + dy * s))
                        except Exception:  # noqa: BLE001
                            gz = None
                        if gz is not None and np.isfinite(float(gz)):
                            zs.append(float(gz))
                    if len(zs) >= 4:
                        rec["dirs"][name] = {
                            "z_min": round(min(zs), 3),
                            "z_max": round(max(zs), 3),
                            "span": round(max(zs) - min(zs), 3),
                            "n": len(zs)}
                if rec["dirs"]:
                    rec["best_span"] = round(min(
                        d["span"] for d in rec["dirs"].values()), 3)
                    rows.append(rec)
                print(f"[terrain] ({x:.0f},{y:.0f}) "
                      f"best_span={rec.get('best_span')}", flush=True)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        dst = OUT_DIR / time.strftime("terrain_%Y%m%d_%H%M%S.json")
        dst.write_text(json.dumps(
            {"map": args.map, "x": list(args.x), "y": list(args.y),
             "step": args.step, "span": args.span, "points": rows},
            ensure_ascii=False, indent=1), encoding="utf-8")
        flat = sorted((r for r in rows if r.get("best_span", 9) < 0.15),
                      key=lambda r: r["best_span"])
        print(f"\n[terrain] {len(flat)}/{len(rows)} 个点有 <0.15m 的平坦方向")
        for r in flat[:15]:
            d = min(r["dirs"].items(), key=lambda kv: kv[1]["span"])
            print(f"  ({r['x']:.0f},{r['y']:.0f}) dir={d[0]} "
                  f"span={d[1]['span']:.3f}m z={d[1]['z_min']:.2f}")
        print(f"[terrain] -> {dst}")
    finally:
        # 必须连引擎一起杀：conn.close() 只断开 RPC，不结束 Tech 进程。
        # 2026-11-08 实测：探测跑完后残留 5 个 BeamNG 进程，下一次采集
        # 直接判 "engine state unknown before attempt; refusing"。
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass
        if pid:
            subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"],
                           capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
            deadline = time.monotonic() + 60.0
            while time.monotonic() < deadline:
                out = subprocess.run(["tasklist"], capture_output=True,
                                     text=True, encoding="utf-8",
                                     errors="replace").stdout
                if "beamng" not in out.lower():
                    break
                time.sleep(1.0)
            print(f"[terrain] engine cleanup done "
                  f"(gone={'beamng' not in out.lower()})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

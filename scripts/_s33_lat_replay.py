"""Replay the s32 telemetry through the REAL drive-loop glue.

Each frame builds a fresh dict, exactly as ``FSDStack.tick()`` does, and the
planner instance is created once - so the rate term is exercised the way it
will be on the car.  Prints per-run how many frames the cap really reduces
speed, and how many of those only the RATE term could have caught.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from beamng_autopilot.fsd_drive import _lat_err_cap_step  # noqa: E402
from beamng_autopilot.planning.longitudinal import (  # noqa: E402
    LAT_ERR_DEADBAND_M, LongitudinalPlanner)


def load(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, list) else data.get("frames", [])


def replay(frames):
    planner = LongitudinalPlanner()
    t = 0.0
    out = []
    for f in frames:
        t += float(f.get("dt") or 0.53)
        v = f.get("speed")
        lat = f.get("ref_lat_m")
        # a fresh dict per tick, as FSDStack.tick() really builds it
        meta = {} if lat is None else {"ref_lat_m": lat}
        cap = _lat_err_cap_step(meta, t, float(v or 0.0), planner)
        out.append({
            "v": v, "lat": lat, "cap": float(cap),
            "tele": meta.get("lat_err_cap"),
        })
    return out


def main():
    base = pathlib.Path("logs/stage16")
    print(f"deadband = {LAT_ERR_DEADBAND_M}\n")
    for run in ("s32_live_r1", "s32_live_r2", "s32_live_r3"):
        path = base / run
        if not path.exists():
            continue
        rows = replay(load(path))
        meas = [r for r in rows if r["lat"] is not None]
        real = [r for r in meas if r["cap"] < r["v"] - 0.05]
        # frames where magnitude alone is inside the deadband -> rate did it
        rate_only = [r for r in real if abs(r["lat"]) <= LAT_ERR_DEADBAND_M]
        print(f"=== {run} ===")
        print(f"  frames {len(rows)}  measured {len(meas)}  "
              f"real reduction {len(real)}  rate-only {len(rate_only)}")
        for r in real:
            flag = " RATE" if abs(r["lat"]) <= LAT_ERR_DEADBAND_M else ""
            print(f"    v={r['v']:5.2f} lat={r['lat']:+6.3f} "
                  f"-> cap={r['cap']:5.2f}{flag}")
        print()


if __name__ == "__main__":
    main()

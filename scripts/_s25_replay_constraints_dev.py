"""阶段 25 r1 冻结帧重放：用 geometry_probe 里存下的 grid/scene_ref/候选
离线重跑 Constraints.score，核验 Carbon 给出的拒绝分解是否 0 方差可复现。

只读。不改任何阈值、不改任何生产代码路径。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beamng_autopilot.occupancy import OccupancyGrid
from beamng_autopilot.planning import Constraints, Scene
from beamng_autopilot.planning.trajectory import Candidate

LOG = ROOT / "logs/stage16/s25_verify_r1"


def _grid_from_probe(d: dict) -> OccupancyGrid:
    """rebuild the occupancy grid exactly as the probe stored it."""
    return _grid_manual(d)


def _dense(layer):
    """Decode the probe's sparse layer: ``{shape, indices, values}``.

    The probe stores only the non-zero cells (flat row-major indices), so a
    layer that was all zeros comes back as an empty index list - that is a
    real measurement ("nothing there"), not missing data.
    """
    if layer is None:
        return None
    if isinstance(layer, dict):
        shape = tuple(int(x) for x in layer["shape"])
        out = np.zeros(shape, dtype=float)
        idx = np.asarray(layer.get("indices") or [], dtype=np.int64)
        val = np.asarray(layer.get("values") or [], dtype=float)
        if idx.size:
            out.ravel()[idx] = val
        return out
    return np.asarray(layer, dtype=float)


def _grid_manual(d: dict) -> OccupancyGrid:
    g = OccupancyGrid(n_rows=d["n_rows"], n_cols=d["n_cols"],
                      res=d["res_m"], origin=tuple(d["origin"]),
                      heading=float(d.get("heading_rad", 0.0)))
    # ``__post_init__`` zero-fills every layer, so an explicitly captured
    # layer (even an all-zero one) must overwrite it unconditionally.
    for name in ("drivable", "observed", "obstacle", "occupancy"):
        arr = _dense(d.get(name))
        if arr is not None:
            setattr(g, name, arr)
    return g


def main() -> int:
    rows = json.loads(LOG.read_text(encoding="utf-8"))
    print(f"frames: {len(rows)}")
    target = [int(x) for x in sys.argv[1:]] or [21, 22]
    for i in target:
        g = rows[i].get("geometry_probe") or {}
        if not g:
            print(f"i={i}: no geometry_probe")
            continue
        grid_d = g["grid"]
        print(f"\n===== i={i} t={rows[i]['t']} =====")
        print(f"  grid keys: {list(grid_d.keys())}")
        print(f"  scene_ref n={len(g['scene_ref'])}  candidates={len(g['candidates'])}")
        pos = np.asarray(g["pos"], dtype=float)
        heading = float(g["heading_rad"])
        try:
            grid = _grid_from_probe(grid_d)
        except Exception as exc:
            print(f"  grid rebuild FAILED: {exc}")
            continue
        ref = np.asarray(g["scene_ref"], dtype=float)[:, :2]
        # ``lane_cross`` / ``body_cross`` read scene.lane_left/lane_right and
        # are silent no-ops without them (``_scene_boundaries`` returns None),
        # so a replay that omits the boundaries cannot reproduce production.
        def _pts(key):
            v = g.get(key)
            return None if not v else np.asarray(v, dtype=float)[:, :2]

        scene = Scene(pos=pos, heading=heading, grid=grid, route=None,
                      lane_ref=ref, lane_left=_pts("lane_left"),
                      lane_right=_pts("lane_right"),
                      strict_perception=True)
        cons = Constraints()
        cons.reject_counts = {}
        feasible = 0
        for c in g["candidates"]:
            path = np.asarray(c["path"], dtype=float)[:, :2]
            cand = Candidate(path=path, meta=dict(c["meta"]))
            cost, ok = cons.score(scene, cand)
            if ok and np.isfinite(cost):
                feasible += 1
            else:
                st = c["meta"].get("steer")
                print(f"    REJECT {c['meta'].get('kind')} steer={st} "
                      f"cost={cost:.3f}")
        print(f"  n_eval = {feasible}  (telemetry {rows[i].get('n_eval')})")
        print(f"  reject_counts = {dict(cons.reject_counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

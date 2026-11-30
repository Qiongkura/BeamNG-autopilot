"""阶段 26 前置：三个结构缺陷的分项消融反事实（只读，0 方差）。

三个开关互相独立，可任意组合：

``--fix-len``     D1: ``fsd_stack`` fan 的 ``len >= 4`` → ``>= 3``
``--fix-anchor``  D2: ``limit_reference_slew`` 返回 ``prev_ref`` 时按 ego 重锚
``--fix-gate``    D3a: ``align > lane_dev_max_m`` 这条**硬门**改用不越界的度量
``--fix-cost``    D3b: ``cost_lane_align`` 的**代价项**改用不越界的度量

D3 拆成两半是有意的：硬门（可行/不可行）与代价项（排序）是两回事。
只修硬门会留下"可行但代价虚高"的候选，只修代价项则硬门照样误杀。

不带开关 = 基线，必须逐帧复现遥测（``n_eval`` 全中、``best_bear`` 全中）。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beamng_autopilot.drive.geometry import _ref_bearing
from beamng_autopilot.occupancy import OccupancyGrid
from beamng_autopilot.planning import Constraints, Scene
from beamng_autopilot.planning.constraints import _has_lane_reference
from beamng_autopilot.planning.geometry import polyline_point_distances
from beamng_autopilot.planning.lateral_ref import lateral_reference
from beamng_autopilot.planning.trajectory import Candidate

LOGS = ROOT / "logs/stage16"
RUNS = ("s25_verify_r1", "s24s9_verify_r1", "s24s9_verify_r2",
        "s24s9_verify_r3")
PROD = dict(w_collision=5.0, w_curvature=0.5, w_lane_align=1.0)
LANE_DEV_MAX_M = 4.0
FAN_MIN_PTS = 4


def _dense(layer):
    if layer is None:
        return None
    if isinstance(layer, dict):
        out = np.zeros(tuple(int(x) for x in layer["shape"]), dtype=float)
        idx = np.asarray(layer.get("indices") or [], dtype=np.int64)
        val = np.asarray(layer.get("values") or [], dtype=float)
        if idx.size:
            out.ravel()[idx] = val
        return out
    return np.asarray(layer, dtype=float)


def _grid(d):
    g = OccupancyGrid(n_rows=d["n_rows"], n_cols=d["n_cols"],
                      res=d["res_m"], origin=tuple(d["origin"]),
                      heading=float(d.get("heading_rad", 0.0)))
    for name in ("drivable", "observed", "obstacle", "occupancy"):
        arr = _dense(d.get(name))
        if arr is not None:
            setattr(g, name, arr)
    return g


def _pts(g, key):
    v = g.get(key)
    return None if not v else np.asarray(v, dtype=float)[:, :2]


def _scene(g):
    return Scene(pos=np.asarray(g["pos"], dtype=float)[:2],
                 heading=float(g["heading_rad"]), grid=_grid(g["grid"]),
                 route=None, lane_ref=_pts(g, "scene_ref"),
                 lane_left=_pts(g, "lane_left"),
                 lane_right=_pts(g, "lane_right"),
                 strict_perception=True)


def _near(scene, path):
    path = np.asarray(path, dtype=float)[:, :2]
    pos = np.asarray(scene.pos[:2], dtype=float)
    d0 = np.linalg.norm(path - pos, axis=1)
    near = path[d0 <= 25.0]
    return near if len(near) >= 2 else path[: min(4, len(path))]


def align_no_overshoot(scene, path) -> float:
    """``cost_lane_align`` 的度量，但剔除越过**参考最后一段末端**的样本。

    只剔除远端外推：近端（``raw[:, 0] < 0``，即车在此参考的起点之前）
    和内部样本都保留。全部样本都越界时返回 0.0——此时这条参考对这条
    路径的横向偏差**无从测量**，不能拿"路径更长"当偏差收费。
    """
    ref, _ = lateral_reference(scene)
    if ref is None or path is None:
        return 0.0
    ref = np.asarray(ref, dtype=float)[:, :2]
    path = np.asarray(path, dtype=float)[:, :2]
    if len(ref) < 2 or len(path) < 2:
        return 0.0
    near = _near(scene, path)
    if not len(near):
        return 0.0
    a, b = ref[:-1], ref[1:]
    ab = b - a
    l2 = np.einsum("ij,ij->i", ab, ab)
    rel = near[:, None, :] - a[None, :, :]
    raw = np.einsum("ijk,jk->ij", rel, ab) / np.maximum(l2[None, :], 1e-12)
    keep = ~(raw[:, -1] > 1.0)
    if not keep.any():
        return 0.0
    offs = polyline_point_distances(near[keep], ref)
    return float(np.median(offs)) if len(offs) else 0.0


def align_current(scene, path) -> float:
    ref, _ = lateral_reference(scene)
    if ref is None:
        return 0.0
    near = _near(scene, path)
    if not len(near):
        return 0.0
    return float(np.median(polyline_point_distances(
        near, np.asarray(ref, dtype=float)[:, :2])))


def reanchor(path, pos, heading):
    """D2：剪掉车身后的顶点，首点仍 > 2 m 时补 ego。

    返回 ``None`` 表示有效点 < 2 —— 调用方应放弃这次保持（V-26-3b）。
    """
    path = np.asarray(path, dtype=float)[:, :2]
    pos = np.asarray(pos, dtype=float)[:2]
    if len(path) < 2:
        return None
    fwd = np.array([math.cos(float(heading)), math.sin(float(heading))])
    keep = (path - pos) @ fwd >= -0.5
    trimmed = path[keep]
    if len(trimmed) < 2:
        return None
    if np.linalg.norm(trimmed[0] - pos) > 3.0:   # tracks starts_near_m
        return np.vstack([pos, trimmed])
    return trimmed


def run_frame(g, *, fix_len, fix_anchor, fix_gate, fix_cost):
    scene = _scene(g)
    pos = np.asarray(scene.pos, dtype=float)[:2]
    heading = float(scene.heading)

    # D2 是**发布层**的修复：``limit_reference_slew`` 返回的是要写回
    # Scene 的那条参考，所以重锚必须作用在 scene_ref 本身，而不是事后
    # 只把候选路径挪一下。候选 ``lane_center`` 也必须从重锚后的参考重建
    # ——生产里 ``lane_center_ref`` 就取自 ``scene_lane_ref``。
    if fix_anchor and scene.lane_ref is not None:
        ra = reanchor(scene.lane_ref, pos, heading)
        if ra is not None:
            scene.lane_ref = ra

    cons = Constraints(**PROD)
    cons.reject_counts = {}
    ref, _ = lateral_reference(scene)
    ref = None if ref is None else np.asarray(ref, dtype=float)[:, :2]

    cands = []
    added_lc = 0
    for c in g["candidates"]:
        path = np.asarray(c["path"], dtype=float)[:, :2]
        meta = dict(c["meta"])
        if fix_anchor and str(meta.get("kind")) == "lane_center" \
                and ref is not None:
            path = ref.copy()          # 从重锚后的参考重建
        cands.append((path, meta))
    if fix_len and ref is not None and len(ref) == FAN_MIN_PTS - 1 \
            and not any(str(m.get("kind")) == "lane_center" for _p, m in cands):
        cands.append((ref.copy(), {"kind": "lane_center", "offset": 0.0}))
        added_lc = 1

    feasible = []
    revived_gate = 0
    for path, meta in cands:
        cost, ok = cons.score(scene, Candidate(path=path, meta=meta))
        if not ok and fix_gate and _has_lane_reference(scene):
            # 硬门单独修：**只**改可行/不可行，代价项照旧（生产里
            # ``cost += w_lane_align * align`` 用的是未修的度量）。
            # 于是复活的候选"可行但昂贵"——这正是 D3a/D3b 必须同修的
            # 原因：只修硬门会留下偏贵的候选，只修代价则它们仍被误杀。
            al_now = align_current(scene, path)
            al_new = align_no_overshoot(scene, path)
            if al_now > LANE_DEV_MAX_M >= al_new:
                ok = True
                revived_gate += 1
        if ok and np.isfinite(cost) and cost < 1e8:
            if fix_cost and _has_lane_reference(scene):
                al_now = align_current(scene, path)
                al_new = align_no_overshoot(scene, path)
                cost = cost - cons.w_lane_align * al_now \
                    + cons.w_lane_align * al_new
            feasible.append((cost, str(meta.get("kind", "")), path))
    feasible.sort(key=lambda t: t[0])
    return {
        "ref_n": 0 if ref is None else len(ref),
        "ref_extent_m": 0.0 if ref is None else float(np.sum(
            np.linalg.norm(np.diff(ref, axis=0), axis=1))),
        "n_cand": len(cands),
        "n_eval": len(feasible),
        "best_cost": feasible[0][0] if feasible else None,
        "best_kind": feasible[0][1] if feasible else None,
        "best_bear": (_ref_bearing(feasible[0][2], pos)
                      if feasible else None),
        "lane_bear": _ref_bearing(ref, pos) if ref is not None else None,
        "added_lc": added_lc,
        "revived_gate": revived_gate,
        "silent": len(cands) - len(feasible)
        - sum(cons.reject_counts.values()),
    }


def main() -> int:
    flags = set(sys.argv[1:])
    kw = dict(fix_len="--fix-len" in flags,
              fix_anchor="--fix-anchor" in flags,
              fix_gate="--fix-gate" in flags,
              fix_cost="--fix-cost" in flags)
    verbose = "-v" in flags
    label = " ".join(f"{k[4:]}={int(v)}" for k, v in kw.items())
    print(f"== {label or 'BASELINE'} ==")
    hdr = (f"  {'i':>3s} {'ref_n':>5s} {'ref_m':>6s} {'ncan':>4s} "
           f"{'nel':>4s} {'tel':>4s} {'best':>12s} {'bear':>8s} "
           f"{'lane':>8s} {'dev':>6s} {'sil':>3s}")
    agg = dict(frames=0, tel_mismatch=0, bearing_off=0, silent=0,
               stalled=0, len_added=0, gate_revived=0, frames_changed=0)
    for run in RUNS:
        p = LOGS / run
        if not p.exists():
            continue
        rows = json.loads(p.read_text(encoding="utf-8"))
        print(f"\n===== {run} =====")
        if verbose:
            print(hdr)
        for i, row in enumerate(rows):
            g = row.get("geometry_probe") or {}
            if not g.get("candidates"):
                continue
            r = run_frame(g, **kw)
            tel = row.get("n_eval")
            bear, lane = r["best_bear"], r["lane_bear"]
            dev = None if (bear is None or lane is None) else abs(
                (bear - lane + 180.0) % 360.0 - 180.0)
            agg["frames"] += 1
            agg["silent"] += max(0, r["silent"])
            agg["len_added"] += r["added_lc"]
            agg["gate_revived"] += r["revived_gate"]
            if tel != r["n_eval"]:
                agg["tel_mismatch"] += 1
            if dev is not None and dev > 10.0:
                agg["bearing_off"] += 1
            if r["best_kind"] is None and row.get("brake") is not None:
                if float(row.get("brake") or 0.0) >= 0.9:
                    agg["stalled"] += 1
            if verbose:
                print(f"  {i:3d} {r['ref_n']:5d} {r['ref_extent_m']:6.2f} "
                      f"{r['n_cand']:4d} {r['n_eval']:4d} {str(tel):>4s} "
                      f"{str(r['best_kind']):>12s} {str(bear):>8s} "
                      f"{str(lane):>8s} "
                      f"{'' if dev is None else f'{dev:6.2f}'} "
                      f"{r['silent']:3d}"
                      f"{'!' if tel != r['n_eval'] else ''}")
    print(f"\n  summary: frames={agg['frames']} "
          f"telemetry_mismatch={agg['tel_mismatch']} "
          f"bearing_off={agg['bearing_off']} silent={agg['silent']} "
          f"lane_center_added={agg['len_added']} "
          f"gate_revived={agg['gate_revived']} "
          f"stalled_no_path={agg['stalled']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

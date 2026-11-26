# -*- coding: utf-8 -*-
"""诊断 ``painted_body_cross``：触发判定的到底是哪一条漆线？

背景（``docs/T16_STAGE10_CLOSED_LOOP_FIRST_DRIVE_20261125.md`` §11、§12）：
``east_coast_usa`` xy6 上，``--cam-dx-off=-0.327857`` 把 ``lane_paired`` 从
22/43 提到 41/42、把感知车道宽从 4.367 m 收到 3.500 m，**同时**把
``painted_body_cross`` 从 14 帧推到 32 帧，车被 ``force_stop`` 锁死。

``painted_body_cross`` 的判据（``fsd_drive.py:2909-2938``，原样照搬）::

    _corners_body = footprint_corners(_pbody, float(heading))
    for _mk in _plmarks:                     # 每一条漆线
        _nearw = _mw[25 m 内]
        if len(_nearw) < 4: continue
        _mlat = mean((_nearw - _pbody) @ _lbody)
        if _mlat <= 0.1: continue            # 只看车左侧的线
        for _corner in _corners_body:
            _clat, _cov = _boundary_lateral(corner_x, corner_y, _mw, _fbody)
            if _cov and _clat > 0.05:
                painted_body_cross = True    # 命中第一条就 break

**本脚本只用生产函数**（``footprint_corners`` / ``_boundary_lateral`` /
``painted_line_markings``），不自己重写任何横向数学——第一版自己手写了
``_lateral_of_point`` 且符号与生产相反，导致"5.9 m 外的线也判成触发"，
得出的结论完全不可信。

用法::

    .venv\\Scripts\\python.exe scripts\\m5_painted_body_cross_diag.py ^
        --episode logs/m5_e2e/shadow_fsd_1795620633_20261125_233131.npz ^
        --telemetry logs/ab_cam_dx/B_off328.json --cam-dx-off -0.327857
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 与 fsd_drive.run() 里的常量保持一致
SEARCH_RADIUS_M = 25.0
MIN_NEAR_POINTS = 4
LEFT_MARKING_MLAT = 0.1
BODY_CROSS_CLAT = 0.05


def _reproduce(sem_line, cam, pos, heading):
    """照生产代码逐字复算一次判定，返回每一步的证据。

    ``sem_line`` 是语义线 mask（shadow label == 2）。
    """
    from beamng_autopilot.planning.constraints import _boundary_lateral
    from beamng_autopilot.vehicle_body import footprint_corners
    from beamng_autopilot.vision.lanes import painted_line_markings

    class _Sem:
        masks = {"line": sem_line}

    marks = painted_line_markings(
        _Sem(), cam, pos, heading,
        ground_z=float(pos[2]), rgb=None) or []

    fwd = np.array([math.cos(heading), math.sin(heading)])
    left = np.array([-fwd[1], fwd[0]])
    p2 = np.asarray(pos[:2], dtype=float)
    corners = footprint_corners(p2, float(heading))

    events = []
    winner = None
    for mi, mk in enumerate(marks):
        mw = np.asarray(mk.world, dtype=float)[:, :2]
        near = mw[np.linalg.norm(mw - p2, axis=1) < SEARCH_RADIUS_M]
        ev = {"mark": mi, "n_pts": len(mw), "n_near": len(near),
              "skipped": None, "mlat": None, "worst_clat": None,
              "worst_corner": None, "hit": False}
        if len(near) < MIN_NEAR_POINTS:
            ev["skipped"] = f"近点不足 ({len(near)} < {MIN_NEAR_POINTS})"
            events.append(ev)
            continue
        mlat = float(np.mean((near - p2) @ left))
        ev["mlat"] = mlat
        if mlat <= LEFT_MARKING_MLAT:
            ev["skipped"] = f"_mlat={mlat:+.3f} <= {LEFT_MARKING_MLAT}"
            events.append(ev)
            continue
        for ci, corner in enumerate(corners):
            clat, cov = _boundary_lateral(
                float(corner[0]), float(corner[1]), mw, fwd)
            if ev["worst_clat"] is None or (cov and clat > ev["worst_clat"]):
                ev["worst_clat"] = float(clat)
                ev["worst_corner"] = ci
            if cov and clat > BODY_CROSS_CLAT:
                ev["hit"] = True
                break
        events.append(ev)
        # 生产代码：命中第一条就 break，后面的线不再考虑
        if ev["hit"]:
            winner = ev
            break
    return marks, corners, events, winner


def _body_edge_min_distance(p2, heading, mw):
    """车身四角到这条线的世界最小距离（只做报告，不参与判定）。"""
    from beamng_autopilot.planning.constraints import _boundary_lateral
    from beamng_autopilot.vehicle_body import footprint_corners
    fwd = np.array([math.cos(heading), math.sin(heading)])
    out = []
    for c in footprint_corners(np.asarray(p2, float), float(heading)):
        lat, cov = _boundary_lateral(float(c[0]), float(c[1]), mw, fwd)
        out.append((abs(float(lat)), cov))
    return out


def diagnose(episode: Path, telemetry: Path, *, cam_dx_off: float,
             limit: int = 5, verbose: bool = True) -> dict:
    from beamng_autopilot.vision.ring import CAMERA_RING, FRONT_MAIN

    ep = np.load(episode, allow_pickle=True)
    tel = json.loads(Path(telemetry).read_text(encoding="utf-8"))
    rows = tel["frames"] if isinstance(tel, dict) and "frames" in tel else tel

    mount = {m.role: m for m in CAMERA_RING}[FRONT_MAIN]
    h = int(ep["rgb"].shape[1])
    w = int(ep["rgb"].shape[2])
    # 两臂必须用同一个构造路径（生产 Tech 链走的就是 CameraMount）
    cam = mount.camera_model(w, h, cam_dx_off=cam_dx_off)

    hits = [i for i, r in enumerate(rows) if r.get("painted_body_cross")]
    n_ep = int(ep["x"].shape[0])
    keep = [i for i in hits if i < n_ep]

    if verbose:
        print(f"episode={episode.name}  cam_dx_off={cam_dx_off:+.6f}")
        print(f"telemetry painted_body_cross 帧 {len(hits)}，"
              f"episode 帧数 {n_ep}，可复算 {len(keep)}\n")

    report = []
    reproduced = 0
    for k in keep[:limit]:
        pos = np.array([ep["x"][k], ep["y"][k],
                        float(rows[k].get("ego_ground_gap_m") or 0.0) * 0.0])
        heading = float(ep["heading"][k])
        _marks, corners, events, winner = _reproduce(
            ep["label"][k] == 2, cam, pos, heading)

        ok = winner is not None
        if ok:
            reproduced += 1
        if verbose:
            p2 = pos[:2]
            print(f"--- 帧 {k}: pos=({p2[0]:.2f},{p2[1]:.2f}) "
                  f"hdg={math.degrees(heading):.2f}° marks={len(events)} "
                  f"-> {'复现' if ok else '未复现'}")
            for ev in events:
                if ev["skipped"]:
                    print(f"    mark#{ev['mark']}: {ev['skipped']}")
                else:
                    tol = (f"_mlat={ev['mlat']:+.3f} "
                           f"四角最大 _clat={ev['worst_clat']:+.3f}"
                           f"(角{ev['worst_corner']})")
                    print(f"    mark#{ev['mark']}: {tol} "
                          f"-> {'命中' if ev['hit'] else '未命中'}")
            if winner is not None:
                mi = winner["mark"]
                mw = np.asarray(_marks[mi].world, float)[:, :2]
                near = mw[np.linalg.norm(mw - p2, axis=1) < SEARCH_RADIUS_M]
                fwd = np.array([math.cos(heading), math.sin(heading)])
                left = np.array([-fwd[1], fwd[0]])
                rel_f = (near - p2) @ fwd
                rel_l = (near - p2) @ left
                # 真正"车体压线"必须同时满足：线在车身纵向范围内
                # (|fwd| <= HALF_LENGTH_M) 且横向距离 < HALF_WIDTH_M。
                # ``_clat`` 只是"角点在这条线的哪一侧"，线在前方 3 m 处
                # 也能给出很大的正值——那不是压线。
                from beamng_autopilot.vehicle_body import (
                    HALF_LENGTH_M, HALF_WIDTH_M)
                in_body = np.abs(rel_f) <= HALF_LENGTH_M
                if in_body.any():
                    lat_at_body = float(np.min(np.abs(rel_l[in_body])))
                else:
                    lat_at_body = float("inf")
                real = bool(in_body.any() and lat_at_body < HALF_WIDTH_M)
                print(f"    生效 mark#{mi}: _clat={winner['worst_clat']:+.3f}"
                      f"（角{winner['worst_corner']}，轴距半长 "
                      f"{HALF_LENGTH_M:.2f} / 半宽 {HALF_WIDTH_M:.2f}）")
                print(f"    线在车体系 fwd=[{rel_f.min():+.2f},{rel_f.max():+.2f}] "
                      f"left=[{rel_l.min():+.2f},{rel_l.max():+.2f}]"
                      f" -> {'车体真的压线' if real else '车体未压线（线在车身纵向范围之外或横向仍有余量）'}")
                extra = {"real_cross": real,
                         "lat_at_body": (None if lat_at_body == float("inf")
                                         else lat_at_body),
                         "line_fwd_min": float(rel_f.min())}
            else:
                extra = {}
        else:
            extra = {}
        report.append({"frame": k, "reproduced": ok, **extra,
                       "winner": (winner or {}).get("mark"),
                       "worst_clat": (winner or {}).get("worst_clat"),
                       "n_marks": len(events)})

    if verbose:
        print(f"\n复现率: {reproduced}/{min(len(keep), limit)}")
    return {"hits": len(hits), "reproduced": reproduced, "report": report}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="painted_body_cross 离线诊断")
    ap.add_argument("--episode", required=True)
    ap.add_argument("--telemetry", required=True)
    ap.add_argument("--cam-dx-off", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=5)
    a = ap.parse_args(argv)
    diagnose(Path(a.episode), Path(a.telemetry),
             cam_dx_off=a.cam_dx_off, limit=a.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

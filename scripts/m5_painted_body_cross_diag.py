# -*- coding: utf-8 -*-
"""诊断 ``painted_body_cross``：触发判定的到底是哪一条漆线？

背景（``docs/T16_STAGE10_CLOSED_LOOP_FIRST_DRIVE_20261125.md`` §11.4）：
``east_coast_usa`` xy6 上,``--cam-dx-off=-0.327857`` 把 ``lane_paired`` 从
22/43 提到 41/42、把感知车道宽从 4.367 m 收到 3.500 m（更接近真实双车道），
**同时**把 ``painted_body_cross`` 从 14 帧推到 32 帧，车被 ``force_stop``
锁死、30 s 只走 2.02 m。

``painted_body_cross`` 的判据（``fsd_drive.py`` 内联）：

    for _mk in _plmarks:                     # 每一条漆线
        _nearw = 25 m 内的点
        _mlat  = 平均横向（左为正）
        if _mlat <= 0.1: continue            # 只看车左侧的线
        for _corner in 四角:
            if _cov and _clat > 0.05: 命中

它**不区分是哪一条线**——只要 ``_plmarks`` 里有任意一条满足就算。

这个脚本用 shadow episode（同一次实跑的逐帧 RGB + 位姿）离线重算，回答
两个问题：

1. 触发帧里,``_plmarks`` 有几条线？命中的那条 ``_mlat`` 是多少？
2. 车体是否**真的**压线（命中线的最近点距离 < 车体半宽）？

用法::

    .venv\\Scripts\\python.exe scripts/m5_painted_body_cross_diag.py ^
        --episode logs/m5_e2e/shadow_fsd_1795620633_20261125_233131.npz ^
        --telemetry logs/ab_cam_dx/B_off328.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

EGO_ORIGIN_GROUND_GAP_M = 0.17
BODY_HALF_WIDTH_M = 0.90


def _body_corners(pos_xy, heading: float, half_len=2.35, half_wid=0.90):
    f = np.array([math.cos(heading), math.sin(heading)])
    l = np.array([-f[1], f[0]])
    out = []
    for a in (-half_len, half_len):
        for b in (-half_wid, half_wid):
            out.append(pos_xy + a * f + b * l)
    return out


def _lateral_of_point(point, polyline, fwd):
    """Signed lateral of ``point`` relative to ``polyline`` (left = +)."""
    d = np.asarray(polyline, float) - np.asarray(point, float)
    lat = d @ np.array([-fwd[1], fwd[0]])
    along = d @ fwd
    # 只取正前方 -5..25 m 的点，和 _boundary_lateral 的覆盖口径一致
    m = (along > -5.0) & (along < 25.0)
    if not m.any():
        return None
    i = int(np.argmin(np.abs(along[m])))
    return float(lat[m][i])


def diagnose(episode: Path, telemetry: Path, *, cam_dx_off: float,
             limit: int = 5) -> dict:
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from beamng_autopilot.vision.lanes import painted_line_markings
    from beamng_autopilot.vision.projection import default_camera
    from beamng_autopilot.vision.ring import CAMERA_RING, FRONT_MAIN

    ep = np.load(episode, allow_pickle=True)
    tel = json.loads(Path(telemetry).read_text(encoding="utf-8"))
    rows = tel["frames"] if isinstance(tel, dict) and "frames" in tel else tel

    mount = {m.role: m for m in CAMERA_RING}[FRONT_MAIN]
    h = int(ep["rgb"].shape[1])
    w = int(ep["rgb"].shape[2])
    cam = mount.camera_model(w, h, cam_dx_off=cam_dx_off) \
        if cam_dx_off else default_camera(w, h)

    hits = [i for i, r in enumerate(rows) if r.get("painted_body_cross")]
    # shadow 与 telemetry 的帧可能错位，取共同长度
    n = min(len(hits), int(ep["x"].shape[0]))

    print(f"episode={episode.name}  frames={n}  cam_dx_off={cam_dx_off}")
    print(f"painted_body_cross telemetry 帧: {len(hits)}  -> 前 {limit} 帧逐条排查\n")

    report = []
    for k in hits[:limit]:
        pos = np.array([ep["x"][k], ep["y"][k], 0.0])
        heading = float(ep["heading"][k])
        rgb = ep["rgb"][k]
        # 语义线 mask 直接来自 shadow 的 label（2 = line）
        sem_line = ep["label"][k] == 2

        class _Sem:
            masks = {"line": sem_line}

        marks = painted_line_markings(
            _Sem(), cam, pos, heading,
            ground_z=pos[2] - EGO_ORIGIN_GROUND_GAP_M, rgb=rgb)
        marks = marks or []

        fwd = np.array([math.cos(heading), math.sin(heading)])
        left = np.array([-fwd[1], fwd[0]])
        p2 = pos[:2]
        corners = _body_corners(p2, heading)

        print(f"--- 帧 {k}: pos=({p2[0]:.1f},{p2[1]:.1f}) hdg={math.degrees(heading):.1f}° "
              f"marks={len(marks)}")

        triggered_by = None
        for mi, mk in enumerate(marks):
            mw = np.asarray(mk.world, float)[:, :2]
            near = mw[np.linalg.norm(mw - p2, axis=1) < 25.0]
            if len(near) < 4:
                continue
            mlat = float(np.mean((near - p2) @ left))
            if mlat <= 0.1:
                continue
            worst = None
            for c in corners:
                lat = _lateral_of_point(c, mw, fwd)
                if lat is not None and (worst is None or lat > worst):
                    worst = lat
            if worst is not None and worst > 0.05:
                # 生产代码命中第一条就 ``break``，这里必须照做，否则报出来的
                # 是"最后一条"而不是真正生效的那一条。
                if triggered_by is None:
                    triggered_by = (mi, mlat, worst, len(near))
                print(f"    mark#{mi}: 点数={len(mw)} 近点={len(near)} "
                      f"_mlat={mlat:+.3f} 四角最大 _clat={worst:+.3f}  "
                      f"-> 触发{'（生效）' if triggered_by[0] == mi else '（被前面抢先）'}")
            else:
                print(f"    mark#{mi}: 点数={len(mw)} 近点={len(near)} "
                      f"_mlat={mlat:+.3f} 四角最大 _clat={worst}  (未触发)")

        if triggered_by is None:
            print("    !! 离线重算未复现触发（位姿/相机模型与实跑不完全一致）")
            report.append(dict(frame=k, reproduced=False))
            continue

        mi, mlat, worst, nn = triggered_by
        # 真实车体位置：命中线到车体中心的最小横向距离
        mw = np.asarray(marks[mi].world, float)[:, :2]
        near = mw[np.linalg.norm(mw - p2, axis=1) < 25.0]
        lateral_to_body = float(np.min(np.abs((near - p2) @ left))) \
            if len(near) else float("nan")
        physically_on_line = lateral_to_body < BODY_HALF_WIDTH_M
        print(f"    命中 mark#{mi}: _mlat={mlat:+.3f}  "
              f"线到车体中心最近 {lateral_to_body:.3f} m  "
              f"(半宽 {BODY_HALF_WIDTH_M}) -> "
              f"{'真实压线' if physically_on_line else '尚未压到车身'}")
        report.append(dict(frame=k, reproduced=True, mark=mi, mlat=mlat,
                           worst_clat=worst, lateral_to_body=lateral_to_body,
                           physically_on_line=physically_on_line))

    return dict(hits=len(hits), report=report)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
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

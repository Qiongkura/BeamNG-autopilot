# -*- coding: utf-8 -*-
"""残差协议 C：到局部漆带中心线 / 按线宽归一化的只读测量。

预注册：``docs/T16_RESIDUAL_C_PREREG_20261112.md``。本工具不定义通过门，
不重导出、不写池、不改默认门禁；只输出现有 1080 帧的 C 测量分布。

用法::

    python scripts/m5_residual_c_centerline.py --all
    python scripts/m5_residual_c_centerline.py --site S1 --cell noon_clear
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(ROOT / "scripts"))
import m5_proving_export as X  # noqa: E402
import m5_residual_protocol_compare as R  # noqa: E402
from m5_proving_capture import P_CELLS, TODS, WEATHERS  # noqa: E402

DIAG_DIR = ROOT / "logs" / "m5_seg" / "proving_diagnostics"
MATRIX_SITES = ("S1", "S2", "S3", "P")
SCHEMA = "proving_residual_c_centerline_v1"
LOCAL_RADIUS_PX = 40.0
LOCAL_RADIUS_FALLBACK_PX = 80.0
LOCAL_MIN_PIXELS = 20
CHECK_MIN_M = 5.0
CHECK_MAX_M = 25.0


def matrix_cells() -> dict[str, tuple[str, ...]]:
    full = tuple(f"{tod}_{weather}" for tod in TODS for weather in WEATHERS)
    return {site: (P_CELLS if site == "P" else full) for site in MATRIX_SITES}


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _quantiles(values) -> dict:
    arr = np.asarray([v for v in values if np.isfinite(v)], float)
    if not arr.size:
        return {"n": 0, "med": None, "p90": None, "max": None}
    return {
        "n": int(arr.size),
        "med": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(np.max(arr)),
    }


def measure_point(paint_pts: np.ndarray, qx: float, qy: float,
                  depth: float, fx: float) -> dict:
    """单点 C 测量；paint_pts 为 (N,2) 的 (x,y) 像素坐标。"""
    if not len(paint_pts):
        return {"status": "unknown", "reason": "no_paint"}
    d2 = np.sum((paint_pts - np.array([qx, qy], float)) ** 2, axis=1)
    i0 = int(np.argmin(d2))
    p0 = paint_pts[i0]
    dmin_px = float(math.sqrt(float(d2[i0])))
    if dmin_px > LOCAL_RADIUS_FALLBACK_PX:
        return {"status": "unknown", "reason": "paint_too_far",
                "dmin_px": dmin_px}
    local = paint_pts[d2 <= LOCAL_RADIUS_PX ** 2]
    if len(local) < LOCAL_MIN_PIXELS:
        local = paint_pts[d2 <= LOCAL_RADIUS_FALLBACK_PX ** 2]
    if len(local) < LOCAL_MIN_PIXELS:
        return {"status": "unknown", "reason": "too_few_local_paint",
                "dmin_px": dmin_px, "n_local": int(len(local))}
    mean = local.mean(axis=0)
    centered = local - mean
    cov = centered.T @ centered / max(1, len(local) - 1)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    t = vecs[:, order[0]]
    n = np.array([-t[1], t[0]])
    proj_n = centered @ n
    width_px = float(np.percentile(proj_n, 95) - np.percentile(proj_n, 5))
    half_width_px = max(width_px / 2.0, 0.5)
    d_center_px = float(abs((np.array([qx, qy], float) - mean) @ n))
    return {
        "status": "measured",
        "dmin_px": dmin_px,
        "d_center_px": d_center_px,
        "d_center_m": d_center_px * float(depth) / float(fx),
        "dmin_m": dmin_px * float(depth) / float(fx),
        "width_px": width_px,
        "half_width_px": half_width_px,
        "norm": d_center_px / half_width_px,
        "inside_paint": bool(d_center_px <= half_width_px),
        "n_local": int(len(local)),
    }


def _role_metrics(points: list[dict]) -> dict:
    meas = [p for p in points if p.get("status") == "measured"]
    if not meas:
        return {"status": "unknown", "n_points": len(points),
                "n_measured": 0, "n_unknown": len(points)}
    def vals(key):
        return [float(p[key]) for p in meas if p.get(key) is not None]
    return {
        "status": "measured" if len(meas) == len(points) else "partial",
        "n_points": len(points), "n_measured": len(meas),
        "n_unknown": len(points) - len(meas),
        "d_center_px": _quantiles(vals("d_center_px")),
        "d_center_m": _quantiles(vals("d_center_m")),
        "dmin_px": _quantiles(vals("dmin_px")),
        "dmin_m": _quantiles(vals("dmin_m")),
        "norm": _quantiles(vals("norm")),
        "width_px": _quantiles(vals("width_px")),
        "center_minus_dmin_px": _quantiles(
            [p["d_center_px"] - p["dmin_px"] for p in meas]),
        "inside_paint_ratio": (
            sum(1 for p in meas if p.get("inside_paint")) / len(meas)),
    }


def measure_frame(rgb, cam, pos, heading, geom) -> tuple[dict, list[dict]]:
    paint = X.paint_mask(np.asarray(rgb, np.uint8))
    ys, xs = np.nonzero(paint)
    paint_pts = (np.column_stack([xs, ys]).astype(float)
                 if len(xs) else np.zeros((0, 2), float))
    by_role = {"left": [], "right": []}
    flat = []
    pos2 = np.asarray(pos, float)[:2]
    fx = float(cam.fx)
    for g in geom:
        role = str(g.get("role"))
        if role not in by_role:
            continue
        for pt in g.get("truth_points") or []:
            world = np.asarray(pt["world"], float)
            depth = float(np.linalg.norm(world[:2] - pos2))
            if not (CHECK_MIN_M <= depth <= CHECK_MAX_M):
                continue
            u, v, ok = cam.project([world], pos, heading)
            if not ok[0] or not np.isfinite(u[0]):
                continue
            uu, vv = float(u[0]), float(v[0])
            if not (0 <= uu < cam.width and 0 <= vv < cam.height):
                continue
            m = measure_point(paint_pts, uu, vv, depth, fx)
            m["role"] = role
            m["depth_m"] = depth
            by_role[role].append(m)
            flat.append(m)
    return ({role: _role_metrics(pts) for role, pts in by_role.items()},
            flat)


def verify_cell(site: str, cell: str) -> dict:
    loaded = R._load_cell(site, cell)
    frame_recs = []
    points = []
    errors = []
    for fp in loaded["frames"]:
        try:
            with np.load(fp, allow_pickle=True) as z:
                rgb = np.asarray(z["frame"], np.uint8)
                cam = z["cam"][0]
                pos = np.asarray(z["pos"], float)
                heading = float(z["heading"])
            metrics, flat = measure_frame(
                rgb, cam, pos, heading, loaded["geom"])
            for p in flat:
                p.update({"site": site, "cell": cell,
                          "tod": cell.split("_")[0],
                          "weather": cell.split("_")[-1],
                          "file": fp.name})
                points.append(p)
            frame_recs.append({"file": fp.name, "metrics": metrics})
        except Exception as exc:  # noqa: BLE001 - 记录而不掩盖
            errors.append({"file": fp.name,
                           "error": f"{type(exc).__name__}: {exc}"})
    return {
        "site": site, "cell": cell,
        "attempt": loaded["attempt"],
        "frames_dir": str(loaded["frames_dir"]),
        "source_binding_status": loaded["source_binding_status"],
        "frame_manifest_reverification":
            loaded["frame_manifest_reverification"],
        "errors": errors,
        "frames": frame_recs,
        "points": points,
    }


def _summary_for(points: list[dict]) -> dict:
    out = {}
    for role in ("left", "right"):
        pts = [p for p in points if p.get("role") == role]
        meas = [p for p in pts if p.get("status") == "measured"]
        out[role] = {
            "n_points": len(pts),
            "n_measured": len(meas),
            "n_unknown": len(pts) - len(meas),
            "d_center_px": _quantiles(
                [p["d_center_px"] for p in meas]),
            "d_center_m": _quantiles(
                [p["d_center_m"] for p in meas]),
            "dmin_px": _quantiles([p["dmin_px"] for p in meas]),
            "dmin_m": _quantiles([p["dmin_m"] for p in meas]),
            "norm": _quantiles([p["norm"] for p in meas]),
            "width_px": _quantiles([p["width_px"] for p in meas]),
            "inside_paint_ratio": (
                sum(1 for p in meas if p.get("inside_paint")) / len(meas)
                if meas else None),
            "center_minus_dmin_px": _quantiles(
                [p["d_center_px"] - p["dmin_px"] for p in meas]),
        }
    return out


def summarize(cells: list[dict]) -> dict:
    points = [p for c in cells for p in c.get("points") or []]
    by_weather = {w: [] for w in WEATHERS}
    by_tod = {t: [] for t in TODS}
    by_site = {s: [] for s in MATRIX_SITES}
    by_cell = {}
    for p in points:
        if p.get("weather") in by_weather:
            by_weather[p["weather"]].append(p)
        if p.get("tod") in by_tod:
            by_tod[p["tod"]].append(p)
        if p.get("site") in by_site:
            by_site[p["site"]].append(p)
    for c in cells:
        by_cell[f"{c['site']}/{c['cell']}"] = _summary_for(
            c.get("points") or [])
    return {
        "n_cells": len(cells),
        "n_frames": sum(len(c.get("frames") or []) for c in cells),
        "n_points": len(points),
        "overall": _summary_for(points),
        "by_weather": {k: _summary_for(v) for k, v in by_weather.items()},
        "by_tod": {k: _summary_for(v) for k, v in by_tod.items()},
        "by_site": {k: _summary_for(v) for k, v in by_site.items()},
        "by_cell": by_cell,
        "frame_errors": sum(len(c.get("errors") or []) for c in cells),
        "cells_with_errors": sum(
            1 for c in cells if c.get("errors")),
    }


def _git_head() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
            capture_output=True, text=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _guard_out(path: Path) -> Path:
    resolved = path.resolve()
    for root in (X.POOL_DIR, X.CAP_DIR):
        try:
            resolved.relative_to(root.resolve())
        except ValueError:
            continue
        raise SystemExit(f"诊断输出不得写入证据/池目录: {resolved}")
    return resolved


def _targets(args) -> list[tuple[str, str]]:
    matrix = matrix_cells()
    if args.cell and not args.site:
        raise SystemExit("--cell 需要同时给 --site")
    if args.all:
        return [(site, cell) for site in MATRIX_SITES for cell in matrix[site]]
    if not args.site:
        raise SystemExit("需要 --all 或 --site")
    if args.cell:
        if args.cell not in matrix[args.site]:
            raise SystemExit(f"{args.site}/{args.cell} 不在预注册矩阵内")
        return [(args.site, args.cell)]
    return [(args.site, cell) for cell in matrix[args.site]]


def build_doc(cells: list[dict], targets: list[tuple[str, str]],
              *, complete: bool) -> dict:
    return {
        "schema": SCHEMA,
        "prereg": "docs/T16_RESIDUAL_C_PREREG_20261112.md",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_head": _git_head(),
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()).hexdigest(),
        "command": " ".join(sys.argv),
        "scope": "offline_read_only_no_gate_no_pool_write",
        "complete": complete,
        "progress": {"done": len(cells), "total": len(targets)},
        "summary": summarize(cells),
        "cells": cells,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site", choices=MATRIX_SITES)
    ap.add_argument("--cell")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    targets = _targets(args)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    if args.out:
        out = _guard_out(Path(args.out))
        out.parent.mkdir(parents=True, exist_ok=True)
    else:
        fd, name = tempfile.mkstemp(
            prefix="c_centerline_residual_", suffix=".json",
            dir=str(DIAG_DIR))
        os.close(fd)
        out = Path(name)

    cells = []
    for index, (site, cell) in enumerate(targets, 1):
        print(f"[c] {site}/{cell} ({index}/{len(targets)}) ...", flush=True)
        try:
            cells.append(verify_cell(site, cell))
        except Exception as exc:  # noqa: BLE001
            cells.append({
                "site": site, "cell": cell, "attempt": None,
                "frames": [], "points": [],
                "errors": [{"file": None,
                            "error": f"{type(exc).__name__}: {exc}"}]})
        out.write_text(
            json.dumps(_json_safe(build_doc(cells, targets, complete=False)),
                       ensure_ascii=False, indent=1),
            encoding="utf-8")
        last = cells[-1]
        print(f"  -> frames={len(last.get('frames') or [])} "
              f"errors={len(last.get('errors') or [])}", flush=True)

    doc = build_doc(cells, targets, complete=True)
    if doc["summary"]["cells_with_errors"]:
        doc["complete"] = False
    out.write_text(json.dumps(_json_safe(doc), ensure_ascii=False, indent=1),
                   encoding="utf-8")
    s = doc["summary"]
    left = s["overall"]["left"]
    print(f"[c] -> {out}")
    print(f"[c] frames={s['n_frames']} points={s['n_points']} "
          f"left_measured={left['n_measured']} left_unknown={left['n_unknown']} "
          f"errors={s['frame_errors']}")
    return 2 if s["cells_with_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

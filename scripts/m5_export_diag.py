# -*- coding: utf-8 -*-
"""导出拒绝诊断（只读，产物绝不进训练池）。

对每个采集格的帧逐帧跑 ``label_and_gate_frame``，把拒绝原因拆到
**深度分层**：远场（>10m）线宽不足 2px，近场（<10m）才可核对。整帧
一个 p90 会把两种物理情形混在一起，看不出根因。

产物写到 ``logs/m5_seg/proving_diag/<site>/<cell>.json``，与
``proving_pool`` 完全隔离（预注册：诊断输出不进训练池）。

用法::

    python scripts/m5_export_diag.py --site S3 --cell noon_clear
    python scripts/m5_export_diag.py --all
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import m5_proving_export as X  # noqa: E402

DIAG_DIR = ROOT / "logs" / "m5_seg" / "proving_diag"

#: 深度分层（近场可核对 / 中距 / 远场线宽不足）
DEPTH_BANDS = ((2.0, 10.0), (10.0, 18.0), (18.0, 25.0))


def _band(depth: float) -> str:
    for lo, hi in DEPTH_BANDS:
        if lo <= depth < hi:
            return f"{lo:.0f}-{hi:.0f}m"
    return "out"


def diagnose_frame(rgb, cam, pos, heading, geom) -> dict:
    """单帧：逐真值点记录深度、残差、是否命中，按深度带聚合。"""
    h, w = rgb.shape[:2]
    paint = X.paint_mask(rgb)
    ys, xs = np.nonzero(paint)
    paint_pts = (np.column_stack([xs, ys]).astype(float) if len(xs)
                 else np.zeros((0, 2), float))
    fx = float(cam.fx)
    pos2 = np.asarray(pos, float)[:2]

    rec: dict = {"paint_px": int(len(xs)),
                 "paint_frac": round(float(len(xs)) / (h * w), 5),
                 "bands": {}, "roles": {}}
    for g in geom:
        role = g["role"]
        pts = []
        for pt in g["truth_points"]:
            world = np.asarray(pt["world"], float)
            depth = float(np.linalg.norm(world[:2] - pos2))
            if not (X.CHECK_MIN_M <= depth <= X.CHECK_MAX_M):
                continue
            u, v, ok = X._project(cam, pos, heading, [world])
            if not ok[0] or not np.isfinite(u[0]):
                continue
            uu, vv = float(u[0]), float(v[0])
            if not (0 <= uu < w and 0 <= vv < h):
                continue
            if paint_pts.size:
                dmin = float(np.hypot(paint_pts[:, 0] - uu,
                                      paint_pts[:, 1] - vv).min())
            else:
                dmin = float("inf")
            pts.append({"depth": depth, "res_px": dmin,
                        "res_m": dmin * depth / fx,
                        "hit": dmin <= X.RADIUS_PX,
                        "u": uu, "v": vv})
        bands: dict = {}
        for lo, hi in DEPTH_BANDS:
            sel = [p for p in pts if lo <= p["depth"] < hi]
            if not sel:
                continue
            res_m = [p["res_m"] for p in sel if np.isfinite(p["res_m"])]
            bands[f"{lo:.0f}-{hi:.0f}m"] = {
                "n": len(sel),
                "hit_ratio": round(sum(p["hit"] for p in sel) / len(sel), 3),
                "res_m_med": (round(float(np.median(res_m)), 4)
                              if res_m else None),
                "res_m_max": (round(float(np.max(res_m)), 4)
                              if res_m else None),
                "res_px_med": round(float(np.median(
                    [p["res_px"] for p in sel if np.isfinite(p["res_px"])]
                    or [0.0])), 2),
            }
        rec["bands"][role] = bands
        rec["roles"][role] = {"n_points": len(pts)}

    # 组件层：厚度/跨度按深度分层（近场宽、远场窄，整组件 p90 会失真）
    assign = X._assign_paint_components(paint, cam, pos, heading, geom)
    comps: dict = {}
    for role in ("left", "right"):
        cs = [c for c in assign["components"] if c["role"] == role]
        comps[role] = {
            "n": len(cs),
            "thickness_px": [round(c["thickness_px"], 1) for c in cs],
            "span_m": [round(c["span_m"], 2) for c in cs],
            "delta_m": [c["delta_m"] for c in cs],
        }
    rec["components"] = comps
    rec["unassigned"] = assign["unassigned"]
    return rec


def diagnose_cell(site: str, cell: str, built_path: Path) -> dict:
    src = X.CAP_DIR / site / cell
    built_doc = json.loads(Path(built_path).read_text(encoding="utf-8"))
    built_lines = X.validate_built_lines(built_doc)
    geom = X.geometry_from_built(built_lines)
    frames_dir, attempt_rec = X.resolve_attempt_frames(src)
    frames = sorted(frames_dir.glob("frame_*.npz"))

    per_frame = []
    reason_hist = Counter()
    for fp in frames:
        z = np.load(fp, allow_pickle=True)
        rgb = np.asarray(z["frame"], np.uint8)
        cam = z["cam"][0]
        pos = np.asarray(z["pos"], float)
        heading = float(z["heading"])
        g = X.label_and_gate_frame(rgb, cam, pos, heading, geom)
        d = diagnose_frame(rgb, cam, pos, heading, geom)
        d["file"] = fp.name
        d["ok"] = g["ok"]
        d["reasons"] = g["reasons"]
        d["metrics"] = g["metrics"]
        per_frame.append(d)
        for r in g["reasons"]:
            reason_hist[r.split("=")[0].split("(")[0]] += 1

    # 聚合各深度带
    agg: dict = {}
    for role in ("left", "right"):
        agg[role] = {}
        for lo, hi in DEPTH_BANDS:
            key = f"{lo:.0f}-{hi:.0f}m"
            band_rows = [f["bands"][role][key] for f in per_frame
                         if role in f["bands"] and key in f["bands"][role]]
            if not band_rows:
                continue
            agg[role][key] = {
                "frames": len(band_rows),
                "hit_ratio_med": round(float(np.median(
                    [b["hit_ratio"] for b in band_rows])), 3),
                "res_m_med_med": round(float(np.median(
                    [b["res_m_med"] for b in band_rows
                     if b["res_m_med"] is not None] or [0.0])), 4),
                "res_px_med_med": round(float(np.median(
                    [b["res_px_med"] for b in band_rows])), 2),
            }
    return {"site": site, "cell": cell,
            "frames_dir": str(frames_dir),
            "attempt_status": (attempt_rec or {}).get("status"),
            "n_frames": len(frames),
            "kept": sum(1 for f in per_frame if f["ok"]),
            "reason_hist": dict(reason_hist),
            "bands_agg": agg,
            "paint_px_med": round(float(np.median(
                [f["paint_px"] for f in per_frame] or [0])), 0),
            "frames": per_frame}


def _built_for(site: str, cell: str) -> Path:
    """找该格的 built 记录；没有就借用同站点任一格的（几何同规格）。"""
    src = X.CAP_DIR / site / cell
    cands = sorted(src.glob("attempt_*/probe.built.json"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    if cands:
        return cands[0]
    legacy = src / "probe.built.json"
    if legacy.is_file():
        return legacy
    for other in sorted((X.CAP_DIR / site).glob("*/attempt_*/probe.built.json")):
        return other
    raise SystemExit(f"{site}/{cell} 找不到 probe.built.json")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site", choices=("S1", "S2", "S3", "P"))
    ap.add_argument("--cell")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--built", default=None)
    args = ap.parse_args()

    if args.all:
        targets = [(s.name, c.name)
                   for s in sorted(X.CAP_DIR.iterdir()) if s.is_dir()
                   for c in sorted(s.iterdir())
                   if c.is_dir() and (c / "capture.json").is_file()]
    elif args.site and args.cell:
        targets = [(args.site, args.cell)]
    else:
        raise SystemExit("需要 --all 或 --site/--cell")

    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for site, cell in targets:
        built = Path(args.built) if args.built else _built_for(site, cell)
        try:
            doc = diagnose_cell(site, cell, built)
        except SystemExit as exc:
            print(f"[diag] SKIP {site}/{cell}: {exc}")
            continue
        doc["built_source"] = str(built)
        dst = DIAG_DIR / site
        dst.mkdir(parents=True, exist_ok=True)
        (dst / f"{cell}.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        out.append((site, cell, doc["n_frames"], doc["kept"],
                    doc["paint_px_med"], doc["reason_hist"]))
        print(f"[diag] {site}/{cell}: {doc['kept']}/{doc['n_frames']} kept, "
              f"paint_px_med={doc['paint_px_med']:.0f}")
        for role in ("left", "right"):
            for band, v in doc["bands_agg"].get(role, {}).items():
                print(f"    {role:5s} {band:7s} frames={v['frames']:3d} "
                      f"hit={v['hit_ratio_med']:.2f} "
                      f"res_m_med={v['res_m_med_med']:.4f} "
                      f"res_px_med={v['res_px_med_med']:.1f}")
    print(f"\n[diag] -> {DIAG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

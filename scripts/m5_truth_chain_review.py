# -*- coding: utf-8 -*-
"""真值链复核 Stage 4a（只读）：冻结 Stage 3p 相机下的渲染漆线偏移、
跨度、C 中心线残差与 R-5 分类。

预注册：``docs/T16_TRUTH_CHAIN_STAGE4A_PREREG_20261114.md``。
只读分析：不重拟合、不改标签/门/池、不选残差协议；输出只写
``proving_diagnostics/``。

用法::

    python scripts/m5_truth_chain_review.py \
      --attempts <S1> <S2> <S3> <P> \
      --params logs/m5_seg/proving_diagnostics/calibration_stage3p_fit_20261114.json \
      --out logs/m5_seg/proving_diagnostics/truth_chain_review_20261114.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(ROOT / "scripts"))

import m5_proving_export as X  # noqa: E402
import m5_residual_c_centerline as C  # noqa: E402
import m5_proving_diag_a1 as A1  # noqa: E402
from beamng_autopilot.vision.projection import CameraModel  # noqa: E402

SPEC = importlib.util.spec_from_file_location(
    "fit_mod", str(ROOT / "scripts" / "m5_calibration_multiview_fit.py"))
f = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(f)

SCHEMA = "truth_chain_review_v1"
BANDS = (("near", 0.0, 10.0), ("mid", 10.0, 20.0), ("far", 20.0, 1e9))
ARTIFACT_M = 0.5
DECLARED_SPAN_M = 3.6


def load_frozen_params(path: Path) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    params = doc["full_fit"]["params"]
    if not params:
        raise SystemExit(f"参数 JSON 缺 full_fit.params: {path}")
    return params


class FrozenCam:
    """a1.scan_line_offsets 需要的 .project(pts, pos, heading) 适配器。

    pos/heading 已绑定在 rec 里；投影走标定工程自己的
    ``project(rec, view, params, pts)``（含 gz_off/cam_dx_off）。
    """

    def __init__(self, fitmod, rec, view, params):
        self._fit = fitmod
        self._rec = rec
        self._view = view
        self._params = params

    def project(self, pts, pos, heading):
        return self._fit.project(self._rec, self._view, self._params, pts)


def band_of(depth: float) -> str:
    for name, lo, hi in BANDS:
        if lo <= depth < hi:
            return name
    return "far"


def review_attempt(att: Path, params: dict, records: dict,
                   artifacts: list, c_rows: list) -> dict:
    manifest = json.loads((att / "attempt_manifest.json").read_text(
        encoding="utf-8"))
    site = str(manifest.get("site") or "unknown")
    built = json.loads((att / "probe.built.json").read_text(
        encoding="utf-8"))
    lines = {str(ln["role"]): ln for ln in built.get("lines", [])
             if str(ln.get("role")) in ("left", "right")}
    frames = sorted((att / "probe.frames").glob("frame_*.npz"))
    per_line = {role: [] for role in lines}
    span_by_pose = []
    n_frames = 0
    for fp in frames:
        with np.load(fp, allow_pickle=True) as z:
            rgb = np.asarray(z["frame"], np.uint8)
            rec = {
                "pos": np.asarray(z["pos"], float),
                "heading": float(z["heading"]),
                "role": str(z["role"]),
                "mount_offset": np.asarray(z["mount_offset"], float),
                "mount_fwd": np.asarray(z["mount_fwd"], float),
                "mount_up": np.asarray(z["mount_up"], float),
                "fov_deg": float(z["fov_deg"]),
            }
        view = f.declared_view(rec)
        cam = FrozenCam(f, rec, view, params)
        paint = X.paint_mask(rgb)
        ys, xs = np.nonzero(paint)
        paint_pts = (np.column_stack([xs, ys]).astype(float)
                     if len(xs) else np.zeros((0, 2), float))
        scans = {}
        for role, ln in lines.items():
            scans[role] = A1.scan_line_offsets(
                cam, rec["pos"], rec["heading"], rgb.shape,
                ln["nodes"], paint_pts)
        n_frames += 1
        for role, nodes in scans.items():
            for node in nodes:
                if node["offset_m"] is None:
                    continue
                rec_row = dict(site=site, line=role, frame=fp.name,
                               depth=node["depth_m"],
                               offset=node["offset_m"],
                               dist_px=node["dist_px"])
                records[site].append(rec_row)
                per_line[role].append(rec_row)
                if abs(node["offset_m"]) > ARTIFACT_M:
                    artifacts.append(rec_row)
        # 跨度：左右线节点链同一站点序号配对（同 s 序列生成）
        lo = scans.get("left") or []
        ro = scans.get("right") or []
        for i, (lnode, rnode) in enumerate(zip(lo, ro)):
            if lnode["offset_m"] is None or rnode["offset_m"] is None:
                continue
            if abs(lnode["depth_m"] - rnode["depth_m"]) > 0.5:
                continue
            span_by_pose.append(dict(
                site=site, frame=fp.name, idx=i,
                depth=lnode["depth_m"],
                span_offset=lnode["offset_m"] - rnode["offset_m"]))
        # C 残差（只记录）
        cam_cm = CameraModel(rec["mount_offset"], rec["mount_fwd"],
                             rec["mount_up"], rec["fov_deg"],
                             rgb.shape[1], rgb.shape[0])
        try:
            c_metrics, c_flat = C.measure_frame(
                rgb, cam_cm, rec["pos"], rec["heading"],
                built.get("lines", []))
        except Exception as exc:  # noqa: BLE001 - 逐帧记录不掩盖
            c_rows.append(dict(site=site, frame=fp.name,
                               error=f"{type(exc).__name__}: {exc}"))
            continue
        for pt in c_flat:
            if pt.get("status") == "measured":
                c_rows.append(dict(
                    site=site, frame=fp.name, role=pt.get("role"),
                    depth=pt.get("depth_m"),
                    d_center_m=pt.get("d_center_m"),
                    norm=pt.get("norm"),
                    inside_paint=pt.get("inside_paint")))
    return dict(site=site, n_frames=n_frames, per_line=per_line,
                span=span_by_pose)


def agg_stats(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "median": None, "max": None,
                "signed_median": None}
    arr = np.abs(np.asarray(vals, float))
    signed = np.asarray(vals, float)
    return {"n": int(len(arr)),
            "median": float(np.median(arr)),
            "max": float(np.max(arr)),
            "signed_median": float(np.median(signed))}


def classify_r5(site_stats: dict) -> dict:
    medians = [v["median"] for v in site_stats.values()]
    maxima = [v["max"] for v in site_stats.values()]
    if any(m is None for m in medians) or len(medians) < 4:
        return {"class": "insufficient", "medians": medians,
                "maxima": maxima}
    if all(m <= 0.05 for m in medians) and all(m <= 0.15 for m in maxima):
        cls = "camera_explained"
    elif (all(0.05 < m <= 0.20 for m in medians)
          and len(set(np.sign(medians))) == 1
          and (max(medians) - min(medians)) <= 0.05
          and all(m <= 0.30 for m in maxima)):
        cls = "constant_placement_offset"
    else:
        cls = "unexplained"
    return {"class": cls, "medians": medians, "maxima": maxima}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--attempts", nargs="+", type=Path, required=True)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    params = load_frozen_params(args.params)
    records: dict[str, list] = {s: [] for s in
                                ("S1", "S2", "S3", "P")}
    artifacts: list = []
    c_rows: list = []
    attempts = {}
    for att in args.attempts:
        info = review_attempt(att, params, records, artifacts, c_rows)
        attempts[str(att)] = info
        print(f"[review] {info['site']}: frames={info['n_frames']} "
              f"samples={ {r: len(v) for r, v in info['per_line'].items()} }",
              flush=True)

    lines_summary = {}
    for site, rows in records.items():
        for line in ("left", "right"):
            rows_l = [r for r in rows if r["line"] == line]
            clean = [r["offset"] for r in rows_l
                     if abs(r["offset"]) <= ARTIFACT_M]
            entry = {"overall": agg_stats(clean), "bands": {}}
            for name, lo, hi in BANDS:
                band_vals = [r["offset"] for r in rows_l
                             if abs(r["offset"]) <= ARTIFACT_M
                             and lo <= r["depth"] < hi]
                entry["bands"][name] = agg_stats(band_vals)
            lines_summary[f"{site}/{line}"] = entry

    span_summary = {}
    for site in records:
        vals = [s["span_offset"] for att in attempts.values()
                for s in att["span"] if s["site"] == site
                and abs(s["span_offset"]) <= ARTIFACT_M]
        span_summary[site] = agg_stats(vals)

    right_stats = {}
    for site in records:
        rows_r = [r for r in records[site] if r["line"] == "right"
                  and abs(r["offset"]) <= ARTIFACT_M]
        right_stats[site] = agg_stats([r["offset"] for r in rows_r])
    left_stats = {}
    for site in records:
        rows_l = [r for r in records[site] if r["line"] == "left"
                  and abs(r["offset"]) <= ARTIFACT_M]
        left_stats[site] = agg_stats([r["offset"] for r in rows_l])

    c_summary = {}
    for row in c_rows:
        if "error" in row:
            c_summary.setdefault(row["site"], {"errors": 0})["errors"] += 1
    c_measured = {}
    for row in c_rows:
        if row.get("d_center_m") is None:
            continue
        c_measured.setdefault((row["site"], row.get("role")), [])
        c_measured[(row["site"], row.get("role"))].append(row)
    c_stats = {}
    for (site, role), pts in sorted(c_measured.items()):
        dc = [p["d_center_m"] for p in pts]
        inside = [p["inside_paint"] for p in pts]
        c_stats[f"{site}/{role}"] = {
            "n": len(dc),
            "d_center_median_m": float(np.median(np.abs(dc))),
            "d_center_max_m": float(np.max(np.abs(dc))),
            "inside_paint_rate": float(np.mean(inside)),
        }

    signed_line_summary = {}
    for site, rows in records.items():
        for line in ("left", "right"):
            vals = [r["offset"] for r in rows if r["line"] == line
                    and abs(r["offset"]) <= ARTIFACT_M]
            signed_line_summary[f"{site}/{line}"] = agg_stats(vals)

    r5 = classify_r5(right_stats)
    left_cls = classify_r5(left_stats)
    doc = {
        "schema": SCHEMA,
        "prereg": "docs/T16_TRUTH_CHAIN_STAGE4A_PREREG_20261114.md",
        "params_source": str(args.params),
        "frozen_params": params,
        "attempts": {k: {"site": v["site"], "n_frames": v["n_frames"]}
                     for k, v in attempts.items()},
        "lines": lines_summary,
        "lines_signed": signed_line_summary,
        "span": {"declared_m": DECLARED_SPAN_M, "by_site": span_summary},
        "artifacts": {"threshold_m": ARTIFACT_M, "n": len(artifacts),
                      "rows": artifacts},
        "c_centerline": {"note": "只记录不立门（自证风险）",
                         "errors": c_summary, "by_site_role": c_stats},
        "r5_right": r5,
        "r5_left": left_cls,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    print(f"[review] -> {args.out}", flush=True)
    print(json.dumps({
        "r5_right": r5,
        "r5_left": left_cls,
        "span": span_summary,
        "artifacts_n": len(artifacts),
        "c_by_site_role": {k: {"n": v["n"],
                               "med": round(v["d_center_median_m"], 4),
                               "inside": round(v["inside_paint_rate"], 3)}
                           for k, v in c_stats.items()},
    }, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()

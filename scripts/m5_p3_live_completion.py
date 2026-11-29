# -*- coding: utf-8 -*-
"""P3 live 同条件雨雾重采 pilot：编排 + 只读重算。

预注册：``docs/T16_P3_LIVE_COMPLETION_PREREG_20261112.md``。

不写 ``proving_capture`` / ``proving_pool``，不改 ``capture.json``，
不重导出、不训练/评测/晋级。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import m5_p2_live_check as L  # noqa: E402
import m5_p3_failure_classify as P3  # noqa: E402
import m5_proving_export as X  # noqa: E402

DIAG_DIR = ROOT / "logs" / "m5_seg" / "proving_diagnostics"
OUT_DIR = DIAG_DIR / "p3_live_completion_20261112"
SCHEMA = "proving_p3_live_completion_v1"
CELLS = (
    ("S1", "noon_fog"), ("S2", "noon_fog"), ("S3", "noon_fog"),
    ("S1", "noon_rain"), ("S2", "noon_rain"), ("S3", "noon_rain"),
)
FOG_CELLS = CELLS[:3]
RAIN_CELLS = CELLS[3:]
EXPECTED_FRAMES = 27
RAIN_EXISTING_KEPT = 68
RAIN_TOL = 7


def _existing_kept(site: str, cell: str) -> int | None:
    path = ROOT / "logs" / "m5_seg" / "proving_pool" / site / cell / "manifest.json"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return int(doc["kept"])
    except (OSError, ValueError, TypeError, KeyError):
        return None


def analyze_cell(rec: dict) -> dict:
    """对一格诊断帧跑当前导出器门禁；只读。"""
    frames_dir = Path(rec["frames_dir"])
    built_path = frames_dir.parent / "probe.built.json"
    built_doc = json.loads(built_path.read_text(encoding="utf-8"))
    lines = X.validate_built_lines(built_doc)
    geom = X.geometry_from_built(lines)
    frames = []
    for fp in sorted(frames_dir.glob("frame_*.npz")):
        with np.load(fp, allow_pickle=True) as z:
            rgb = np.asarray(z["frame"], np.uint8)
            cam = z["cam"][0]
            pos = np.asarray(z["pos"], float)
            heading = float(z["heading"])
        g = X.label_and_gate_frame(rgb, cam, pos, heading, geom)
        reasons = list(g.get("reasons") or [])
        cls = P3.classify_rejected(reasons, g.get("metrics"))
        frames.append({
            "file": fp.name, "ok": bool(g.get("ok")),
            "reasons": reasons,
            "flags": P3.reason_flags(reasons),
            "primary": cls["category"],
            "component_subcause": cls["component_subcause"],
            "metrics": g.get("metrics"),
        })
    kept = sum(1 for f in frames if f["ok"])
    rejected = len(frames) - kept
    by_primary = {}
    for f in frames:
        if not f["ok"]:
            key = f["primary"]
            by_primary[key] = by_primary.get(key, 0) + 1
    by_sub = {}
    for f in frames:
        if not f["ok"] and f.get("component_subcause"):
            key = f["component_subcause"]
            by_sub[key] = by_sub.get(key, 0) + 1
    return {
        "frames": frames, "kept": kept, "rejected": rejected,
        "n_frames": len(frames),
        "by_primary": by_primary, "by_component_subcause": by_sub,
        "built": str(built_path),
    }


def cell_status(rec: dict) -> str:
    if not rec.get("valid"):
        return "UNKNOWN"
    if int((rec.get("frame_verification") or {}).get("declared_count") or 0) \
            != EXPECTED_FRAMES:
        return "UNKNOWN"
    analysis = rec.get("analysis") or {}
    if analysis.get("n_frames") != EXPECTED_FRAMES:
        return "UNKNOWN"
    return "MEASURED"


def aggregate_verdict(cells: list[dict]) -> dict:
    fog = [c for c in cells if (c["site"], c["cell"]) in FOG_CELLS
           and c.get("cell_status") == "MEASURED"]
    rain = [c for c in cells if (c["site"], c["cell"]) in RAIN_CELLS
            and c.get("cell_status") == "MEASURED"]
    out = {}
    if len(fog) == len(FOG_CELLS):
        n = sum(c["analysis"]["kept"] for c in fog)
        out["fog"] = {
            "measured_cells": len(fog), "kept": n,
            "verdict": "FOG_STILL_ZERO" if n == 0 else "FOG_RECOVERABLE",
        }
    else:
        out["fog"] = {"measured_cells": len(fog),
                      "verdict": "UNKNOWN_INCOMPLETE"}
    if len(rain) == len(RAIN_CELLS):
        n = sum(c["analysis"]["kept"] for c in rain)
        delta = n - RAIN_EXISTING_KEPT
        if delta >= -RAIN_TOL:
            verdict = ("RAIN_REPRODUCIBLE" if delta <= RAIN_TOL
                       else "RAIN_HIGHER_YIELD")
        else:
            verdict = "RAIN_LOWER_YIELD"
        out["rain"] = {"measured_cells": len(rain), "kept": n,
                       "existing_kept": RAIN_EXISTING_KEPT,
                       "delta": delta, "verdict": verdict}
    else:
        out["rain"] = {"measured_cells": len(rain),
                       "verdict": "UNKNOWN_INCOMPLETE"}
    return out


def run(*, dry_run: bool, timeout_s: float, out_path: Path) -> int:
    out_path = L._guard_out(out_path)
    cells = []
    for index, (site, cell) in enumerate(CELLS, 1):
        out_dir = OUT_DIR / f"{site}_{cell}"
        print(f"[p3] {index}/{len(CELLS)} {site}/{cell} -> {out_dir}",
              flush=True)
        if dry_run:
            continue
        try:
            rec = L.run_live(site, cell, out_dir, "proving_lane",
                             timeout_s=timeout_s)
        except Exception as exc:  # noqa: BLE001
            rec = {"site": site, "cell": cell, "scene_type": "proving_lane",
                   "valid": False,
                   "error": f"{type(exc).__name__}: {exc}"}
        if rec.get("valid"):
            try:
                rec["analysis"] = analyze_cell(rec)
            except Exception as exc:  # noqa: BLE001
                rec["analysis_error"] = f"{type(exc).__name__}: {exc}"
        rec["cell_status"] = cell_status(rec)
        rec["existing_kept"] = _existing_kept(site, cell)
        cells.append(rec)
        print(f"  -> {rec['cell_status']} kept="
              f"{(rec.get('analysis') or {}).get('kept')}", flush=True)
        doc = {
            "schema": SCHEMA,
            "prereg": "docs/T16_P3_LIVE_COMPLETION_PREREG_20261112.md",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_head": L._git_head(),
            "script_sha256": hashlib.sha256(
                Path(__file__).read_bytes()).hexdigest(),
            "scope": "live_read_only_no_pool_write",
            "complete": False,
            "cells": cells,
        }
        L._write(out_path, doc)
        if not rec.get("cleanup", {}).get("ownership_verified"):
            print("[p3] cleanup/ownership failure: stopping batch", flush=True)
            break
    verdict = aggregate_verdict(cells)
    doc = {
        "schema": SCHEMA,
        "prereg": "docs/T16_P3_LIVE_COMPLETION_PREREG_20261112.md",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_head": L._git_head(),
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()).hexdigest(),
        "scope": "live_read_only_no_pool_write",
        "complete": bool(not dry_run and len(cells) == len(CELLS)),
        "verdict": verdict, "cells": cells,
    }
    L._write(out_path, doc)
    print(f"[p3] -> {out_path} verdict={verdict}", flush=True)
    if dry_run:
        return 0
    return 0 if doc["complete"] else 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out) if args.out else (
        DIAG_DIR / "p3_live_completion_20261112_v1.json")
    return run(dry_run=args.dry_run, timeout_s=args.timeout, out_path=out)


if __name__ == "__main__":
    raise SystemExit(main())

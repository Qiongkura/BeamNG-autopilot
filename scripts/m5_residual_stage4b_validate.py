# -*- coding: utf-8 -*-
"""Stage 4b 协议验证（只读）：在 Stage 4a 四站帧上以冻结 Stage 3p
相机 + 渲染位置参照（左 +0.1 m）重算左线米制门，并与声明相机
原口径对照。阈值不变（0.080/0.160/0.80）；只报告，不改门/池。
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

SPEC = importlib.util.spec_from_file_location(
    "fit_mod", str(ROOT / "scripts" / "m5_calibration_multiview_fit.py"))
f = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(f)

SCHEMA = "residual_stage4b_validate_v1"
DELTA_LEFT_M = 0.1
DELTA_RIGHT_M = -0.3


def load_frozen_params(path: Path) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    return doc["full_fit"]["params"]


class CamAdapter:
    """导出门需要的相机接口，投影走冻结的标定工程。"""

    def __init__(self, fitmod, rec, view, params, width, height):
        self._fit = fitmod
        self._rec = rec
        self._view = view
        self._params = params
        self.width = int(width)
        self.height = int(height)

    @property
    def fx(self) -> float:
        role = self._rec["role"]
        return float(self._params.get(
            f"fx_{role}", self._view.get("fx", 300.0)))

    def project(self, pts, pos, heading):
        return self._fit.project(self._rec, self._view, self._params, pts)


class DeclaredCamAdapter(CamAdapter):
    @property
    def fx(self) -> float:
        return float(self._view.get("fx", 300.0))

    def project(self, pts, pos, heading):
        return self._fit.project(self._rec, self._view, {}, pts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--attempts", nargs="+", type=Path, required=True)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    params = load_frozen_params(args.params)
    rows = []
    for att in args.attempts:
        site = json.loads((att / "attempt_manifest.json").read_text(
            encoding="utf-8")).get("site") or "unknown"
        built = json.loads((att / "probe.built.json").read_text(
            encoding="utf-8"))
        geom = X.geometry_from_built(
            X.validate_built_lines(built))
        frames = sorted((att / "probe.frames").glob("frame_*.npz"))
        for fp in frames:
            with np.load(fp, allow_pickle=True) as z:
                rgb = np.asarray(z["frame"], np.uint8)
                rec = dict(
                    pos=np.asarray(z["pos"], float),
                    heading=float(z["heading"]),
                    role=str(z["role"]),
                    mount_offset=np.asarray(z["mount_offset"], float),
                    mount_fwd=np.asarray(z["mount_fwd"], float),
                    mount_up=np.asarray(z["mount_up"], float),
                    fov_deg=float(z["fov_deg"]))
            view = f.declared_view(rec)
            h, w = rgb.shape[:2]
            frozen = CamAdapter(f, rec, view, params, w, h)
            declared = DeclaredCamAdapter(f, rec, view, params, w, h)
            try:
                new = X.label_and_gate_frame(
                    rgb, frozen, rec["pos"], rec["heading"], geom)
            except Exception as exc:  # noqa: BLE001
                rows.append(dict(site=site, frame=fp.name, role=rec["role"],
                                 error=f"{type(exc).__name__}: {exc}"))
                continue
            try:
                old = X.label_and_gate_frame(
                    rgb, declared, rec["pos"], rec["heading"], geom)
                old_med = old["metrics"].get("left_residual_med_m")
                old_max = old["metrics"].get("left_residual_max_m")
                old_cov = old["metrics"].get("left_coverage")
            except Exception as exc:  # noqa: BLE001
                old_med = old_max = old_cov = None
            med = new["metrics"].get("left_residual_med_m")
            mx = new["metrics"].get("left_residual_max_m")
            cov = new["metrics"].get("left_coverage")
            new_med = (med - DELTA_LEFT_M) if med is not None else None
            new_max = (mx - DELTA_LEFT_M) if mx is not None else None
            gate_ok = (cov is not None and cov >= X.LEFT_COVERAGE_MIN
                       and new_med is not None
                       and new_med <= X.LEFT_RESIDUAL_MED_MAX_M
                       and new_max is not None
                       and new_max <= X.LEFT_RESIDUAL_MAX_M)
            rows.append(dict(
                site=site, frame=fp.name, role=rec["role"],
                med_m=med, max_m=mx, coverage=cov,
                new_med_m=new_med, new_max_m=new_max, gate_ok=gate_ok,
                old_med_m=old_med, old_max_m=old_max, old_cov=old_cov,
                reasons=list(new.get("reasons") or [])))
        print(f"[validate] {site}: frames={len(frames)}", flush=True)

    ok_rows = [r for r in rows if r.get("gate_ok") is not None]
    kept = sum(1 for r in ok_rows if r["gate_ok"])
    new_meds = [r["new_med_m"] for r in ok_rows if r["new_med_m"] is not None]
    new_maxs = [r["new_max_m"] for r in ok_rows if r["new_max_m"] is not None]
    covs = [r["coverage"] for r in ok_rows if r["coverage"] is not None]
    old_meds = [r["old_med_m"] for r in ok_rows
                if r.get("old_med_m") is not None]
    old_maxs = [r["old_max_m"] for r in ok_rows
                if r.get("old_max_m") is not None]
    summary = {
        "n_frames": len(rows),
        "n_scored": len(ok_rows),
        "errors": sum(1 for r in rows if "error" in r),
        "kept": kept,
        "kept_rate": (kept / len(ok_rows)) if ok_rows else None,
        "new_med_abs_median": (float(np.median(np.abs(new_meds)))
                               if new_meds else None),
        "new_max": (float(np.max(new_maxs)) if new_maxs else None),
        "coverage_median": (float(np.median(covs)) if covs else None),
        "old_med_abs_median": (float(np.median(np.abs(old_meds)))
                               if old_meds else None),
        "old_max": (float(np.max(old_maxs)) if old_maxs else None),
    }
    by_site = {}
    for site in sorted({r["site"] for r in ok_rows}):
        rs = [r for r in ok_rows if r["site"] == site]
        k = sum(1 for r in rs if r["gate_ok"])
        by_site[site] = {"n": len(rs), "kept": k,
                         "kept_rate": k / len(rs) if rs else None}
    doc = {
        "schema": SCHEMA,
        "prereg": "docs/T16_RESIDUAL_PROTOCOL_STAGE4B_PREREG_20261114.md",
        "delta_left_m": DELTA_LEFT_M,
        "delta_right_m": DELTA_RIGHT_M,
        "frozen_params": params,
        "thresholds": {"med_m": X.LEFT_RESIDUAL_MED_MAX_M,
                       "max_m": X.LEFT_RESIDUAL_MAX_M,
                       "coverage": X.LEFT_COVERAGE_MIN},
        "summary": summary,
        "by_site": by_site,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    print(f"[validate] -> {args.out}", flush=True)
    print(json.dumps({"summary": summary, "by_site": by_site},
                     ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()

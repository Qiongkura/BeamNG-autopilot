# -*- coding: utf-8 -*-
"""P3 离线失败分类：40 格 pilot 池拒帧的门禁原因拆解。

预注册：``docs/T16_P3_OFFLINE_FAILURE_PREREG_20261112.md``。只读：
不启动 BeamNG，不重采/重导出，不读写训练池，不改门禁/阈值/模型。

用法::

    python scripts/m5_p3_failure_classify.py --all
    python scripts/m5_p3_failure_classify.py --site S1 --cell noon_clear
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
from collections import Counter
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
SCHEMA = "proving_p3_failure_classify_v1"
PRIMARY_ORDER = ("redundant", "component", "offset", "corridor",
                 "coverage", "residual", "other")
CATEGORY_ORDER = PRIMARY_ORDER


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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_path(value) -> Path | None:
    if not value:
        return None
    p = Path(str(value))
    if not p.is_absolute():
        p = ROOT / p
    return p.resolve()


def _pre_gate(reason: str) -> bool:
    return (reason == "duplicate" or reason.startswith("pose_repeat("))


def reason_category(reason: str) -> str:
    """把导出器的 reason 字符串归到冻结类别。"""
    if _pre_gate(reason):
        return "redundant"
    if "_component_span_or_missing" in reason:
        return "component"
    if "_offset=" in reason:
        return "offset"
    if reason.startswith("corridor="):
        return "corridor"
    if reason.startswith("left_coverage="):
        return "coverage"
    if reason.startswith("left_residual_"):
        return "residual"
    return "other"


def reason_flags(reasons) -> list[str]:
    cats = {reason_category(str(r)) for r in reasons or []}
    return [c for c in CATEGORY_ORDER if c in cats]


def component_subcause(metrics: dict) -> str:
    m = metrics or {}
    left = m.get("left_component") or {}
    right = m.get("right_component") or {}
    lc = int(left.get("components") or 0)
    rc = int(right.get("components") or 0)
    lk = int(left.get("kept") or 0)
    rk = int(right.get("kept") or 0)
    ls = float(left.get("span_m") or 0.0)
    rs = float(right.get("span_m") or 0.0)
    if lc + rc == 0:
        return "no_component"
    if lc == 0:
        return "left_no_component"
    if lk == 0:
        return "left_thickness"
    if ls < float(X.COMPONENT_SPAN_MIN_M):
        return "left_span_short"
    left_usable = lk > 0 and ls >= float(X.COMPONENT_SPAN_MIN_M)
    right_unusable = (rc == 0 or rk == 0
                      or rs < float(X.COMPONENT_SPAN_MIN_M))
    if left_usable and right_unusable:
        return "right_only"
    return "component_other"


def classify_rejected(reasons, metrics: dict | None = None) -> dict:
    flags = reason_flags(reasons)
    primary = next((c for c in PRIMARY_ORDER if c in flags), "other")
    sub = component_subcause(metrics or {}) if "component" in flags else None
    return {
        "category": primary,
        "flags": flags,
        "flag_count": len(flags),
        "component_subcause": sub,
    }


def _reconcile(manifest_reasons, gate_reasons, manifest_kept, gate_ok,
               metrics) -> dict:
    """返回分类与是否 mismatch；预门禁 redundant 单独处理。"""
    if any(_pre_gate(str(r)) for r in manifest_reasons or []):
        return {"category": "redundant", "flags": ["redundant"],
                "flag_count": 1, "component_subcause": None,
                "mismatch": False, "mismatch_detail": None}
    mc = {reason_category(str(r)) for r in manifest_reasons or []}
    gc = {reason_category(str(r)) for r in gate_reasons or []}
    problems = []
    if bool(manifest_kept) != bool(gate_ok):
        problems.append(
            f"kept={manifest_kept} vs gate.ok={gate_ok}")
    if gate_ok and gate_reasons:
        problems.append(f"kept frame has gate reasons={sorted(gc)}")
    if not gate_ok and mc != gc:
        problems.append(f"manifest={sorted(mc)} vs gate={sorted(gc)}")
    if problems:
        return {"category": "UNKNOWN", "flags": [], "flag_count": 0,
                "component_subcause": None, "mismatch": True,
                "mismatch_detail": "；".join(problems)}
    if gate_ok:
        return {"category": "kept", "flags": [], "flag_count": 0,
                "component_subcause": None, "mismatch": False,
                "mismatch_detail": None}
    out = classify_rejected(manifest_reasons, metrics)
    out.update({"mismatch": False, "mismatch_detail": None})
    return out


def _source_problems(manifest: dict, frames_dir: Path,
                     capture_path: Path) -> list[str]:
    problems = []
    fs = (manifest.get("frames_source") or {}).get("path")
    if _resolve_path(fs) != frames_dir.resolve():
        problems.append(f"frames_source={fs}")
    bs = (manifest.get("built_source") or {}).get("path")
    if _resolve_path(bs) != (frames_dir.parent / "probe.built.json").resolve():
        problems.append(f"built_source={bs}")
    want = (manifest.get("capture_source") or {}).get("sha256")
    if not want or want != _sha256_file(capture_path):
        problems.append("capture_source.sha256")
    return problems


def _unknown_record(frame: str, detail: str) -> dict:
    return {"file": frame, "category": "UNKNOWN", "flags": [],
            "flag_count": 0, "component_subcause": None,
            "mismatch": True, "mismatch_detail": detail}


def verify_cell(site: str, cell: str) -> dict:
    loaded = R._load_cell(site, cell)
    manifest_path = X.POOL_DIR / site / cell / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"缺池 manifest {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames = loaded["frames"]
    capture_path = X.CAP_DIR / site / cell / "capture.json"
    source_problems = _source_problems(
        manifest, loaded["frames_dir"], capture_path)

    # 池 manifest 的 kept 条目用导出后的名字，原始源帧名在 source_npz；
    # 拒帧条目仍用源帧名。分类以当前 attempt 的源帧名为主键。
    kept_recs = {}
    for f in manifest.get("frames") or []:
        src = str(f.get("source_npz") or f.get("file"))
        kept_recs[src] = f
    rej_recs = {str(r.get("file")): r for r in
                (manifest.get("rejections") or [])}
    actual = [fp.name for fp in frames]
    declared = set(kept_recs) | set(rej_recs)
    mismatch_details = list(source_problems)
    if len(actual) != 27:
        mismatch_details.append(f"actual_frames={len(actual)}")
    if len(declared) != len(actual):
        mismatch_details.append(
            f"declared={len(declared)} actual={len(actual)}")
    if set(actual) != declared:
        missing = sorted(declared - set(actual))
        extra = sorted(set(actual) - declared)
        mismatch_details.append(
            f"missing={missing[:3]} extra={extra[:3]}")

    records = []
    for fp in frames:
        name = fp.name
        if source_problems:
            rec = _unknown_record(name, "source_identity_mismatch")
            rec.update({"site": site, "cell": cell,
                        "tod": cell.split("_")[0],
                        "weather": cell.split("_")[-1]})
            records.append(rec)
            continue
        if name not in declared:
            rec = _unknown_record(name, "frame_not_in_manifest")
            rec.update({"site": site, "cell": cell,
                        "tod": cell.split("_")[0],
                        "weather": cell.split("_")[-1]})
            records.append(rec)
            continue
        if name in rej_recs:
            mrec = rej_recs[name]
            mreasons = mrec.get("reasons") or []
            mmetrics = mrec.get("metrics") or {}
        else:
            mrec = kept_recs[name]
            mreasons = []
            mmetrics = {}
        try:
            with np.load(fp, allow_pickle=True) as z:
                rgb = np.asarray(z["frame"], np.uint8)
                cam = z["cam"][0]
                pos = np.asarray(z["pos"], float)
                heading = float(z["heading"])
            gate = X.label_and_gate_frame(
                rgb, cam, pos, heading, loaded["geom"])
        except Exception as exc:  # noqa: BLE001 - 记录而不掩盖
            rec = _unknown_record(
                name, f"{type(exc).__name__}: {exc}")
            rec.update({"site": site, "cell": cell,
                        "tod": cell.split("_")[0],
                        "weather": cell.split("_")[-1]})
            records.append(rec)
            continue
        out = _reconcile(
            mreasons, gate.get("reasons") or [],
            name in kept_recs, bool(gate.get("ok")), mmetrics)
        rec = {
            "file": name, "site": site, "cell": cell,
            "tod": cell.split("_")[0], "weather": cell.split("_")[-1],
            "manifest_status": "kept" if name in kept_recs else "rejected",
            "gate_ok": bool(gate.get("ok")),
            "manifest_reasons": [str(x) for x in mreasons],
            "gate_reasons": [str(x) for x in (gate.get("reasons") or [])],
            **out,
        }
        records.append(rec)

    extra_declared = sorted(declared - set(actual))
    for name in extra_declared:
        rec = _unknown_record(name, "declared_not_on_disk")
        rec.update({"site": site, "cell": cell,
                    "tod": cell.split("_")[0],
                    "weather": cell.split("_")[-1]})
        records.append(rec)

    mismatches = [r for r in records if r.get("mismatch")]
    status = "manifest_mismatch" if mismatch_details or mismatches else "ok"
    return {
        "site": site, "cell": cell,
        "attempt": loaded["attempt"],
        "frames_dir": str(loaded["frames_dir"]),
        "manifest": str(manifest_path),
        "manifest_sha256": _sha256_file(manifest_path),
        "source_binding_status": loaded["source_binding_status"],
        "frame_manifest_reverification":
            loaded["frame_manifest_reverification"],
        "source_problems": source_problems,
        "mismatch_details": mismatch_details,
        "status": status,
        "frames": records,
    }


def _new_counters() -> dict:
    return {"total": 0, "kept": 0, "rejected": 0, "unknown": 0,
            "primary": Counter(), "flags": Counter(),
            "component_subcause": Counter()}


def _add(counter: dict, rec: dict) -> None:
    counter["total"] += 1
    if rec["category"] == "kept":
        counter["kept"] += 1
        return
    counter["rejected"] += 1
    if rec["category"] == "UNKNOWN":
        counter["unknown"] += 1
    elif rec["category"]:
        counter["primary"][rec["category"]] += 1
    for flag in rec.get("flags") or []:
        counter["flags"][flag] += 1
    if rec.get("component_subcause"):
        counter["component_subcause"][rec["component_subcause"]] += 1


def _finish(counter: dict) -> dict:
    return {
        "total": counter["total"], "kept": counter["kept"],
        "rejected": counter["rejected"], "unknown": counter["unknown"],
        "primary": dict(counter["primary"]),
        "flags": dict(counter["flags"]),
        "component_subcause": dict(counter["component_subcause"]),
    }


def summarize(cells: list[dict]) -> dict:
    frames = [f for c in cells for f in c.get("frames") or []]
    overall = _new_counters()
    by_weather = {w: _new_counters() for w in WEATHERS}
    by_tod = {t: _new_counters() for t in TODS}
    by_site = {s: _new_counters() for s in MATRIX_SITES}
    by_cell = {}
    hist = Counter()
    for rec in frames:
        _add(overall, rec)
        weather = rec.get("weather")
        tod = rec.get("tod")
        site = rec.get("site")
        if weather in by_weather:
            _add(by_weather[weather], rec)
        if tod in by_tod:
            _add(by_tod[tod], rec)
        if site in by_site:
            _add(by_site[site], rec)
        if rec["category"] not in ("kept", "UNKNOWN"):
            hist[int(rec.get("flag_count") or 0)] += 1
    for c in cells:
        key = f"{c['site']}/{c['cell']}"
        cnt = _new_counters()
        for rec in c.get("frames") or []:
            _add(cnt, rec)
        by_cell[key] = _finish(cnt)

    mismatches = [r for r in frames if r.get("mismatch")]
    mismatch_cells = sorted({f"{c['site']}/{c['cell']}" for c in cells
                             if c.get("status") != "ok"})
    return {
        "n_cells": len(cells),
        "n_frames": len(frames),
        "overall": _finish(overall),
        "by_weather": {k: _finish(v) for k, v in by_weather.items()},
        "by_tod": {k: _finish(v) for k, v in by_tod.items()},
        "by_site": {k: _finish(v) for k, v in by_site.items()},
        "by_cell": by_cell,
        "flag_count_hist": dict(sorted(hist.items())),
        "manifest_mismatch_frames": len(mismatches),
        "manifest_mismatch_cells": mismatch_cells,
        "mismatch_details": [
            {"file": r.get("file"), "site": r.get("site"),
             "cell": r.get("cell"), "detail": r.get("mismatch_detail")}
            for r in mismatches],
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
        "prereg": "docs/T16_P3_OFFLINE_FAILURE_PREREG_20261112.md",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_head": _git_head(),
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()).hexdigest(),
        "command": " ".join(sys.argv),
        "scope": "offline_read_only_no_live_no_pool_write",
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
            prefix="p3_failure_classify_", suffix=".json", dir=str(DIAG_DIR))
        os.close(fd)
        out = Path(name)

    cells = []
    for index, (site, cell) in enumerate(targets, 1):
        print(f"[p3] {site}/{cell} ({index}/{len(targets)}) ...", flush=True)
        try:
            cells.append(verify_cell(site, cell))
        except Exception as exc:  # noqa: BLE001
            cells.append({
                "site": site, "cell": cell, "attempt": None,
                "status": "error", "frames": [],
                "mismatch_details": [f"{type(exc).__name__}: {exc}"]})
        out.write_text(
            json.dumps(_json_safe(build_doc(cells, targets, complete=False)),
                       ensure_ascii=False, indent=1),
            encoding="utf-8")
        last = cells[-1]
        print(f"  -> {last['status']}", flush=True)

    doc = build_doc(cells, targets, complete=True)
    s = doc["summary"]
    if s["manifest_mismatch_cells"] or any(
            c.get("status") == "error" for c in cells):
        doc["complete"] = False
    out.write_text(json.dumps(_json_safe(doc), ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"[p3] -> {out}")
    print(f"[p3] cells={s['n_cells']} frames={s['n_frames']} "
          f"kept={s['overall']['kept']} rejected={s['overall']['rejected']} "
          f"mismatch_cells={len(s['manifest_mismatch_cells'])}")
    if s["manifest_mismatch_cells"] or any(
            c.get("status") == "error" for c in cells):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

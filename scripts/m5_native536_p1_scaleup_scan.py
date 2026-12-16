"""Read-only multi-map geometry scan for P1 scaleup route selection.

This versioned scanner reuses the frozen prescreen geometry/isolation gates
(``scripts/m5_native536_p1_prescreen.py``) but never drives, never writes
dataset frames, and saves only a fresh road-network snapshot plus a per-map
geometry report.  It opens the live game read-only, one map per process
recommended, and writes into a brand-new output directory.

The scan is used to shortlist compliant candidate roads for the P1 scaleup
Asset A / Asset B targets before explicit per-road full-route prescreen
probes.  It never modifies any registry, dataset, model or frozen artifact.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import m5_native536_p1_prescreen as ps  # noqa: E402
from m5_native536_p1_exclusion_registry import (  # noqa: E402
    load_json, map_key, rid_norm, sha256_file)

SCHEMA = "native536-p1-scaleup-scan-v1"
DEFAULT_MAPS = list(ps.DEFAULT_MAPS)


class ScanError(RuntimeError):
    """Scan input/session failure; no partial report is claimed as complete."""


def failure_counts(records: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for rec in records:
        for fail in rec.get("failures") or []:
            key = (fail.split("_below_")[0]
                   if "_below_" in fail else fail.split("_at_node")[0])
            counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def material_counts(records: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for rec in records:
        material = str(rec.get("material") or "")
        counts[material] = counts.get(material, 0) + 1
    return dict(sorted(counts.items()))


def summarize_records(map_name: str, records: list[dict]) -> dict:
    eligible = [r for r in records if r.get("geometry_ok")]
    eligible.sort(key=lambda r: (-float(r.get("polyline_length_m") or 0.0),
                                 str(r.get("road_id") or "")))
    return {
        "map": map_key(map_name),
        "roads_total": len(records),
        "roads_geometry_ok": len(eligible),
        "failure_counts": failure_counts(records),
        "material_counts": material_counts(records),
        "eligible": [dict(r) for r in eligible],
    }


def scan_map(map_name: str, args, registry: dict, out_dir: Path) -> dict:
    ex_roads, ex_positions = ps.exclusion_index(registry)
    mkey = map_key(map_name)
    ex_r = ex_roads.get(mkey, set())
    ex_p = ex_positions.get(mkey, [])
    with ps.map_session(map_name, args) as ctx:
        snap, groups, data = ps._map_common(ctx, map_name, out_dir)
        records = []
        for rid, indices in groups.items():
            records.append(ps.evaluate_road_geometry(
                map_name=mkey, rid=rid, nodes=data["nodes"],
                heights=data["heights"], indices=indices,
                trees=data["trees"], ex_roads=ex_r,
                ex_positions=ex_p,
                raw_meta=ctx["raw_meta"].get(rid)))
        summary = summarize_records(mkey, records)
        report = {
            "schema": SCHEMA,
            "mode": "geometry_scan",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "script": {"path": Path(__file__).resolve().relative_to(
                ROOT).as_posix(), "sha256": sha256_file(Path(__file__))},
            "registry": {
                "path": args.registry.resolve().relative_to(
                    ROOT).as_posix(),
                "sha256": sha256_file(args.registry.resolve())},
            "roadnet_snapshot": snap,
            "session_map": ctx["session_map"],
            "map_source": ctx["map_source"],
            "annotation": ctx["annotation"],
            "map": summary["map"],
            "roads_total": summary["roads_total"],
            "roads_geometry_ok": summary["roads_geometry_ok"],
            "failure_counts": summary["failure_counts"],
            "material_counts": summary["material_counts"],
            "eligible": summary["eligible"],
            "note": ("read-only geometry shortlist; no frames/probes written; "
                     "selected targets still require explicit full-route "
                     "prescreen probes and visual review"),
        }
        rpath = out_dir / f"scan_{mkey}_roads.json"
        if rpath.exists():
            raise ScanError(f"refusing to overwrite scan report: {rpath}")
        rpath.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                         encoding="utf-8")
        return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registry", type=Path,
                    default=ROOT / "logs/experiments/native536_p1/"
                                "exclusion_registry_v4.json")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--maps", nargs="+", default=DEFAULT_MAPS)
    ap.add_argument("--vehicle", default="etk800")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--runtime", choices=("auto", "steam", "tech"),
                    default="tech")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:                             # noqa: BLE001
        pass
    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"[scaleup-scan] refusing to overwrite: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    registry_path = args.registry.resolve()
    registry = load_json(registry_path)
    if registry.get("schema") not in (
            "native536-p1-exclusion-registry-v1",
            "native536-p1-exclusion-registry-v2"):
        raise SystemExit("[scaleup-scan] unexpected registry schema")
    maps = [map_key(m) for m in args.maps]
    if len(set(maps)) != len(maps):
        raise SystemExit(f"[scaleup-scan] duplicate maps: {maps}")
    for map_name in maps:
        print(f"[scaleup-scan] map={map_name} start", flush=True)
        try:
            report = scan_map(map_name, args, registry, out_dir)
        except Exception as exc:                  # noqa: BLE001
            err = {
                "schema": SCHEMA, "mode": "geometry_scan",
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "map": map_name, "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
            (out_dir / f"scan_{map_name}_error.json").write_text(
                json.dumps(err, ensure_ascii=False, indent=1),
                encoding="utf-8")
            print(f"[scaleup-scan] map={map_name} ERROR: {err['error']}",
                  file=sys.stderr, flush=True)
            return 2
        print(f"[scaleup-scan] map={map_name} roads={report['roads_total']} "
              f"eligible={report['roads_geometry_ok']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

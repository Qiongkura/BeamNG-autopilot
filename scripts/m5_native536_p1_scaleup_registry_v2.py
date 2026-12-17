"""Build the post-scaleup exclusion registry v6 (frozen v5 stays untouched).

The new registry starts from the byte-frozen ``exclusion_registry_v5.json``
set payloads (13,665 consumed frames across 10 sets, verified by SHA256), adds
read-only-scanned records for every frame saved by the 2026-12-16 P1 scaleup
collection and its curated exports, and records the Option-A clean Asset B
reuse manifest (208 frames = 101 Italy dark + 107 Italy right-dirt shoulder).

It deliberately does NOT freeze a new reserved target or new preregistration:
``reserved_targets`` remains ``not_configured`` and the output is intended for
read-only prescreen-v2 discovery/probing only.  The existing v5 registry,
curated/raw datasets and all previous artifacts are never modified.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import m5_native536_p1_exclusion_registry as legacy

SCHEMA_V2 = legacy.SCHEMA_V2
DEFAULT_BASE = (ROOT / "logs/experiments/native536_p1/"
                "exclusion_registry_v5.json")
EXPECTED_BASE_SHA = (
    "1b910da2a2df5f1e0df2b69b2fa3091cbbd0325b12e718cf3ba079b15e738403")
EXPECTED_BASE_UNION_FRAMES = 13665
DEFAULT_OUT = ROOT / "logs/experiments/native536_p1/exclusion_registry_v6.json"
SCALEUP_REL = Path("logs/experiments/native536_p1/scaleup_20261216")
CURATED_A_REL = Path("logs/m5_seg/curated_p1_asset_a_20261216")
CURATED_B_REL = Path("logs/m5_seg/curated_p1_asset_b_20261216")
EXPECTED_NEW_COUNTS = {
    "scaleup_asset_a_sources": 315,
    "scaleup_asset_b_sources": 327,
    "scaleup_asset_a_curated_locked": 310,
    "scaleup_asset_b_clean_reused": 208,
    "scaleup_asset_b_stopped_jungle": 81,
}
DEFAULT_REUSE_CONFIG = {
    "clean_runs": [
        ("run_b_dark_lowlight_train_italy", 101),
        ("run_b_right_dirt_shoulder_italy_45057_fwd", 55),
        ("run_b_right_dirt_shoulder_italy_45057_rev", 52),
    ],
    "stopped_runs": [
        ("run_b_dark_lowlight_jungle_49495_jungle", 81),
    ],
    "expected_clean_total": 208,
    "curated_b_rel": str(CURATED_B_REL),
}
RegistryError = legacy.RegistryError


def _load(path: Path) -> dict:
    blob = legacy.load_json(path)
    if not isinstance(blob, dict):
        raise RegistryError(f"JSON root must be an object: {path}")
    return blob


def _meta_list(meta: dict) -> list[dict]:
    rows = meta.get("frames")
    if not isinstance(rows, list):
        return []
    return [r for r in rows if isinstance(r, dict)]


def build_raw_scaleup_set(root: Path, dirs: list[Path], *,
                          role: str) -> tuple[dict, list[dict]]:
    """Hash and record every saved frame of scaleup raw map collections."""
    records = []
    dirs_out = []
    for d in dirs:
        meta_path = d / "meta.json"
        if not meta_path.is_file():
            continue
        meta = _load(meta_path)
        map_name = legacy.map_key(
            meta.get("map") or meta.get("requested_map"), d.name)
        cell_by = {
            str(c.get("cell")): c
            for c in (meta.get("cells") or []) if isinstance(c, dict)
        }
        frames = sorted(
            _meta_list(meta), key=lambda r: int(r.get("i", 0)))
        actual_files = sorted(d.glob("*/frame_*.npz"))
        seen_paths = set()
        for mrec in frames:
            cell_name = str(mrec.get("cell") or "")
            rel = mrec.get("path")
            if not rel:
                rel = f"{cell_name}/frame_{int(mrec.get('i', 0)):05d}.npz"
            path = (d / str(rel)).resolve()
            if not path.is_file():
                raise RegistryError(f"scaleup raw frame missing: {path}")
            seen_paths.add(path)
            insp = legacy.inspect_frame(path, root)
            cell = cell_by.get(cell_name) or {}
            rid_raw = (mrec.get("road_id_target")
                       or mrec.get("road_id_live"))
            rid = legacy.rid_norm(rid_raw)
            rec = legacy._blank_record(
                path, root, insp, map_name=map_name, road_id=rid,
                pos=mrec.get("pos"), heading=mrec.get("heading"),
                timestamp=mrec.get("t_wall"), cls=cell_name)
            rec.update({
                "dir": legacy.rel_posix(d, root),
                "meta_present": True,
                "meta_sha256": legacy.sha256_file(meta_path),
                "pos_source": ("meta.frames.pos"
                               if rec.get("pos") is not None else None),
                "road_id_source": (
                    "meta.frames.road_id_target"
                    if legacy.rid_norm(mrec.get("road_id_target"))
                    else "meta.frames.road_id_live"
                    if rid else None),
                "asset": cell.get("asset"),
                "stratum": cell.get("stratum"),
                "target_id": cell.get("registry_target_id"),
                "cell": cell_name,
                "source_frame_index": int(mrec.get("i", 0)),
                "requested_drive_in_lane":
                    (cell.get("requested") or {}).get("drive_in_lane"),
                "collection_status": cell.get("status"),
            })
            records.append(rec)
        actual_resolved = {p.resolve() for p in actual_files}
        if actual_resolved != seen_paths:
            raise RegistryError(
                f"{d}: raw frame files {len(actual_resolved)} != meta "
                f"frame records {len(seen_paths)}")
        dirs_out.append({
            "dir": legacy.rel_posix(d, root),
            "frames": len(frames),
            "map": map_name,
            "meta_sha256": legacy.sha256_file(meta_path),
            "cells": [str(c.get("cell")) for c in (meta.get("cells") or [])
                      if isinstance(c, dict)],
        })
    return legacy._set_summary(
        records, role=role, extra={"dirs": dirs_out}), dirs_out


def build_curated_scaleup_set(root: Path, dirs: list[Path], *,
                              role: str) -> tuple[dict, list[dict]]:
    """Hash and record curated exported frames from metadata-only directories."""
    records = []
    runs_out = []
    for run in dirs:
        meta_path = run / "meta.json"
        if not meta_path.is_file():
            continue
        meta = _load(meta_path)
        map_name = legacy.map_key(
            meta.get("map_name") or meta.get("requested_map"), run.name)
        rid = legacy.rid_norm(meta.get("road_id"))
        frames = sorted(
            _meta_list(meta), key=lambda r: int(
                r.get("frame_id", r.get("i", 0))))
        actual_files = sorted(run.glob("frame_*.npz"))
        if len(actual_files) != len(frames):
            raise RegistryError(
                f"{run}: curated frame files {len(actual_files)} != meta "
                f"frame records {len(frames)}")
        ann_path = run / "annotation.json"
        ann_sha = (legacy.sha256_file(ann_path)
                   if ann_path.is_file() else None)
        for mrec in frames:
            fid = int(mrec.get("frame_id", mrec.get("i", 0)))
            path = run / f"frame_{fid:05d}.npz"
            if not path.is_file():
                raise RegistryError(f"curated frame missing: {path}")
            insp = legacy.inspect_frame(path, root)
            rec = legacy._blank_record(
                path, root, insp, map_name=map_name, road_id=rid,
                pos=mrec.get("pos"), heading=mrec.get("heading"),
                timestamp=mrec.get("t_wall"),
                cls=meta.get("stratum") or mrec.get("class"))
            rec.update({
                "dir": legacy.rel_posix(run, root),
                "meta_present": True,
                "meta_sha256": legacy.sha256_file(meta_path),
                "annotation_sha256": ann_sha,
                "pos_source": ("meta.frames.pos"
                               if rec.get("pos") is not None else None),
                "road_id_source": "meta.road_id" if rid else None,
                "asset": meta.get("asset"),
                "asset_role": meta.get("asset_role"),
                "target_id": meta.get("target_id"),
                "stratum": meta.get("stratum"),
                "cell": meta.get("cell"),
                "frame_id": fid,
                "source_frame_index": mrec.get("source_frame_index"),
                "source_path": mrec.get("source_path"),
                "source_file_sha256": mrec.get("source_file_sha256"),
            })
            records.append(rec)
        runs_out.append({
            "run": run.name,
            "dir": legacy.rel_posix(run, root),
            "frames": len(frames),
            "map": map_name,
            "road_id": rid,
            "asset": meta.get("asset"),
            "target_id": meta.get("target_id"),
            "stratum": meta.get("stratum"),
            "meta_sha256": legacy.sha256_file(meta_path),
            "annotation_sha256": ann_sha,
        })
    return legacy._set_summary(
        records, role=role, extra={"runs": runs_out}), runs_out


def _run_manifest_entry(root: Path, run_dir: Path, expected: int | None,
                        *, stopped: bool) -> dict:
    meta_path = run_dir / "meta.json"
    if not meta_path.is_file():
        raise RegistryError(f"curated Asset B run missing meta: {run_dir}")
    meta = _load(meta_path)
    actual = len(sorted(run_dir.glob("frame_*.npz")))
    if expected is not None and actual != int(expected):
        raise RegistryError(
            f"{run_dir.name}: frame_count {actual} != expected {expected}")
    ann_path = run_dir / "annotation.json"
    return {
        "run": run_dir.name,
        "dir": legacy.rel_posix(run_dir, root),
        "frames": actual,
        "expected_frames": (None if expected is None else int(expected)),
        "asset": meta.get("asset"),
        "target_id": meta.get("target_id"),
        "stratum": meta.get("stratum"),
        "map_name": meta.get("map_name"),
        "road_id": legacy.rid_norm(meta.get("road_id")),
        "meta_sha256": legacy.sha256_file(meta_path),
        "annotation_sha256": (
            legacy.sha256_file(ann_path) if ann_path.is_file() else None),
        "source_collection": meta.get("source_collection"),
        "usage_policy": meta.get("usage_policy"),
        "stop_loss": bool(stopped),
        "not_for_training": bool(stopped),
        "used_in_reuse": not bool(stopped),
        "status": ("STOP_LOSS_NOT_FOR_TRAINING" if stopped
                   else "clean_reuse_candidate"),
    }


def build_reuse_manifest(root: Path, config: dict | None = None) -> dict:
    """Record the clean 208 Asset B reuse plan and excluded stop-loss run."""
    cfg = dict(DEFAULT_REUSE_CONFIG)
    if config:
        cfg.update(config)
    rel = cfg.get("curated_b_rel") or str(CURATED_B_REL)
    b_root = Path(rel)
    if not b_root.is_absolute():
        b_root = root / b_root
    clean_entries = []
    stopped_entries = []
    by_stratum: dict[str, int] = {}
    for run_name, expected in cfg["clean_runs"]:
        entry = _run_manifest_entry(
            root, b_root / run_name, expected, stopped=False)
        clean_entries.append(entry)
        st = str(entry.get("stratum") or "")
        by_stratum[st] = by_stratum.get(st, 0) + int(entry["frames"])
    for run_name, expected in cfg["stopped_runs"]:
        stopped_entries.append(_run_manifest_entry(
            root, b_root / run_name, expected, stopped=True))
    clean_total = sum(int(e["frames"]) for e in clean_entries)
    expected_total = cfg.get("expected_clean_total")
    if expected_total is not None and clean_total != int(expected_total):
        raise RegistryError(
            f"clean reuse total {clean_total} != expected {expected_total}")
    return {
        "schema": "native536-p1-scaleup-reuse-manifest-v1",
        "option": "A",
        "reuse_decision": (
            "OPTION_A_CLEAN_208_PLUS_ONE_NON_ITALY_DARK_ROUTE"),
        "new_prereg_frozen": False,
        "expected_clean_total": (None if expected_total is None
                                 else int(expected_total)),
        "frames_total": clean_total,
        "by_stratum": by_stratum,
        "clean_runs": clean_entries,
        "excluded_stop_loss_runs": stopped_entries,
        "note": (
            "Clean Asset B 208 frames are reuse candidates for a future "
            "preregistration; the stopped jungle_49495 run is excluded and "
            "must never enter training. Nothing is frozen in this read-only "
            "prescreen registry."),
    }


def _build_union(sets: dict[str, dict]) -> dict:
    pos_index, road_index = legacy.build_exclusion_index(sets)
    all_content = sorted(h for p in sets.values()
                         for h in p.get("content_hashes") or [])
    all_files = sorted(h for p in sets.values()
                       for h in p.get("file_hashes") or [])
    maps = sorted({m for p in sets.values()
                   for m in p.get("maps") or []})
    return {
        "frame_count": sum(int(p.get("frame_count") or 0)
                           for p in sets.values()),
        "maps": maps,
        "content_hash_count": len(all_content),
        "unique_content_hash_count": len(set(all_content)),
        "file_hash_count": len(all_files),
        "unique_file_hash_count": len(set(all_files)),
        "road_ids_by_map": {k: sorted(v) for k, v in sorted(
            road_index.items())},
        "position_count_by_map": {k: len(v) for k, v in sorted(
            pos_index.items())},
    }


def build_registry_v6(
        root: Path, *, script_path: Path,
        base_registry_path: Path | None = None,
        expected_base_sha: str = EXPECTED_BASE_SHA,
        expected_base_union_frames: int | None = EXPECTED_BASE_UNION_FRAMES,
        expected_new_counts: dict | None = None,
        reuse_config: dict | None = None) -> dict:
    root = Path(root).resolve()
    script_path = Path(script_path).resolve()
    base_path = (Path(base_registry_path).resolve()
                 if base_registry_path is not None
                 else (root / "logs/experiments/native536_p1/"
                       "exclusion_registry_v5.json"))
    if not base_path.is_file():
        raise RegistryError(f"base registry not found: {base_path}")
    base_sha = legacy.sha256_file(base_path)
    if base_sha.lower() != str(expected_base_sha or "").strip().lower():
        raise RegistryError(
            f"base registry SHA mismatch: {base_sha} != {expected_base_sha}")
    base = _load(base_path)
    if base.get("schema") != SCHEMA_V2:
        raise RegistryError(
            f"unexpected base registry schema {base.get('schema')!r}")
    base_union_frames = int((base.get("union") or {}).get("frame_count") or 0)
    if expected_base_union_frames is not None and \
            base_union_frames != int(expected_base_union_frames):
        raise RegistryError(
            f"base union frame_count {base_union_frames} != expected "
            f"{expected_base_union_frames}")
    base_sets = base.get("sets")
    if not isinstance(base_sets, dict) or not base_sets:
        raise RegistryError("base registry has no sets")

    scaleup_root = root / SCALEUP_REL
    a_raw_dirs = sorted(
        d for d in (scaleup_root / "asset_a").glob("*") if d.is_dir())
    b_raw_dirs = sorted(
        d for d in (scaleup_root / "asset_b").glob("*") if d.is_dir())
    a_cur_dirs = sorted(
        d for d in (root / CURATED_A_REL).glob("*") if d.is_dir())
    reuse_manifest = build_reuse_manifest(root, reuse_config)
    cfg = dict(DEFAULT_REUSE_CONFIG)
    if reuse_config:
        cfg.update(reuse_config)
    rel_b = cfg.get("curated_b_rel") or str(CURATED_B_REL)
    cur_b_root = Path(rel_b)
    if not cur_b_root.is_absolute():
        cur_b_root = root / cur_b_root
    clean_dirs = [cur_b_root / name for name, _ in cfg["clean_runs"]]
    stopped_dirs = [cur_b_root / name for name, _ in cfg["stopped_runs"]]

    a_sources, _ = build_raw_scaleup_set(
        root, a_raw_dirs, role="consumed_scaleup_asset_a_sources")
    b_sources, _ = build_raw_scaleup_set(
        root, b_raw_dirs, role="consumed_scaleup_asset_b_sources")
    a_curated, _ = build_curated_scaleup_set(
        root, a_cur_dirs, role="asset_a_locked_eval_only_curated")
    b_clean, _ = build_curated_scaleup_set(
        root, clean_dirs, role="asset_b_reused_clean_training_expansion")
    b_stopped, _ = build_curated_scaleup_set(
        root, stopped_dirs, role="asset_b_stop_loss_not_for_training")
    new_sets = {
        "scaleup_asset_a_sources": a_sources,
        "scaleup_asset_b_sources": b_sources,
        "scaleup_asset_a_curated_locked": a_curated,
        "scaleup_asset_b_clean_reused": b_clean,
        "scaleup_asset_b_stopped_jungle": b_stopped,
    }
    counts = (EXPECTED_NEW_COUNTS if expected_new_counts is None
              else expected_new_counts)
    for name, expected in counts.items():
        if name not in new_sets:
            raise RegistryError(f"unknown expected scaleup set {name!r}")
        got = int(new_sets[name]["frame_count"])
        if got != int(expected):
            raise RegistryError(
                f"{name}: frame_count {got} != expected {expected}")
    collisions = sorted(set(base_sets) & set(new_sets))
    if collisions:
        raise RegistryError(f"set name collision with base: {collisions}")
    sets = dict(base_sets)
    sets.update(new_sets)
    union = _build_union(sets)
    policy = dict(base.get("policy") or {})
    policy["scaleup_consumed_sets"] = sorted(new_sets)
    policy["new_preregistration_status"] = (
        "not_frozen_read_only_prescreen_registry_only")
    return {
        "schema": SCHEMA_V2,
        "generated_at_utc": legacy.datetime.now(
            legacy.timezone.utc).isoformat(),
        "script": {
            "path": legacy.rel_posix(script_path, root),
            "sha256": legacy.sha256_file(script_path),
        },
        "supersedes": {
            "registry": legacy.rel_posix(base_path, root),
            "sha256": base_sha,
            "sets_preserved": True,
            "union_frame_count": base_union_frames,
            "base_reserved_targets_not_carried_forward": True,
        },
        "policy": policy,
        "sets": sets,
        "union": union,
        "scaleup_reuse": reuse_manifest,
        "reserved_targets": {
            "status": "not_configured",
            "targets": [],
            "validation": {
                "passed": False,
                "reason": (
                    "new preregistration is not frozen; this registry is "
                    "for read-only prescreen-v2 only"),
            },
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--base-registry", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--base-registry-sha256", default=EXPECTED_BASE_SHA)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    root = args.root.resolve()
    out = args.out if args.out.is_absolute() else root / args.out
    try:
        blob = build_registry_v6(
            root, script_path=Path(__file__).resolve(),
            base_registry_path=args.base_registry,
            expected_base_sha=args.base_registry_sha256)
        digest, sidecar = legacy.write_registry(out, blob)
    except RegistryError as exc:
        print(f"[scaleup-registry] REFUSED: {exc}", file=sys.stderr)
        return 2
    u = blob["union"]
    print(f"[scaleup-registry] wrote {out}")
    print(f"[scaleup-registry] sha256={digest} sidecar={sidecar}")
    print("[scaleup-registry] sets="
          f"{ {k: v['frame_count'] for k, v in blob['sets'].items()} }")
    print(f"[scaleup-registry] union frames={u['frame_count']} "
          f"unique_content={u['unique_content_hash_count']} "
          f"unique_files={u['unique_file_hash_count']} maps={u['maps']}")
    print(f"[scaleup-registry] reuse_total="
          f"{blob['scaleup_reuse']['frames_total']} "
          f"reserved={blob['reserved_targets']['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

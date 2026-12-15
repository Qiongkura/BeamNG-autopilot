"""Build the machine-readable P1 exclusion registry (read-only inputs).

Writes ``logs/experiments/native536_p1/exclusion_registry.json`` plus a
sidecar ``.sha256``.  It merges every already-consumed native-536/legacy
frame set, records per-frame path/map/pose/road id/content+file hashes, and
validates the reserved asset A/B route targets against the exclusion union.

Never modifies any dataset, model, checkpoint, evaluation file or frozen
preregistration.  Refuses to overwrite an existing registry: a changed
registry is a new version and must be reviewed with a new SHA.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = (ROOT / "logs" / "experiments" / "native536_p1"
               / "exclusion_registry.json")
SCHEMA_V1 = "native536-p1-exclusion-registry-v1"
SCHEMA_V2 = "native536-p1-exclusion-registry-v2"
SCHEMA = SCHEMA_V2
MIN_DIST_M = 500.0
ROAD_OVERLAP_DIST_M = 5.0
ROAD_OVERLAP_FRACTION = 0.10
EXPECTED_COUNTS = {
    "frozen_2558": 2558,
    "p_fold": 24,
    "holdout_west_clean": 30,
    "s51_x236": 85,
    "B_shadow": 125,
    "legacy_t16_exports": 218,
    "legacy_t16_shadow_reviews": 199,
    "offline_pairing_1685": 1685,
    "quarantine": 2214,
    "raw_consumed": 6527,
}
SIX_SHADOW_DIRS = {
    "logs/experiments/t16_east_shadow_recover_20261209/"
    "t16_east_shadow_raw_20261209_off40_t16/m5auto_a0_known_line_a0s0/front_main":
        "29346",
    "logs/experiments/t16_east_shadow_recover_20261209/"
    "t16_east_shadow_raw_20261209_off44_t16/m5auto_a1_known_line_a1s1/front_main":
        "30048",
    "logs/experiments/t16_east_shadow_recover_20261209/"
    "t16_east_shadow_raw_20261209_off75/m5auto_a4_known_line_a4s0/front_main":
        "30115",
    "logs/experiments/t16_east_shadow_recover_20261209/"
    "t16_scenes_20261102_124241/m5auto_a1_known_line_a1s0/front_main":
        "28503",
    "logs/experiments/t16_east_shadow_recover_20261209/"
    "t16_scenes_20261102_135337/m5auto_a2_known_line_a2s0/front_main":
        "29588",
    "logs/experiments/t16_east_shadow_recover_20261209/"
    "t16_scenes_20261102_144138/m5auto_a1_known_line_a1s0/front_main":
        "30161",
}
MAP_TOKENS = (
    ("east_coast_usa", "east_coast_usa"),
    ("west_coast_usa", "west_coast_usa"),
    ("utah", "utah"),
    ("italy", "italy"),
    ("hirochi_raceway", "hirochi_raceway"),
    ("hirochi", "hirochi_raceway"),
    ("jungle_rock_island", "jungle_rock_island"),
    ("jungle", "jungle_rock_island"),
    ("johnson_valley", "johnson_valley"),
    ("johnson", "johnson_valley"),
    ("small_island", "small_island"),
    ("industrial", "industrial"),
    ("glow_city", "glow_city"),
)


class RegistryError(RuntimeError):
    """The registry cannot be trusted; nothing is written."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def rid_norm(value) -> str:
    """Normalise ``road30193`` / ``59537.0`` / 59537 to the digits token."""
    if value is None:
        return ""
    match = re.search(r"\d+", str(value))
    return match.group(0) if match else str(value).strip()


def map_key(value, hint: str = "") -> str:
    for raw in (value, hint):
        s = str(raw or "").strip().lower()
        if not s:
            continue
        if "gridmap" in s or "proving" in s:
            return "gridmap_v2"
        for token, name in MAP_TOKENS:
            if token in s:
                return name
        for token, name in (("east", "east_coast_usa"),
                            ("west", "west_coast_usa"),
                            ("utah", "utah"),
                            ("italy", "italy")):
            if token in s:
                return name
    return str(value or hint or "").strip().lower() or "unknown"


def rel_posix(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def frame_index(path: Path) -> str:
    match = re.search(r"(\d+)", path.stem)
    if not match:
        return path.stem
    try:
        return str(int(match.group(1)))
    except ValueError:
        return match.group(1)


def _indexed(rows: list | None) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        key = row.get("i", row.get("frame_id"))
        if key is None:
            continue
        try:
            out[str(int(key))] = row
        except (TypeError, ValueError):
            out[str(key)] = row
    return out


def _finite_pair(value) -> list[float] | None:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            x, y = float(value[0]), float(value[1])
        except (TypeError, ValueError):
            return None
        if math.isfinite(x) and math.isfinite(y):
            return [round(x, 3), round(y, 3)]
    return None


def _json_scalar(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def inspect_frame(path: Path, root: Path) -> dict:
    """Hash file bytes, image pixels and label pixels; read optional npz pose."""
    raw = path.read_bytes()
    out = {
        "path": rel_posix(path, root),
        "file_sha256": sha256_bytes(raw),
        "image_sha": None,
        "label_sha": None,
        "shape": None,
        "npz_pos": None,
        "npz_heading": None,
        "npz_t": None,
        "npz_extra": {},
    }
    try:
        with np.load(io.BytesIO(raw), allow_pickle=True) as z:
            files = set(z.files)
            image_key = next((k for k in ("colour", "rgb", "frame")
                              if k in files), None)
            if image_key is None:
                raise RegistryError(f"no image array in {path}")
            image = np.ascontiguousarray(z[image_key], dtype=np.uint8)
            out["image_sha"] = sha256_bytes(image.tobytes())
            out["shape"] = list(image.shape)
            if "label" in files:
                label = np.ascontiguousarray(z["label"], dtype=np.uint8)
                out["label_sha"] = sha256_bytes(label.tobytes())
            if "pos" in files:
                pos = np.asarray(z["pos"], dtype=float).reshape(-1)
                if pos.size >= 2:
                    out["npz_pos"] = [round(float(pos[0]), 3),
                                      round(float(pos[1]), 3)]
            if "heading" in files:
                out["npz_heading"] = float(np.asarray(
                    z["heading"], dtype=float).reshape(-1)[0])
            if "t" in files:
                out["npz_t"] = float(np.asarray(
                    z["t"], dtype=float).reshape(-1)[0])
            for key in ("cell", "source", "source_sha256", "site"):
                if key in files:
                    out["npz_extra"][key] = _json_scalar(z[key])
    except RegistryError:
        raise
    except Exception as exc:                      # noqa: BLE001
        raise RegistryError(f"cannot read frame {path}: {exc}") from exc
    return out


def _blank_record(path: Path, root: Path, inspected: dict, *,
                  map_name: str, road_id: str, pos, heading=None,
                  timestamp=None, cls=None) -> dict:
    return {
        "path": rel_posix(path, root),
        "map": map_name,
        "road_id": road_id or None,
        "pos": _finite_pair(pos),
        "heading": None if heading is None else round(float(heading), 6),
        "timestamp": _json_scalar(timestamp),
        "cls": cls,
        "image_sha": inspected["image_sha"],
        "label_sha": inspected["label_sha"],
        "file_sha256": inspected["file_sha256"],
        "shape": inspected["shape"],
    }


class SceneCache:
    """Resolve legacy export scene reports (map / ego_pos / road_id)."""

    def __init__(self, root: Path):
        self.root = root
        self._reports: dict[Path, dict] = {}

    def report(self, path: Path) -> dict:
        if path not in self._reports:
            self._reports[path] = load_json(path) if path.is_file() else {}
        return self._reports[path]

    def lookup(self, batch_rel: str, scene: str) -> dict:
        batch = Path(str(batch_rel).replace("\\", "/"))
        if batch.is_absolute():
            path = batch / "scene_report.json"
            try:
                batch_rel_out = batch.relative_to(self.root).as_posix()
            except ValueError:
                batch_rel_out = batch.as_posix()
        else:
            path = self.root / batch / "scene_report.json"
            batch_rel_out = batch.as_posix()
        rep = self.report(path) if path.is_file() else {}
        rec = (rep.get("scenes") or {}).get(scene) or {}
        if not rec:
            return {}
        generated = rec.get("generated") or {}
        return {
            "batch": batch_rel_out,
            "scene": scene,
            "map": map_key(rep.get("map") or rec.get("map")),
            "ego_pos": _finite_pair(rec.get("ego_pos")),
            "road_id": rid_norm(generated.get("road_id")),
        }

    def resolve_dir(self, d: Path, reclaim: dict | None = None) -> dict:
        if reclaim:
            hit = self.lookup(str(reclaim.get("batch") or ""),
                              str(reclaim.get("scene") or ""))
            if hit:
                return hit
        for base in (d.parent.parent, d.parent):
            er = base / "export_report.json"
            if not er.is_file():
                continue
            rep = self.report(er)
            batch = str(rep.get("batch") or "")
            if not batch:
                continue
            sr_path = Path(batch.replace("\\", "/"))
            if not sr_path.is_absolute():
                sr_path = self.root / sr_path
            scenes = (self.report(sr_path / "scene_report.json").get("scenes")
                      or {})
            leaf = d.parent.name if d.name == "front_main" else d.name
            cands = [k for k in scenes if leaf == k or leaf.endswith(k)
                     or k in str(d)]
            if not cands:
                continue
            scene = max(cands, key=len)
            hit = self.lookup(str(sr_path.relative_to(self.root))
                              if sr_path.is_relative_to(self.root)
                              else str(sr_path), scene)
            if hit:
                return hit
        return {}


def _meta_frames(meta: dict) -> dict[str, dict]:
    return _indexed(meta.get("frames"))


def build_frozen_2558(root: Path) -> list[dict]:
    records = []
    base = root / "logs" / "m5_seg" / "curated_native536_20261211"
    for split in ("train", "val"):
        for d in sorted((base / split).iterdir()):
            if not d.is_dir():
                continue
            ann = load_json(d / "annotation.json") if (
                d / "annotation.json").is_file() else {}
            meta = load_json(d / "meta.json") if (
                d / "meta.json").is_file() else {}
            ann_by = _indexed(ann.get("frames"))
            meta_by = _meta_frames(meta)
            prov = ann.get("truth_provenance") or {}
            map_name = map_key((prov.get("asset") or {}).get("map"), d.name)
            for path in sorted(d.glob("frame_*.npz")):
                idx = frame_index(path)
                mrec = meta_by.get(idx) or {}
                arec = ann_by.get(idx) or {}
                insp = inspect_frame(path, root)
                rec = _blank_record(
                    path, root, insp, map_name=map_name,
                    road_id=rid_norm(mrec.get("road_id")
                                     or arec.get("road_id")),
                    pos=mrec.get("pos") or arec.get("pos"),
                    heading=mrec.get("heading"),
                    timestamp=mrec.get("t_wall"),
                    cls=mrec.get("cls") or arec.get("cls"))
                rec.update({
                    "split": split,
                    "run": d.name,
                    "source_id": (prov.get("run") or {}).get("id"),
                    "label_source": ann.get("label_source"),
                })
                records.append(rec)
    return records


def build_p_fold(root: Path) -> list[dict]:
    records = []
    base = root / "logs" / "m5_seg" / "trainset_t16v2" / "holdout_p" / "P"
    for cell in ("noon_clear", "noon_rain", "night_clear"):
        d = base / cell
        for path in sorted(d.glob("frame_*.npz")):
            insp = inspect_frame(path, root)
            rec = _blank_record(
                path, root, insp, map_name="gridmap_v2", road_id="", pos=None)
            rec.update({
                "cell": cell,
                "frozen_eval_frame": cell in ("noon_clear", "night_clear"),
                "source": insp["npz_extra"].get("source"),
                "source_sha256": insp["npz_extra"].get("source_sha256"),
            })
            records.append(rec)
    return records


def _old_scene_frames(root: Path, dirs: list[Path], cache: SceneCache,
                      *, role_note: str | None = None,
                      reclaim_by_dir: dict[str, dict] | None = None
                      ) -> tuple[list[dict], list[dict]]:
    reclaim_by_dir = reclaim_by_dir or {}
    records: list[dict] = []
    dirs_out: list[dict] = []
    for d in dirs:
        if not d.is_dir():
            dirs_out.append({"dir": rel_posix(d, root), "frames": 0,
                             "missing": True})
            continue
        meta_path = d.parent / "meta.json"
        if not meta_path.is_file():
            meta_path = d / "meta.json"
        meta = load_json(meta_path) if meta_path.is_file() else {}
        meta_by = _meta_frames(meta)
        rel = rel_posix(d, root)
        reclaim = reclaim_by_dir.get(rel)
        scene = cache.resolve_dir(d, reclaim)
        map_name = map_key(meta.get("map_name") or scene.get("map"),
                           rel)
        scene_pos = scene.get("ego_pos")
        scene_rid = scene.get("road_id") or ""
        if not scene_rid and reclaim and reclaim.get("road_id") is not None:
            scene_rid = rid_norm(reclaim.get("road_id"))
        files = sorted(d.glob("frame_*.npz"))
        dir_roads = set()
        for path in files:
            idx = frame_index(path)
            mrec = meta_by.get(idx) or {}
            insp = inspect_frame(path, root)
            pos = _finite_pair(mrec.get("pos")) or scene_pos
            pos_source = ("meta.frames.pos" if _finite_pair(mrec.get("pos"))
                          else ("scene_report.ego_pos" if scene_pos else None))
            rid = rid_norm(mrec.get("road_id")) or scene_rid
            if not rid and reclaim and reclaim.get("road_id") is not None:
                rid = rid_norm(reclaim.get("road_id"))
            rid_source = ("meta.frames.road_id" if rid_norm(mrec.get("road_id"))
                          else ("scene_report.generated.road_id" if scene_rid
                                else ("reclaim.road_id" if rid and reclaim
                                      else None)))
            rec = _blank_record(
                path, root, insp, map_name=map_name, road_id=rid,
                pos=pos, heading=mrec.get("heading"),
                timestamp=mrec.get("t_wall"), cls=mrec.get("cls"))
            rec.update({
                "pos_source": pos_source,
                "road_id_source": rid_source,
                "exposure": mrec.get("exposure"),
            })
            if reclaim:
                rec["reclaim_batch"] = reclaim.get("batch")
                rec["reclaim_scene"] = reclaim.get("scene")
                rec["reclaim_road_id"] = rid_norm(reclaim.get("road_id"))
                anchor = _finite_pair(reclaim.get("anchor_pos"))
                if anchor:
                    rec["reclaim_anchor_pos"] = anchor
            if role_note:
                rec["note"] = role_note
            if rid:
                dir_roads.add(rid)
            records.append(rec)
        dirs_out.append({
            "dir": rel, "frames": len(files), "map": map_name,
            "road_ids": sorted(dir_roads),
            "scene_pos_resolved": bool(scene_pos),
            "scene_road_id": scene_rid or None,
            "reclaim": bool(reclaim),
        })
    return records, dirs_out


def build_holdout_west(root: Path, cache: SceneCache) -> list[dict]:
    dirs = [root / str(p).replace("\\", "/") for p in load_json(
        root / "logs/experiments/shadow_fix/audit_runs_holdout_west.json")]
    records, _ = _old_scene_frames(root, dirs, cache)
    return records


def build_b_shadow(root: Path, cache: SceneCache) -> list[dict]:
    sf = root / "logs/experiments/shadow_fix"
    runs_b = load_json(sf / "clean_retrain_runs_B.json")
    prereg = load_json(sf / "shadow_retrain_prereg.json")
    shadow = (prereg.get("data") or {}).get("shadow", {}).get("dirs") or []
    dirs = ([root / str(p).replace("\\", "/") for p in runs_b]
            + [root / str(p).replace("\\", "/") for p in shadow])
    reclaim = load_json(sf / "shadow_reclaim_export.json")
    by_dir = {}
    for row in reclaim:
        if row.get("status") == "exported" and row.get("dir"):
            key = str(row["dir"]).replace("\\", "/").rstrip("/")
            if not key.endswith("/front_main"):
                key += "/front_main"
            by_dir[key] = row
    records, _ = _old_scene_frames(root, dirs, cache,
                                   reclaim_by_dir=by_dir)
    for rec in records:
        rel = rec["path"].rsplit("/", 1)[0]
        if rel in SIX_SHADOW_DIRS:
            rec["pose_missing_policy"] = "road_id+hash (legacy meta lacks ego_pos)"
            rec["policy_road_id"] = SIX_SHADOW_DIRS[rel]
    return records


def build_s51(root: Path) -> list[dict]:
    records = []
    base = root / "logs/experiments/s51_x236_frames"
    groups = (("frozen_trip", "frame_d[0-9]*.npz"),
              ("extra_numeric", "frame_[0-9]*.npz"))
    for subset, pattern in groups:
        for path in sorted(base.glob(pattern)):
            insp = inspect_frame(path, root)
            rec = _blank_record(
                path, root, insp, map_name="east_coast_usa", road_id="",
                pos=insp["npz_pos"], heading=insp["npz_heading"],
                timestamp=insp["npz_t"])
            rec.update({
                "subset": subset,
                "pos_source": "npz.pos",
                "road_id_source": None,
            })
            records.append(rec)
    return records


def build_legacy_exports(root: Path, cache: SceneCache) -> list[dict]:
    exp = root / "logs" / "experiments"
    dirs = []
    for base in sorted(exp.glob("t16_*_export_*")):
        if base.is_dir():
            for front in sorted(base.glob("*/front_main")):
                if front.is_dir():
                    dirs.append(front)
    records, _ = _old_scene_frames(root, dirs, cache)
    return records


def build_legacy_reviews(root: Path) -> list[dict]:
    records = []
    exp = root / "logs" / "experiments"
    for top in sorted(exp.glob("t16_native536_shadow_*")):
        if not top.is_dir():
            continue
        for path in sorted(top.rglob("frame_*.npz")):
            meta_path = path.parent / "meta.json"
            if not meta_path.is_file():
                meta_path = path.parent.parent / "meta.json"
            meta = load_json(meta_path) if meta_path.is_file() else {}
            meta_by = _meta_frames(meta)
            mrec = meta_by.get(frame_index(path)) or {}
            insp = inspect_frame(path, root)
            map_name = map_key(meta.get("map_name"), str(path))
            rid = rid_norm(mrec.get("road_id") or meta.get("road_id"))
            rec = _blank_record(
                path, root, insp, map_name=map_name, road_id=rid,
                pos=mrec.get("pos"), heading=mrec.get("heading"),
                timestamp=mrec.get("t_wall"), cls=mrec.get("cls"))
            rec.update({
                "review_set": rel_posix(top, root),
                "pos_source": "meta.frames.pos" if _finite_pair(
                    mrec.get("pos")) else None,
                "road_id_source": "meta" if rid else None,
            })
            records.append(rec)
    return records


def build_offline_pairing_1685(root: Path) -> tuple[list[dict], str]:
    base = root / "logs/experiments/native536_offline_pairing"
    manifests = sorted(base.glob("pairing_*/input_manifest.json"))
    if not manifests:
        raise RegistryError("offline pairing input manifest missing")
    manifest_path = manifests[-1]
    manifest = load_json(manifest_path)
    expected = {}
    for row in manifest.get("files") or []:
        if row.get("path"):
            expected[Path(str(row["path"]).replace("\\", "/")).as_posix()] = (
                row.get("sha256"))
    records = []
    for key in sorted(expected):
        path = root / key
        if not path.is_file():
            raise RegistryError(f"manifest frame missing: {key}")
        insp = inspect_frame(path, root)
        if expected[key] and insp["file_sha256"] != expected[key]:
            raise RegistryError(f"manifest file hash mismatch: {key}")
        condition = path.parent.name.replace(".frames", "")
        rec = _blank_record(
            path, root, insp, map_name="gridmap_v2", road_id="",
            pos=insp["npz_pos"], heading=insp["npz_heading"],
            timestamp=insp["npz_t"])
        rec.update({
            "subset": condition,
            "pos_source": "npz.pos",
        })
        records.append(rec)
    return records, sha256_file(manifest_path)


def build_collection(root: Path, dirs: list[Path], *,
                     role: str) -> tuple[list[dict], list[dict]]:
    records = []
    dirs_out = []
    for d in dirs:
        meta_path = d / "meta.json"
        meta = load_json(meta_path) if meta_path.is_file() else {}
        meta_by = _meta_frames(meta)
        map_name = map_key(meta.get("map_name") or meta.get("requested_map"),
                           d.name)
        files = sorted(d.glob("frame_*.npz"))
        dir_roads = set()
        for path in files:
            mrec = meta_by.get(frame_index(path)) or {}
            insp = inspect_frame(path, root)
            rid = rid_norm(mrec.get("road_id"))
            rec = _blank_record(
                path, root, insp, map_name=map_name, road_id=rid,
                pos=mrec.get("pos"), heading=mrec.get("heading"),
                timestamp=mrec.get("t_wall"), cls=mrec.get("cls"))
            rec.update({
                "dir": rel_posix(d, root),
                "meta_present": meta_path.is_file(),
                "pos_source": "meta.frames.pos" if _finite_pair(
                    mrec.get("pos")) else None,
                "road_id_source": "meta.frames.road_id" if rid else None,
            })
            if rid:
                dir_roads.add(rid)
            records.append(rec)
        dirs_out.append({
            "dir": rel_posix(d, root), "frames": len(files),
            "map": map_name, "meta_present": meta_path.is_file(),
            "road_ids": sorted(dir_roads),
        })
    return records, dirs_out


def build_quarantine(root: Path) -> tuple[list[dict], list[dict]]:
    dirs = []
    for base in sorted((root / "logs/m5_seg").glob("_quarantine_*")):
        if not base.is_dir():
            continue
        for child in sorted(base.iterdir()):
            if child.is_dir():
                dirs.append(child)
    return build_collection(root, dirs, role="quarantined_consumed")


def build_raw_consumed(root: Path) -> tuple[list[dict], list[dict]]:
    dirs = [d for d in sorted((root / "logs/m5_seg").glob(
        "run_native536_*")) if d.is_dir()]
    return build_collection(root, dirs, role="raw_consumed_sources")


def _roadnet_snapshot(root: Path, map_name: str,
                      roadnet_dir: Path | None = None) -> dict | None:
    candidates: list[Path] = []
    if roadnet_dir is not None:
        candidates.append(Path(roadnet_dir) / "roadnet_{}.json".format(map_name))
    candidates.extend([
        root / "logs/experiments/shadow_fix/roadnet_{}.json".format(map_name),
        root / "logs/experiments/native536_p1/roadnet_{}.json".format(map_name),
        root / "logs/experiments/native536_c2_truth/"
               "road_geometry_{}.json".format(map_name),
    ])
    for path in candidates:
        if path.is_file():
            blob = load_json(path)
            if isinstance(blob, dict):
                return blob
    return None


def _roadnet_points(root: Path, map_name: str,
                    roadnet_dir: Path | None = None
                    ) -> dict[str, list[list[float]]]:
    blob = _roadnet_snapshot(root, map_name, roadnet_dir)
    if not blob:
        return {}
    groups: dict[str, list[list[float]]] = defaultdict(list)
    if "nodes" in blob and "node_roads" in blob:
        for xy, rid in zip(blob["nodes"], blob["node_roads"]):
            pair = _finite_pair(xy)
            if pair:
                key = rid_norm(rid)
                if key:
                    groups[key].append(pair)
        return dict(groups)
    roads = blob.get("roads") or {}
    for rid, meta in roads.items():
        for edge in (meta or {}).get("edges") or []:
            for key in ("middle", "left", "right"):
                pair = _finite_pair(edge.get(key))
                if pair:
                    groups[rid_norm(rid)].append(pair)
    return dict(groups)


def nearest_road_ids(root: Path, map_name: str,
                     positions: list[list[float]],
                     roadnet_dir: Path | None = None
                     ) -> list[str | None]:
    groups = _roadnet_points(root, map_name, roadnet_dir)
    if not groups or not positions:
        return [None] * len(positions)
    nodes, rids = [], []
    for rid, pts in groups.items():
        for xy in pts:
            nodes.append(xy)
            rids.append(rid)
    arr = np.asarray(nodes, dtype=float)
    out = []
    for pos in positions:
        if not pos:
            out.append(None)
            continue
        d2 = ((arr[:, 0] - pos[0]) ** 2 + (arr[:, 1] - pos[1]) ** 2)
        idx = int(np.argmin(d2))
        out.append(rids[idx] if math.sqrt(float(d2[idx])) <= 15.0 else None)
    return out


def _set_summary(records: list[dict], *, role: str,
                 extra: dict | None = None) -> dict:
    maps = sorted({r["map"] for r in records if r.get("map")})
    roads: dict[str, set[str]] = defaultdict(set)
    positions: dict[str, list] = defaultdict(list)
    for rec in records:
        if rec.get("road_id"):
            roads[rec["map"]].add(rec["road_id"])
        if rec.get("pos"):
            positions[rec["map"]].append(rec["pos"])
    out = {
        "role": role,
        "frame_count": len(records),
        "maps": maps,
        "road_ids_by_map": {k: sorted(v) for k, v in sorted(roads.items())},
        "positions_by_map": {k: v for k, v in sorted(positions.items())},
        "content_hashes": sorted(r["image_sha"] for r in records
                                 if r.get("image_sha")),
        "file_hashes": sorted(r["file_sha256"] for r in records
                              if r.get("file_sha256")),
        "records": records,
    }
    if extra:
        out.update(extra)
    return out


def build_exclusion_index(sets: dict[str, dict]) -> tuple[dict[str, list[list[float]]],
                                                         dict[str, set[str]]]:
    pos: dict[str, list[list[float]]] = defaultdict(list)
    roads: dict[str, set[str]] = defaultdict(set)
    for payload in sets.values():
        for map_name, items in payload["positions_by_map"].items():
            pos[map_name].extend(items)
        for map_name, ids in payload["road_ids_by_map"].items():
            roads[map_name].update(ids)
    return pos, roads


def find_overlapping_roads(points: list[list[float]],
                           other_groups: dict[str, list[list[float]]],
                           *, exclude_rid: str = "",
                           dist_m: float = ROAD_OVERLAP_DIST_M,
                           min_fraction: float = ROAD_OVERLAP_FRACTION
                           ) -> list[dict]:
    """Return other DecalRoads sharing >=min_fraction of target nodes <dist_m."""
    arr = np.asarray(points, dtype=float).reshape(-1, 2)
    if not len(arr):
        return []
    hits = []
    for other_rid, other_points in sorted(other_groups.items()):
        if other_rid == exclude_rid or not other_points:
            continue
        other = np.asarray(other_points, dtype=float).reshape(-1, 2)
        if not len(other):
            continue
        dists, _ = cKDTree(other).query(arr, k=1)
        fraction = float(np.mean(dists < dist_m))
        if fraction >= min_fraction:
            hits.append({
                "road_id": other_rid,
                "fraction_nodes_within_5m": round(fraction, 6),
                "min_distance_m": round(float(np.min(dists)), 3),
            })
    hits.sort(key=lambda h: (-h["fraction_nodes_within_5m"], h["road_id"]))
    return hits


def _verify_evidence_file(root: Path, *,
                          rel_path: str | None,
                          expected_sha: str | None,
                          label: str,
                          required: bool) -> tuple[dict, list[str]]:
    rel = str(rel_path or "").strip().replace("\\", "/")
    sha = str(expected_sha or "").strip().lower()
    failures = []
    info = {
        "path": rel or None,
        "sha256": sha or None,
        "sha256_actual": None,
        "verified": False,
    }
    if not rel:
        if required:
            failures.append(f"missing {label} path")
        if sha:
            failures.append(f"{label}_sha256 supplied without path")
        return info, failures
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        if required:
            failures.append(f"missing/invalid {label}_sha256")
    path = Path(rel)
    full = (path if path.is_absolute() else root / path).resolve()
    try:
        full.relative_to(root.resolve())
    except ValueError:
        failures.append(f"{label} path outside root: {rel}")
        return info, failures
    if not full.is_file():
        failures.append(f"{label} missing: {rel}")
        return info, failures
    actual = sha256_file(full)
    info["sha256_actual"] = actual
    if sha and re.fullmatch(r"[0-9a-f]{64}", sha):
        if actual != sha:
            failures.append(
                f"{label} sha mismatch: {actual} != {sha}")
            return info, failures
        info["verified"] = True
    return info, failures


def _locked_start_pose(snapshot: dict | None, rid: str,
                       start_node_index, start_direction
                       ) -> tuple[dict, list[str]]:
    failures = []
    info = {
        "start_node_index": None,
        "start_direction": None,
        "start_node_xy": None,
        "start_z": None,
        "start_heading": None,
        "start_edge_neighbor_index": None,
        "start_edge_kind": None,
    }
    try:
        idx = int(start_node_index)
    except (TypeError, ValueError):
        return info, ["invalid start_node_index"]
    try:
        direction = int(start_direction)
    except (TypeError, ValueError):
        return info, ["invalid start_direction"]
    if direction not in (1, -1):
        return info, [f"start_direction must be +1/-1, got {direction}"]
    info["start_node_index"] = idx
    info["start_direction"] = direction
    if not isinstance(snapshot, dict) or not snapshot.get("nodes") \
            or not snapshot.get("node_roads"):
        return info, ["no node-index roadnet snapshot for locked start pose"]
    nodes = snapshot["nodes"]
    node_roads = snapshot["node_roads"]
    if idx < 0 or idx >= len(nodes) or idx >= len(node_roads):
        failures.append(f"start_node_index {idx} out of range")
        return info, failures
    if rid_norm(node_roads[idx]) != rid:
        failures.append(
            f"start_node_index {idx} belongs to road "
            f"{rid_norm(node_roads[idx])!r}, not {rid!r}")
        return info, failures
    matches = [i for i, r in enumerate(node_roads) if rid_norm(r) == rid]
    nbr = idx + direction
    kind = "adjacent"
    if nbr not in matches:
        cands = [i for i in matches if i != idx]
        if not cands:
            failures.append(f"road {rid} has no neighbour for start {idx}")
            return info, failures
        nbr = min(cands, key=lambda i: float(np.linalg.norm(
            np.asarray(nodes[i], dtype=float)
            - np.asarray(nodes[idx], dtype=float))))
        kind = "nearest_fallback"
    xy = _finite_pair(nodes[idx])
    nbr_xy = _finite_pair(nodes[nbr])
    if xy is None or nbr_xy is None:
        failures.append(f"invalid start coordinates at node {idx}")
        return info, failures
    dx = nbr_xy[0] - xy[0]
    dy = nbr_xy[1] - xy[1]
    if math.hypot(dx, dy) <= 1e-9:
        failures.append(f"degenerate start edge at node {idx}")
        return info, failures
    info.update({
        "start_node_xy": xy,
        "start_z": (round(float(snapshot["heights"][idx]), 3)
                    if snapshot.get("heights") is not None
                    and idx < len(snapshot["heights"]) else None),
        "start_heading": round(float(math.atan2(dy, dx)), 6),
        "start_edge_neighbor_index": int(nbr),
        "start_edge_kind": kind,
    })
    return info, failures


def enrich_reserved_targets(root: Path, spec: dict | None,
                            pos_index: dict[str, list[list[float]]],
                            road_index: dict[str, set[str]], *,
                            schema: str = SCHEMA_V1,
                            roadnet_dir: Path | None = None) -> dict:
    if schema not in (SCHEMA_V1, SCHEMA_V2):
        raise RegistryError(f"unsupported registry schema: {schema}")
    if not spec:
        return {"status": "not_configured", "targets": [],
                "validation": {"passed": False,
                               "reason": "no reserved target spec supplied"}}
    targets = []
    start_failures: list[str] = []
    evidence_failures: list[str] = []
    net_cache: dict[str, dict[str, list[list[float]]]] = {}
    snap_cache: dict[str, dict | None] = {}
    for item in spec.get("targets") or []:
        map_name = map_key(item.get("map"))
        rid = rid_norm(item.get("road_id"))
        tid = str(item.get("id") or f"{map_name}:{rid}")
        if map_name not in net_cache:
            snap_cache[map_name] = _roadnet_snapshot(root, map_name,
                                                     roadnet_dir)
            net_cache[map_name] = _roadnet_points(root, map_name,
                                                  roadnet_dir)
        points = net_cache[map_name].get(rid)
        if not points:
            raise RegistryError(
                f"reserved target {item.get('id')!r}: road {rid!r} not in "
                f"{map_name} road network snapshot")
        arr = np.asarray(points, dtype=float)
        center = [round(float(arr[:, 0].mean()), 3),
                  round(float(arr[:, 1].mean()), 3)]
        radius = float(np.max(np.hypot(arr[:, 0] - center[0],
                                       arr[:, 1] - center[1])))
        bounds = [round(float(arr[:, 0].min()), 3),
                  round(float(arr[:, 1].min()), 3),
                  round(float(arr[:, 0].max()), 3),
                  round(float(arr[:, 1].max()), 3)]
        length = sum(float(np.hypot(*(arr[i] - arr[i - 1])))
                     for i in range(1, len(arr)))
        ex_pos = np.asarray(pos_index.get(map_name) or [], dtype=float)
        if ex_pos.size:
            d2 = ((arr[:, None, 0] - ex_pos[None, :, 0]) ** 2
                  + (arr[:, None, 1] - ex_pos[None, :, 1]) ** 2)
            min_dist = math.sqrt(float(d2.min()))
        else:
            min_dist = None
        same_map_exclusion_metadata = bool(
            map_name in road_index or map_name in pos_index)
        overlap = rid in road_index.get(map_name, set())
        overlaps = find_overlapping_roads(
            points, net_cache[map_name], exclude_rid=rid)

        has_start = (item.get("start_node_index") is not None
                     or item.get("start_direction") is not None)
        start_info = {
            "start_node_index": None, "start_direction": None,
            "start_node_xy": None, "start_z": None,
            "start_heading": None, "start_edge_neighbor_index": None,
            "start_edge_kind": None,
        }
        if schema == SCHEMA_V2 and (
                item.get("start_node_index") is None
                or item.get("start_direction") is None):
            start_failures.append(
                f"{tid}: missing locked start_node_index/start_direction")
        elif has_start:
            start_info, errs = _locked_start_pose(
                snap_cache[map_name], rid, item.get("start_node_index"),
                item.get("start_direction"))
            for msg in errs:
                start_failures.append(f"{tid}: {msg}")

        evidence, ev_errs = _verify_evidence_file(
            root, rel_path=item.get("prescreen_report"),
            expected_sha=item.get("prescreen_sha256"),
            label="prescreen_report",
            required=(schema == SCHEMA_V2))
        for msg in ev_errs:
            evidence_failures.append(f"{tid}: {msg}")
        preview, pv_errs = _verify_evidence_file(
            root, rel_path=item.get("preview"),
            expected_sha=item.get("preview_sha256"),
            label="preview", required=False)
        for msg in pv_errs:
            evidence_failures.append(f"{tid}: {msg}")
        prescreen_meta = item.get("prescreen")
        if prescreen_meta is not None and not isinstance(prescreen_meta, dict):
            evidence_failures.append(f"{tid}: prescreen metadata must be dict")
            prescreen_meta = {}

        record = {
            "id": tid,
            "asset": str(item.get("asset") or ""),
            "stratum": str(item.get("stratum") or ""),
            "map": map_name,
            "road_id": rid,
            "center": center,
            "radius_m": round(radius, 3),
            "bounds": bounds,
            "polyline_length_m": round(length, 3),
            "node_count": len(points),
            "min_distance_to_exclusions_m": (
                round(min_dist, 3) if min_dist is not None else None),
            "no_same_map_exclusions": not same_map_exclusion_metadata,
            "road_id_overlap": overlap,
            "overlapping_decalroads": overlaps,
            "notes": str(item.get("notes") or ""),
            "prescreen_report": evidence["path"],
            "prescreen_sha256": evidence["sha256"],
            "prescreen_evidence": evidence,
            "preview": preview["path"],
            "preview_sha256": preview["sha256"],
            "preview_evidence": preview,
            "prescreen": prescreen_meta or {},
        }
        record.update(start_info)
        targets.append(record)
    failures = list(start_failures) + list(evidence_failures)
    for t in targets:
        if t["map"] == "gridmap_v2":
            failures.append(f"{t['id']}: map gridmap_v2 is excluded")
        if t["road_id_overlap"]:
            failures.append(f"{t['id']}: road_id {t['road_id']} overlaps exclusion")
        if t["overlapping_decalroads"]:
            desc = ", ".join(
                f"{o['road_id']} ({o['fraction_nodes_within_5m']:.2f})"
                for o in t["overlapping_decalroads"])
            failures.append(
                f"{t['id']}: overlapping DecalRoad >= "
                f"{ROAD_OVERLAP_FRACTION:.0%} nodes <{ROAD_OVERLAP_DIST_M:g}m: "
                f"{desc}")
        if t["min_distance_to_exclusions_m"] is None:
            if not t["no_same_map_exclusions"]:
                failures.append(
                    f"{t['id']}: map has exclusion road IDs but no "
                    f"same-map exclusion positions to check")
        elif t["min_distance_to_exclusions_m"] < MIN_DIST_M:
            failures.append(
                f"{t['id']}: min_dist={t['min_distance_to_exclusions_m']} < {MIN_DIST_M}")
    for i, a in enumerate(targets):
        for b in targets[i + 1:]:
            if a["map"] == b["map"] and a["road_id"] == b["road_id"]:
                failures.append(f"duplicate reserved road_id {a['road_id']}: "
                                f"{a['id']} vs {b['id']}")
            if a["map"] != b["map"]:
                continue
            pts_a = np.asarray(net_cache[a["map"]][a["road_id"]], dtype=float)
            pts_b = np.asarray(net_cache[b["map"]][b["road_id"]], dtype=float)
            d2 = ((pts_a[:, None, 0] - pts_b[None, :, 0]) ** 2
                  + (pts_a[:, None, 1] - pts_b[None, :, 1]) ** 2)
            d = math.sqrt(float(d2.min()))
            if d < MIN_DIST_M:
                failures.append(
                    f"{a['id']} vs {b['id']}: distance {d:.1f} < {MIN_DIST_M}")
    return {
        "status": "locked" if not failures else "validation_failed",
        "policy": {
            "min_distance_m": MIN_DIST_M,
            "zero_road_id_overlap": True,
            "road_overlap": {
                "other_road_node_distance_m": ROAD_OVERLAP_DIST_M,
                "reject_fraction_at_or_above": ROAD_OVERLAP_FRACTION,
            },
            "locked_start_pose_required": schema == SCHEMA_V2,
            "prescreen_evidence_sha_required": schema == SCHEMA_V2,
            "new_map_zero_exclusions_vacuous": True,
            "target_schema": schema,
        },
        "targets": targets,
        "validation": {"passed": not failures, "failures": failures},
    }

def build_registry(root: Path, *, script_path: Path,
                   reserved_spec: dict | None = None,
                   schema: str = SCHEMA,
                   roadnet_dir: Path | None = None) -> dict:
    if schema not in (SCHEMA_V1, SCHEMA_V2):
        raise RegistryError(f"unsupported registry schema: {schema}")
    cache = SceneCache(root)
    p_fold = build_p_fold(root)
    s51 = build_s51(root)
    s51_positions = [r.get("pos") for r in s51]
    s51_roads = nearest_road_ids(root, "east_coast_usa", s51_positions,
                                 roadnet_dir)
    for rec, rid in zip(s51, s51_roads):
        if rid:
            rec["road_id"] = rid
            rec["road_id_source"] = "nearest_roadnet_node_within_15m"

    raw_records, raw_dirs = build_raw_consumed(root)
    q_records, q_dirs = build_quarantine(root)
    proving, proving_manifest_sha = build_offline_pairing_1685(root)
    sets = {
        "frozen_2558": _set_summary(
            build_frozen_2558(root), role="frozen_train_val_pool",
            extra={"dataset_id":
                   "e70167e92deda9ca82175cabf4047fc5fc11303af553210ad89cf6b5bcc52f68",
                   "manifest_note": "frozen Round-2 train/val pool; never train on A"}),
        "p_fold": _set_summary(
            p_fold, role="consumed_selection_holdout",
            extra={"map_exclusion_rule": "map==gridmap_v2 rejected; content/file hash"
                  , "frozen_eval_frames": sum(
                      1 for r in p_fold if r.get("frozen_eval_frame"))}),
        "holdout_west_clean": _set_summary(
            build_holdout_west(root, cache),
            role="consumed_selection_holdout"),
        "s51_x236": _set_summary(
            s51, role="consumed_recorded_trip",
            extra={"frozen_trip_frames": 69, "extra_numeric_frames": 16}),
        "B_shadow": _set_summary(
            build_b_shadow(root, cache), role="consumed_legacy_shadow"),
        "legacy_t16_exports": _set_summary(
            build_legacy_exports(root, cache),
            role="consumed_legacy_t16_exports"),
        "legacy_t16_shadow_reviews": _set_summary(
            build_legacy_reviews(root),
            role="consumed_legacy_shadow_reviews"),
        "offline_pairing_1685": _set_summary(
            proving, role="consumed_offline_pairing",
            extra={"input_manifest_sha256": proving_manifest_sha}),
        "quarantine": _set_summary(
            q_records, role="quarantined_consumed",
            extra={"dirs": q_dirs}),
        "raw_consumed": _set_summary(
            raw_records, role="raw_consumed_sources",
            extra={"dirs": raw_dirs}),
    }
    for name, expected in EXPECTED_COUNTS.items():
        got = sets[name]["frame_count"]
        if got != expected:
            raise RegistryError(
                f"{name}: frame_count {got} != expected {expected}")
    pos_index, road_index = build_exclusion_index(sets)
    reserved = enrich_reserved_targets(
        root, reserved_spec, pos_index, road_index, schema=schema,
        roadnet_dir=roadnet_dir)
    if reserved.get("status") == "validation_failed":
        raise RegistryError("reserved targets failed validation: "
                            + "; ".join(reserved["validation"]["failures"]))
    all_content = sorted(h for p in sets.values()
                         for h in p["content_hashes"])
    all_files = sorted(h for p in sets.values() for h in p["file_hashes"])
    map_set = sorted({m for p in sets.values() for m in p["maps"]})
    pose_missing_policy = {
        "p_fold": {
            "map": "gridmap_v2",
            "rule": ("no cross-map pose comparison; reject candidate if "
                     "map==gridmap_v2 or content/file hash matches P_fold"),
            "frames": sets["p_fold"]["frame_count"],
        },
        "B_shadow_missing_pose_dirs": [
            {"dir": d, "road_id": rid,
             "rule": "road_id + content/file hash; legacy meta lacks ego_pos"}
            for d, rid in sorted(SIX_SHADOW_DIRS.items())
        ],
        "reclaim_export_roads": {
            "road_ids": sorted({
                rid_norm(r.get("road_id"))
                for r in load_json(root / "logs/experiments/shadow_fix/"
                                   "shadow_reclaim_export.json")
                if r.get("status") == "exported" and r.get("road_id")
                is not None}),
            "rule": "included in east road_id exclusion even if not in 6 dirs",
        },
        "fail_closed": ("reject candidate when map, pos, road_id and "
                        "content/file hash are all unavailable"),
    }
    return {
        "schema": schema,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": {
            "path": rel_posix(script_path, root),
            "sha256": sha256_file(script_path),
        },
        "policy": {
            "min_spatial_distance_m": MIN_DIST_M,
            "same_map_road_id_zero_overlap": True,
            "road_overlap": {
                "other_road_node_distance_m": ROAD_OVERLAP_DIST_M,
                "reject_fraction_at_or_above": ROAD_OVERLAP_FRACTION,
            },
            "content_hash": "sha256(contiguous uint8 colour/rgb/frame bytes)",
            "file_hash": "sha256(file bytes)",
            "pose_missing_policy": pose_missing_policy,
        },
        "sets": sets,
        "union": {
            "frame_count": sum(p["frame_count"] for p in sets.values()),
            "maps": map_set,
            "content_hash_count": len(all_content),
            "unique_content_hash_count": len(set(all_content)),
            "file_hash_count": len(all_files),
            "unique_file_hash_count": len(set(all_files)),
            "road_ids_by_map": {k: sorted(v) for k, v in sorted(
                road_index.items())},
            "position_count_by_map": {k: len(v) for k, v in sorted(
                pos_index.items())},
        },
        "reserved_targets": reserved,
    }


def write_registry(path: Path, blob: dict) -> tuple[str, Path]:
    if path.exists():
        raise RegistryError(f"refusing to overwrite existing registry: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(blob, ensure_ascii=False, indent=1, sort_keys=True,
                      allow_nan=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    digest = sha256_file(path)
    sidecar = path.with_suffix(".sha256")
    sidecar.write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest, sidecar


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--reserved-spec", type=Path, default=None)
    ap.add_argument("--schema-version", choices=("1", "2"), default="2")
    ap.add_argument("--roadnet-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    root = args.root.resolve()
    out = args.out if args.out.is_absolute() else root / args.out
    spec = load_json(args.reserved_spec) if args.reserved_spec else None
    schema = SCHEMA_V1 if args.schema_version == "1" else SCHEMA_V2
    roadnet_dir = (args.roadnet_dir.resolve()
                   if args.roadnet_dir is not None else None)
    blob = build_registry(root, script_path=Path(__file__).resolve(),
                          reserved_spec=spec, schema=schema,
                          roadnet_dir=roadnet_dir)
    digest, sidecar = write_registry(out, blob)
    u = blob["union"]
    print(f"[p1-registry] wrote {out}")
    print(f"[p1-registry] sha256={digest} sidecar={sidecar}")
    print(f"[p1-registry] sets={ {k: v['frame_count'] for k, v in blob['sets'].items()} }")
    print(f"[p1-registry] union frames={u['frame_count']} "
          f"unique_content={u['unique_content_hash_count']} "
          f"unique_files={u['unique_file_hash_count']} "
          f"maps={u['maps']}")
    print(f"[p1-registry] reserved={blob['reserved_targets']['status']} "
          f"targets={len(blob['reserved_targets']['targets'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

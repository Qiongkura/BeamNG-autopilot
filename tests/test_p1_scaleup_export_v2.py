"""Unit tests for the guardrails-v2 P1 scaleup exporter."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from beamng_autopilot_tech.annotations import to_label  # noqa: E402


@pytest.fixture(scope="module")
def tool():
    name = "_p1_scaleup_export_v2_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_native536_p1_scaleup_export_v2.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


ANNOTATION = {
    "label_source": "beamng_tech_annotation",
    "label_usage": "training_evaluation_only",
    "palette_version": "beamng_get_annotations_v1",
    "palette_source": "beamng_get_annotations",
    "annotation_review_required": True,
    "palette": {
        "road": [[128, 128, 128]],
        "line": [[255, 196, 128], [196, 196, 255], [255, 128, 128]],
    },
    "annotation_classes": {
        "BACKGROUND": [16, 16, 16],
        "SKY": [0, 156, 255],
        "ASPHALT": [128, 128, 128],
        "SOLID_LINE": [255, 196, 128],
        "DASHED_LINE": [196, 196, 255],
        "ZEBRA_CROSSING": [255, 128, 128],
    },
}
ROAD_C = (128, 128, 128)
BG_C = (16, 16, 16)
SOLID_C = (255, 196, 128)
H, W = 403, 536


def _frame_arrays(kind: str):
    colour = np.zeros((H, W, 3), dtype=np.uint8)
    colour[:] = (40, 40, 40)
    colour[int(H * 0.40):, :] = (180, 180, 180)
    annotation = np.zeros((H, W, 3), dtype=np.uint8)
    annotation[:] = BG_C
    annotation[int(H * 0.55):, :] = ROAD_C
    if kind == "line":
        x0 = int(W * 0.80)
        y0, y1 = int(H * 0.62), int(H * 0.87)
        annotation[y0:y1, x0:x0 + 6] = SOLID_C
        colour[y0:y1, x0:x0 + 6] = (250, 250, 250)
    if kind == "bad":
        colour[:] = (4, 4, 4)
    if kind == "half_road":
        annotation[:] = BG_C
        annotation[int(H * 0.55):, W // 2:] = ROAD_C
        colour[:] = (40, 40, 40)
        colour[int(H * 0.55):, W // 2:] = (180, 180, 180)
    label = to_label(
        annotation, road_colors=[ROAD_C],
        line_colors=[(255, 196, 128), (196, 196, 255), (255, 128, 128)]
    ).astype(np.uint8)
    return colour, label, annotation


def _write_collection(tmp_path: Path, tool, *, kinds=("clean", "line", "bad"),
                      cell_name="A_test_cell", target_id="A_test_target",
                      asset="A", target_road="12345",
                      pose_probe_guardrails=True,
                      collect_schema="native536-p1-scaleup-collect-v2"):
    reg_dir = tmp_path / "registry"
    reg_dir.mkdir(parents=True, exist_ok=True)
    registry = {
        "schema": "native536-p1-exclusion-registry-v2",
        "reserved_targets": {
            "status": "locked",
            "validation": {"passed": True},
            "targets": [{
                "id": target_id, "asset": asset, "map": "italy",
                "road_id": target_road,
            }],
        },
        "sets": {"demo": {"records": [{
            "map": "italy", "road_id": "99999",
            "pos": [10000.0, 10000.0],
            "image_sha": "old-image-sha", "file_sha256": "old-file-sha",
            "label_sha": "old-label-sha",
        }]}},
    }
    registry_path = reg_dir / "exclusion_registry_test.json"
    registry_path.write_text(json.dumps(registry, indent=1), encoding="utf-8")
    reg_sha = _sha(registry_path)

    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({
        "schema": "native536-p1-scaleup-plan-v2",
        "map": "italy", "cells": [{"cell": cell_name}],
    }, indent=1), encoding="utf-8")

    coll_dir = tmp_path / "collection"
    cell_dir = coll_dir / cell_name
    cell_dir.mkdir(parents=True, exist_ok=False)
    frames = []
    for i, kind in enumerate(kinds):
        colour, label, annotation = _frame_arrays(kind)
        frame_path = cell_dir / f"frame_{i:05d}.npz"
        np.savez_compressed(
            frame_path, colour=colour, label=label,
            annotation=annotation, annotation_raw=annotation,
            label_source=np.asarray("beamng_tech_annotation"),
            palette_version=np.asarray("beamng_get_annotations_v1"))
        metrics = tool.v2.brightness_metrics(colour, label)
        quality = tool.guardrails.evaluate_frame_guardrails(
            metrics, "day", True, drive_in_lane=False)
        road0 = tool.guardrails.diagnose_road0_truncation(colour, label)
        frames.append({
            "cell": cell_name, "i": i,
            "path": f"{cell_name}/frame_{i:05d}.npz",
            "pos": [0.0, 0.0, 3.0], "heading": 0.0,
            "t_wall": 1797421050.0 + i,
            "road_id_live": target_road, "road_id_target": target_road,
            "route_road_id_ok": True,
            "brightness": metrics,
            "truth_quality": quality,
            "road0_diagnostic": road0,
            "eligible": bool(quality["ok"]),
            "pose_dedup": {"delta_pos_m": None, "delta_heading_deg": None,
                           "min_dist_m": 0.5, "min_heading_deg": 2.0},
            "road_pixels": int(np.count_nonzero(label == 1)),
            "line_pixels": int(np.count_nonzero(label == 2)),
            "background_or_unmapped_pixels": int(
                np.count_nonzero(label == 0)),
            "needs_line_review": bool(not np.any(label == 2)),
        })
    probe = {"ok": True, "drive_in_lane": False}
    if pose_probe_guardrails:
        probe["guardrails_version"] = tool.guardrails.SCHEMA
    cell_rec = {
        "cell": cell_name, "asset": asset, "stratum": "test_stratum",
        "registry_target_id": target_id, "map": "italy",
        "road_id": target_road,
        "requested": {
            "tod": "12:00", "weather_preset": "sunny", "headlights": 0,
            "quality_mode": "day", "frames": len(kinds),
            "drive_in_lane": False, "non_blocking": False,
            "start_node_index": None, "start_direction": None,
        },
        "headlights_verified": True,
        "status": "collected",
        "frames_saved": len(kinds),
        "environment": {"valid": True},
        "pose_probe": probe,
        "driving_state_issues": [],
        "warmup_moved_m": 30.0,
        "start_node_index": 1, "start_direction": 1,
        "start_heading": 0.0, "start_source": "locked_target",
    }
    collector = ROOT / "scripts" / "m5_native536_p1_scaleup_collect_v2.py"
    meta = {
        "schema": collect_schema,
        "created_at_utc": "2026-12-17T00:00:00+00:00",
        "script": {"path": "scripts/m5_native536_p1_scaleup_collect_v2.py",
                   "sha256": _sha(collector)},
        "registry": {"path": str(registry_path), "sha256": reg_sha},
        "plan": {"path": str(plan_path), "sha256": _sha(plan_path)},
        "map": "italy",
        "cells": [cell_rec],
        "frames": frames,
        "annotation": copy.deepcopy(ANNOTATION),
        "palette_version": "beamng_get_annotations_v1",
        "map_name_source": "session.get_current().level",
        "guardrails": {"version": tool.guardrails.SCHEMA},
        "collection_args": {"warmup_s": 8.0, "speed": 8.0, "rate": 4.0,
                            "min_dist_m": 0.5, "min_heading_deg": 2.0},
        "pose_dedup": {"min_dist_m": 0.5, "min_heading_deg": 2.0},
    }
    (coll_dir / "meta.json").write_text(
        json.dumps(meta, indent=1), encoding="utf-8")
    return coll_dir, registry_path, reg_sha


def test_export_v2_hardens_no_line_and_reports(tool, tmp_path):
    coll, registry, reg_sha = _write_collection(tmp_path, tool)
    out = tmp_path / "curated"
    report = tool.export_asset(
        "A", [coll], out, registry, reg_sha)
    assert report["schema"] == "native536-p1-scaleup-export-v2"
    assert report["guardrails"]["version"] == "native536-p1-guardrails-v2"
    row = report["cells"][0]
    assert row["eligible_frames_exported"] == 1
    assert row["source_frame_indices_exported"] == [0]
    assert "line_lower_present_on_lane_off_route" in row["dropped_by_reason"]
    assert row["straddle_evidence"]["frames_with_line_px_lower_gt_0"] == 0
    assert row["wrong_way_evidence"]["frames_flagged_exported"] == 0
    assert row["road0_evidence"]["frames_suspect_exported"] == 0
    assert row["lane_line_evidence"]["all_exported_passed"] is True
    meta = json.loads(
        (out / "run_a_test_cell" / "meta.json").read_text(encoding="utf-8"))
    assert meta["schema"] == "native536-p1-scaleup-curated-meta-v2"
    ann = json.loads(
        (out / "run_a_test_cell" / "annotation.json").read_text(
            encoding="utf-8"))
    assert ann["truth_provenance"]["generator"]["name"] == (
        "m5_native536_p1_scaleup_export_v2.py")


def test_export_v2_drops_road0_and_caps_fail_closed(tool, tmp_path):
    kinds = ("clean",) * 21 + ("half_road",)
    coll, registry, reg_sha = _write_collection(
        tmp_path / "ok", tool, kinds=kinds)
    report = tool.export_asset(
        "A", [coll], tmp_path / "ok" / "curated", registry, reg_sha)
    row = report["cells"][0]
    assert row["eligible_frames_exported"] == 21
    assert row["road0_dropped"] == 1
    assert row["source_frame_indices_dropped"] == [21]
    assert "road0_truncation_suspect" in row["dropped_by_reason"]
    assert row["road0_filter"]["guard_ok"] is True

    bad_dir = tmp_path / "bad"
    coll2, registry2, reg_sha2 = _write_collection(
        bad_dir, tool, kinds=("clean", "clean", "half_road"))
    out2 = bad_dir / "curated"
    with pytest.raises(tool.ExportError, match="road0 truncation"):
        tool.export_asset("A", [coll2], out2, registry2, reg_sha2)
    assert not out2.exists()


def test_export_v2_rejects_legacy_schema_and_probe(tool, tmp_path):
    coll, registry, reg_sha = _write_collection(
        tmp_path / "legacy", tool,
        collect_schema="native536-p1-scaleup-collect-v1")
    with pytest.raises(tool.ExportError, match="collector schema"):
        tool.export_asset(
            "A", [coll], tmp_path / "legacy" / "out", registry, reg_sha)

    coll2, registry2, reg_sha2 = _write_collection(
        tmp_path / "probe", tool, pose_probe_guardrails=False)
    with pytest.raises(tool.ExportError, match="pose_probe guardrails"):
        tool.export_asset(
            "A", [coll2], tmp_path / "probe" / "out", registry2, reg_sha2)


def test_quota_spec_fail_closed_and_applies(tool):
    cells = [
        {"cell": "c1", "stratum": "dark", "map": "italy",
         "target_id": "T1", "requested": {"non_blocking": False},
         "eligible_frames": [1] * 10},
        {"cell": "c2", "stratum": "shoulder", "map": "italy",
         "target_id": "T2", "requested": {"non_blocking": False},
         "eligible_frames": [1] * 5},
    ]
    with pytest.raises(tool.ExportError, match="explicit quota_spec"):
        tool.check_prereg_quotas("A", cells, None)
    spec = {
        "schema": tool.QUOTA_SPEC_SCHEMA,
        "asset": "A",
        "strata": {"dark": {"min": 8, "max": 12},
                   "shoulder": {"min": 4, "max": 8}},
        "total": {"min": 12, "max": 20},
        "routes_min": 2,
        "maps_min": 1,
        "required_maps_in_stratum": {"dark": ["italy"]},
    }
    out = tool.check_prereg_quotas("A", cells, spec)
    assert out["ok"] is True
    assert out["strata_frames"] == {"dark": 10, "shoulder": 5}
    with pytest.raises(tool.ExportError, match="quota check failed"):
        tool.check_prereg_quotas(
            "A", cells, dict(spec, total={"min": 100}))
    with pytest.raises(tool.ExportError, match="unknown keys"):
        tool.check_prereg_quotas("A", cells, dict(spec, extra=1))

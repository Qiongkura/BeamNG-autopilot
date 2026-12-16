"""Unit tests for the guarded P1 scaleup clean exporter."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from beamng_autopilot.experiments.credentials import (  # noqa: E402
    folder_road_credential,
    read_dir_credentials,
    truth_verified,
)
from beamng_autopilot_tech.annotations import to_label  # noqa: E402


@pytest.fixture(scope="module")
def tool():
    name = "_p1_scaleup_export_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_native536_p1_scaleup_export.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def collect_v2():
    name = "_p1_scaleup_export_v2_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_native536_p1_pilot_collect_v2.py")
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

# 403 x 536, matching frozen P1 dimensions.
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
        # Valid labels/annotation alignment, but road pixels are near black
        # so the frozen truth-quality gate must reject this frame.
        colour[:] = (4, 4, 4)
    if kind == "checker_rtq":
        # Bright, abundant road pixels that pass the collector brightness /
        # truth-quality gate but form an isolated 1-px checkerboard, so the
        # exporter's aligned road_truth_quality check flags ``checker``.
        annotation[:] = BG_C
        road_mask = np.zeros((H, W), dtype=bool)
        y0 = int(H * 0.20)
        ys = np.arange(y0, H)[:, None]
        xs = np.arange(W)[None, :]
        road_mask[y0:, :] = ((ys + xs) % 2 == 0)
        annotation[road_mask] = ROAD_C
        colour[:] = (40, 40, 40)
        colour[road_mask] = (180, 180, 180)
    label = to_label(annotation,
                     road_colors=[ROAD_C],
                     line_colors=[(255, 196, 128), (196, 196, 255),
                                  (255, 128, 128)]).astype(np.uint8)
    return colour, label, annotation


def _write_collection(tmp_path: Path, tool, collect_v2, *,
                      kinds=("clean", "line", "bad"),
                      cell_name="A_test_cell",
                      target_id="A_test_target",
                      asset="A", cell_asset="A",
                      status="collected",
                      registry_extra_records=None,
                      registry_sha_override=None,
                      tamper_frame=None,
                      route_bad_indices=(),
                      omit_sky_class=False,
                      target_road="12345"):
    reg_dir = tmp_path / "registry"
    reg_dir.mkdir(parents=True, exist_ok=True)
    records = [{
        "map": "italy", "road_id": "99999", "pos": [10000.0, 10000.0],
        "image_sha": "old-image-sha", "file_sha256": "old-file-sha",
        "label_sha": "old-label-sha",
    }]
    if registry_extra_records:
        records = registry_extra_records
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
        "sets": {"demo": {"records": records}},
    }
    registry_path = reg_dir / "exclusion_registry_test.json"
    registry_path.write_text(json.dumps(registry, indent=1), encoding="utf-8")
    reg_sha = _sha(registry_path)

    plan_path = tmp_path / "plan.json"
    plan = {
        "schema": "native536-p1-scaleup-plan-v1",
        "map": "italy",
        "cells": [{"cell": cell_name}],
    }
    plan_path.write_text(json.dumps(plan, indent=1), encoding="utf-8")

    coll_dir = tmp_path / "collection"
    cell_dir = coll_dir / cell_name
    cell_dir.mkdir(parents=True, exist_ok=False)
    frames = []
    route_bad = set(route_bad_indices or ())
    for i, kind in enumerate(kinds):
        colour, label, annotation = _frame_arrays(kind)
        frame_path = cell_dir / f"frame_{i:05d}.npz"
        saved_colour = colour
        if tamper_frame == i:
            saved_colour = colour.copy()
            saved_colour[int(H * 0.40):, :] = (120, 120, 120)
        np.savez_compressed(
            frame_path,
            colour=saved_colour, label=label, annotation=annotation,
            annotation_raw=annotation,
            label_source=np.asarray("beamng_tech_annotation"),
            palette_version=np.asarray("beamng_get_annotations_v1"),
        )
        # Metadata metrics reflect the pre-tamper frame (if any), so a tamper
        # contradicts recomputation in the exporter.
        metrics = collect_v2.brightness_metrics(colour, label)
        quality = collect_v2.evaluate_truth_quality(metrics, "day", True)
        route_ok = i not in route_bad
        if not route_ok:
            quality = dict(quality)
            quality["ok"] = False
            quality["reasons"] = list(quality["reasons"]) + [
                "route_road_id_mismatch"]
        frames.append({
            "cell": cell_name, "i": i,
            "path": f"{cell_name}/frame_{i:05d}.npz",
            "pos": [0.0, 0.0, 3.0], "heading": 0.0,
            "t_wall": 1797421050.0 + i,
            "road_id_live": target_road if route_ok else "99998",
            "road_id_target": target_road,
            "route_road_id_ok": route_ok,
            "brightness": metrics,
            "truth_quality": quality,
            "eligible": bool(quality["ok"] and route_ok),
            "pose_dedup": {"delta_pos_m": None, "delta_heading_deg": None,
                           "min_dist_m": 0.5, "min_heading_deg": 2.0},
            "road_pixels": int(np.count_nonzero(label == 1)),
            "line_pixels": int(np.count_nonzero(label == 2)),
            "background_or_unmapped_pixels": int(
                np.count_nonzero(label == 0)),
            "needs_line_review": bool(not np.any(label == 2)),
        })
    cell_rec = {
        "cell": cell_name, "asset": cell_asset, "stratum": "test_stratum",
        "registry_target_id": target_id, "map": "italy",
        "road_id": target_road,
        "requested": {
            "tod": "12:00", "weather_preset": "sunny", "headlights": 0,
            "quality_mode": "day", "frames": len(kinds),
            "drive_in_lane": False, "non_blocking": False,
            "start_node_index": None, "start_direction": None,
        },
        "headlights_verified": True,
        "status": status,
        "frames_saved": len(kinds),
        "environment": {"valid": True},
        "pose_probe": {"ok": True, "drive_in_lane": False},
        "driving_state_issues": [],
        "warmup_moved_m": 30.0,
        "start_node_index": 1,
        "start_direction": 1,
        "start_heading": 0.0,
        "start_source": "locked_target",
    }
    annotation_meta = copy.deepcopy(ANNOTATION)
    if omit_sky_class:
        annotation_meta["annotation_classes"].pop("SKY", None)
    meta = {
        "schema": "native536-p1-scaleup-collect-v1",
        "created_at_utc": "2026-12-16T00:00:00+00:00",
        "script": {
            "path": "scripts/m5_native536_p1_scaleup_collect.py",
            "sha256": _sha(ROOT / "scripts" / "m5_native536_p1_scaleup_collect.py"),
        },
        "registry": {"path": str(registry_path), "sha256": reg_sha},
        "plan": {"path": str(plan_path), "sha256": _sha(plan_path)},
        "map": "italy",
        "cells": [cell_rec],
        "frames": frames,
        "annotation": annotation_meta,
        "palette_version": "beamng_get_annotations_v1",
        "map_name_source": "session.get_current().level",
        "collection_args": {"warmup_s": 8.0, "speed": 8.0, "rate": 4.0,
                            "min_dist_m": 0.5, "min_heading_deg": 2.0},
        "pose_dedup": {"min_dist_m": 0.5, "min_heading_deg": 2.0},
    }
    (coll_dir / "meta.json").write_text(
        json.dumps(meta, indent=1), encoding="utf-8")
    return {
        "collection_dir": coll_dir,
        "registry_path": registry_path,
        "registry_sha": registry_sha_override or reg_sha,
        "plan_path": plan_path,
        "cell_name": cell_name,
        "target_id": target_id,
    }


def test_export_happy_path_credentials_behavior_and_leakage(tmp_path, tool,
                                                            collect_v2):
    fx = _write_collection(tmp_path, tool, collect_v2,
                           kinds=("clean", "line", "bad"))
    out_dir = tmp_path / "curated_a"
    report = tool.export_asset(
        "A", [fx["collection_dir"]], out_dir, fx["registry_path"],
        fx["registry_sha"])
    assert report["all_checks_passed"] is True
    assert report["human_line_signoff"] is False
    assert report["totals"]["source_frames_saved"] == 3
    assert report["totals"]["eligible_frames_exported"] == 2
    assert report["totals"]["dropped_frames"] == 1
    assert report["leakage"]["all_ok"] is True
    assert report["policy"]["asset_role"] == "asset_a_eval_only_holdout"
    assert report["policy"]["label_usage"] == "evaluation_only"

    run_dir = out_dir / tool.run_dir_name(fx["cell_name"])
    assert len(list(run_dir.glob("frame_*.npz"))) == 2
    assert not (run_dir / "frame_00002.npz").exists()
    ann = json.loads((run_dir / "annotation.json").read_text(encoding="utf-8"))
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert truth_verified(ann) is True
    assert ann["label_source"] == "engine_verified"
    assert ann["truth_contract"] == "v1"
    assert ann["label_usage"] == "evaluation_only"
    assert ann["asset_role"] == "asset_a_eval_only_holdout"
    assert ann["channels"]["ROAD"]["status"] == "measured"
    assert ann["channels"]["LINE"]["status"] == "measured"
    assert ann["channels"]["SHOULDER"]["status"] == "unknown"
    assert ann["channels"]["ROLE"]["status"] == "unknown"
    assert len(ann["frames"]) == 2
    assert ann["frames"][1]["source_frame_index"] == 1
    assert ann["frames"][1]["line_px"] == 6 * (int(H * 0.87) - int(H * 0.62))
    assert ann["frames"][1]["line_px_right_lower"] > 0
    assert ann["frames"][1]["truth_quality"]["ok"] is True
    assert ann["frames"][1]["center_straddle_frac"] == 0.0
    assert ann["frames"][0]["line_px"] == 0
    beh = ann["line_annotation_behavior"]
    assert beh["frames_total"] == 2
    assert beh["frames_with_any_line"] == 1
    assert beh["frames_with_right_lower_line"] == 1
    assert beh["right_lower_line2_detected"] is True
    assert beh["annotation_line_class_px"]["SOLID_LINE"]["px_full_total"] > 0
    assert beh["annotation_line_class_px"]["SOLID_LINE"]["px_right_lower_total"] > 0
    assert ann["route_line_annotation_behavior"]["frames_with_any_line"] == 1

    assert meta["schema"] == "native536-p1-scaleup-curated-meta-v1"
    assert meta["map_name"] == "italy"
    assert meta["map_name_source"] == "session.get_current().level"
    assert meta["source_id"] == (
        "p1_scaleup_20261216_" + fx["target_id"])
    assert meta["asset_role"] == "asset_a_eval_only_holdout"
    assert [f["source_frame_index"] for f in meta["frames"]] == [0, 1]
    assert meta["frames"][0]["path"] == (
        f"{run_dir.name}/frame_00000.npz")
    cred = read_dir_credentials(run_dir)
    assert cred["label_source"] == "engine_verified"
    assert cred["truth_verified"] is True
    assert folder_road_credential(run_dir)["status"] == "measured"
    cell_report = report["cells"][0]
    assert cell_report["source_frame_indices_dropped"] == [2]
    assert cell_report["eligible_frames_exported"] == 2
    assert cell_report["straddle_evidence"]["frames_above_0_25"] == 0
    assert cell_report["leakage"]["min_distance_to_exclusions_m"] > 500.0
    # Root report stays inside the curated dir by default.
    assert (out_dir / "export_report.json").is_file()


def test_export_refuses_registry_sha_mismatch(tmp_path, tool, collect_v2):
    fx = _write_collection(tmp_path, tool, collect_v2)
    out_dir = tmp_path / "curated_bad_sha"
    with pytest.raises(tool.ExportError, match="registry SHA256 mismatch"):
        tool.export_asset(
            "A", [fx["collection_dir"]], out_dir, fx["registry_path"], "0" * 64)
    assert not out_dir.exists()


def test_export_refuses_incomplete_cell(tmp_path, tool, collect_v2):
    fx = _write_collection(tmp_path, tool, collect_v2, status="partial")
    out_dir = tmp_path / "curated_partial"
    with pytest.raises(tool.ExportError, match="not collected"):
        tool.export_asset(
            "A", [fx["collection_dir"]], out_dir, fx["registry_path"],
            fx["registry_sha"])
    assert not out_dir.exists()


def test_export_refuses_quality_contradiction(tmp_path, tool, collect_v2):
    fx = _write_collection(tmp_path, tool, collect_v2,
                           kinds=("clean", "line"), tamper_frame=0)
    out_dir = tmp_path / "curated_tamper"
    with pytest.raises(tool.ExportError, match="contradict"):
        tool.export_asset(
            "A", [fx["collection_dir"]], out_dir, fx["registry_path"],
            fx["registry_sha"])
    assert not out_dir.exists()


def test_export_refuses_road_id_leakage(tmp_path, tool, collect_v2):
    records = [{
        "map": "italy", "road_id": "12345", "pos": [10000.0, 10000.0],
        "image_sha": "old-image-sha", "file_sha256": "old-file-sha",
        "label_sha": "old-label-sha",
    }]
    fx = _write_collection(
        tmp_path, tool, collect_v2, kinds=("clean",),
        registry_extra_records=records)
    out_dir = tmp_path / "curated_leak_road"
    with pytest.raises(tool.ExportError, match="leakage/exclusion check failed"):
        tool.export_asset(
            "A", [fx["collection_dir"]], out_dir, fx["registry_path"],
            fx["registry_sha"])
    assert not out_dir.exists()


def test_export_refuses_distance_leakage(tmp_path, tool, collect_v2):
    records = [{
        "map": "italy", "road_id": "99999", "pos": [100.0, 0.0],
        "image_sha": "old-image-sha", "file_sha256": "old-file-sha",
        "label_sha": "old-label-sha",
    }]
    fx = _write_collection(
        tmp_path, tool, collect_v2, kinds=("clean",),
        registry_extra_records=records)
    out_dir = tmp_path / "curated_leak_dist"
    with pytest.raises(tool.ExportError, match="leakage/exclusion check failed"):
        tool.export_asset(
            "A", [fx["collection_dir"]], out_dir, fx["registry_path"],
            fx["registry_sha"])
    assert not out_dir.exists()


def test_export_refuses_content_hash_leakage(tmp_path, tool, collect_v2):
    colour, _label, _ann = _frame_arrays("clean")
    content_sha = hashlib.sha256(colour.tobytes()).hexdigest()
    records = [{
        "map": "italy", "road_id": "99999", "pos": [10000.0, 10000.0],
        "image_sha": content_sha, "file_sha256": "old-file-sha",
        "label_sha": "old-label-sha",
    }]
    fx = _write_collection(
        tmp_path, tool, collect_v2, kinds=("clean",),
        registry_extra_records=records)
    out_dir = tmp_path / "curated_leak_content"
    with pytest.raises(tool.ExportError, match="leakage/exclusion check failed"):
        tool.export_asset(
            "A", [fx["collection_dir"]], out_dir, fx["registry_path"],
            fx["registry_sha"])
    assert not out_dir.exists()


def test_export_refuses_overwrite_and_marks_read_only(tmp_path, tool,
                                                      collect_v2):
    fx = _write_collection(tmp_path, tool, collect_v2,
                           kinds=("clean", "line"))
    out_dir = tmp_path / "curated_ro"
    report = tool.export_asset(
        "A", [fx["collection_dir"]], out_dir, fx["registry_path"],
        fx["registry_sha"], mark_read_only=True)
    assert report["totals"]["eligible_frames_exported"] == 2
    files = [p for p in out_dir.rglob("*") if p.is_file()]
    assert files
    try:
        for p in files:
            assert not (p.stat().st_mode & stat.S_IWUSR)
        with pytest.raises(tool.ExportError, match="refusing to overwrite"):
            tool.export_asset(
                "A", [fx["collection_dir"]], out_dir, fx["registry_path"],
                fx["registry_sha"])
    finally:
        for p in files:
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)


def test_asset_b_policy_and_dropped_reasons(tmp_path, tool, collect_v2):
    fx = _write_collection(
        tmp_path, tool, collect_v2, kinds=("clean", "bad"),
        cell_name="B_test_cell", target_id="B_test_target",
        asset="B", cell_asset="B", target_road="54321")
    out_dir = tmp_path / "curated_b"
    report = tool.export_asset(
        "B", [fx["collection_dir"]], out_dir, fx["registry_path"],
        fx["registry_sha"])
    assert report["policy"]["asset_role"] == "asset_b_training_expansion"
    assert report["policy"]["label_usage"] == "training_expansion_only"
    assert report["totals"]["eligible_frames_exported"] == 1
    assert report["totals"]["dropped_frames"] == 1
    assert report["totals"]["dropped_by_reason"]
    run_dir = out_dir / tool.run_dir_name("B_test_cell")
    ann = json.loads((run_dir / "annotation.json").read_text(encoding="utf-8"))
    assert ann["label_usage"] == "training_expansion_only"
    assert ann["line_annotation_behavior"]["right_lower_line2_detected"] is False
    assert ann["forbidden_uses"]


def test_ineligible_rtq_bad_frame_does_not_block_export(tmp_path, tool,
                                                        collect_v2):
    fx = _write_collection(
        tmp_path, tool, collect_v2, kinds=("clean", "checker_rtq"),
        route_bad_indices=(1,))
    out_dir = tmp_path / "curated_ineligible_rtq"
    report = tool.export_asset(
        "A", [fx["collection_dir"]], out_dir, fx["registry_path"],
        fx["registry_sha"])
    assert report["all_checks_passed"] is True
    assert report["totals"]["source_frames_saved"] == 2
    assert report["totals"]["eligible_frames_before_rtq_filter"] == 1
    assert report["totals"]["eligible_rtq_dropped_frames"] == 0
    assert report["totals"]["ineligible_frames_with_rtq_bad"] == 1
    assert report["totals"]["eligible_frames_exported"] == 1
    cell = report["cells"][0]
    assert cell["eligible_frames_exported"] == 1
    assert cell["eligible_rtq_dropped"] == 0
    assert cell["source_frame_indices_dropped"] == [1]
    assert cell["dropped_by_reason"].get("road_truth_quality:checker") == 1
    assert cell["dropped_by_reason"].get("route_road_id_mismatch") == 1
    assert cell["rtq_filter"]["ineligible_frames_with_rtq_bad"] == 1
    detail = cell["rtq_filter"]["ineligible_rtq_bad_details"][0]
    assert detail["collector_eligible"] is False
    assert detail["road_truth_quality"]["bad"] == ["checker"]
    run_dir = out_dir / tool.run_dir_name(fx["cell_name"])
    assert len(list(run_dir.glob("frame_*.npz"))) == 1


def test_eligible_rtq_bad_frame_is_dropped_and_recorded(tmp_path, tool,
                                                       collect_v2):
    fx = _write_collection(
        tmp_path, tool, collect_v2,
        kinds=("clean",) * 20 + ("checker_rtq",))
    out_dir = tmp_path / "curated_single_rtq_drop"
    report = tool.export_asset(
        "A", [fx["collection_dir"]], out_dir, fx["registry_path"],
        fx["registry_sha"])
    assert report["all_checks_passed"] is True
    assert report["totals"]["eligible_frames_before_rtq_filter"] == 21
    assert report["totals"]["eligible_rtq_dropped_frames"] == 1
    assert report["totals"]["ineligible_frames_with_rtq_bad"] == 0
    assert report["totals"]["eligible_frames_exported"] == 20
    assert report["totals"]["dropped_frames"] == 1
    cell = report["cells"][0]
    assert cell["eligible_rtq_dropped"] == 1
    assert cell["eligible_rtq_drop_frac"] == round(1 / 21, 6)
    assert cell["source_frame_indices_dropped"] == [20]
    assert cell["dropped_by_reason"] == {"road_truth_quality:checker": 1}
    rtq = cell["rtq_filter"]
    assert rtq["guard_ok"] is True
    assert rtq["eligible_rtq_dropped"] == 1
    assert rtq["ineligible_frames_with_rtq_bad"] == 0
    detail = rtq["eligible_rtq_dropped_details"][0]
    assert detail["source_frame_index"] == 20
    assert detail["collector_eligible"] is True
    assert detail["road_truth_quality"]["bad"] == ["checker"]
    assert detail["drop_reasons"] == ["road_truth_quality:checker"]
    run_dir = out_dir / tool.run_dir_name(fx["cell_name"])
    assert len(list(run_dir.glob("frame_*.npz"))) == 20
    ann = json.loads((run_dir / "annotation.json").read_text(encoding="utf-8"))
    assert len(ann["frames"]) == 20
    assert all(
        f["road_truth_quality"]["bad"] == [] and
        f["road_truth_quality"]["sky_checked"] is True
        for f in ann["frames"])


def test_eligible_rtq_drop_rate_over_five_percent_is_blocked(
        tmp_path, tool, collect_v2):
    fx = _write_collection(
        tmp_path, tool, collect_v2,
        kinds=("clean",) * 9 + ("checker_rtq",))
    out_dir = tmp_path / "curated_rtq_rate"
    with pytest.raises(tool.ExportError,
                       match="road_truth_quality drop rate"):
        tool.export_asset(
            "A", [fx["collection_dir"]], out_dir, fx["registry_path"],
            fx["registry_sha"])
    assert not out_dir.exists()


def test_rtq_sky_unchecked_is_hard_blocked(tmp_path, tool, collect_v2):
    fx = _write_collection(
        tmp_path, tool, collect_v2, kinds=("clean",),
        omit_sky_class=True)
    out_dir = tmp_path / "curated_rtq_sky"
    with pytest.raises(tool.ExportError, match="sky check failed"):
        tool.export_asset(
            "A", [fx["collection_dir"]], out_dir, fx["registry_path"],
            fx["registry_sha"])
    assert not out_dir.exists()


def test_min_cell_export_frames_guard(tmp_path, tool, collect_v2):
    fx = _write_collection(
        tmp_path, tool, collect_v2, kinds=("clean", "line"))
    out_dir = tmp_path / "curated_cell_min"
    with pytest.raises(tool.ExportError, match="cell minimum 3"):
        tool.export_asset(
            "A", [fx["collection_dir"]], out_dir, fx["registry_path"],
            fx["registry_sha"],
            min_cell_export_frames={fx["cell_name"]: 3})
    assert not out_dir.exists()


def _quota_cell(cell, stratum, mp, target, n, non_blocking=False):
    return {
        "cell": cell,
        "stratum": stratum,
        "map": mp,
        "target_id": target,
        "requested": {"non_blocking": non_blocking},
        "eligible_frames": [None] * n,
    }


def test_prereg_quota_checks(tool):
    a_cells = [
        _quota_cell("a_industry", "lowlight_dawn_night", "industrial",
                    "A_lowlight", 38),
        _quota_cell("a_hirochi_day", "day_clear_bright_concrete",
                    "hirochi_raceway", "A_day", 67),
        _quota_cell("a_rain", "diagnostic_rain", "hirochi_raceway",
                    "L2_rain", 20, True),
        _quota_cell("a_fog", "diagnostic_fog", "hirochi_raceway",
                    "L2_fog", 20, True),
        _quota_cell("a_small", "right_dirt_shoulder_negative",
                    "small_island", "A_small", 30),
        _quota_cell("a_it44989", "lowlight_dawn_night", "italy",
                    "A_it44989", 30),
        _quota_cell("a_it45079", "right_dirt_shoulder_negative", "italy",
                    "A_it45079", 40),
        _quota_cell("a_jungle", "dappled_tree_shadow", "jungle_rock_island",
                    "A_jungle", 65),
    ]
    res_a = tool.check_prereg_quotas("A", a_cells)
    assert res_a["ok"] is True
    assert res_a["total_exported_frames"] == 310
    assert res_a["blocking_total_frames"] == 270
    assert res_a["blocking_strata_frames"] == {
        "lowlight_dawn_night": 68,
        "day_clear_bright_concrete": 67,
        "right_dirt_shoulder_negative": 70,
        "dappled_tree_shadow": 65,
    }
    assert res_a["non_blocking_diagnostics_frames"] == {
        "diagnostic_rain": 20, "diagnostic_fog": 20}
    a_bad = copy.deepcopy(a_cells)
    a_bad[0]["eligible_frames"] = [None] * 29
    with pytest.raises(tool.ExportError, match="prereg quota check failed"):
        tool.check_prereg_quotas("A", a_bad)

    b_cells = [
        _quota_cell("b_italy", "dark_background_lowlight_training", "italy",
                    "B_italy", 101),
        _quota_cell("b_jungle", "dark_background_lowlight_training",
                    "jungle_rock_island", "B_jungle", 81),
        _quota_cell("b_fwd", "right_dirt_shoulder_negative", "italy",
                    "B_shoulder", 55),
        _quota_cell("b_rev", "right_dirt_shoulder_negative", "italy",
                    "B_shoulder", 52),
    ]
    res_b = tool.check_prereg_quotas("B", b_cells)
    assert res_b["ok"] is True
    assert res_b["total_exported_frames"] == 289
    assert res_b["strata_frames"] == {
        "dark_background_lowlight_training": 182,
        "right_dirt_shoulder_negative": 107,
    }
    assert res_b["dark_maps"] == ["italy", "jungle_rock_island"]
    b_bad = copy.deepcopy(b_cells)
    b_bad[1]["eligible_frames"] = [None] * 78
    with pytest.raises(tool.ExportError, match="prereg quota check failed"):
        tool.check_prereg_quotas("B", b_bad)

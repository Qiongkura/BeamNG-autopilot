"""Unit tests for the read-only P1 pilot audit."""
from __future__ import annotations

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


@pytest.fixture(scope="module")
def tool():
    name = "_p1_pilot_audit_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_native536_p1_pilot_audit.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_inspect_frame_and_isolation(tool, tmp_path):
    colour = np.zeros((12, 16, 3), dtype=np.uint8)
    colour[:] = 90
    label = np.zeros((12, 16), dtype=np.uint8)
    label[6:, :] = 1
    path = tmp_path / "frame.npz"
    np.savez_compressed(path, colour=colour, label=label,
                        label_source=np.asarray("beamng_tech_annotation"))
    insp = tool.inspect_frame(path)
    assert len(insp["file_sha256"]) == 64
    assert len(insp["image_sha"]) == 64
    assert len(insp["label_sha"]) == 64
    assert insp["label_source"] == "beamng_tech_annotation"
    assert insp["colour"].shape == (12, 16, 3)
    assert insp["label"].shape == (12, 16)

    registry = {
        "reserved_targets": {"targets": [
            {"id": "T1", "map": "italy", "road_id": "45075"}]},
        "sets": {"demo": {"records": [
            {"image_sha": "img-x", "file_sha256": "file-x",
             "map": "italy", "road_id": "99999",
             "pos": [0.0, 0.0]},
        ]}},
    }
    index = tool.registry_index(registry)
    assert index["roads_by_map"]["italy"] == ["99999"]
    hashes = {"image_sha": insp["image_sha"],
              "file_sha256": insp["file_sha256"]}
    far = {"map": "italy", "road_id": "45075", "pos": [1000.0, 0.0]}
    res = tool.check_frame_isolation(far, hashes, registry, index)
    assert res["ok"] is True
    assert res["min_distance_to_exclusions_m"] == pytest.approx(1000.0)
    close = {"map": "italy", "road_id": "45075", "pos": [100.0, 0.0]}
    res = tool.check_frame_isolation(close, hashes, registry, index)
    assert res["ok"] is False
    assert res["min_distance_to_exclusions_m"] == pytest.approx(100.0)
    overlap = {"map": "italy", "road_id": "99999", "pos": [1000.0, 0.0]}
    assert tool.check_frame_isolation(overlap, hashes, registry,
                                      index)["road_id_overlap"] is True
    wrong = {"map": "italy", "road_id": "12345", "pos": [1000.0, 0.0]}
    res = tool.check_frame_isolation(wrong, hashes, registry, index)
    assert res["matches_reserved_target"] is False
    assert res["ok"] is False
    hit = {"image_sha": "img-x", "file_sha256": insp["file_sha256"]}
    res = tool.check_frame_isolation(far, hit, registry, index)
    assert res["content_hash_collision"] is True
    assert res["ok"] is False
    hit2 = {"image_sha": insp["image_sha"], "file_sha256": "file-x"}
    assert tool.check_frame_isolation(far, hit2, registry,
                                      index)["file_hash_collision"] is True


def _make_frame(path: Path, colour_value: int) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = 300, 400
    colour = np.full((h, w, 3), colour_value, dtype=np.uint8)
    label = np.zeros((h, w), dtype=np.uint8)
    label[120:, :] = 1
    label[:40, :] = 0
    colour[:40, :, :] = 20
    np.savez_compressed(path, colour=colour, label=label,
                        label_source=np.asarray("beamng_tech_annotation"))
    # metrics computed by the frozen collector helper
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_p1_collect_for_test",
        ROOT / "scripts" / "m5_native536_p1_pilot_collect.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_p1_collect_for_test"] = mod
    spec.loader.exec_module(mod)
    metrics = mod.brightness_metrics(colour, label)
    quality = mod.evaluate_truth_quality(metrics, "day", True)
    return {"metrics": metrics, "quality": quality}


def _write_audit_inputs(tmp_path: Path):
    color_ok = 120
    reg = {
        "schema": "native536-p1-exclusion-registry-v1",
        "reserved_targets": {
            "targets": [{"id": "T1", "map": "italy", "road_id": "45075",
                         "asset": "A"}]},
        "sets": {"demo": {"records": [
            {"image_sha": "excluded-image", "file_sha256": "excluded-file",
             "map": "italy", "road_id": "99999", "pos": [0.0, 0.0]}]}},
    }
    reg_path = tmp_path / "registry.json"
    reg_path.write_text(json.dumps(reg), encoding="utf-8")
    plan = {
        "schema": "native536-p1-pilot-plan-v1",
        "cells": [
            {"cell": "D1", "asset": "A", "stratum": "d",
             "registry_target_id": "T1", "map": "italy",
             "road_id": "45075", "tod": "12:00",
             "weather_preset": "sunny", "headlights": 0,
             "frames": 2, "quality_mode": "day", "non_blocking": False},
            {"cell": "L2_demo", "asset": "L2", "stratum": "diag",
             "registry_target_id": "T1", "map": "italy",
             "road_id": "45075", "tod": "12:00",
             "weather_preset": "rainy", "headlights": 0,
             "frames": 1, "quality_mode": "diagnostic",
             "non_blocking": True},
        ],
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    frames = []
    cells_meta = []
    specs = [("D1", 0, 0, 1), ("L2_demo", 0, 1, 1)]
    for cid, i, x_offset, saved in specs:
        fpath = pilot / cid / f"frame_{i:05d}.npz"
        info = _make_frame(fpath, color_ok)
        frames.append({
            "cell": cid, "i": i, "path": f"{cid}/frame_{i:05d}.npz",
            "pos": [1000.0 + x_offset, 0.0, 10.0],
            "heading": 0.0, "t_wall": 1.0,
            "road_id_live": "45075", "road_id_target": "45075",
            "route_road_id_ok": True,
            "brightness": info["metrics"],
            "truth_quality": info["quality"],
            "eligible": True,
        })
    for cell in plan["cells"]:
        cells_meta.append({
            "cell": cell["cell"], "asset": cell["asset"],
            "stratum": cell["stratum"],
            "registry_target_id": "T1", "map": "italy",
            "road_id": "45075",
            "requested": {"tod": "12:00",
                          "weather_preset": cell["weather_preset"],
                          "headlights": 0,
                          "quality_mode": cell["quality_mode"],
                          "frames": cell["frames"],
                          "non_blocking": cell["non_blocking"]},
            "status": "partial_1_of_2" if cell["cell"] == "D1"
                      else "collected",
            "frames_saved": 1 if cell["cell"] == "D1" else 1,
            "environment": {"valid": True, "weather_requested":
                            cell["weather_preset"],
                            "weather_after": cell["weather_preset"],
                            "tod_requested": "12:00",
                            "tod_after": "12:00:00",
                            "weather_matches": True, "tod_matches": True},
            "lights_sent": True,
            "lights_readback": {"lowbeam": 0.0},
            "headlights_verified": True,
            "pose_probe": {"ok": True},
        })
    meta = {
        "schema": "native536-p1-pilot-collect-v1",
        "created_at_utc": "2026-12-15T00:00:00+00:00",
        "script": {"path": "scripts/m5_native536_p1_pilot_collect.py",
                   "sha256": _sha_file(
                       ROOT / "scripts" / "m5_native536_p1_pilot_collect.py")},
        "registry": {"path": str(reg_path), "sha256": _sha_file(reg_path)},
        "plan": {"path": str(plan_path), "sha256": _sha_file(plan_path)},
        "map": "italy", "cells": cells_meta, "frames": frames,
        "annotation": {"label_source": "beamng_tech_annotation"},
    }
    (pilot / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return pilot, reg_path, plan_path


def test_build_audit_end_to_end_flags_incomplete_blocking_cell(tool,
                                                               tmp_path):
    pilot, reg_path, plan_path = _write_audit_inputs(tmp_path)
    out = tmp_path / "audit_out"
    audit = tool.build_audit(pilot, reg_path, plan_path, out)
    assert audit["checks"]["schema_ok"] is True
    assert audit["checks"]["registry_sha_matches_meta"] is True
    assert audit["checks"]["plan_sha_matches_meta"] is True
    assert audit["checks"]["collector_sha_matches_file"] is True
    assert audit["checks"]["label_source_ok"] is True
    assert audit["checks"]["env_readback_ok"] is True
    assert audit["checks"]["headlights_verified_ok"] is True
    assert audit["checks"]["route_road_id_ok"] is True
    assert audit["checks"]["isolation_ok"] is True
    assert audit["checks"]["truth_recompute_ok"] is True
    assert audit["checks"]["blocking_cells_complete"] is False
    assert audit["checks"]["pilot_integrity_pass"] is False
    assert audit["totals"]["frames_saved"] == 2
    assert audit["totals"]["frames_eligible"] == 2
    assert (out / "contact_sheet.png").is_file()
    assert (out / "lowlight_mosaic.png").is_file()
    assert audit["mosaics"]["contact_sheet"]["sha256"]
    assert audit["mosaics"]["lowlight_mosaic"]["sha256"]
    assert [c["cell"] for c in audit["cells"]] == ["D1", "L2_demo"]
    # tampered brightness meta must fail recompute consistency
    meta_path = pilot / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["frames"][0]["truth_quality"]["ok"] = False
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    audit2 = tool.build_audit(pilot, reg_path, plan_path, tmp_path / "a2")
    assert audit2["checks"]["truth_recompute_ok"] is False
    assert audit2["checks"]["pilot_integrity_pass"] is False


def test_hist_image_uses_shared_luma_axis(tool, tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_p1_collect_hist_test",
        ROOT / "scripts" / "m5_native536_p1_pilot_collect.py")
    collector = importlib.util.module_from_spec(spec)
    sys.modules["_p1_collect_hist_test"] = collector
    spec.loader.exec_module(collector)
    colour = np.full((60, 80, 3), 60, dtype=np.uint8)
    label = np.zeros((60, 80), dtype=np.uint8)
    label[20:, :] = 1
    img = tool._hist_image(colour, label, collector, width=300, height=225)
    assert img.size == (300, 225)
    px = img.load()
    x20 = int(round(tool._hist_x(20, 300)))
    x120 = int(round(tool._hist_x(120, 300)))
    assert x20 < x120
    y_mid = tool.HIST_PLOT_TOP + 5
    assert px[x20, y_mid] == (0, 0, 0)
    assert px[x120, y_mid] == (120, 120, 255)
    # reference lines live inside the shared plot area, not per-class panes
    assert tool.HIST_PLOT_LEFT < x20 < x120 < 300 - tool.HIST_PLOT_RIGHT_PAD
    # rendered background curve must be distinguishable from blank canvas
    changed = sum(1 for y in range(tool.HIST_PLOT_TOP,
                                   225 - tool.HIST_PLOT_BOTTOM_PAD)
                  for x in range(tool.HIST_PLOT_LEFT,
                                 300 - tool.HIST_PLOT_RIGHT_PAD)
                  if px[x, y] != (250, 250, 250))
    assert changed > 20

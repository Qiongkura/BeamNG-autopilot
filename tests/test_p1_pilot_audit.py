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

    # new maps with zero exclusion metadata pass isolation vacuously
    new_reg = {
        "reserved_targets": {"targets": [
            {"id": "N1", "map": "small_island", "road_id": "27782"}]},
        "sets": {"demo": {"records": []}},
    }
    new_index = tool.registry_index(new_reg)
    fresh = {"map": "small_island", "road_id": "27782", "pos": [0.0, 0.0]}
    fresh_res = tool.check_frame_isolation(fresh, hashes, new_reg, new_index)
    assert fresh_res["no_same_map_exclusions"] is True
    assert fresh_res["distance_ok"] is True
    assert fresh_res["ok"] is True
    # partial map metadata (road ids but no positions) still fails closed
    partial = {
        "reserved_targets": {"targets": [
            {"id": "N1", "map": "small_island", "road_id": "27782"}]},
        "sets": {"demo": {"records": [
            {"map": "small_island", "road_id": "99999"}]}},
    }
    partial_res = tool.check_frame_isolation(
        fresh, hashes, partial, tool.registry_index(partial))
    assert partial_res["no_same_map_exclusions"] is False
    assert partial_res["distance_ok"] is False
    assert partial_res["ok"] is False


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


def _make_custom_frame(path: Path, road_value: int, bg_value: int) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = 300, 400
    colour = np.empty((h, w, 3), dtype=np.uint8)
    colour[:150] = bg_value
    colour[150:] = road_value
    label = np.zeros((h, w), dtype=np.uint8)
    label[150:] = 1
    np.savez_compressed(path, colour=colour, label=label,
                        label_source=np.asarray("beamng_tech_annotation"))
    return {"colour": colour, "label": label}


def _write_v2_audit_inputs(tool, base: Path, run_name: str = "pilot"):
    collector = tool._load_collector()
    base.mkdir(parents=True, exist_ok=True)
    reg = {
        "schema": "native536-p1-exclusion-registry-v2",
        "reserved_targets": {
            "status": "locked",
            "validation": {"passed": True},
            "targets": [{
                "id": "T1", "map": "small_island", "road_id": "27782",
                "asset": "A", "start_node_index": 353,
                "start_direction": 1,
            }],
        },
        "sets": {"demo": {"records": [
            {"image_sha": "excluded-image", "file_sha256": "excluded-file",
             "map": "small_island", "road_id": "99999", "pos": [0.0, 0.0]},
        ]}},
    }
    reg_path = base / "registry_v2.json"
    reg_path.write_text(json.dumps(reg), encoding="utf-8")
    plan = {
        "schema": "native536-p1-pilot-plan-v2",
        "cells": [{
            "cell": "L1", "asset": "B", "stratum": "lowlight",
            "registry_target_id": "T1", "map": "small_island",
            "road_id": "27782", "tod": "19:30",
            "weather_preset": "sunny_evening", "headlights": 2,
            "frames": 1, "quality_mode": "lowlight", "drive_in_lane": True,
            "non_blocking": False,
        }],
    }
    plan_path = base / "plan_v2.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    pilot = base / run_name
    frame_path = pilot / "L1" / "frame_00000.npz"
    arrays = _make_custom_frame(frame_path, 60, 20)
    frame_metrics = collector.brightness_metrics(arrays["colour"],
                                                 arrays["label"])
    frame_quality = collector.evaluate_truth_quality(
        frame_metrics, "lowlight", True)
    off_arrays = _make_custom_frame(
        pilot / "evidence" / "L1" / "headlight_off.npz", 35, 10)
    on_arrays = _make_custom_frame(
        pilot / "evidence" / "L1" / "headlight_on.npz", 60, 10)
    off_metrics = collector.brightness_metrics(off_arrays["colour"],
                                               off_arrays["label"])
    on_metrics = collector.brightness_metrics(on_arrays["colour"],
                                              on_arrays["label"])
    effect = {
        "ok": True,
        "road_luma_p50_delta": round(
            float(on_metrics["road_luma_p50"])
            - float(off_metrics["road_luma_p50"]), 3),
        "bg_luma_p50_delta": round(
            float(on_metrics["bg_luma_p50"])
            - float(off_metrics["bg_luma_p50"]), 3),
        "min_road_delta": 2.0,
        "off": off_metrics,
        "on": on_metrics,
        "evidence": {
            "off": {
                "path": "evidence/L1/headlight_off.npz",
                "sha256": _sha_file(
                    pilot / "evidence/L1/headlight_off.npz"),
            },
            "on": {
                "path": "evidence/L1/headlight_on.npz",
                "sha256": _sha_file(
                    pilot / "evidence/L1/headlight_on.npz"),
            },
        },
    }
    frame = {
        "cell": "L1", "i": 0, "path": "L1/frame_00000.npz",
        "pos": [1000.0, 0.0, 10.0], "heading": 0.0, "t_wall": 1.0,
        "road_id_live": "27782", "road_id_target": "27782",
        "route_road_id_ok": True, "brightness": frame_metrics,
        "truth_quality": frame_quality, "eligible": bool(frame_quality["ok"]),
    }
    cell_rec = {
        "cell": "L1", "asset": "B", "stratum": "lowlight",
        "registry_target_id": "T1", "map": "small_island",
        "road_id": "27782",
        "requested": {
            "tod": "19:30", "weather_preset": "sunny_evening",
            "headlights": 2, "quality_mode": "lowlight", "frames": 1,
            "non_blocking": False,
        },
        "status": "collected", "frames_saved": 1,
        "environment": {
            "valid": True, "weather_requested": "sunny_evening",
            "weather_after": "sunny_evening", "tod_requested": "19:30",
            "tod_after": "19:30:00", "weather_matches": True,
            "tod_matches": True,
        },
        "lights_sent": True,
        "lights_readback": {
            "headlights": 2.0, "lowbeam": 1.0, "highbeam": 0.0,
            "gear": "R", "parkingbrake": 1.0,
        },
        "headlights_verified": True,
        "pose_probe": {
            "ok": True, "drive_in_lane": True, "road_frac": 0.36,
            "line_px": 900, "line_px_all": 1200, "line_x": 0.30,
            "line_px_left": 900, "line_px_lower": 1200,
            "line_left_x_median": 0.30, "line_lower_x_median": 0.33,
            "center_straddle_frac": 0.0,
            "line_lower_x_hist10": [0.0, 0.0, 0.0, 1.0, 0.0,
                                    0.0, 0.0, 0.0, 0.0, 0.0],
        },
        "start_node_index": 353, "start_direction": 1,
        "warmup_s": 8.0, "warmup_moved_m": 30.0, "drive_in_lane": True,
        "driving_state_issues": [],
        "driving_state": {"gear": "D", "parkingbrake": 0.0},
        "lights_readback_driving": {
            "headlights": 2.0, "lowbeam": 1.0, "highbeam": 0.0,
            "lights": 2.0, "gear": "D", "parkingbrake": 0.0,
        },
        "headlight_effect": effect,
        "parkingbrake_release": {"sent": True, "error": None},
        "stationary_brake": {"sent": True, "error": None},
    }
    meta = {
        "schema": "native536-p1-pilot-collect-v2",
        "created_at_utc": "2026-12-15T00:00:00+00:00",
        "script": {
            "path": "scripts/m5_native536_p1_pilot_collect_v2.py",
            "sha256": _sha_file(
                ROOT / "scripts" / "m5_native536_p1_pilot_collect_v2.py"),
        },
        "registry": {"path": str(reg_path), "sha256": _sha_file(reg_path)},
        "plan": {"path": str(plan_path), "sha256": _sha_file(plan_path)},
        "map": "small_island", "cells": [cell_rec], "frames": [frame],
        "annotation": {"label_source": "beamng_tech_annotation"},
    }
    (pilot / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return pilot, reg_path, plan_path


def test_build_audit_v2_lowlight_valid_and_tamper(tool, tmp_path):
    pilot, reg_path, plan_path = _write_v2_audit_inputs(tool, tmp_path)
    out = tmp_path / "audit_v2"
    audit = tool.build_audit(pilot, reg_path, plan_path, out)
    checks = audit["checks"]
    for key in (
            "schema_ok", "registry_schema_ok", "locked_registry_ok",
            "registry_sha_matches_meta", "plan_sha_matches_meta",
            "collector_sha_matches_file", "label_source_ok",
            "plan_cells_match", "fail_closed_skips_clean",
            "env_readback_ok", "headlights_verified_ok",
            "driving_state_ok", "start_pose_ok", "headlight_effect_ok",
            "route_road_id_ok", "isolation_ok", "truth_recompute_ok",
            "centerline_straddle_ok", "drive_in_lane_ok",
            "blocking_cells_complete", "blocking_cells_eligible_complete",
            "pilot_integrity_pass"):
        assert checks[key] is True, key
    assert audit["totals"]["frames_saved"] == 1
    assert audit["totals"]["frames_eligible"] == 1
    assert audit["cells"][0]["headlight_effect_error"] is None

    meta_path = pilot / "meta.json"
    original = meta_path.read_text(encoding="utf-8")
    meta = json.loads(original)
    # tampered stored effect metric must fail evidence verification
    meta["cells"][0]["headlight_effect"]["road_luma_p50_delta"] = 1.0
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    bad = tool.build_audit(pilot, reg_path, plan_path, tmp_path / "audit_eff")
    assert bad["checks"]["headlight_effect_ok"] is False
    assert bad["checks"]["pilot_integrity_pass"] is False
    assert "headlight" in (bad["cells"][0]["headlight_effect_error"] or "")

    # gear R / low warmup readback fails the driving-state check
    meta = json.loads(original)
    meta["cells"][0]["lights_readback_driving"]["gear"] = "R"
    meta["cells"][0]["warmup_moved_m"] = 4.0
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    bad2 = tool.build_audit(pilot, reg_path, plan_path, tmp_path / "audit_drv")
    assert bad2["checks"]["driving_state_ok"] is False
    assert bad2["checks"]["pilot_integrity_pass"] is False

    # tampered start pose fails
    meta = json.loads(original)
    meta["cells"][0]["start_node_index"] = 999
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    bad3 = tool.build_audit(pilot, reg_path, plan_path, tmp_path / "audit_pose")
    assert bad3["checks"]["start_pose_ok"] is False
    assert bad3["checks"]["pilot_integrity_pass"] is False

    # tampered evidence file fails even with the stored sha unchanged
    meta_path.write_text(original, encoding="utf-8")
    ev_path = pilot / "evidence" / "L1" / "headlight_on.npz"
    ev_original = ev_path.read_bytes()
    with np.load(ev_path) as data:
        colour = data["colour"].copy()
        label = data["label"].copy()
    colour[:] = 200
    np.savez_compressed(ev_path, colour=colour, label=label)
    bad4 = tool.build_audit(pilot, reg_path, plan_path, tmp_path / "audit_ev")
    assert bad4["checks"]["headlight_effect_ok"] is False
    assert "sha mismatch" in (bad4["cells"][0]["headlight_effect_error"] or "")
    ev_path.write_bytes(ev_original)


def test_build_multi_audit_combines_runs(tool, tmp_path):
    pilot_a, reg_a, plan_a = _write_v2_audit_inputs(
        tool, tmp_path / "a", run_name="runA")
    pilot_b, _reg_b, plan_b = _write_v2_audit_inputs(
        tool, tmp_path / "b", run_name="runB")
    out = tmp_path / "multi_audit"
    audit = tool.build_multi_audit(
        [(pilot_a, plan_a), (pilot_b, plan_b)], reg_a, out)
    assert audit["multi_run"] is True
    assert audit["checks"]["pilot_integrity_pass"] is True
    assert audit["checks"]["all_runs_integrity_pass"] is True
    assert audit["checks"]["all_reserved_targets_have_blocking_cell"] is True
    assert audit["checks"]["driving_state_ok"] is True
    assert audit["checks"]["headlight_effect_ok"] is True
    assert audit["totals"]["frames_saved"] == 2
    assert audit["totals"]["frames_eligible"] == 2
    assert sorted(c["run"] for c in audit["cells"]) == ["runA", "runB"]
    assert len(audit["inputs"]["runs"]) == 2
    assert (out / "contact_sheet.png").is_file()
    assert (out / "lowlight_mosaic.png").is_file()
    assert audit["mosaics"]["contact_sheet"]["sha256"]
    assert audit["mosaics"]["lowlight_mosaic"]["sha256"]
    md = tool.render_summary_md(audit)
    assert "Runs:" in md and "runA" in md


def test_audit_headlight_contract_fails_closed_on_missing_or_mismatch(tool,
                                                                     tmp_path):
    pilot, reg_path, plan_path = _write_v2_audit_inputs(
        tool, tmp_path / "missing_hl")
    meta_path = pilot / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["cells"][0].pop("headlights_verified")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    audit = tool.build_audit(pilot, reg_path, plan_path,
                             tmp_path / "missing_hl_out")
    assert audit["checks"]["headlights_verified_ok"] is False
    assert audit["checks"]["pilot_integrity_pass"] is False
    assert audit["cells"][0]["headlights_verified_contract_ok"] is False
    assert audit["cells"][0]["headlights_verified_recomputed"] is True

    pilot2, reg2, plan2 = _write_v2_audit_inputs(
        tool, tmp_path / "mismatch_hl")
    meta_path2 = pilot2 / "meta.json"
    meta2 = json.loads(meta_path2.read_text(encoding="utf-8"))
    meta2["cells"][0]["headlights_verified"] = False
    meta_path2.write_text(json.dumps(meta2), encoding="utf-8")
    audit2 = tool.build_audit(pilot2, reg2, plan2,
                              tmp_path / "mismatch_hl_out")
    assert audit2["checks"]["headlights_verified_ok"] is False
    assert audit2["checks"]["pilot_integrity_pass"] is False
    assert audit2["cells"][0]["headlights_verified_contract_ok"] is False


def test_audit_eligible_uses_recomputed_quality_and_straddle_gate(
        tool, tmp_path):
    pilot, reg_path, plan_path = _write_v2_audit_inputs(
        tool, tmp_path / "straddle")
    frame_path = pilot / "L1" / "frame_00000.npz"
    with np.load(frame_path) as data:
        colour = data["colour"].copy()
        label = data["label"].copy()
    label[150:, 190:210] = 2
    colour[150:, 190:210] = 160
    np.savez_compressed(frame_path, colour=colour, label=label,
                        label_source=np.asarray("beamng_tech_annotation"))
    audit = tool.build_audit(pilot, reg_path, plan_path,
                             tmp_path / "straddle_out")
    assert audit["checks"]["centerline_straddle_ok"] is False
    assert audit["checks"]["truth_recompute_ok"] is False
    assert audit["checks"]["blocking_cells_eligible_complete"] is False
    assert audit["checks"]["pilot_integrity_pass"] is False
    assert audit["cells"][0]["eligible"] == 0
    assert audit["cells"][0]["quality_fail"] == 1
    assert audit["frames"][0]["eligible_audited"] is False
    assert audit["frames"][0]["centerline_straddle_ok"] is False
    assert "centerline_straddle" in (
        audit["frames"][0]["truth_quality_recomputed"]["reasons"])


def test_audit_drive_in_lane_contract_fails_closed(tool, tmp_path):
    pilot, reg_path, plan_path = _write_v2_audit_inputs(
        tool, tmp_path / "lane_meta")
    meta_path = pilot / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["cells"][0]["drive_in_lane"] = False
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    audit = tool.build_audit(pilot, reg_path, plan_path,
                             tmp_path / "lane_meta_out")
    assert audit["checks"]["drive_in_lane_ok"] is False
    assert audit["checks"]["pilot_integrity_pass"] is False
    assert audit["cells"][0]["drive_in_lane_ok"] is False

    pilot2, reg2, plan2 = _write_v2_audit_inputs(
        tool, tmp_path / "lane_probe")
    meta_path2 = pilot2 / "meta.json"
    meta2 = json.loads(meta_path2.read_text(encoding="utf-8"))
    meta2["cells"][0]["pose_probe"].pop("line_left_x_median")
    meta_path2.write_text(json.dumps(meta2), encoding="utf-8")
    audit2 = tool.build_audit(pilot2, reg2, plan2,
                              tmp_path / "lane_probe_out")
    assert audit2["checks"]["drive_in_lane_ok"] is False
    assert audit2["checks"]["pilot_integrity_pass"] is False


def test_render_summary_md_multi_run_is_generic(tool, tmp_path):
    pilot_a, reg_a, plan_a = _write_v2_audit_inputs(
        tool, tmp_path / "a", run_name="runA")
    pilot_b, _reg_b, plan_b = _write_v2_audit_inputs(
        tool, tmp_path / "b", run_name="runB")
    audit = tool.build_multi_audit(
        [(pilot_a, plan_a), (pilot_b, plan_b)], reg_a,
        tmp_path / "multi_md")
    md = tool.render_summary_md(audit)
    assert "多 run" in md
    assert "T16_NATIVE536_P1_PILOT_PREREG" not in md
    assert "2026-12-15" not in md
    input_lines = [ln for ln in md.splitlines() if ln.startswith("- ")]
    assert input_lines
    assert all("None" not in ln for ln in input_lines)
    assert "centerline_straddle_ok" in md
    assert "drive_in_lane_ok" in md

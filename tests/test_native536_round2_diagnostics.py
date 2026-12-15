"""Pure unit tests for the read-only native536 Round-2 diagnostics.

The replay itself is not run here: these tests must not load a checkpoint,
import the model stack, or connect to BeamNG.
"""
from __future__ import annotations

import copy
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
    name = "_native536_round2_diagnostics_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_native536_round2_diagnostics.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_round2_model_paths_are_fixed(tool):
    paths = tool.round2_models()
    assert list(paths) == ["deployed", "s42_last", "s1337_last", "s2026_last"]
    assert paths["deployed"] == ROOT / "logs/m5_seg/seg_model/best.pt"
    for seed in (42, 1337, 2026):
        assert paths[f"s{seed}_last"] == (
            ROOT / "logs/experiments/native536_round2_3seed"
            / f"seed{seed}" / "checkpoint_last.pt")


def test_metrics_from_table_matches_class_count_arithmetic(tool):
    table = [[80, 10, 10], [5, 70, 5], [5, 5, 20]]
    out = tool.metrics_from_table(table, 7)
    assert out["frames"] == 7
    assert out["table_true_rows_predicted_columns"] == table
    assert out["iou_background_asphalt_line"] == pytest.approx(
        [80 / 110, 70 / 95, 20 / 45])
    assert out["miou"] == pytest.approx(np.mean([80 / 110, 70 / 95, 20 / 45]))
    assert out["pixel_accuracy"] == pytest.approx(170 / 210)
    assert out["asphalt_precision"] == pytest.approx(70 / 85)
    assert out["asphalt_recall"] == pytest.approx(70 / 80)
    assert out["background_called_asphalt"] == pytest.approx(0.10)
    with pytest.raises(tool.ev.EvalIncomplete):
        tool.metrics_from_table([[1, 2], [3, 4]], 1)
    with pytest.raises(tool.ev.EvalIncomplete):
        tool.metrics_from_table([[1.0, 0, 0], [0, 1, 0], [0, 0, 1]], 3)
    with pytest.raises(tool.ev.EvalIncomplete):
        tool.metrics_from_table([[-1, 0, 0], [0, 1, 0], [0, 0, 1]], 3)
    with pytest.raises(tool.ev.EvalIncomplete):
        tool.metrics_from_table(table, 0)


def test_split_criteria_uses_frozen_c3_thresholds(tool):
    deployed = tool.metrics_from_table(
        [[80, 10, 10], [5, 70, 5], [5, 5, 20]], 7)
    same = tool.split_criteria(copy.deepcopy(deployed), deployed)
    assert same["pass"] is True
    assert set(same["items"]) == {
        "background_iou", "asphalt_iou", "line_iou", "miou",
        "asphalt_precision", "background_called_asphalt"}
    assert all(row["pass"] for row in same["items"].values())

    ok_edge = copy.deepcopy(deployed)
    ok_edge["iou_background_asphalt_line"][0] = \
        deployed["iou_background_asphalt_line"][0] - 0.03 - 1e-12
    ok_edge["background_called_asphalt"] = \
        deployed["background_called_asphalt"] + 0.02 - 1e-12
    assert tool.split_criteria(ok_edge, deployed)["pass"] is True

    bad_iou = copy.deepcopy(deployed)
    bad_iou["iou_background_asphalt_line"][0] = \
        deployed["iou_background_asphalt_line"][0] - 0.03 - 1e-6
    assert tool.split_criteria(bad_iou, deployed)["items"][
        "background_iou"]["pass"] is False
    assert tool.split_criteria(bad_iou, deployed)["pass"] is False

    bad_bg = copy.deepcopy(deployed)
    bad_bg["background_called_asphalt"] = \
        deployed["background_called_asphalt"] + 0.02 + 1e-6
    assert tool.split_criteria(bad_bg, deployed)["items"][
        "background_called_asphalt"]["pass"] is False
    assert tool.split_criteria(bad_bg, deployed)["pass"] is False


def _c2_fixture():
    return {
        "evaluation_completed": True,
        "promotion_pass": False,
        "promotion_failures": ["m_last C2 FAIL"],
        "primary_models": ["m_last"],
        "criteria": {"m_last": {"2": {"pass": False, "bad": {
            "3": {"cells": 5, "deployed_cells": 7,
                  "reason": "drops 2 cells vs deployed"}}}}},
        "c2_fail_evidence": {"m_last": [{
            "frame": 3, "frame_npz": "frame_d00004.npz",
            "cells": 5, "deployed_cells": 7,
            "reason": "drops 2 cells vs deployed",
            "missing_vs_deployed_count": 2,
            "missing_vs_deployed_cells": [
                {"row": 1, "col": 2, "fwd": 7.25, "lat": -1.25},
                {"row": 2, "col": 3, "fwd": 8.75, "lat": -0.75}],
            "overlay": "c2_fail_overlays/m_last_f3.png",
        }]},
    }


def _write_c2(tmp_path, summary):
    eval_dir = tmp_path / "eval"
    overlays = eval_dir / "c2_fail_overlays"
    overlays.mkdir(parents=True)
    (overlays / "m_last_f3.png").write_bytes(b"png")
    (eval_dir / "summary.json").write_text(json.dumps(summary),
                                           encoding="utf-8")
    return eval_dir


def test_archive_c2_evidence_hashes_and_validates(tool, tmp_path):
    summary = _c2_fixture()
    eval_dir = _write_c2(tmp_path, summary)
    out = tool.archive_c2_evidence(summary, eval_dir)
    assert out["overlay_count"] == 1
    assert out["all_overlays_present"] is True
    row = out["records"][0]
    assert row["model"] == "m_last"
    assert row["frame"] == 3
    assert row["missing_vs_deployed_count"] == 2
    assert row["overlay_sha256"] == tool.ev.sha256_file(
        eval_dir / "c2_fail_overlays/m_last_f3.png")


def test_archive_c2_evidence_fails_closed(tool, tmp_path):
    summary = _c2_fixture()
    eval_dir = _write_c2(tmp_path, summary)
    # missing overlay
    (eval_dir / "c2_fail_overlays/m_last_f3.png").unlink()
    with pytest.raises(tool.ev.EvalIncomplete):
        tool.archive_c2_evidence(summary, eval_dir)
    (eval_dir / "c2_fail_overlays/m_last_f3.png").write_bytes(b"png")
    # extra overlay
    (eval_dir / "c2_fail_overlays/extra.png").write_bytes(b"png")
    with pytest.raises(tool.ev.EvalIncomplete):
        tool.archive_c2_evidence(summary, eval_dir)
    (eval_dir / "c2_fail_overlays/extra.png").unlink()
    # coordinate outside the 60-cell band
    bad = _c2_fixture()
    bad["c2_fail_evidence"]["m_last"][0]["missing_vs_deployed_cells"][0][
        "fwd"] = 10.25
    with pytest.raises(tool.ev.EvalIncomplete):
        tool.archive_c2_evidence(bad, eval_dir)


def test_s51_frame_inventory_is_exact(tool, tmp_path):
    expected = 3
    for index in range(expected):
        (tmp_path / f"frame_d{index + 1:05d}.npz").write_bytes(b"x")
    (tmp_path / "frame_00001.npz").write_bytes(b"y")
    paths, ignored = tool.s51_frame_paths(tmp_path, expected=expected)
    assert [p.name for p in paths] == [
        "frame_d00001.npz", "frame_d00002.npz", "frame_d00003.npz"]
    assert ignored == ["frame_00001.npz"]
    (tmp_path / "frame_d00004.npz").write_bytes(b"z")
    with pytest.raises(tool.ev.EvalIncomplete):
        tool.s51_frame_paths(tmp_path, expected=expected)


def test_load_s51_frames_schema(tool, tmp_path):
    path = tmp_path / "frame_d00001.npz"
    cam = np.empty((1,), dtype=object)
    cam[0] = {"fov_deg": 65.0}
    np.savez(path, frame=np.zeros((4, 5, 3), dtype=np.uint8),
             pos=np.array([1.0, 2.0, 3.0]), heading=0.5,
             cam=cam, t=1.25)
    frames = tool.load_s51_frames([path])
    assert len(frames) == 1
    assert frames[0]["seq"] == 1
    assert frames[0]["cam"] == {"fov_deg": 65.0}
    np.savez(path, frame=np.zeros((4, 5, 3), dtype=np.uint8),
             pos=np.array([1.0, 2.0]), heading=0.5, cam=cam, t=1.25)
    with pytest.raises(tool.ev.EvalIncomplete):
        tool.load_s51_frames([path])


def _gate(tool, frac, n):
    return tool._drivable_gate(frac, n, cells=100)


def _row(tool, frame, *, present, paired=False, two_sided=False,
         usable=False, mode="pair", c1=0.7, c12=0.7, n1=10, n12=10):
    planes = {}
    for plane in ("production_plane", "road_plane_eval"):
        planes[plane] = {
            "ground_z": 1.0,
            "c1": _gate(tool, c1, n1),
            "c12": _gate(tool, c12, n12),
        }
    return {
        "frame": frame, "filename": f"frame_d{frame + 1:05d}.npz",
        "x": 0.0, "speed": None, "markings_count": 1,
        "markings_present": present, "frame_present": present,
        "paired": paired, "two_sided": two_sided, "inferred": False,
        "usable": usable, "mode": mode, "span_m": 5.0, "width_m": 3.5,
        "confidence": 0.6, "center_n": 4, "left_kind": "solid",
        "right_kind": "solid", "road_mask_valid": True,
        "road_px": 100, "line_px": 5, "drivable": planes,
    }


def test_summarize_s51_rows_counts_and_flips(tool):
    rows = [
        _row(tool, 0, present=True, paired=True, two_sided=True,
             usable=True, c1=0.4, c12=0.8),
        _row(tool, 1, present=True, paired=False, mode="mirror_right",
             c1=0.7, c12=0.7),
        _row(tool, 2, present=False, mode=None, n1=0, n12=0),
    ]
    out = tool.summarize_s51_rows(rows)
    assert out["frames"] == 3
    assert out["markings_present_frames"] == 2
    assert out["frame_present_frames"] == 2
    assert out["paired_frames"] == 1
    assert out["two_sided_frames"] == 1
    assert out["usable_frames"] == 1
    d = out["drivable"]["road_plane_eval"]
    assert d["c1"]["checked_frames"] == 2
    assert d["c1"]["pass_frames"] == 1
    assert d["c1"]["reject_frames"] == 1
    assert d["c12"]["checked_frames"] == 2
    assert d["c12"]["pass_frames"] == 2
    assert d["fail_to_pass_flips"] == 1
    assert d["fail_to_pass_frames"] == [0]
    assert d["pass_to_fail_flips"] == 0
    assert d["mean_frac_delta_c12_minus_c1"] == pytest.approx(0.2)
    assert d["both_pass"] == 1
    assert d["frames_with_drivable_grid_delta"] == 0
    assert out["subsets"]["road_plane_eval"]["usable"]["c12"][
        "pass_frames"] == 1


def test_s57_decomposition_and_comparison(tool):
    frames = []
    for i in range(3):
        frames.append({
            "t": float(i), "pos": [-100.0 - i, 0.0, 0.0], "speed": 5.0,
            "frame_ms": {"local": 10.0, "tick": 100.0, "grid_mon": 5.0,
                         "rest": 20.0},
            "tick_ms": {"ring": 50.0, "range": 60.0, "plan": 10.0 + i,
                        "total": 100.0},
            "plan_src": "nav_round" if i != 1 else "perception-curve",
            "n_candidates": 4, "n_eval": 2,
        })
    frames.append({
        "t": 10.416, "pos": [-185.5, 0.0, 0.0], "speed": 6.015,
        "frame_ms": {"local": 10.0, "tick": 100.0, "grid_mon": 5.0,
                     "rest": 20.0},
        "tick_ms": {"ring": 50.0, "range": 60.0, "plan": 12.0,
                    "total": 100.0},
        "plan_src": "perception-curve", "n_candidates": 4, "n_eval": 0,
        "source": "refused_short_stop",
        "hold_audit": {"remaining_arc_m": 7.958,
                       "required_stop_m": 9.841},
        "reason": "path hold (creep)",
    })
    row = tool.decompose_trip_frames(frames, "on_r2")
    assert row["trip"] == "s57_async2v2_on_r2"
    assert row["frames"] == 4
    assert row["frame_ms"]["total"]["median"] == 135.0
    assert row["frame_ms"]["gap"]["median"] == 35.0
    assert row["plan_by_src"]["perception-curve"]["frames"] == 2
    assert len(row["refused_short_stop"]) == 1
    refused = row["refused_short_stop"][0]
    assert refused["deficit_m"] == pytest.approx(1.883, abs=1e-3)
    assert refused["max_stoppable_mps"] == pytest.approx(5.294, abs=1e-3)
    assert tool.speed_for_arc(8.008) == pytest.approx(5.314, abs=1e-3)

    computed = {"trips": [row]}
    reference = [{**copy.deepcopy(row), "item4": {"ignored": True}}]
    match = tool.compare_s57(computed, reference)
    assert match["reference_present"] is True
    assert match["matches_existing"] is True
    broken = copy.deepcopy(reference)
    broken[0]["frames"] = 99
    mismatch = tool.compare_s57(computed, broken)
    assert mismatch["matches_existing"] is False
    assert any("frames" in item for item in mismatch["mismatches"])


def test_render_is_explicitly_diagnostic(tool):
    summary = {
        "completed": True, "diagnostic_only": True,
        "promotion_eligible": False, "no_criterion_changes": True,
        "models": {"deployed": "abc"},
        "p_fold_split": {}, "c2_evidence": {
            "records": [], "overlay_count": 0,
            "all_overlays_present": True, "review_note": "external"},
        "s51_x236": {}, "s57_async2v2": {
            "trips": [], "comparison": {"reference_present": False,
                                         "matches_existing": None,
                                         "mismatches": []}},
    }
    text = tool.render(summary)
    assert "diagnostic only" in text
    assert "no criterion, threshold or checkpoint was changed" in text
    assert "no training, no game connection, no promotion decision" in text
    assert "P_fold split" in text
    assert "C2 failure evidence archive" in text
    assert "s51_x236 moving-frame replay" in text
    assert "s57_async2v2 offline decomposition" in text


def test_identity_record_excludes_mutable_status(tool):
    summary = {
        "completed": False, "error": "bad", "p_fold_split": {},
        "source_sha256": {"x": "y"}, "inputs": {"frames": 1},
        "diagnostic_only": True, "promotion_eligible": False,
        "no_criterion_changes": True, "models": {"deployed": "abc"},
    }
    rec = tool.identity_record(summary)
    assert "completed" not in rec
    assert "error" not in rec
    assert rec["diagnostic_only"] is True
    assert rec["models"] == {"deployed": "abc"}


def test_source_identity_includes_pipeline_modules(tool):
    identity = tool.source_identity()
    for key in ("diagnostics_script", "segmentation", "semantic",
                "pairing", "tracking", "reference", "occupancy", "geometry"):
        assert key in identity
        assert len(identity[key]) == 64

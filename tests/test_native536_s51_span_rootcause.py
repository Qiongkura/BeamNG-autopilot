"""Pure unit tests for the s51 short-pair span root-cause diagnostic.

These tests do not load a checkpoint, import the segmentation model stack or
connect to BeamNG.  They exercise the pure span decomposition, mode/limiter
aggregation, transition comparison and read-only report contract.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


@pytest.fixture(scope="module")
def tool():
    name = "_native536_s51_span_rootcause_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_native536_s51_span_rootcause.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _pair(tool, left_span, right_span, *, left_start=4.0, right_start=5.0,
          left_kind="solid", left_color="yellow",
          right_kind="solid", right_color="white", right_near=3):
    left = {
        "side": "left", "kind": left_kind, "color": left_color,
        "span": float(left_span), "start_s": float(left_start),
        "end_s": float(left_start + left_span), "near_n": 4,
    }
    right = {
        "side": "right", "kind": right_kind, "color": right_color,
        "span": float(right_span), "start_s": float(right_start),
        "end_s": float(right_start + right_span), "near_n": right_near,
    }
    decomp = tool.limiting_decomposition(left, right)
    pair = {
        **decomp,
        "pair_span": decomp["overlap_span"],
        "left": left, "right": right, "geometry_used": True,
    }
    return pair


def _row(frame, mode, span, *, pair=None, right_pool=0, center_arc=None):
    return {
        "frame": frame,
        "filename": f"frame_d{frame + 1:05d}.npz",
        "mode": mode,
        "frame_present": mode not in (None, "none"),
        "paired": bool(pair) or mode == "centre_line_own_lane",
        "two_sided": bool(pair),
        "usable": mode not in (None, "none"),
        "span_m": span,
        "width_m": 4.5 if pair else None,
        "confidence": 0.7,
        "center_n": 4,
        "center_arc_m": center_arc if center_arc is not None else span,
        "span_minus_center_arc_m": (
            round(float(span) - float(center_arc), 4)
            if span is not None and center_arc is not None else None),
        "markings": [],
        "pools": {"left_count": 1 if pair else 0,
                  "right_count": right_pool,
                  "axis_count": 0, "right_candidates": []},
        "pair": pair,
    }


def test_limiting_decomposition_right_short_edge(tool):
    left = {"start_s": 3.97, "end_s": 38.15, "span": 34.18}
    right = {"start_s": 5.09, "end_s": 11.09, "span": 6.0}
    out = tool.limiting_decomposition(left, right)
    assert out["overlap_span"] == pytest.approx(6.0)
    assert out["shorter_side"] == "right"
    assert out["limits_end"] == "right"
    assert out["limits_start"] == "right"
    assert out["primary_limiter"] == "right"
    assert out["span_over_shorter_edge"] == pytest.approx(1.0)


def test_limiting_decomposition_left_short_and_tie(tool):
    left = {"start_s": 2.0, "end_s": 8.0, "span": 6.0}
    right = {"start_s": 2.0, "end_s": 20.0, "span": 18.0}
    out = tool.limiting_decomposition(left, right)
    assert out["shorter_side"] == "left"
    assert out["limits_end"] == "left"
    assert out["primary_limiter"] == "left"
    assert out["overlap_span"] == pytest.approx(6.0)

    same = tool.limiting_decomposition(
        {"start_s": 3.0, "end_s": 9.0, "span": 6.0},
        {"start_s": 3.0, "end_s": 9.0, "span": 6.0})
    assert same["shorter_side"] == "tie"
    assert same["limits_end"] == "tie"
    assert same["primary_limiter"] == "tie"


def test_project_marking_statistics(tool):
    world = np.array([[5.0, 1.0], [10.0, 1.0], [15.0, 1.0], [20.0, 1.0]])
    mk = SimpleNamespace(
        world=world, pixels=np.zeros((7, 2)), kind="solid", color="white",
        confidence=0.75, meta={"merged_from": 2})
    out = tool.project_marking(mk, np.array([0.0, 0.0, 0.0]), 0.0)
    assert out["kind"] == "solid"
    assert out["color"] == "white"
    assert out["span_s"] == pytest.approx(15.0)
    assert out["start_s"] == pytest.approx(5.0)
    assert out["end_s"] == pytest.approx(20.0)
    assert out["lat_med"] == pytest.approx(1.0)
    assert out["near_n"] == 1
    assert out["n_pixels"] == 7
    assert out["merged_from"] == 2


def test_mode_breakdown_and_pair_limiters(tool):
    pair1 = _pair(tool, 34.18, 6.0, right_start=5.09)
    pair2 = _pair(tool, 34.18, 10.0, right_start=5.0, right_color="yellow")
    rows = [
        _row(0, "centre_line_own_lane", 34.18),
        _row(1, "pair", 6.0, pair=pair1, right_pool=1, center_arc=4.0),
        _row(2, "pair", 10.0, pair=pair2, right_pool=1, center_arc=9.0),
        _row(3, "mirror_left", 20.0),
    ]
    md = tool.mode_breakdown(rows)
    assert md["present_frames"] == 4
    assert md["pair_frames"] == 2
    assert md["modes"]["pair"]["frames"] == 2
    assert md["modes"]["pair"]["span_m"]["median"] == pytest.approx(8.0)
    assert md["pair_only_span_m"]["median"] == pytest.approx(8.0)
    assert md["all_frame_present_span_m"]["median"] == pytest.approx(15.0)

    lim = tool.pair_limiter_summary(rows)
    assert lim["pair_frames"] == 2
    assert lim["primary_limiter_counts"] == {"right": 2}
    assert lim["shorter_side_counts"] == {"right": 2}
    assert lim["right_edge_kind_color"] == {"solid/white": 1,
                                            "solid/yellow": 1}
    assert lim["left_edge_kind_color"] == {"solid/yellow": 2}
    assert lim["overlap_matches_lane_span"] == 2
    assert lim["center_arc_shorter_than_span_1m"] == 1
    assert lim["span_minus_center_arc_m"]["median"] == pytest.approx(1.5)


def test_compare_to_deployed_transitions_and_matched_pair(tool):
    dep_rows = [
        _row(0, "centre_line_own_lane", 34.18, right_pool=0),
        _row(1, "pair", 10.0,
             pair=_pair(tool, 20.0, 10.0), right_pool=1),
        _row(2, "mirror_left", 20.0),
    ]
    cand_rows = [
        _row(0, "pair", 6.0,
             pair=_pair(tool, 34.18, 6.0, right_start=5.09), right_pool=1),
        _row(1, "pair", 11.0,
             pair=_pair(tool, 20.0, 11.0), right_pool=1),
        _row(2, "mirror_left", 20.0),
    ]
    out = tool.compare_to_deployed(cand_rows, dep_rows)
    assert out["transitions"]["counts"] == {
        "centre_line_own_lane->pair": 1,
        "pair->pair": 1,
        "mirror_left->mirror_left": 1,
    }
    cp = out["transitions"]["centre_line_to_pair"]
    assert cp["frames"] == 1
    assert cp["deployed_right_pool_empty"] == 1
    assert cp["candidate_right_pool_nonempty"] == 1
    assert cp["primary_limiter_counts"] == {"right": 1}
    assert cp["candidate_left_kind_color"] == {"solid/yellow": 1}
    assert cp["candidate_right_kind_color"] == {"solid/white": 1}
    assert out["matched_pair_frames"] == 1
    assert out["matched_pair_span_ratio"]["median"] == pytest.approx(1.1)
    assert out["matched_pair_candidate_longer"] == 1


def test_build_section_and_render_contract(tool):
    dep_rows = [
        _row(0, "centre_line_own_lane", 34.18, right_pool=0),
        _row(1, "pair", 10.0, pair=_pair(tool, 20.0, 10.0), right_pool=1),
    ]
    cand_rows = [
        _row(0, "pair", 6.0,
             pair=_pair(tool, 34.18, 6.0, right_start=5.09), right_pool=1),
        _row(1, "pair", 11.0, pair=_pair(tool, 20.0, 11.0), right_pool=1),
    ]
    rows_by_model = {
        "deployed": {"evidence_on": dep_rows, "evidence_off": dep_rows},
        "s42_last": {"evidence_on": cand_rows, "evidence_off": cand_rows},
        "s1337_last": {"evidence_on": cand_rows, "evidence_off": cand_rows},
        "s2026_last": {"evidence_on": cand_rows, "evidence_off": cand_rows},
    }
    section = tool.build_section(rows_by_model)
    section["mask_pixel_summary"] = {
        name: {"line_px": {"median": 5000.0},
               "right_white_marking_frames": 10}
        for name in tool.MODEL_ORDER}
    text = tool.render_report({"s51_span_rootcause": section})
    assert "Diagnostic only" in text
    assert "no criterion, threshold, checkpoint, model or dataset" in text
    assert "no training, no game connection, no deployment" in text
    assert "human_line_signoff=false" in text
    assert "Mode transitions versus deployed" in text
    assert "Pair span decomposition and limiting edge" in text
    assert "Sensitivity arm" in text
    assert "promotion_pass=false" in text


def test_source_identity_includes_rootcause_and_pipeline(tool):
    identity = tool.source_identity()
    for key in ("rootcause_script", "mainline_diag_script",
                "round2_diag_script", "eval_script", "segmentation",
                "semantic", "pairing", "tracking", "reference",
                "constants", "line_scope", "lanes"):
        assert key in identity
        assert len(identity[key]) == 64

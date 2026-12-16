"""Pure unit tests for versioned evaluator v2's independent-truth C2 gate.

These tests never load a checkpoint, import the model stack, or touch the
game.  They pin the frozen C2 v2 thresholds, fail-closed behavior, read-only
legacy column, promotion rule, and the RGB->BGR overlay fix.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


@pytest.fixture(scope="module")
def v2():
    name = "_native536_3seed_eval_v2_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_native536_3seed_eval_v2.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _row(index, *, road_cells=60, paved_coverage=1.0, truth_missing=0,
         paved_outside=0, truth_cells=60):
    return {
        "frame": index,
        "truth_cells": truth_cells,
        "road_cells": road_cells,
        "paved_cells": 60,
        "road_coverage": paved_coverage,
        "paved_coverage": paved_coverage,
        "road_outside": paved_outside,
        "paved_outside": paved_outside,
        "truth_missing": truth_missing,
        "road_precision_vs_truth": 1.0,
        "paved_precision_vs_truth": 1.0,
    }


def _rows(**overrides):
    return {i: _row(i, **overrides) for i in range(46)
            if i not in (3, 38, 40)}


def _f56(grass=0.08, grass_max=0.14):
    return {
        "frames": 25,
        "own_median": 0.48,
        "right_half_median": 0.27,
        "grass_max": grass_max,
        "f56": {"frame": 56, "own": 0.48, "right_half": 0.27,
                "grass": grass},
    }


def test_frozen_gate_constants_and_frame_count(v2):
    assert v2.C2_V2_TRUTH_FRAMES == 43
    assert v2.C2_V2_UNKNOWN_FRAMES_MAX == 0
    assert v2.C2_V2_MEAN_PAVED_COVERAGE_MIN == 0.98
    assert v2.C2_V2_MIN_PAVED_COVERAGE_MIN == 0.90
    assert v2.C2_V2_TRUTH_MISSING_TOTAL_MAX == 20
    assert v2.C2_V2_PAVED_OUTSIDE_TOTAL_MAX == 370
    assert v2.C2_V2_PAVED_OUTSIDE_MAX_MAX == 30
    assert v2.C2_V2_F56_GRASS_MAX == 0.14
    assert v2.C2_V2_GRASS_MAX_MAX == 0.18
    assert v2.C2_V2_ROAD_CELLS_MIN == 36
    assert list(v2.C2_V2_THRESHOLDS) == [
        "unknown_frames_max", "road_cells_min_per_frame",
        "mean_paved_coverage_min", "min_paved_coverage_min",
        "truth_missing_total_max", "paved_outside_total_max",
        "paved_outside_max_max", "f56_grass_max", "grass_max_max"]


def test_gate_passes_at_exact_boundaries(v2):
    rows = _rows()
    # 42 full rows + one at 0.90: mean > 0.98, min exactly 0.90.
    rows[0] = _row(0, paved_coverage=0.90, truth_missing=20,
                   paved_outside=30)
    for index in (1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 13):
        rows[index] = _row(index, paved_outside=30)
    rows[12] = _row(12, paved_outside=10)
    # outside total = 11*30 + 30 + 10 = 370; max = 30; missing total = 20.
    f56 = _f56(grass=0.14, grass_max=0.18)
    gate = v2.c2_v2_gate(rows, 0, f56)
    assert gate["pass"] is True and gate["failures"] == []
    metrics = gate["metrics"]
    assert metrics["road_cells_min"] == 60
    assert metrics["mean_paved_coverage"] == pytest.approx(
        (42 + 0.90) / 43)
    assert metrics["min_paved_coverage"] == pytest.approx(0.90)
    assert metrics["truth_missing_total"] == 20
    assert metrics["paved_outside_total"] == 370
    assert metrics["paved_outside_max"] == 30
    assert metrics["f56_grass"] == pytest.approx(0.14)
    assert metrics["grass_max"] == pytest.approx(0.18)


@pytest.mark.parametrize("mutation,needle", [
    ("unknown", "unknown_frames"),
    ("road_floor", "road_cells_below_36"),
    ("mean", "mean_paved_coverage"),
    ("min", "min_paved_coverage"),
    ("missing_total", "truth_missing_total"),
    ("outside_total", "paved_outside_total"),
    ("outside_max", "paved_outside_max"),
    ("f56_grass", "f56_grass"),
    ("grass_max", "grass_max"),
])
def test_gate_rejects_each_violation(v2, mutation, needle):
    rows = _rows()
    unknown = 0
    f56 = _f56()
    if mutation == "unknown":
        unknown = 1
    elif mutation == "road_floor":
        rows[0] = _row(0, road_cells=35)
    elif mutation == "mean":
        # mean 40/43 = 0.9302 < 0.98 while min stays 0.90.
        for index in rows:
            rows[index] = _row(index, paved_coverage=0.90)
        for index in list(rows)[:13]:
            rows[index] = _row(index, paved_coverage=1.0)
    elif mutation == "min":
        rows[0] = _row(0, paved_coverage=0.89)
    elif mutation == "missing_total":
        rows[0] = _row(0, truth_missing=21)
    elif mutation == "outside_total":
        for index in list(rows)[:12]:
            rows[index] = _row(index, paved_outside=30)
        rows[list(rows)[12]] = _row(list(rows)[12], paved_outside=11)
    elif mutation == "outside_max":
        rows[0] = _row(0, paved_outside=31)
    elif mutation == "f56_grass":
        f56 = _f56(grass=0.141)
    elif mutation == "grass_max":
        f56 = _f56(grass_max=0.181)
    gate = v2.c2_v2_gate(rows, unknown, f56)
    assert gate["pass"] is False
    assert any(needle in reason for reason in gate["failures"]), gate


def test_gate_accepts_dict_or_list_but_requires_all_43_frames(v2):
    rows = _rows()
    assert v2.c2_v2_gate(rows, 0, _f56())["pass"] is True
    as_list = list(rows.values())
    assert v2.c2_v2_gate(as_list, 0, _f56())["pass"] is True
    missing = dict(rows)
    missing.pop(0)
    with pytest.raises(v2.EvalV2Incomplete):
        v2.c2_v2_gate(missing, 0, _f56())
    extra = dict(rows)
    extra[99] = _row(99)
    with pytest.raises(v2.EvalV2Incomplete):
        v2.c2_v2_gate(extra, 0, _f56())


def test_gate_fail_closed_on_nan_missing_f56_and_bad_flags(v2):
    rows = _rows()
    bad = dict(rows)
    bad[0] = _row(0, paved_coverage=float("nan"))
    with pytest.raises(v2.EvalV2Incomplete):
        v2.c2_v2_gate(bad, 0, _f56())
    bad = dict(rows)
    bad[0] = _row(0, road_cells=True)
    with pytest.raises(v2.EvalV2Incomplete):
        v2.c2_v2_gate(bad, 0, _f56())
    bad = dict(rows)
    bad[0] = _row(0, paved_coverage=1.1)
    with pytest.raises(v2.EvalV2Incomplete):
        v2.c2_v2_gate(bad, 0, _f56())
    with pytest.raises(v2.EvalV2Incomplete):
        v2.c2_v2_gate(rows, 0, {})
    with pytest.raises(v2.EvalV2Incomplete):
        v2.c2_v2_gate(rows, -1, _f56())
    with pytest.raises(v2.EvalV2Incomplete):
        v2.c2_v2_gate(rows, 44, _f56())
    f56_nan = _f56()
    f56_nan["f56"]["grass"] = float("nan")
    with pytest.raises(v2.EvalV2Incomplete):
        v2.c2_v2_gate(rows, 0, f56_nan)


def test_legacy_c2_is_read_only_and_never_blocks_v2(v2):
    deployed = _rows()
    candidate = _rows()
    candidate[6] = _row(6, road_cells=55)   # legacy drop 5 vs deployed
    legacy = v2.legacy_c2_read_only(candidate, deployed)
    assert legacy["pass"] is False
    assert "6" in legacy["bad"]
    assert "drops 5 cells vs deployed" in legacy["bad"]["6"]["reason"]
    assert "read-only" in legacy["note"]
    # v2 metrics stay perfect, so v2 gate still passes; old relative rule is
    # reported but is not the v2 promotion gate.
    assert v2.c2_v2_gate(candidate, 0, _f56())["pass"] is True


def test_v2_absolute_floor_still_fails_below_36(v2):
    rows = _rows()
    rows[15] = _row(15, road_cells=36)
    assert v2.c2_v2_gate(rows, 0, _f56())["pass"] is True
    rows[15] = _row(15, road_cells=35)
    gate = v2.c2_v2_gate(rows, 0, _f56())
    assert gate["pass"] is False
    assert gate["metrics"]["road_cells_below_floor_frames"] == [15]


def test_promotion_verdict_only_last_candidates_and_all_criteria(v2):
    criteria = {}
    for seed in v2.ev.SEEDS:
        criteria[f"s{seed}_last"] = {
            "1": {"pass": True}, "2": {"pass": True},
            "3": {"pass": True}}
        criteria[f"s{seed}_best"] = {
            "1": {"pass": False}, "2": {"pass": False},
            "3": {"pass": False}}
    criteria["_c4"] = {"pass": True, "pairs": {}}
    assert v2.promotion_verdict_v2(criteria) == (True, [])
    criteria["s1337_last"]["2"]["pass"] = False
    ok, failures = v2.promotion_verdict_v2(criteria)
    assert not ok and failures == ["s1337_last C2 FAIL"]
    criteria["s1337_last"]["2"]["pass"] = True
    criteria["_c4"] = {
        "pass": False,
        "pairs": {"s42_vs_s2026": {"pass": False, "abs_diff": 0.1501}},
    }
    ok, failures = v2.promotion_verdict_v2(criteria)
    assert not ok
    assert failures == ["last C4 s42_vs_s2026 |diff|=0.150100"]


def test_overlay_writer_preserves_rgb_colours_via_rgb_to_bgr(v2, tmp_path):
    from PIL import Image
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    frame[:, :, 0] = 12
    frame[:, :, 1] = 34
    frame[:, :, 2] = 56
    truth = np.zeros((60, 60), dtype=bool)
    candidate = np.zeros((60, 60), dtype=bool)
    missing = np.zeros((60, 60), dtype=bool)
    outside = np.zeros((60, 60), dtype=bool)
    truth[15, 29] = True
    candidate[15, 30] = True
    missing[15, 31] = True
    outside[14, 29] = True
    path = tmp_path / "overlay.png"
    digest = v2.write_c2_v2_overlay(
        path, frame, truth, candidate, missing, outside, title="test")
    assert digest == v2.sha256_file(path)

    arr = np.asarray(Image.open(path).convert("RGB"))
    def count(rgb):
        return int(np.all(arr == np.asarray(rgb, dtype=np.uint8), axis=2).sum())
    # Intended RGB colours are present after decoding the saved PNG.
    assert count(v2.COLOR_TRUTH) >= 25
    assert count(v2.COLOR_CANDIDATE) >= 25
    assert count(v2.COLOR_MISSING) >= 25
    assert count(v2.COLOR_OUTSIDE) >= 25
    # The channel-swapped versions (the old cv2 RGB->BGR bug) are absent.
    assert count((v2.COLOR_MISSING[2], v2.COLOR_MISSING[1],
                  v2.COLOR_MISSING[0])) == 0
    assert count((v2.COLOR_OUTSIDE[2], v2.COLOR_OUTSIDE[1],
                  v2.COLOR_OUTSIDE[0])) == 0
    assert count((v2.COLOR_CANDIDATE[2], v2.COLOR_CANDIDATE[1],
                  v2.COLOR_CANDIDATE[0])) == 0


def test_overlay_rejects_wrong_mask_shape(v2):
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    bad = np.zeros((10, 10), dtype=bool)
    good = np.zeros((60, 60), dtype=bool)
    with pytest.raises(v2.EvalV2Incomplete):
        v2.render_c2_v2_overlay(frame, bad, good, good, good)


def test_compare_exact_requires_exact_values_and_finite(v2):
    diffs: list[float] = []
    count = v2._compare_exact({"a": 1, "b": [0.5, 0]}, {"a": 1, "b": [0.5, 0]},
                              "x", diffs)
    assert count == 3 and diffs == [0.0, 0.0, 0.0]
    with pytest.raises(v2.EvalV2Incomplete):
        v2._compare_exact({"a": 0.5000001}, {"a": 0.5}, "x", [])
    with pytest.raises(v2.EvalV2Incomplete):
        v2._compare_exact({"a": float("nan")}, {"a": 0.5}, "x", [])
    with pytest.raises(v2.EvalV2Incomplete):
        v2._compare_exact({"a": True}, {"a": 1}, "x", [])


def test_aggregate_c2_matches_expected_fields(v2):
    rows = _rows()
    rows[0] = _row(0, road_cells=40, paved_coverage=0.5,
                   truth_missing=10, paved_outside=4)
    agg = v2.aggregate_c2(rows)
    assert agg["frames"] == 43
    assert agg["road_cells_min"] == 40
    assert agg["truth_missing_total"] == 10
    assert agg["paved_outside_total"] == 4
    assert agg["paved_outside_max"] == 4
    assert agg["paved_coverage_min"] == pytest.approx(0.5)
    assert agg["paved_coverage_mean"] == pytest.approx((42 + 0.5) / 43)

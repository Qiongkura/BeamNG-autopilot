"""Pure unit tests for the read-only C2 engine-truth audit helpers.

These tests do not load a checkpoint, import the model stack, or connect to
BeamNG.
"""
from __future__ import annotations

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
    name = "_native536_c2_truth_audit_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_native536_c2_truth_audit.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _road_blob(*, width=3.0, offset_y=0.0, x0=-5.0, x1=25.0,
               step=1.0, schema=None, map_name=None):
    rows = []
    x = x0
    while x <= x1 + 1e-9:
        y = float(offset_y)
        rows.append({
            "middle": [float(x), y, 1.0],
            "left": [float(x), y + float(width), 1.0],
            "right": [float(x), y - float(width), 1.0],
        })
        x += step
    return {
        "schema": schema or "native536-road-geometry-v1",
        "map": map_name or "east_coast_usa",
        "roads": {"roadA": {"lanesLeft": 1, "lanesRight": 1,
                            "edges": rows}},
    }


def _fake_grid(mask: np.ndarray):
    class _G:
        drivable = mask.astype(np.float32)
    return _G()


def test_geometry_snapshot_validation(tool, tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps(_road_blob()), encoding="utf-8")
    blob = tool.load_geometry_snapshot(good)
    assert blob["map"] == tool.MAP_NAME
    with pytest.raises(tool.AuditIncomplete):
        tool.load_geometry_snapshot(tmp_path / "missing.json")
    bad_schema = tmp_path / "bad_schema.json"
    bad_schema.write_text(json.dumps(_road_blob(schema="wrong")),
                          encoding="utf-8")
    with pytest.raises(tool.AuditIncomplete):
        tool.load_geometry_snapshot(bad_schema)
    bad_map = tmp_path / "bad_map.json"
    bad_map.write_text(json.dumps(_road_blob(map_name="west_coast_usa")),
                       encoding="utf-8")
    with pytest.raises(tool.AuditIncomplete):
        tool.load_geometry_snapshot(bad_map)
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"schema": tool.SNAPSHOT_SCHEMA,
                                 "map": tool.MAP_NAME, "roads": {}}),
                     encoding="utf-8")
    with pytest.raises(tool.AuditIncomplete):
        tool.load_geometry_snapshot(empty)


def test_parse_road_quads_skips_bad_rows_and_degenerate(tool):
    blob = _road_blob(width=3.0)
    edges = blob["roads"]["roadA"]["edges"]
    edges.insert(2, {"middle": [0.0, 0.0, 1.0], "left": None,
                     "right": [0.0, -3.0, 1.0]})  # splits chain
    edges.append({"middle": [25.0, 0.0, 1.0], "left": [25.0, 3.0, 1.0],
                  "right": [25.0, -3.0, 1.0]})   # repeated row: zero-area
    parsed = tool.parse_road_quads(blob)
    assert parsed["stats"]["skipped_rows"] == 1
    assert parsed["stats"]["skipped_degenerate"] == 1
    assert parsed["quads"].shape[1:] == (4, 2)
    assert set(parsed["road_ids"]) == {"roadA"}
    assert parsed["bbox_min"].shape == parsed["bbox_max"].shape


def test_points_in_quad_inclusive_boundary(tool):
    quad = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
    pts = np.array([[1.0, 1.0], [0.0, 1.0], [2.0, 2.0],
                    [3.0, 1.0], [-0.1, -0.1]])
    inside = tool.points_in_quad(pts, quad)
    assert inside.tolist() == [True, True, True, False, False]
    diamond = np.array([[1.0, 0.0], [2.0, 1.0], [1.0, 2.0], [0.0, 1.0]])
    assert tool.points_in_quad(np.array([[1.0, 1.0], [0.5, 0.5]]),
                               diamond).tolist() == [True, True]
    assert tool.points_in_quad(np.array([[0.0, 0.0]]),
                               diamond).tolist() == [False]


def test_compute_truth_grid_full_and_narrow_band(tool):
    full = tool.parse_road_quads(_road_blob(width=3.0))
    out = tool.compute_truth_grid(full, np.array([0.0, 0.0, 1.0]), 0.0)
    assert out["truth_cells"] == 60
    assert out["contributing_roads"] == ["roadA"]
    assert int(out["band"].sum()) == 60
    # narrow lane |lat| <= 0.6: only the two centre columns (±0.25) hit
    narrow = tool.parse_road_quads(_road_blob(width=0.6))
    out2 = tool.compute_truth_grid(narrow, np.array([0.0, 0.0, 1.0]), 0.0)
    assert out2["truth_cells"] == 20
    # road far away from the band -> fail closed UNKNOWN
    far = tool.parse_road_quads(_road_blob(width=3.0, offset_y=8.0))
    with pytest.raises(tool.AuditIncomplete):
        tool.compute_truth_grid(far, np.array([0.0, 0.0, 1.0]), 0.0)
    # heading rotation keeps determinism
    out3 = tool.compute_truth_grid(full, np.array([0.0, 0.0, 1.0]), 0.7)
    out4 = tool.compute_truth_grid(full, np.array([0.0, 0.0, 1.0]), 0.7)
    assert np.array_equal(out3["truth_grid"], out4["truth_grid"])
    assert 1 <= out3["truth_cells"] <= 60


def test_band_metrics_coverage_and_outside(tool):
    truth = np.zeros((60, 60), dtype=bool)
    band = np.zeros((60, 60), dtype=bool)
    band[10, 27:33] = True
    truth[10, 27:30] = True          # 3 truth cells
    road = np.zeros((60, 60), dtype=bool)
    road[10, 27] = True              # 1 road cell (inside truth)
    paved = np.zeros((60, 60), dtype=bool)
    paved[10, 27] = True             # inside truth
    paved[10, 28] = True             # inside truth
    paved[10, 30] = True             # outside truth
    out = tool.band_metrics(truth, _fake_grid(road), _fake_grid(paved), band)
    assert out["truth_cells"] == 3
    assert out["road_cells"] == 1
    assert out["paved_cells"] == 3
    assert out["road_coverage"] == pytest.approx(1 / 3)
    assert out["paved_coverage"] == pytest.approx(2 / 3)
    assert out["road_outside"] == 0
    assert out["paved_outside"] == 1
    assert out["truth_missing"] == 1
    assert out["paved_precision_vs_truth"] == pytest.approx(2 / 3)
    with pytest.raises(tool.AuditIncomplete):
        bad_truth = truth.copy()
        bad_truth[0, 0] = True
        tool.band_metrics(bad_truth, _fake_grid(road), _fake_grid(paved),
                          band)


def test_legacy_c2_bad_reproduces_frozen_reasons(tool):
    ref = {i: 60 for i in tool.ev.C2_FRAMES}
    cells = dict(ref)
    cells[6] = 53       # drop 7 -> but frozen s42 uses 56->53; here just logic
    ref[8] = 37         # small reference so only the absolute floor fails
    cells[8] = 35       # below 0.6
    bad = tool.legacy_c2_bad(cells, ref)
    assert bad["6"]["reason"] == "drops 7 cells vs deployed"
    assert bad["8"]["reason"] == "below 0.6"
    assert set(bad) == {"6", "8"}
    # exact frozen expectations are pinned
    assert tool.EXPECTED_C2_BAD_COUNT == 17
    assert sum(len(v) for v in tool.EXPECTED_LEGACY_BAD.values()) == 17
    assert tool.EXPECTED_LEGACY_BAD["deployed"] == {}
    # replay the frozen s2026 values against its frozen deployed values
    ref2 = {i: 56 for i in tool.ev.C2_FRAMES}
    ref2[15] = 60
    for i in (6, 8, 11, 12, 13):
        ref2[i] = 56 if i in (6, 11, 12) else 52 if i == 8 else 55
    cells2 = {i: ref2[i] for i in tool.ev.C2_FRAMES}
    for i, row in tool.EXPECTED_LEGACY_BAD["s2026_last"].items():
        cells2[int(i)] = row["cells"]
        ref2[int(i)] = row["deployed_cells"]
    assert tool.legacy_c2_bad(cells2, ref2) == \
        tool.EXPECTED_LEGACY_BAD["s2026_last"]


def test_missing_vs_deployed_coordinates_and_order(tool):
    band = np.zeros((60, 60), dtype=bool)
    band[10, 27:33] = True
    deployed = np.zeros((60, 60), dtype=bool)
    deployed[10, 27] = True
    deployed[10, 28] = True
    candidate = np.zeros((60, 60), dtype=bool)
    candidate[10, 27] = True
    rows = tool.missing_vs_deployed(_fake_grid(deployed),
                                    _fake_grid(candidate), band)
    assert rows == [{"row": 10, "col": 28, "fwd": 9.75, "lat": 0.75}]


def test_f56_summary_aggregates_and_requires_f56(tool):
    rows = []
    for index, frame in enumerate(tool.ev.BAND_FRAMES):
        own = 0.2 if frame == 56 else 0.5
        grass = 0.1 if frame == 56 else 0.05
        rows.append({"frame": frame, "own": own, "right_half": 0.4,
                     "grass": grass})
    out = tool.f56_summary(rows)
    assert out["frames"] == 25
    assert out["own_median"] == pytest.approx(0.5)
    assert out["right_half_median"] == pytest.approx(0.4)
    assert out["grass_max"] == pytest.approx(0.1)
    assert out["f56"]["frame"] == 56
    with pytest.raises(tool.AuditIncomplete):
        tool.f56_summary(rows[:-1])


def test_truth_band_hash_and_cell_entries(tool):
    out = tool.compute_truth_grid(
        tool.parse_road_quads(_road_blob(width=3.0)),
        np.array([0.0, 0.0, 1.0]), 0.0)
    entries = tool.cell_entries(out["truth_band"], out["grid"])
    assert len(entries) == 60
    assert tool.truth_band_hash(entries) == tool.truth_band_hash(entries)
    assert entries[0] == {"row": 10, "col": 27, "fwd": 9.75, "lat": 1.25}


def test_render_summary_md_is_explicitly_diagnostic(tool):
    summary = {
        "diagnostic_only": True,
        "promotion_eligible": False,
        "no_criterion_changes": True,
        "prereg": {"path": "docs/x.md"},
        "geometry": {"path": "logs/geom.json", "sha256": "abc",
                     "parse": {"valid_quads": 10, "skipped_rows": 0,
                               "skipped_degenerate": 0}},
        "inputs": {"frames_43": {"frames": 43, "sha256": "def"}},
        "legacy_check": {"all_match_frozen": True, "failure_records": 17},
        "truth": {"min": 10, "median": 40.0, "max": 60, "mean": 39.5},
        "models": {
            "deployed": {
                "aggregate": {"paved_coverage_mean": 0.8,
                              "paved_coverage_min": 0.7,
                              "road_coverage_mean": 0.7,
                              "paved_outside_total": 5,
                              "paved_outside_max": 2,
                              "road_outside_total": 4,
                              "truth_missing_total": 6,
                              "road_cells_min": 40, "road_cells_max": 55},
                "legacy_c2_bad": {},
                "failure_verification": [],
                "f56": {"own_median": 1.0, "right_half_median": 1.0,
                        "grass_max": 0.18,
                        "f56": {"own": 1.0, "right_half": 1.0,
                                "grass": 0.14}},
            },
            "s42_last": {
                "aggregate": {"paved_coverage_mean": 0.8,
                              "paved_coverage_min": 0.7,
                              "road_coverage_mean": 0.7,
                              "paved_outside_total": 5,
                              "paved_outside_max": 2,
                              "road_outside_total": 4,
                              "truth_missing_total": 6,
                              "road_cells_min": 40, "road_cells_max": 55},
                "legacy_c2_bad": {"6": {"cells": 53, "deployed_cells": 56,
                                        "reason": "drops 3 cells vs deployed"}},
                "failure_verification": [{
                    "frame": 6, "cells": 53, "deployed_cells": 56,
                    "missing_cells": 3, "missing_in_truth": 0,
                    "missing_outside_truth": 3}],
                "f56": {"own_median": 1.0, "right_half_median": 1.0,
                        "grass_max": 0.18,
                        "f56": {"own": 1.0, "right_half": 1.0,
                                "grass": 0.14}},
            },
            "s1337_last": {
                "aggregate": {"paved_coverage_mean": 0.8,
                              "paved_coverage_min": 0.7,
                              "road_coverage_mean": 0.7,
                              "paved_outside_total": 5,
                              "paved_outside_max": 2,
                              "road_outside_total": 4,
                              "truth_missing_total": 6,
                              "road_cells_min": 40, "road_cells_max": 55},
                "legacy_c2_bad": {},
                "failure_verification": [],
                "f56": {"own_median": 1.0, "right_half_median": 1.0,
                        "grass_max": 0.18,
                        "f56": {"own": 1.0, "right_half": 1.0,
                                "grass": 0.14}},
            },
            "s2026_last": {
                "aggregate": {"paved_coverage_mean": 0.8,
                              "paved_coverage_min": 0.7,
                              "road_coverage_mean": 0.7,
                              "paved_outside_total": 5,
                              "paved_outside_max": 2,
                              "road_outside_total": 4,
                              "truth_missing_total": 6,
                              "road_cells_min": 40, "road_cells_max": 55},
                "legacy_c2_bad": {},
                "failure_verification": [],
                "f56": {"own_median": 1.0, "right_half_median": 1.0,
                        "grass_max": 0.18,
                        "f56": {"own": 1.0, "right_half": 1.0,
                                "grass": 0.14}},
            },
        },
    }
    text = tool.render_summary_md(summary)
    assert "diagnostic_only" in text
    assert "no pass/fail verdict" in text
    assert "legacy C2 replay matches frozen Round-2" in text
    assert "truth T_i" in text
    assert "f56 / grass linkage" in text
    assert "never enter training" in text
    assert "No dynamic closed-loop" in text

"""Pure helpers of the Round-2 white-line-aug exploration."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _explore():
    _load("m5_native536_3seed_train", "scripts/m5_native536_3seed_train.py")
    _load("m5_native536_3seed_eval", "scripts/m5_native536_3seed_eval.py")
    _load("m5_native536_round1_diagnostics",
          "scripts/m5_native536_round1_diagnostics.py")
    return _load("_native536_explore",
                 "scripts/m5_native536_round2_explore.py")


def _rows(value=60):
    return [{"c1_cells": value, "c12_cells": value} for _ in range(69)]


def test_c2_drop_of_three_cells_fails_and_two_passes():
    ex = _explore()
    ref = _rows(60)
    rows = _rows(60)
    rows[0]["c1_cells"] = 58          # drop 2 -> pass
    rows[1]["c1_cells"] = 57          # drop 3 -> fail
    rows[2]["c1_cells"] = 35          # absolute floor 36 -> fail
    bad = ex._c2_bad(rows, ref, "c1")
    assert 1 in bad and 2 in bad and 0 not in bad


def test_c1_floor_is_integer_cells():
    ex = _explore()
    rows = _rows(60)
    rows[46]["c1_cells"] = 36
    assert ex._c1_bad(rows, "c1") == []
    rows[46]["c1_cells"] = 35
    assert 46 in ex._c1_bad(rows, "c1")


def test_compare_omits_missing_s42_baseline():
    ex = _explore()
    line = {"holdout_west_clean": {"line_iou": 0.5},
            "P_noon_clear": {"line_iou": 0.4},
            "P_night_clear": {"line_iou": 0.9}}
    report = {"trip": _rows(), "line": line}
    comparison = ex._compare(report, report, None)
    assert set(comparison) == {"explore", "deployed"}
    assert comparison["explore"]["c2_c1_bad"] == []
    assert comparison["explore"]["c2_c12_bad"] == []
    assert comparison["explore"]["line"]["P_noon_clear"]["line_iou"] == 0.4


def test_exploration_argv_adds_only_the_white_line_augmentation(tmp_path):
    ex = _explore()
    argv = ex._argv([tmp_path / "train"], [tmp_path / "val"],
                    tmp_path / "out", 0.0)
    assert "--white-line-aug" in argv
    assert argv[argv.index("--white-line-aug") + 1] == "0.0"
    assert argv[argv.index("--seed") + 1] == "42"
    assert "--line-weight" in argv and argv[argv.index("--line-weight") + 1] == "2.0"

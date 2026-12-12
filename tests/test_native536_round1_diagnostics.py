"""Pure helpers of the read-only Round-1 diagnostics."""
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


def _diag():
    _load("m5_native536_3seed_train", "scripts/m5_native536_3seed_train.py")
    _load("m5_native536_3seed_eval", "scripts/m5_native536_3seed_eval.py")
    return _load("_native536_diag",
                 "scripts/m5_native536_round1_diagnostics.py")


def test_line_metrics_count_precision_and_recall():
    diag = _diag()
    table = [[10, 1, 0], [2, 20, 1], [0, 2, 5]]
    row = diag.line_metrics(table)
    assert row["pred_line_px"] == 6
    assert row["true_line_px"] == 7
    assert row["line_precision"] == 5 / 6
    assert row["line_recall"] == 5 / 7
    assert row["line_iou"] == 5 / 8


def test_line_metrics_are_zero_without_line_pixels():
    diag = _diag()
    row = diag.line_metrics([[1, 0, 0], [0, 1, 0], [0, 0, 0]])
    assert row == {"line_iou": 0.0, "line_precision": 0.0,
                   "line_recall": 0.0, "pred_line_px": 0,
                   "true_line_px": 0}


def test_models_are_deployed_plus_three_last_checkpoints():
    diag = _diag()
    paths = diag.models()
    assert list(paths) == ["deployed", "s42_last", "s1337_last", "s2026_last"]
    assert all(paths[name].name == "checkpoint_last.pt"
               for name in list(paths)[1:])

"""Integer conservation and per-image identity for the paired pixel audit."""
from __future__ import annotations

import numpy as np
import pytest

from beamng_autopilot.experiments.labels import array_hash, frame_recall, recall_summary


def sample():
    rgb = np.zeros((2, 3, 3), np.uint8)
    rgb[0, :] = 255
    label = np.array([[2, 2, 255], [2, 1, 0]], np.uint8)
    line = np.array([[True, False, True], [True, True, False]])
    return rgb, label, line


def test_paired_pixel_counts_ignore_non_line_truth_and_pool_by_pixel():
    rgb, label, line = sample()
    row = frame_recall("a", rgb, label, line)
    assert row["label"] == dict(tp=2, fn=1, truth_px=3)
    assert row["paint"] == dict(tp=1, fn=1, truth_px=2)
    assert row["excluded"] == dict(tp=1, fn=0, truth_px=1)
    label[0] = 0
    second = frame_recall("b", rgb, label, ~line)
    assert row["colour_sha256"] == second["colour_sha256"]
    assert row["line_sha256"] != second["line_sha256"]
    assert row["label_sha256"] != second["label_sha256"]
    report = recall_summary([row, second], source="semantic")
    assert report["counts"]["label"] == dict(tp=2, fn=2, truth_px=4)
    assert report["recall_label"] == report["recall_paint"] == 0.5
    assert report["recall_excluded"] == report["nonpaint_frac"] == 0.5
    assert recall_summary([second], source="semantic")["recall_paint"] is None


def test_empty_support_and_invalid_receipts():
    rgb, label, line = sample()
    row = frame_recall("a", rgb, label * 0, line)
    report = recall_summary([row], source="semantic")
    for key in ("recall_label", "recall_paint", "recall_excluded", "nonpaint_frac"):
        assert report[key] is None
    with pytest.raises(ValueError, match="duplicate"):
        recall_summary([row, row], source="semantic")
    row["paint"]["fn"] += 1
    with pytest.raises(ValueError, match="partition"):
        recall_summary([row], source="semantic")
    row["label"]["fn"] += 1
    with pytest.raises(ValueError, match="invalid"):
        recall_summary([row], source="semantic")
    with pytest.raises(ValueError, match="misaligned"):
        frame_recall("bad", rgb, label, line[:1])
    assert array_hash(line) != array_hash(line.reshape(3, 2))

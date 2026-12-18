"""R2 keeps the frozen matrix gate separate from the semantic scope comparison."""
from __future__ import annotations

import numpy as np
import pytest

from beamng_autopilot.experiments.labels import frame_recall
from scripts import m5_arm_gate_measure, m5_marking_identity_probe, m5_r2_verdict
from scripts import m5_seg_eval_matrix


def _inputs():
    rgb = np.zeros((1, 2, 3), dtype=np.uint8)
    rgb[0, 0] = 255
    label = np.array([[2, 2]], dtype=np.uint8)
    raw = frame_recall("scene/frame", rgb, label, [[0, 0]])
    semantic = frame_recall("scene/frame", rgb, label, [[1, 0]])
    cands = [dict(reference_available=ref, matched=True, role_agrees=True,
                  off_road_frac=frac, role="near_left", engine_role="near_left")
             for ref, frac in [(False, 0), (True, 0.5), (True, None)]]
    row = dict(P_frame=True, scene="scene", view="front_main", camera={},
               counts=m5_marking_identity_probe.frame_counts(cands, in_p=True),
               candidates=cands, paired_recall=semantic)
    return row, raw


def test_candidate_and_mask_receipts_are_on_same_frames():
    row, raw = _inputs()
    arm = m5_arm_gate_measure.summarize_rows([row])
    s = arm["surface_scope"]
    assert arm["M"] == 2 and s["M"] == s["R"] == 0
    assert s["matched_lost"] == s["unknown_M"] == s["unreferenced_matches"] == 1
    assert s["inconsistent_frames"] == 0 and s["candidate_identity_rate"] is None
    assert arm["by_role"]["near_left"]["M"] == 2
    result = m5_r2_verdict.paint_scope_recall([row], [raw])
    assert result["complete"] and result["different_masks"] == 1
    assert result["matrix"]["recall_label"] == 0
    assert result["recall_label"] == 0.5 and result["recall_paint"] == 1
    assert result["recall_excluded"] == 0
    assert [c["bucket"] for c in result["records"][0]["candidates"]] == [
        "retained", "excluded", "unknown"]


def test_matrix_audits_the_exact_mask_without_repredicting(tmp_path):
    class SingleUse:
        last_timing_ms = {}
        calls = 0

        def predict_with_probs(self, colour):
            self.calls += 1
            return np.ones((1, 2)), np.array([[255, 0]], np.uint8), None

    seg = SingleUse()
    name = str(tmp_path / "frame_test.npz")
    rgb = np.zeros((1, 2, 3), dtype=np.uint8)
    label = np.array([[2, 2]], dtype=np.uint8)
    audits, totals = [], {}
    m5_seg_eval_matrix._eval_frames(seg, [(name, rgb, label)], totals, [],
                                    paired_rows=audits)
    assert seg.calls == len(audits) == 1
    assert audits[0]["frame"] == name
    assert audits[0]["label"]["tp"] == totals["tp_px"] == 1
    assert audits[0]["label"]["fn"] == totals["fn_px"] == 1


def test_background_cut_is_applied_before_rounding():
    pixels = np.zeros((10001, 2))
    pixels[5000:, 0] = 1
    c = m5_marking_identity_probe.candidate_label_breakdown(pixels, [[0, 2]])
    assert c["off_road_frac"] < 0.5


def test_unpaired_frames_never_silently_enter_the_comparison():
    row, raw = _inputs()
    result = m5_r2_verdict.paint_scope_recall([row], [raw, dict(raw, frame="other")])
    assert not result["complete"] and result["missing_frames"] == ["other"]
    assert result["recall_label"] is result["recall_paint"] is None
    for key in ("colour_sha256", "label_sha256", "paint_sha256", "frame"):
        with pytest.raises(ValueError, match="mismatch"):
            m5_r2_verdict.paint_scope_recall([row], [{**raw, key: "different"}])
    with pytest.raises(ValueError, match="duplicate"):
        m5_r2_verdict.paint_scope_recall([row, row], [raw])
    with pytest.raises(ValueError, match="positive frame"):
        m5_r2_verdict.paint_scope_recall([dict(row, P_frame=False)], [raw])

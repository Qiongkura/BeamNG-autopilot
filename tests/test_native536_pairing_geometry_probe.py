"""Pure unit tests for the read-only pairing geometry probe.

These tests do not load a checkpoint, import the segmentation model stack
or connect to BeamNG.  They exercise the overlap-uniform geometry prototype,
the in-memory patch guard, rollout-row comparison, anchor validation and
the read-only report contract.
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
def probe():
    name = "_native536_pairing_geometry_probe_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "m5_native536_pairing_geometry_probe.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _cand(world):
    return SimpleNamespace(world=np.asarray(world, dtype=float))


def _obj(probe, left, right, pos=None, heading=0.0):
    pos = np.zeros(2) if pos is None else np.asarray(pos, dtype=float)
    fwd = np.array([np.cos(heading), np.sin(heading)])
    return (probe.overlap_uniform_geometry(
        _cand(left), _cand(right), pos, fwd, 1.5, 18),
        pos, fwd)


def _row(frame, *, mode="pair", span=10.0, width=4.5, arc=7.0,
         center_n=5, gate_n=2, checked=False, passed=False,
         rejected=False, usable=True):
    return {
        "frame": frame, "mode": mode, "frame_present": True,
        "paired": mode not in ("mirror_left", "mirror_right", "none"),
        "two_sided": mode == "pair", "usable": usable,
        "span_m": span, "width_m": width, "center_arc_m": arc,
        "center_n": center_n, "gate_n": gate_n,
        "gate_checked": checked, "gate_pass": passed,
        "gate_reject": rejected, "gate_frac": (1.0 if passed else None),
    }


def test_overlap_uniform_recovers_short_edge_center_arc(probe):
    from beamng_autopilot.lane.pairing import _pair_world_geometry_legacy

    xl = np.arange(0.0, 40.01, 0.5)
    left = np.column_stack([xl, np.full(len(xl), 2.0)])
    xr = np.arange(5.0, 15.01, 0.25)
    right = np.column_stack([xr, np.full(len(xr), -2.0)])
    pos = np.zeros(2)
    fwd = np.array([1.0, 0.0])
    base = _pair_world_geometry_legacy(
        _cand(left), _cand(right), pos, fwd, 1.5, 18)
    variant = probe.overlap_uniform_geometry(
        _cand(left), _cand(right), pos, fwd, 1.5, 18)
    assert base is not None and variant is not None
    bs, bc, _bl, _br, bvalid = base
    vs, vc, vl, vr, vvalid = variant
    assert int(vvalid.sum()) >= int(bvalid.sum())
    assert len(vs) <= 18
    assert len(vs) >= 3
    assert np.all(np.diff(vs) >= -1e-9)
    base_arc = float(np.linalg.norm(
        np.diff(bc[bvalid], axis=0), axis=1).sum())
    var_arc = float(np.linalg.norm(
        np.diff(vc[vvalid], axis=0), axis=1).sum())
    assert var_arc > base_arc + 1.0
    # Stations are interior to the short edge and match it as nearest
    # points: no clamped endpoint is emitted as a valid station.
    assert vvalid.all()
    np.testing.assert_allclose(vl[:, 0], vr[:, 0], atol=1e-9)
    assert float(vl[:, 0].min()) >= 5.0 + probe.PAIR_KEEP_MARGIN_M - 1e-6
    assert float(vl[:, 0].max()) <= 15.0 - probe.PAIR_KEEP_MARGIN_M + 1e-6
    np.testing.assert_allclose(vc, 0.5 * (vl + vr), atol=1e-9)


def test_overlap_uniform_falls_back_for_dense_sawtooth_reference(probe):
    """The overlap-uniform grid must not turn a sawtooth reference into a
    high-frequency centre; the spatial-extent guard restores the legacy
    station grid and the existing jaggedness contract still holds."""
    from beamng_autopilot.lane.constants import LANE_BOUNDARY_MAX_JAGGEDNESS
    from beamng_autopilot.lane.pairing import (
        _boundary_jaggedness, _pair_world_geometry)

    long_left = np.column_stack([np.arange(0.0, 40.01, 1.5),
                                 np.full(27, 2.0)])
    sd = np.arange(4.0, 16.001, 0.036)
    lat = -2.8 + 0.8 * np.where(np.arange(len(sd)) % 2 == 0, 1.0, -1.0)
    dense_saw = np.column_stack([sd, lat])
    pos = np.zeros(2)
    fwd = np.array([1.0, 0.0])
    base = _pair_world_geometry(
        _cand(long_left), _cand(dense_saw), pos, fwd, 1.5, 18)
    variant = probe.overlap_uniform_geometry(
        _cand(long_left), _cand(dense_saw), pos, fwd, 1.5, 18)
    assert base is not None and variant is not None
    for before, after in zip(base, variant):
        np.testing.assert_allclose(before, after, atol=1e-12)
    _s, cw, _lw, rw, _valid = variant

    def to_car(world):
        rel = np.asarray(world, dtype=float)[:, :2] - pos
        return np.column_stack([rel @ fwd, rel @ np.array([0.0, 1.0])])

    right_jag = _boundary_jaggedness(to_car(rw))
    center_jag = _boundary_jaggedness(to_car(cw))
    assert right_jag is not None and center_jag is not None
    assert right_jag < LANE_BOUNDARY_MAX_JAGGEDNESS, right_jag
    assert center_jag < LANE_BOUNDARY_MAX_JAGGEDNESS, center_jag


def test_overlap_uniform_preserves_legacy_world_branch(probe):
    """When the legacy grid yields fewer than three valid stations the
    production resolver uses the car-frame branch; the prototype must
    return the exact legacy geometry instead of newly enabling a world
    geometry branch on those frames."""
    from beamng_autopilot.lane.pairing import _pair_world_geometry

    xl = np.arange(0.0, 40.01, 0.5)
    left = np.column_stack([xl, np.full(len(xl), 2.0)])
    xr = np.arange(10.0, 11.201, 0.05)
    right = np.column_stack([xr, np.full(len(xr), -2.0)])
    pos = np.zeros(2)
    fwd = np.array([1.0, 0.0])
    base = _pair_world_geometry(
        _cand(left), _cand(right), pos, fwd, 1.5, 18)
    variant = probe.overlap_uniform_geometry(
        _cand(left), _cand(right), pos, fwd, 1.5, 18)
    assert base is not None and variant is not None
    assert int(base[4].sum()) < 3
    for before, after in zip(base, variant):
        np.testing.assert_allclose(before, after, atol=1e-12)


def test_overlap_uniform_is_equivariant_and_deterministic(probe):
    xl = np.arange(0.0, 30.01, 0.7)
    left = np.column_stack([xl, np.full(len(xl), 1.75)])
    xr = np.arange(4.0, 14.01, 0.3)
    right = np.column_stack([xr, np.full(len(xr), -1.75)])
    base = probe.overlap_uniform_geometry(
        _cand(left), _cand(right), np.zeros(2), np.array([1.0, 0.0]),
        1.5, 18)
    repeat = probe.overlap_uniform_geometry(
        _cand(left), _cand(right), np.zeros(2), np.array([1.0, 0.0]),
        1.5, 18)
    assert base is not None and repeat is not None
    for a, b in zip(base, repeat):
        np.testing.assert_array_equal(a, b)
    heading = 0.63
    rotation = np.array([[np.cos(heading), -np.sin(heading)],
                         [np.sin(heading), np.cos(heading)]])
    origin = np.array([31.0, -7.0])
    left_m = left @ rotation.T + origin
    right_m = right @ rotation.T + origin
    fwd = rotation @ np.array([1.0, 0.0])
    moved = probe.overlap_uniform_geometry(
        _cand(left_m), _cand(right_m), origin, fwd, 1.5, 18)
    assert moved is not None
    np.testing.assert_allclose(moved[0], base[0], atol=1e-9)
    np.testing.assert_array_equal(moved[4], base[4])
    for before, after in zip(base[1:4], moved[1:4]):
        np.testing.assert_allclose(
            after, before @ rotation.T + origin, atol=1e-9)


def test_overlap_uniform_preserves_reference_direction(probe):
    # Both equal-length lines are within the overlap; output remains
    # sorted by car-frame s and side assignment follows the longer ref.
    x = np.linspace(0.5, 25.0, 31)
    left = np.column_stack([x, np.full(len(x), 2.0)])
    right = np.column_stack([x, np.full(len(x), -2.0)])
    out = probe.overlap_uniform_geometry(
        _cand(left), _cand(right), np.zeros(2), np.array([1.0, 0.0]),
        1.5, 18)
    assert out is not None
    s, _center, lw, rw, valid = out
    assert np.all(np.diff(s) > 0.0)
    assert np.all(np.isfinite(s)) and np.all(np.isfinite(lw))
    assert np.all(lw[:, 1] > rw[:, 1])
    assert valid.any()


def test_overlap_uniform_rejects_degenerate_inputs(probe):
    good = np.array([[0.0, 1.0], [5.0, 1.0], [10.0, 1.0]])
    pos = np.zeros(2)
    fwd = np.array([1.0, 0.0])
    assert probe.overlap_uniform_geometry(
        SimpleNamespace(world=None), _cand(good), pos, fwd, 1.5, 18) is None
    assert probe.overlap_uniform_geometry(
        _cand(good[:1]), _cand(good), pos, fwd, 1.5, 18) is None
    dup = np.array([[0.0, 1.0], [0.0, 1.0]])
    assert probe.overlap_uniform_geometry(
        _cand(good), _cand(dup), pos, fwd, 1.5, 18) is None
    assert probe.overlap_uniform_geometry(
        _cand(good), _cand(good), pos, fwd, 0.0, 18) is None
    assert probe.overlap_uniform_geometry(
        _cand(good), _cand(good), pos, fwd, 1.5, 2) is None
    # Other line too short for the 0.5 m margin at both ends: falls back
    # to the legacy station grid with all stations invalid.
    from beamng_autopilot.lane.pairing import _pair_world_geometry
    tiny = np.array([[4.0, -1.0], [5.0, -1.0]])
    tiny_base = _pair_world_geometry(
        _cand(good), _cand(tiny), pos, fwd, 1.5, 18)
    tiny_var = probe.overlap_uniform_geometry(
        _cand(good), _cand(tiny), pos, fwd, 1.5, 18)
    assert tiny_base is not None and tiny_var is not None
    assert not tiny_var[4].any()
    for before, after in zip(tiny_base, tiny_var):
        np.testing.assert_allclose(before, after, atol=1e-12)


def test_allocate_run_counts_respects_cap_and_single_run_floor(probe):
    assert probe.allocate_run_counts([8.0], 1.5, 18) == [6]
    assert probe.allocate_run_counts([0.2], 1.5, 18) == [3]
    assert probe.allocate_run_counts([8.0, 2.0], 1.5, 18) == [6, 2]
    capped = probe.allocate_run_counts([100.0, 100.0], 1.5, 6)
    assert capped is not None and sum(capped) == 6
    assert len(capped) == 2 and min(capped) >= 2
    assert probe.allocate_run_counts([1.0, 2.0], 1.5, 3) is None
    assert probe.allocate_run_counts([], 1.5, 18) is None


def test_patched_geometry_guard_restores_original(probe):
    from beamng_autopilot.lane import pairing

    original = pairing._pair_world_geometry
    dummy = lambda *args, **kwargs: None  # noqa: E731
    with probe.patched_pair_world_geometry(dummy):
        assert pairing._pair_world_geometry is dummy
    assert pairing._pair_world_geometry is original
    with pytest.raises(RuntimeError):
        with probe.patched_pair_world_geometry(dummy):
            assert pairing._pair_world_geometry is dummy
            raise RuntimeError("boom")
    assert pairing._pair_world_geometry is original


def test_summarize_rows_and_compare_variants(probe):
    base = [
        _row(0, arc=7.0, center_n=5, width=4.5, gate_n=2),
        _row(1, arc=8.0, center_n=5, width=4.6, gate_n=6,
             checked=True, passed=True),
        _row(2, mode="mirror_left", span=20.0, arc=20.0, center_n=4,
             width=3.5, gate_n=5, checked=True, passed=True),
    ]
    variant = [
        _row(0, arc=9.0, center_n=7, width=4.52, gate_n=5,
             checked=True, passed=True),
        _row(1, arc=9.0, center_n=7, width=4.62, gate_n=6,
             checked=True, passed=False, rejected=True),
        _row(2, mode="mirror_left", span=20.0, arc=20.0, center_n=4,
             width=3.5, gate_n=5, checked=True, passed=True),
    ]
    summed = probe.summarize_rows(variant)
    assert summed["pair"] == 2
    assert summed["gate"]["checked"] == 3
    assert summed["gate"]["pass"] == 2
    assert summed["gate"]["reject"] == 1
    assert summed["gate"]["ungated_count"] == 0
    comparison = probe.compare_variants(base, variant)
    assert comparison["decision_identical"] is True
    assert comparison["mode_changes"] == []
    assert comparison["span_changes"] == []
    assert comparison["usable_changes"] == []
    assert comparison["gate_newly_checked_frames"] == [0]
    assert comparison["gate_newly_ungated_frames"] == []
    assert [x["frame"] for x in comparison["gate_pass_to_reject"]] == [1]
    assert comparison["gate_reject_to_pass"] == []
    assert comparison["center_arc_delta"]["median"] == pytest.approx(1.5)
    assert comparison["width_abs_delta"]["max"] == pytest.approx(0.02)
    # A mode/span flip must be reported explicitly, never hidden.
    changed = [dict(r) for r in base]
    changed[0]["mode"] = "centre_line_own_lane"
    changed[0]["span_m"] = 34.0
    comp2 = probe.compare_variants(changed, variant)
    assert comp2["decision_identical"] is False
    assert [x["frame"] for x in comp2["mode_changes"]] == [0]
    assert [x["frame"] for x in comp2["span_changes"]] == [0]


def test_verify_baseline_anchor_fails_closed(probe):
    good = {
        "present": 61, "pair": 50, "usable": 61,
        "pair_span_m": {"median": 9.96},
        "pair_center_arc_m": {"median": 7.72},
        "gate": {"checked": 57, "pass": 57, "reject": 0,
                 "ungated_count": 4},
    }
    out = probe.verify_baseline_anchor("s42_last", "evidence_on", good)
    assert out["checked"] is True
    bad = dict(good)
    bad["pair"] = 51
    with pytest.raises(Exception):
        probe.verify_baseline_anchor("s42_last", "evidence_on", bad)
    bad2 = dict(good)
    bad2["pair_center_arc_m"] = {"median": 8.0}
    with pytest.raises(Exception):
        probe.verify_baseline_anchor("s42_last", "evidence_on", bad2)


def test_report_and_provenance_contract(probe):
    summary = {"probe": {"models": {}, "overlays": {
        "models": ["deployed", "s42_last"], "arm": "evidence_on",
        "frames": [40, 50], "human_line_signoff": False,
        "files": [], "contact_sheets": []}}}
    text = probe.render_report(summary)
    for phrase in (
            "Diagnostic only",
            "no criterion, threshold, checkpoint, model or dataset",
            "no training, no game connection, no deployment",
            "diagnostic_only=true",
            "promotion_eligible=false",
            "human_line_signoff=false",
            "0.5 m",
            "uniformly over the reference arc"):
        assert phrase in text
    identity = probe.source_identity()
    for key in ("probe_script", "lane_overlay", "pairing", "tracking",
                "reference", "constants", "occupancy", "geometry",
                "rootcause_script"):
        assert key in identity and len(identity[key]) == 64

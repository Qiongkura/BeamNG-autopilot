"""Read-only probe for overlap-uniform lane-pair geometry sampling.

The frozen s51_x236 root-cause diagnostic showed that even inside a
two-sided ``pair`` frame the centre polyline returned by
``pairing._pair_world_geometry`` is often shorter than the pair's car-frame
``span_m``: the longer yellow edge (~35 m) becomes the reference arc and the
18-station cap spreads a ~2 m station grid over the whole reference, so a
short ~10 m white edge only catches a handful of stations.  This probe
compares the production geometry against a prototype that keeps every gate,
threshold, margin and neighbour rule unchanged and only distributes the
station grid uniformly over the reference arc interval that actually
overlaps the other boundary.

The prototype is a pure read-only diagnostic:

* it monkey-patches ``_pair_world_geometry`` in memory for the prototype
  arm and restores the original function in ``finally``;
* it never modifies production files, thresholds, checkpoints, datasets,
  frozen evaluation outputs or the preprint registry;
* it reports mode/span/usable/gate bindings, centre-arc recovery, width
  drift and the pavement-gate ``n<3`` (ungated) frames for both evidence
  arms of all four frozen checkpoints;
* it renders a small set of annotated s51 right-white-edge overlays for
  agent visual spot-checking.  s51 has no pixel-level ground truth and
  ``human_line_signoff=false``; overlays are not training or deployment
  evidence.

This is a design-proposal probe only: ``diagnostic_only=true``,
``promotion_eligible=false``, ``no_threshold_changes=true``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for path in (str(ROOT), str(SCRIPTS)):
    if path not in sys.path:
        sys.path.insert(0, path)

import m5_native536_3seed_eval as ev  # noqa: E402
import m5_native536_mainline_offline_diag as base_diag  # noqa: E402
import m5_native536_round2_diagnostics as r2d  # noqa: E402
import m5_native536_s51_span_rootcause as rootcause  # noqa: E402

DEFAULT_EVAL_DIR = base_diag.DEFAULT_EVAL_DIR
DEFAULT_BASE_DIR = base_diag.DEFAULT_BASE_DIR
DEFAULT_OUT = ROOT / "logs" / "experiments" / "native536_pairing_geometry_probe"
MODEL_ORDER = base_diag.MODEL_ORDER
EVIDENCE_ARMS = base_diag.EVIDENCE_ARMS
VARIANTS = ("baseline", "overlap_uniform")

#: Frozen prototype constants.  These must stay aligned with the proposal
#: and with ``_pair_world_geometry``'s existing 0.5 m keep margin; the
#: proposal explicitly does not relax that margin.
PAIR_KEEP_MARGIN_M = 0.5
#: Numerical guard used only while locating dense overlap runs: a point
#: exactly at the 0.5 m keep boundary can project to 0.49999999999999994
#: after a rigid rotation.  Runs are detected with this tolerance and their
#: sampled stations are inset by it, so the final strict production keep
#: check sees the same interior stations at every heading.
RUN_BOUNDARY_EPS_M = 1e-6
DENSE_STEP_MAX_M = 0.25
DENSE_STEP_MIN_M = 0.10
DENSE_STEP_DIVISOR = 6.0

OVERLAY_MODELS = ("deployed", "s42_last")
OVERLAY_ARM = "evidence_on"
OVERLAY_FRAMES = (40, 46, 50, 55, 60, 64, 68)

#: Baseline anchors from the frozen s51 root-cause diagnostic
#: (``rootcause_20261217_170837/summary.json`` and
#: ``diag_20261217_160725/s51_report.md``) for this exact input/model set.
#: Every baseline replay must reproduce these counts/medians; otherwise the
#: probe fails closed instead of silently comparing a different environment.
BASELINE_ANCHORS = {
    ("deployed", "evidence_on"): {
        "present": 59, "pair": 25, "usable": 59,
        "pair_span_med": 10.59, "pair_center_arc_med": 7.72,
        "gate_checked": 58, "gate_pass": 47, "gate_reject": 11,
        "ungated_count": 1,
    },
    ("deployed", "evidence_off"): {
        "present": 58, "pair": 25, "usable": 58,
        "pair_span_med": 10.56, "pair_center_arc_med": 7.45,
        "gate_checked": 57, "gate_pass": 47, "gate_reject": 10,
        "ungated_count": 1,
    },
    ("s42_last", "evidence_on"): {
        "present": 61, "pair": 50, "usable": 61,
        "pair_span_med": 9.96, "pair_center_arc_med": 7.72,
        "gate_checked": 57, "gate_pass": 57, "gate_reject": 0,
        "ungated_count": 4,
    },
    ("s42_last", "evidence_off"): {
        "present": 61, "pair": 53, "usable": 61,
        "pair_span_med": 9.96, "pair_center_arc_med": 7.83,
        "gate_checked": 56, "gate_pass": 56, "gate_reject": 0,
        "ungated_count": 5,
    },
    ("s1337_last", "evidence_on"): {
        "present": 61, "pair": 52, "usable": 61,
        "pair_span_med": 9.96, "pair_center_arc_med": 7.45,
        "gate_checked": 55, "gate_pass": 55, "gate_reject": 0,
        "ungated_count": 6,
    },
    ("s1337_last", "evidence_off"): {
        "present": 60, "pair": 53, "usable": 60,
        "pair_span_med": 9.95, "pair_center_arc_med": 6.48,
        "gate_checked": 54, "gate_pass": 54, "gate_reject": 0,
        "ungated_count": 6,
    },
    ("s2026_last", "evidence_on"): {
        "present": 61, "pair": 53, "usable": 61,
        "pair_span_med": 9.98, "pair_center_arc_med": 7.82,
        "gate_checked": 56, "gate_pass": 56, "gate_reject": 0,
        "ungated_count": 5,
    },
    ("s2026_last", "evidence_off"): {
        "present": 61, "pair": 53, "usable": 61,
        "pair_span_med": 9.99, "pair_center_arc_med": 7.78,
        "gate_checked": 54, "gate_pass": 54, "gate_reject": 0,
        "ungated_count": 7,
    },
}

# The two s2026 rows / s1337_off center-arc row above are verified against
# the saved probe run in ``main()``; if any frozen input or code changes and
# the baseline no longer matches, ``verify_baseline_anchor`` raises.


# ---------------------------------------------------------------------------
# Identity and small helpers
# ---------------------------------------------------------------------------

def repo_relative(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(Path(path).resolve())


def file_ref(path: Path) -> dict:
    return {"path": repo_relative(path), "sha256": ev.sha256_file(path)}


def source_identity() -> dict[str, str]:
    out = rootcause.source_identity()
    out["probe_script"] = ev.sha256_file(Path(__file__).resolve())
    out["lane_overlay"] = ev.sha256_file(
        ROOT / "beamng_autopilot" / "vision" / "lane_overlay.py")
    return out


def env_flags() -> dict:
    return rootcause.environment_flags()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n",
                    encoding="utf-8")


def _stats(values, digits: int = 4) -> dict:
    return rootcause.span_stats(values, digits)


def _round(value, digits: int = 4):
    return rootcause._round(value, digits)


def _counter(values) -> dict:
    return dict(sorted(Counter(values).items()))


# ---------------------------------------------------------------------------
# Pure overlap-uniform geometry prototype
# ---------------------------------------------------------------------------

def _match_points_to_polyline(points: np.ndarray, polyline: np.ndarray):
    """Nearest-segment projection matching the production matcher.

    Returns ``(matched_points, station_along_polyline, cumulative_arc)``.
    """
    dseg = polyline[1:] - polyline[:-1]
    seg = np.linalg.norm(dseg, axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    seg2 = np.maximum(seg * seg, 1e-12)
    rel = points[:, None, :] - polyline[None, :-1, :]
    t = np.clip(
        np.einsum("nki,ki->nk", rel, dseg) / seg2[None, :], 0.0, 1.0)
    proj = polyline[None, :-1, :] + t[..., None] * dseg[None, :, :]
    d2 = np.sum((proj - points[:, None, :]) ** 2, axis=2)
    bi = np.argmin(d2, axis=1)
    rows = np.arange(len(points))
    return (proj[rows, bi],
            arc[bi] + t[rows, bi] * seg[bi],
            arc)


def _sample_at_arc(polyline: np.ndarray, arc: np.ndarray,
                   ticks: np.ndarray) -> np.ndarray:
    """Linearly interpolate points on an already ordered polyline."""
    ticks = np.asarray(ticks, dtype=float)
    idx = np.searchsorted(arc, ticks)
    idx = np.clip(idx, 1, len(polyline) - 1)
    w = (ticks - arc[idx - 1]) / np.maximum(
        arc[idx] - arc[idx - 1], 1e-12)
    return polyline[idx - 1] + w[:, None] * (
        polyline[idx] - polyline[idx - 1])


def _contiguous_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive ``(first, last)`` indices of contiguous True runs
    that contain at least two dense samples."""
    out = []
    i = 0
    n = len(mask)
    while i < n:
        if not bool(mask[i]):
            i += 1
            continue
        j = i
        while j + 1 < n and bool(mask[j + 1]):
            j += 1
        if j > i:
            out.append((i, j))
        i = j + 1
    return out


def allocate_run_counts(lengths: list[float], station_step: float,
                        max_stations: int) -> list[int] | None:
    """Deterministically distribute stations over valid overlap runs.

    Every run gets at least two stations so its endpoints are represented.
    The total never exceeds ``max_stations``.  Returning ``None`` means the
    cap cannot cover all runs at two stations each (fail-closed: the
    production fallback applies instead of silently dropping fragments).
    """
    if not lengths:
        return None
    cap = max(3, int(max_stations))
    if len(lengths) * 2 > cap:
        return None
    if len(lengths) == 1:
        return [max(3, min(
            cap, int(round(float(lengths[0]) / float(station_step))) + 1))]
    targets = [max(2, int(round(float(L) / float(station_step))) + 1)
               for L in lengths]
    if sum(targets) <= cap:
        return targets
    counts = [2] * len(lengths)
    remaining = cap - 2 * len(lengths)
    # Allocate the remaining stations by descending arc length; ties keep
    # the earlier run so the result is deterministic.
    order = sorted(range(len(lengths)),
                   key=lambda k: (-float(lengths[k]), k))
    for k in order:
        if remaining <= 0:
            break
        extra = min(remaining, max(0, targets[k] - 2))
        if extra <= 0:
            continue
        counts[k] += extra
        remaining -= extra
    if remaining > 0:
        for k in order:
            if remaining <= 0:
                break
            counts[k] += 1
            remaining -= 1
    return counts


def _spatial_extent(points: np.ndarray) -> float:
    """Rotation-invariant spatial span along the point set's principal axis.

    A dense sawtooth has a huge *vertex-to-vertex arc length* while
    occupying a tiny spatial extent.  The production pairing contract is
    explicitly designed not to let such a source become the reference arc
    (see ``test_dense_skeleton_does_not_become_the_reference_arc`` and
    ``test_a_dense_sawtooth_source_does_not_survive_pairing``).  Comparing
    the spatial extent of the chosen reference with the other boundary
    exposes that inversion deterministically without relying on vertex
    count or a raw-space bounding box (which would not be rotation
    invariant).
    """
    p = np.asarray(points, dtype=float)
    if len(p) < 2:
        return 0.0
    if len(p) < 3:
        return float(np.linalg.norm(p[-1] - p[0]))
    centred = p - p.mean(axis=0)
    evals, evecs = np.linalg.eigh(centred.T @ centred)
    axis = evecs[:, int(np.argmax(evals))]
    proj = centred @ axis
    return float(proj.max() - proj.min())


def _assemble_geometry(ref_pts: np.ndarray, other_pts: np.ndarray,
                       keep: np.ndarray, ref_is_left: bool,
                       pos: np.ndarray, fwd: np.ndarray):
    if ref_is_left:
        left_w, right_w = ref_pts, other_pts
    else:
        left_w, right_w = other_pts, ref_pts
    center_w = 0.5 * (left_w + right_w)
    s = (center_w - np.asarray(pos, dtype=float)[:2]) @ np.asarray(
        fwd, dtype=float)[:2]
    order = np.argsort(s)
    return (s[order], center_w[order], left_w[order], right_w[order],
            keep[order])


def _geometry_center_arc(geom) -> float:
    """Arc length of the kept, ahead-of-ego centre stations of a geometry.

    Used by the monotonicity guard: the prototype must never return a
    shorter centre polyline than the legacy station grid on the same
    boundary pair.
    """
    s, center_w, _left_w, _right_w, valid = geom
    keep = valid & (np.asarray(s, dtype=float) >= 0.0)
    pts = np.asarray(center_w, dtype=float)[keep][:, :2]
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def _legacy_geometry_from_ref(ref: np.ndarray, other: np.ndarray,
                              ref_is_left: bool, pos: np.ndarray,
                              fwd: np.ndarray, station_step: float,
                              max_stations: int):
    """Exact production station grid, used whenever the overlap-uniform
    placement is not applicable (spatial-extent guard or no safe runs)."""
    from beamng_autopilot.lane import pairing

    edges = np.linalg.norm(np.diff(ref, axis=0), axis=1)
    total = float(np.sum(edges))
    if total <= 0.0:
        return None
    n = max(3, min(int(max_stations),
                   int(round(total / float(station_step))) + 1))
    ticks = np.linspace(0.0, total, n)
    arc = np.concatenate([[0.0], np.cumsum(edges)])
    ref_pts = _sample_at_arc(ref, arc, ticks)
    other_pts, other_pos, other_arc = _match_points_to_polyline(
        ref_pts, other)
    other_pts = pairing._monotone_match(other_pts, other_pos)
    keep = ((other_pos >= PAIR_KEEP_MARGIN_M)
            & (other_pos <= float(other_arc[-1]) - PAIR_KEEP_MARGIN_M))
    return _assemble_geometry(ref_pts, other_pts, keep, ref_is_left,
                              pos, fwd)


def overlap_uniform_geometry(l, r, pos: np.ndarray, fwd: np.ndarray,
                             station_step: float,
                             max_stations: int):
    """Prototype of ``_pair_world_geometry`` with overlap-uniform stations.

    The production pre-processing is retained verbatim: order both world
    polylines, choose the longer arc as the reference, resample that
    reference at ``station_step``, match the stations onto the *original*
    other polyline with the same monotone match and keep ``[0.5,
    len-0.5]``.  Only the station placement changes: a dense grid locates
    the reference arc interval(s) whose nearest match genuinely lies in the
    other boundary's interior, then the station budget is spread uniformly
    over those interval(s) instead of over the entire reference.

    Fail-closed guards preserve the existing geometry contract:
    * if the chosen reference has a smaller spatial extent than the other
      boundary (a dense sawtooth/skeleton whose arc length is inflated by
      aliasing), fall back to the exact legacy station grid;
    * if the legacy geometry has fewer than three valid stations (so the
      production resolver would use the car-frame branch), return the
      exact legacy geometry and keep that branch unchanged;
    * if no safe overlap run exists, the station cap cannot cover all
      runs, or the new grid has fewer than three valid stations, fall back
      to the exact legacy station grid;
    * if the new grid's kept ahead-of-ego centre arc is shorter than the
      legacy grid's, return the exact legacy geometry (never shorten a
      pair frame's centre polyline).

    No production gate, threshold or margin is touched.
    """
    from beamng_autopilot.lane import pairing

    lw = getattr(l, "world", None)
    rw = getattr(r, "world", None)
    if lw is None or rw is None:
        return None
    lw = np.asarray(lw, dtype=float)[:, :2]
    rw = np.asarray(rw, dtype=float)[:, :2]
    if len(lw) < 2 or len(rw) < 2:
        return None
    if (not math.isfinite(float(station_step))
            or float(station_step) <= 0.0 or int(max_stations) < 3):
        return None
    lw, rw = pairing._order_as_chains(lw, rw)
    la = pairing._polyline_arc_length(lw)
    ra = pairing._polyline_arc_length(rw)
    if la <= 0.0 or ra <= 0.0:
        return None
    if la >= ra:
        ref, other, ref_is_left = lw, rw, True
    else:
        ref, other, ref_is_left = rw, lw, False
    # Spatial-extent guard: a zigzag/sawtooth can win the arc-length
    # comparison while occupying less space than the true boundary.  The
    # production contract deliberately rejects such a source as the
    # reference; never re-grid it into a high-frequency centre.
    if _spatial_extent(ref) + 1e-9 < _spatial_extent(other):
        ref = pairing._resample_polyline(ref, float(station_step))
        if len(ref) < 2:
            return None
        return _legacy_geometry_from_ref(
            ref, other, ref_is_left, pos, fwd,
            float(station_step), int(max_stations))
    # Smooth the reference at the production station step before locating
    # the overlap; this keeps the existing noise-suppression contract.
    ref = pairing._resample_polyline(ref, float(station_step))
    if len(ref) < 2:
        return None
    ref_arc = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(ref, axis=0), axis=1))])
    if float(ref_arc[-1]) <= 0.0:
        return None
    # Branch-preservation guard: production ``_resolve_pair_world_geometry``
    # falls back to the car-frame reconstruction when the legacy world
    # geometry has fewer than three valid stations.  Do not let the denser
    # grid newly switch those frames onto the world-geometry branch; return
    # the exact legacy geometry so that branch stays bit-identical.
    legacy_out = _legacy_geometry_from_ref(
        ref, other, ref_is_left, pos, fwd,
        float(station_step), int(max_stations))
    if legacy_out is None or int(legacy_out[4].sum()) < 3:
        return legacy_out
    dense_step = max(DENSE_STEP_MIN_M,
                     min(DENSE_STEP_MAX_M,
                         float(station_step) / DENSE_STEP_DIVISOR))
    dense = pairing._resample_polyline(ref, dense_step)
    if len(dense) < 2:
        return legacy_out
    dseg = np.linalg.norm(np.diff(dense, axis=0), axis=1)
    darc = np.concatenate([[0.0], np.cumsum(dseg)])
    if float(darc[-1]) <= 0.0:
        return legacy_out
    _, dense_other_pos, other_arc = _match_points_to_polyline(dense, other)
    olen = float(other_arc[-1])
    if olen <= 2.0 * PAIR_KEEP_MARGIN_M:
        return legacy_out
    valid = ((dense_other_pos >= PAIR_KEEP_MARGIN_M - RUN_BOUNDARY_EPS_M)
             & (dense_other_pos
                <= olen - PAIR_KEEP_MARGIN_M + RUN_BOUNDARY_EPS_M))
    runs = _contiguous_true_runs(valid)
    if not runs:
        return legacy_out
    lengths = [float(darc[j] - darc[i]) for i, j in runs]
    counts = allocate_run_counts(lengths, float(station_step),
                                 int(max_stations))
    if counts is None:
        return legacy_out
    ref_parts = []
    for (i, j), count in zip(runs, counts):
        lo = float(darc[i]) + RUN_BOUNDARY_EPS_M
        hi = float(darc[j]) - RUN_BOUNDARY_EPS_M
        if hi <= lo:
            return legacy_out
        ticks = np.linspace(lo, hi, int(count))
        ref_parts.append(_sample_at_arc(dense, darc, ticks))
    ref_pts = np.vstack(ref_parts)
    other_pts, other_pos, other_arc = _match_points_to_polyline(
        ref_pts, other)
    other_pts = pairing._monotone_match(other_pts, other_pos)
    keep = ((other_pos >= PAIR_KEEP_MARGIN_M)
            & (other_pos <= float(other_arc[-1]) - PAIR_KEEP_MARGIN_M))
    if int(keep.sum()) < 3:
        return legacy_out
    uniform_out = _assemble_geometry(
        ref_pts, other_pts, keep, ref_is_left, pos, fwd)
    if _geometry_center_arc(uniform_out) + 1e-9 < _geometry_center_arc(
            legacy_out):
        return legacy_out
    return uniform_out


@contextmanager
def patched_pair_world_geometry(fn):
    """Temporarily install ``fn`` as the production geometry function."""
    from beamng_autopilot.lane import pairing

    original = pairing._pair_world_geometry
    pairing._pair_world_geometry = fn
    try:
        yield
    finally:
        pairing._pair_world_geometry = original


# ---------------------------------------------------------------------------
# Replay and byte/decision comparison
# ---------------------------------------------------------------------------

def replay_s51_geometry(seg, frames: list[dict], *, enable_evidence: bool,
                        variant: str = "baseline",
                        overlay: dict | None = None) -> list[dict]:
    """Replay one s51 sequence and return compact per-frame geometry rows.

    The semantic head is run sequentially (its evidence accumulator is
    temporal) and the production pairing chain is invoked exactly as in
    the frozen diagnostics.  The prototype variant differs only through
    the patched world-geometry function.
    """
    from beamng_autopilot.lane.constants import (
        LANE_OFF_CENTER_WIDTH_MAX_M, LANE_WIDTH_DEFAULT_M,
        LANE_WIDTH_MIN_M)
    from beamng_autopilot.lane.pairing import pair_lane_markings
    from beamng_autopilot.lane.reference import (
        LANE_PAVEMENT_GATE_NO_OCC, _drivable_fraction)
    from beamng_autopilot.lane.tracking import lane_frame_usable
    from beamng_autopilot.occupancy import (
        OccupancyGrid, project_road_mask_to_grid)
    from beamng_autopilot.vision.heads.semantic import SemanticHead
    from beamng_autopilot.vision.hydra import FrameContext

    if variant not in VARIANTS:
        raise ValueError(f"unknown geometry variant: {variant}")
    use_patch = variant == "overlap_uniform"
    head = SemanticHead(segmenter=seg, enable_evidence=enable_evidence)
    head.reset()
    observed_width = float(LANE_WIDTH_DEFAULT_M)
    rows = []

    def run_once():
        nonlocal observed_width, head
        for item in frames:
            pos = item["pos"]
            heading = float(item["heading"])
            ground_z = float(pos[2]) - r2d.GROUND_GAP_M
            ctx = FrameContext(
                frame_rgb=item["frame"], cam=item["cam"], pos=pos,
                heading=heading, ground_z=ground_z, role="front_main",
                timestamp=item["timestamp"], seq=item["seq"])
            out = head.run(ctx)
            if not out.meta.get("road_mask_valid", False):
                raise ev.EvalIncomplete(
                    f"semantic prediction failed at {item['filename']}")
            road = np.asarray(out.masks["road"], dtype=bool)
            line = np.asarray(out.masks["line"], dtype=bool)
            marks = list(out.meta.get("markings") or [])
            dbg: dict = {}
            lane = pair_lane_markings(
                marks, pos, heading, lane_width=observed_width, debug=dbg)
            if lane is not None and lane.two_sided_measured:
                w = float(lane.width)
                if (math.isfinite(w)
                        and LANE_WIDTH_MIN_M <= w
                        <= LANE_OFF_CENTER_WIDTH_MAX_M):
                    observed_width = float(0.8 * observed_width + 0.2 * w)
            usable = bool(lane_frame_usable(lane))
            row = {
                "frame": int(item["seq"] - 1),
                "filename": item["filename"],
                "mode": dbg.get("mode"),
                "frame_present": lane is not None,
                "paired": bool(lane is not None and lane.paired),
                "two_sided": bool(
                    lane is not None and lane.two_sided_measured),
                "usable": usable,
                "span_m": None,
                "width_m": None,
                "confidence": None,
                "center_n": 0,
                "center_arc_m": None,
                "center_s_start": None,
                "center_s_end": None,
                "gate_checked": False,
                "gate_pass": False,
                "gate_reject": False,
                "gate_n": 0,
                "gate_frac": None,
                "line_px": int(np.count_nonzero(line)),
                "road_px": int(np.count_nonzero(road)),
            }
            if lane is not None:
                center = np.asarray(lane.center, dtype=float)
                row["span_m"] = _round(float(lane.span_m))
                row["width_m"] = _round(float(lane.width))
                row["confidence"] = _round(float(lane.confidence))
                row["center_n"] = int(len(center))
                if len(center) >= 2:
                    row["center_arc_m"] = _round(float(
                        np.linalg.norm(
                            np.diff(center[:, :2], axis=0), axis=1).sum()))
                    pos2 = np.asarray(pos, dtype=float)[:2]
                    fwd = np.array([math.cos(heading), math.sin(heading)])
                    ss = (center[:, :2] - pos2) @ fwd
                    row["center_s_start"] = _round(float(ss.min()))
                    row["center_s_end"] = _round(float(ss.max()))
                grid = OccupancyGrid(
                    n_rows=60, n_cols=60, res=0.5,
                    origin=tuple(pos[:2]), heading=heading)
                project_road_mask_to_grid(
                    grid, road, item["cam"], pos, heading,
                    step=4, ground_z=ground_z)
                frac, n = _drivable_fraction(
                    center, grid, pos=pos,
                    ignore_obstacle=LANE_PAVEMENT_GATE_NO_OCC)
                gate = r2d._drivable_gate(
                    frac, n, int(np.count_nonzero(grid.drivable > 0)))
                row.update(
                    gate_checked=bool(gate["checked"]),
                    gate_pass=bool(gate["pass"]),
                    gate_reject=bool(gate["reject"]),
                    gate_n=int(gate["n"]),
                    gate_frac=gate["frac"])
            rows.append(row)
            if (overlay is not None
                    and int(row["frame"]) in set(overlay["frames"])):
                path = (Path(overlay["dir"])
                        / f"{overlay['label']}_f{int(row['frame']):02d}.png")
                _render_overlay(item, marks, lane, dbg, overlay["label"],
                                path)
                overlay["files"].append({
                    "model": overlay["model"],
                    "arm": overlay["arm"],
                    "frame": int(row["frame"]),
                    "path": repo_relative(path),
                    "sha256": _sha256_file(path),
                    "bytes": path.stat().st_size,
                })
        return rows

    if use_patch:
        with patched_pair_world_geometry(overlap_uniform_geometry):
            run_once()
    else:
        run_once()
    del head
    return rows


def summarize_rows(rows: list[dict]) -> dict:
    present = [r for r in rows if r.get("frame_present")]
    pairs = [r for r in present if r.get("mode") == "pair"]
    modes = Counter(str(r.get("mode")) for r in rows)
    gaps = [float(r["span_m"]) - float(r["center_arc_m"]) for r in pairs
            if r.get("span_m") is not None
            and r.get("center_arc_m") is not None]
    widths = [r.get("width_m") for r in pairs]
    arcs = [r.get("center_arc_m") for r in pairs]
    center_ns = [r.get("center_n") for r in pairs]
    ungated = [
        {"frame": int(r["frame"]), "gate_n": int(r.get("gate_n") or 0),
         "center_n": int(r.get("center_n") or 0)}
        for r in present if not r.get("gate_checked")
    ]
    return {
        "frames": len(rows),
        "present": len(present),
        "pair": len(pairs),
        "usable": sum(1 for r in rows if r.get("usable")),
        "mode_counts": _counter(modes.elements()),
        "pair_span_m": _stats([r.get("span_m") for r in pairs]),
        "pair_width_m": _stats(widths),
        "pair_center_arc_m": _stats(arcs),
        "pair_center_n": _stats(center_ns),
        "span_minus_center_arc_m": _stats(gaps),
        "span_minus_center_arc_gt_1m": sum(1 for g in gaps if g > 1.0),
        "gate": {
            "checked": sum(1 for r in present if r.get("gate_checked")),
            "pass": sum(1 for r in present if r.get("gate_pass")),
            "reject": sum(1 for r in present if r.get("gate_reject")),
            "ungated_count": len(ungated),
            "ungated": ungated,
        },
    }


def verify_baseline_anchor(model: str, arm: str, summary: dict) -> dict:
    """Fail closed unless baseline replay matches the frozen anchor."""
    expected = BASELINE_ANCHORS.get((model, arm))
    if expected is None:
        return {"checked": False}
    checks = []
    for key, tol in (("present", 0), ("pair", 0), ("usable", 0),
                     ("gate_checked", 0), ("gate_pass", 0),
                     ("gate_reject", 0), ("ungated_count", 0)):
        if key == "ungated_count":
            actual = summary["gate"]["ungated_count"]
        elif key == "gate_checked":
            actual = summary["gate"]["checked"]
        elif key == "gate_pass":
            actual = summary["gate"]["pass"]
        elif key == "gate_reject":
            actual = summary["gate"]["reject"]
        else:
            actual = summary[key]
        if int(actual) != int(expected[key]):
            raise ev.EvalIncomplete(
                f"baseline anchor {model}/{arm}/{key}: got {actual}, "
                f"expected {expected[key]}")
        checks.append(key)
    for key, field in (("pair_span_med", ("pair_span_m", "median")),
                       ("pair_center_arc_med",
                        ("pair_center_arc_m", "median"))):
        actual = (summary[field[0]] or {}).get(field[1])
        want = float(expected[key])
        if actual is None or abs(float(actual) - want) > 1e-2:
            raise ev.EvalIncomplete(
                f"baseline anchor {model}/{arm}/{key}: got {actual}, "
                f"expected {want}")
        checks.append(key)
    return {"checked": True, "keys": checks}


def _delta_stats(pairs: list[tuple[float, float]], digits: int = 4) -> dict:
    deltas = [float(a) - float(b) for a, b in pairs]
    if not deltas:
        return {"n": 0, "min": None, "median": None, "mean": None,
                "max": None}
    arr = np.asarray(deltas, dtype=float)
    return {
        "n": len(deltas),
        "min": round(float(arr.min()), digits),
        "median": round(float(np.median(arr)), digits),
        "mean": round(float(arr.mean()), digits),
        "max": round(float(arr.max()), digits),
    }


def compare_variants(baseline: list[dict],
                     variant: list[dict]) -> dict:
    """Compare two replay arms frame by frame (baseline minus variant)."""
    if len(baseline) != len(variant):
        raise ev.EvalIncomplete("variant row lengths differ")
    by_frame = {int(r["frame"]): r for r in variant}
    mode_changes, span_changes, usable_changes = [], [], []
    present_changes, paired_changes, two_sided_changes = [], [], []
    width_pairs, arc_pairs, n_pairs = [], [], []
    gate_status_changes = []
    newly_checked, newly_ungated = [], []
    pass_to_reject, reject_to_pass, checked_changes = [], [], []
    for b in baseline:
        v = by_frame.get(int(b["frame"]))
        if v is None:
            raise ev.EvalIncomplete(f"missing variant frame {b['frame']}")
        f = int(b["frame"])
        if b.get("mode") != v.get("mode"):
            mode_changes.append(
                {"frame": f, "baseline": b.get("mode"),
                 "variant": v.get("mode")})
        if (b.get("span_m") is None) != (v.get("span_m") is None) or (
                b.get("span_m") is not None
                and abs(float(b["span_m"]) - float(v["span_m"])) > 1e-4):
            span_changes.append(
                {"frame": f, "baseline": b.get("span_m"),
                 "variant": v.get("span_m")})
        if bool(b.get("usable")) != bool(v.get("usable")):
            usable_changes.append(
                {"frame": f, "baseline": bool(b.get("usable")),
                 "variant": bool(v.get("usable"))})
        for key, out in (
                ("frame_present", present_changes),
                ("paired", paired_changes),
                ("two_sided", two_sided_changes)):
            if bool(b.get(key)) != bool(v.get(key)):
                out.append({"frame": f, "baseline": bool(b.get(key)),
                            "variant": bool(v.get(key))})
        if b.get("mode") == "pair" and v.get("mode") == "pair":
            if b.get("width_m") is not None and v.get("width_m") is not None:
                width_pairs.append((v["width_m"], b["width_m"]))
            if (b.get("center_arc_m") is not None
                    and v.get("center_arc_m") is not None):
                arc_pairs.append((v["center_arc_m"], b["center_arc_m"]))
            n_pairs.append((v.get("center_n") or 0, b.get("center_n") or 0))
        b_checked, v_checked = bool(b.get("gate_checked")), bool(v.get("gate_checked"))
        b_pass, v_pass = bool(b.get("gate_pass")), bool(v.get("gate_pass"))
        b_rej, v_rej = bool(b.get("gate_reject")), bool(v.get("gate_reject"))
        if (b_checked, b_pass, b_rej) != (v_checked, v_pass, v_rej):
            gate_status_changes.append({
                "frame": f,
                "baseline": {"n": b.get("gate_n"), "frac": b.get("gate_frac"),
                             "checked": b_checked, "pass": b_pass,
                             "reject": b_rej},
                "variant": {"n": v.get("gate_n"), "frac": v.get("gate_frac"),
                            "checked": v_checked, "pass": v_pass,
                            "reject": v_rej},
            })
        if not b_checked and v_checked:
            newly_checked.append(f)
        if b_checked and not v_checked:
            newly_ungated.append(f)
        if b_checked and v_checked and b_pass != v_pass:
            checked_changes.append(f)
        if b_pass and v_rej:
            pass_to_reject.append(
                {"frame": f, "baseline_pass": True, "variant_pass": False})
        if b_rej and v_pass:
            reject_to_pass.append(
                {"frame": f, "baseline_reject": True, "variant_pass": True})
    width_pairs = [(float(a), float(b)) for a, b in width_pairs]
    width_abs = [(abs(a - b), 0.0) for a, b in width_pairs]
    width_signed = [(a, b) for a, b in width_pairs]
    n_delta = [(int(a), int(b)) for a, b in n_pairs]
    return {
        "mode_changes": mode_changes,
        "span_changes": span_changes,
        "usable_changes": usable_changes,
        "present_changes": present_changes,
        "paired_changes": paired_changes,
        "two_sided_changes": two_sided_changes,
        "width_abs_delta": _delta_stats(width_abs),
        "width_signed_delta": _delta_stats(width_signed),
        "center_arc_delta": _delta_stats(arc_pairs),
        "center_n_delta": _delta_stats(n_delta),
        "gate_status_changes": gate_status_changes,
        "gate_newly_checked_frames": newly_checked,
        "gate_newly_ungated_frames": newly_ungated,
        "gate_checked_pass_changes": checked_changes,
        "gate_pass_to_reject": pass_to_reject,
        "gate_reject_to_pass": reject_to_pass,
        "decision_identical": bool(
            not mode_changes and not span_changes and not usable_changes
            and not present_changes and not paired_changes
            and not two_sided_changes),
    }


# ---------------------------------------------------------------------------
# Overlays (agent visual spot-check artifacts only)
# ---------------------------------------------------------------------------

def _render_overlay(item: dict, marks: list, lane, dbg: dict,
                    label: str, path: Path) -> None:
    """Render markings and paired centre on an s51 frame for inspection.

    This is an agent visual-review aid only; no pixel ground truth exists
    and no signoff is implied.
    """
    import cv2
    from beamng_autopilot.vision.lane_overlay import project_poly

    img = np.asarray(item["frame"], dtype=np.uint8)[:, :, ::-1].copy()
    pos = np.asarray(item["pos"], dtype=float)
    pos2 = pos[:2]
    heading = float(item["heading"])
    fwd = np.array([math.cos(heading), math.sin(heading)])
    left_ax = np.array([-fwd[1], fwd[0]])
    lum = img.astype(np.float32).mean(axis=2)
    top = float(np.percentile(lum, 99)) if lum.size else 0.0
    if top < 120.0:
        img = np.clip(img.astype(np.float32) * (140.0 / max(top, 1.0)),
                      0, 255).astype(np.uint8)
    for mk in marks:
        pix = np.asarray(getattr(mk, "pixels", []), dtype=np.int32)
        if len(pix) < 2:
            continue
        world = np.asarray(mk.world, dtype=float)[:, :2]
        lat = float(np.median((world - pos2) @ left_ax))
        if str(mk.color) == "yellow":
            color = (0, 230, 255)
        elif lat < -0.08:
            color = (0, 255, 0)
        elif lat > 0.08:
            color = (255, 160, 0)
        else:
            color = (0, 200, 200)
        cv2.polylines(img, [pix], False, color, 1, cv2.LINE_AA)
        cv2.circle(img, (int(pix[0, 0]), int(pix[0, 1])), 2, color, -1)
    if lane is not None and getattr(lane, "center", None) is not None:
        center = np.asarray(lane.center, dtype=float)
        if len(center) >= 2:
            pc = project_poly(item["cam"], center[:, :2], pos, heading,
                              ground_z=float(pos[2]) - r2d.GROUND_GAP_M)
            if pc is not None:
                cv2.polylines(img, [pc.astype(np.int32)], False,
                              (255, 0, 255), 2, cv2.LINE_AA)
    height, width = img.shape[:2]
    cv2.rectangle(img, (0, 0), (width, 38), (0, 0, 0), -1)
    span = None if lane is None else _round(float(lane.span_m), 2)
    cv2.putText(
        img, f"{label} f{int(item['seq']) - 1} mode={dbg.get('mode')} "
             f"span={span}", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
        (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(
        img, "right-white=green yellow=yellow center=magenta", (4, 29),
        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 255, 200), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def write_overlay_contact_sheets(overlay_dir: Path,
                                 files: list[dict]) -> list[dict]:
    import cv2

    sheets = []
    by_model: dict[str, list[dict]] = {}
    for entry in files:
        by_model.setdefault(str(entry["model"]), []).append(entry)
    for model, entries in sorted(by_model.items()):
        entries = sorted(entries, key=lambda x: int(x["frame"]))
        if not entries:
            continue
        cols = 2
        rows = (len(entries) + cols - 1) // cols
        first = cv2.imread(str(ROOT / entries[0]["path"]))
        if first is None:
            continue
        h, w = first.shape[:2]
        sheet = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
        for k, entry in enumerate(entries):
            im = cv2.imread(str(ROOT / entry["path"]))
            if im is None or im.shape[:2] != (h, w):
                continue
            r, c = divmod(k, cols)
            sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = im
        sheet_path = overlay_dir / f"{model}_sheet.png"
        cv2.imwrite(str(sheet_path), sheet)
        sheets.append({
            "model": model,
            "path": repo_relative(sheet_path),
            "sha256": _sha256_file(sheet_path),
            "bytes": sheet_path.stat().st_size,
            "frames": [int(x["frame"]) for x in entries],
        })
    return sheets


# ---------------------------------------------------------------------------
# Report and provenance
# ---------------------------------------------------------------------------

def _fmt(value, spec: str = ".2f") -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    try:
        return format(float(value), spec)
    except (TypeError, ValueError):
        return str(value)


def render_report(summary: dict) -> str:
    probe = summary.get("probe") or {}
    models = probe.get("models") or {}
    lines = [
        "# s51_x236 pairing geometry probe (read-only, 2026-12-17)",
        "",
        "> **Diagnostic only**: no criterion, threshold, checkpoint, model or "
        "dataset was changed; no training, no game connection, no deployment. "
        "`diagnostic_only=true`, `promotion_eligible=false`, "
        "`no_threshold_changes=true`, `human_line_signoff=false`. This probe "
        "supports a design proposal only; it is not a production change or an "
        "evaluation signoff.",
        "",
        "## 1. Scope",
        "",
        "The prototype changes only the placement of world-geometry stations "
        "for `pair` frames: after the production reference selection, "
        "resampling, nearest-point matching, monotone match and 0.5 m keep "
        "margin, stations are distributed uniformly over the reference arc "
        "interval whose match lies inside the other boundary. Pair "
        "selection, scoring, width/centre gates, mode fallbacks, thresholds, "
        "model weights and the 0.5 m end margin are unchanged. A "
        "spatial-extent guard falls back to the exact legacy station grid "
        "when a dense sawtooth/skeleton would be re-gridded, when the "
        "legacy grid has fewer than three valid stations (preserving the "
        "production car-frame branch), when no safe overlap run exists, "
        "when the station cap cannot cover all runs, or when the new grid "
        "would shorten the kept centre arc.",
        "",
        "## 2. Per-model / evidence-arm totals",
        "",
        "| model | arm | variant | present | pair | usable | pair span med m "
        "| pair width med m | center arc med m | center n med | gap med m "
        "| gap>1m | gate checked/pass/reject | ungated |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: "
        "| ---: | ---: | --- | ---: |",
    ]
    for model in MODEL_ORDER:
        for arm_name, _ in EVIDENCE_ARMS:
            arm = (models.get(model) or {}).get(arm_name) or {}
            for variant in VARIANTS:
                item = (arm.get(variant) or {}).get("summary") or {}
                gate = item.get("gate") or {}
                lines.append(
                    f"| {model} | {arm_name} | {variant} | "
                    f"{item.get('present', '—')} | {item.get('pair', '—')} | "
                    f"{item.get('usable', '—')} | "
                    f"{_fmt((item.get('pair_span_m') or {}).get('median'))} | "
                    f"{_fmt((item.get('pair_width_m') or {}).get('median'))} | "
                    f"{_fmt((item.get('pair_center_arc_m') or {}).get('median'))} | "
                    f"{_fmt((item.get('pair_center_n') or {}).get('median'), '.1f')} | "
                    f"{_fmt((item.get('span_minus_center_arc_m') or {}).get('median'))} | "
                    f"{item.get('span_minus_center_arc_gt_1m', '—')} | "
                    f"{gate.get('checked', '—')}/{gate.get('pass', '—')}/"
                    f"{gate.get('reject', '—')} | "
                    f"{gate.get('ungated_count', '—')} |")
    lines += [
        "",
        "## 3. Baseline -> overlap-uniform binding comparison",
        "",
        "| model | arm | mode/span/usable/present/paired/two-sided changes "
        "| center arc delta med m | width |delta| med/max m | center n delta "
        "med | gate newly checked | gate newly ungated | gate pass->reject "
        "| gate reject->pass |",
        "| --- | --- | --- | ---: | --- | ---: | --- | --- | --- | --- |",
    ]
    for model in MODEL_ORDER:
        for arm_name, _ in EVIDENCE_ARMS:
            arm = (models.get(model) or {}).get(arm_name) or {}
            comp = arm.get("comparison") or {}
            counts = "/".join(
                str(len(comp.get(key) or [])) for key in (
                    "mode_changes", "span_changes", "usable_changes",
                    "present_changes", "paired_changes",
                    "two_sided_changes"))
            wd = comp.get("width_abs_delta") or {}
            lines.append(
                f"| {model} | {arm_name} | {counts} | "
                f"{_fmt((comp.get('center_arc_delta') or {}).get('median'))} | "
                f"{_fmt(wd.get('median'))}/{_fmt(wd.get('max'))} | "
                f"{_fmt((comp.get('center_n_delta') or {}).get('median'), '.1f')} | "
                f"{len(comp.get('gate_newly_checked_frames') or [])} | "
                f"{len(comp.get('gate_newly_ungated_frames') or [])} | "
                f"{len(comp.get('gate_pass_to_reject') or [])} | "
                f"{len(comp.get('gate_reject_to_pass') or [])} |")
    overlays = probe.get("overlays") or {}
    lines += [
        "",
        "## 4. Right-white-edge overlay artifacts (agent visual spot-check)",
        "",
        "s51 has no pixel-level ground truth. The following overlays are "
        "rendered for agent visual spot-checking only and do not constitute "
        "human LINE signoff or pixel-precision evidence.",
        "",
        f"- models: `{', '.join(overlays.get('models') or [])}`",
        f"- arm: `{overlays.get('arm')}`",
        f"- frames: `{overlays.get('frames')}`",
        f"- human_line_signoff: `{overlays.get('human_line_signoff')}`",
        "",
    ]
    for entry in overlays.get("files") or []:
        lines.append(
            f"- `{entry.get('path')}` (sha256 `{entry.get('sha256')}`)")
    for sheet in overlays.get("contact_sheets") or []:
        lines.append(
            f"- contact sheet `{sheet.get('path')}` "
            f"(sha256 `{sheet.get('sha256')}`)")
    lines += [
        "",
        "## 5. Boundaries",
        "",
        "- No production file was edited by this run; `_pair_world_geometry` "
        "was patched only inside this process and restored in `finally`.",
        "- No pairing threshold, width/centre gate, safety rule, frozen "
        "evaluation, model, preregistration or dataset was changed.",
        "- The 0.5 m overlap keep margin is deliberately unchanged. Recovery "
        "is reported as measured, not as a claim that the whole `span` minus "
        "centre-arc gap must vanish.",
        "- This probe does not eliminate the remaining endpoint margin loss; "
        "any further recovery needs a separate safety review.",
        "",
        "## 6. Provenance",
        "",
        "- per-frame rows and summaries: `summary.json`;",
        "- source/model/input SHA256: `run_identity.json`, and output file "
        "hashes: `evidence_manifest.json`;",
        "- `human_line_signoff=false`, `promotion_eligible=false`.",
        "",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    ap.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    args = ap.parse_args(argv)

    stamp = time.strftime("probe_%Y%m%d_%H%M%S", time.localtime())
    out_dir = args.out_dir or (DEFAULT_OUT / stamp)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} already holds files")
    out_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = out_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    ev.check_quiet_environment()
    summary = {
        "schema": "native536-pairing-geometry-probe-v1",
        "completed": False,
        "diagnostic_only": True,
        "promotion_eligible": False,
        "no_threshold_changes": True,
        "human_line_signoff": False,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": sys.argv,
        "source_sha256": source_identity(),
        "environment": env_flags(),
        "models": {},
        "inputs": {},
        "probe": {
            "variants": list(VARIANTS),
            "prototype": {
                "keep_margin_m": PAIR_KEEP_MARGIN_M,
                "run_boundary_eps_m": RUN_BOUNDARY_EPS_M,
                "dense_step_min_m": DENSE_STEP_MIN_M,
                "dense_step_max_m": DENSE_STEP_MAX_M,
                "dense_step_divisor": DENSE_STEP_DIVISOR,
                "spatial_extent_guard": True,
                "legacy_branch_guard": "return exact legacy geometry when "
                                       "legacy valid stations < 3",
                "center_arc_monotone_guard": "return exact legacy geometry "
                                             "unless new kept centre arc >= "
                                             "legacy kept centre arc",
                "legacy_fallback": "exact production station grid when the "
                                   "spatial-extent guard triggers, no safe "
                                   "overlap run exists, the station cap "
                                   "cannot cover every run, the new grid "
                                   "has fewer than three valid stations, or "
                                   "the new kept centre arc is shorter",
                "only_change": "uniform station placement over the "
                               "overlap interval; all gates and margins "
                               "unchanged",
            },
            "models": {},
            "anchor_checks": {},
            "overlays": {
                "models": list(OVERLAY_MODELS),
                "arm": OVERLAY_ARM,
                "frames": list(OVERLAY_FRAMES),
                "legend": {
                    "right_white": "green",
                    "yellow": "yellow",
                    "left_white": "blue",
                    "center_white": "cyan",
                    "lane_center": "magenta",
                },
                "files": [],
                "contact_sheets": [],
                "human_line_signoff": False,
                "note": "Agent visual spot-check artifacts only; s51 has no "
                        "pixel-level ground truth and these images are not "
                        "human LINE signoff, training labels or deployment "
                        "evidence.",
            },
            "no_pixel_ground_truth_note": (
                "s51 has no pixel-level ground-truth annotation; marking "
                "overlays are descriptive only."),
            "read_only_note": (
                "diagnostic only; no production geometry, criterion, "
                "threshold, checkpoint, model or dataset was changed."),
        },
    }
    _write_json(out_dir / "summary.json", summary)
    print(f"[pairing-geometry-probe] output {out_dir}", flush=True)
    try:
        frozen, frozen_ref = base_diag.load_frozen_eval(args.eval_dir)
        model_paths, model_sha = base_diag.load_models(args.base_dir, frozen)
        s51_inputs = base_diag.load_s51_inputs()
        summary["models"] = dict(model_sha)
        summary["inputs"] = {
            "round2_eval": frozen_ref,
            "s51_x236": {
                **s51_inputs["identity"],
                "ignored_files": s51_inputs["ignored"],
                "trace": s51_inputs["trace"],
            },
        }
        from beamng_autopilot.vision.segmentation import Segmenter

        for model in MODEL_ORDER:
            print(f"[pairing-geometry-probe] model {model}", flush=True)
            seg = Segmenter(model_path=str(model_paths[model]))
            model_out = summary["probe"]["models"].setdefault(model, {})
            for arm_name, evidence_on in EVIDENCE_ARMS:
                arm_out = model_out.setdefault(arm_name, {})
                rows_by_variant = {}
                for variant in VARIANTS:
                    overlay = None
                    if (variant == "baseline"
                            and arm_name == OVERLAY_ARM
                            and model in OVERLAY_MODELS):
                        overlay = {
                            "dir": str(overlay_dir),
                            "label": model,
                            "frames": list(OVERLAY_FRAMES),
                            "files": summary["probe"]["overlays"]["files"],
                            "model": model,
                            "arm": arm_name,
                        }
                    rows = replay_s51_geometry(
                        seg, s51_inputs["frames"],
                        enable_evidence=evidence_on,
                        variant=variant, overlay=overlay)
                    rows_by_variant[variant] = rows
                    summed = summarize_rows(rows)
                    arm_out[variant] = {
                        "summary": summed,
                        "frames": rows,
                    }
                    if variant == "baseline":
                        anchor = verify_baseline_anchor(
                            model, arm_name, summed)
                        summary["probe"]["anchor_checks"][
                            f"{model}/{arm_name}"] = anchor
                    print(
                        f"[pairing-geometry-probe] {model} {arm_name} "
                        f"{variant}: pair={summed['pair']} "
                        f"arc_med={summed['pair_center_arc_m']['median']} "
                        f"ungated={summed['gate']['ungated_count']}",
                        flush=True)
                    _write_json(out_dir / "summary.json", summary)
                arm_out["comparison"] = compare_variants(
                    rows_by_variant["baseline"],
                    rows_by_variant["overlap_uniform"])
                _write_json(out_dir / "summary.json", summary)
            del seg
            summary["probe"]["overlays"]["contact_sheets"] = (
                write_overlay_contact_sheets(
                    overlay_dir, summary["probe"]["overlays"]["files"]))
        summary["completed"] = True
        _write_json(out_dir / "summary.json", summary)
        (out_dir / "report.md").write_text(
            render_report(summary), encoding="utf-8")
        identity = {
            "schema": summary["schema"],
            "created": summary["created"],
            "argv": summary["argv"],
            "source_sha256": summary["source_sha256"],
            "environment": summary["environment"],
            "models": model_sha,
            "inputs": summary["inputs"],
        }
        _write_json(out_dir / "run_identity.json", identity)
        files = sorted(p for p in out_dir.rglob("*") if p.is_file())
        manifest = {
            "schema": summary["schema"],
            "created": summary["created"],
            "files": [
                {"path": repo_relative(p), "bytes": p.stat().st_size,
                 "sha256": _sha256_file(p)}
                for p in files if p.name != "evidence_manifest.json"
            ],
        }
        _write_json(out_dir / "evidence_manifest.json", manifest)
    except Exception as exc:
        summary["completed"] = False
        summary["error"] = f"{type(exc).__name__}: {exc}"
        _write_json(out_dir / "summary.json", summary)
        print(f"[pairing-geometry-probe] FAILED: {exc}", flush=True)
        raise
    print(f"[pairing-geometry-probe] completed {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

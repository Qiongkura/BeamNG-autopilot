"""Semantic (road / lane-line) task head.

Wraps the learned ``Segmenter`` (road + line masks) and the classic
``LaneDetector`` lane pipeline into one HydraNet head: given one frame
it returns the road / line / offroad masks plus the world-space lane
markings the planner consumes.
"""

from __future__ import annotations

import time

import numpy as np

from ..hydra import FrameContext, TaskOutput


# Probability gate (plan phase E1), default OFF like every other
# behaviour-changing perception switch here: when enabled, the semantic
# head asks the segmenter for the class probabilities of the SAME
# forward pass and removes line pixels that fail the dual gate (line
# probability + road context).  The gate can only REMOVE pixels: the
# existing pipeline, the yellow prior and the evidence accumulator keep
# their roles, so enabling it is a precision/recall trade decided on
# live frames, not offline.
import os as _os
SEG_PROB_GATE_ENABLED = _os.environ.get("BEAMNG_SEG_PROB_GATE", "0") == "1"

# Near/mid/far thresholds (plan phase E2), also opt-in.  Enabling this
# implies the probability gate above and switches it to per-zone
# thresholds, with the far band additionally requiring history support
# from the evidence accumulator; the zone band fractions are starting
# points, not a calibration (see vision.seg_zones).
SEG_ZONES_ENABLED = _os.environ.get("BEAMNG_SEG_ZONES", "0") == "1"

# Fine-grained marking classes (plan phase E5), opt-in: label every
# extracted marking with the taxonomy the downstream rules speak
# (solid/dashed white, yellow centre, white edge, curb, roadside
# artifact) and keep the NON-paint classes out of the lane geometry.
# Off by default like the other perception switches: the thresholds are
# evidence-shaped starting points, not a calibration.
MARK_CLASS_ENABLED = _os.environ.get("BEAMNG_MARK_CLASS", "0") == "1"


class SemanticHead:
    """Road / painted-line segmentation + lane markings task head."""

    name = "semantic"

    def __init__(self, segmenter=None, lane_detector=None,
                 enable_evidence: bool = True, line_segmenter=None):
        # Either may be None: lazily import/construct only when actually
        # used so the head stays usable in offline unit tests without a
        # trained model or a game.  ``line_segmenter`` is an optional
        # deliberate split-model path: a paved-shoulder fine-tune can own
        # the ROAD mask while the proven deployed checkpoint owns the
        # PAINTED-LINE mask.  The two labels have different failure modes;
        # sharing one checkpoint made a road-edge read like a lane line and
        # sent the pairing gate looking for a line at the pavement edge.
        self.segmenter = segmenter
        self.line_segmenter = line_segmenter
        self.lane_detector = lane_detector
        self._lane_fallback = None
        # Multi-frame line evidence (world-space accumulation); front
        # camera only.  Fills single-frame line dropouts from recent
        # sightings without propagating unconfirmed single-frame noise.
        self.enable_evidence = bool(enable_evidence)
        self._evidence = None

    def reset(self) -> None:
        """Drop accumulated line evidence (location-bound; teleport)."""
        if self._evidence is not None:
            self._evidence.reset()
        if self.segmenter is not None and hasattr(self.segmenter, "reset"):
            self.segmenter.reset()
        if (self.line_segmenter is not None
                and self.line_segmenter is not self.segmenter
                and hasattr(self.line_segmenter, "reset")):
            self.line_segmenter.reset()

    def _get_segmenter(self):
        if self.segmenter is None:
            from ..segmentation import Segmenter
            self.segmenter = Segmenter()
        return self.segmenter

    def _get_lanes(self):
        if self.lane_detector is None:
            from ..lanes import LaneDetector
            self.lane_detector = LaneDetector()
        return self.lane_detector

    def _predict_masks(self, ctx, out, stage_ms) -> tuple:
        """Run the segmenter and return (road, line, probs, ok, model).

        A missing model / inference error degrades to "no road, no line
        pixels", which is the same state the planner treats as "no sensor
        lane".

        2026-12-03: this used to return ``road = ones(h, w)`` - a
        full-frame "everything is pavement" mask invented out of a FAILED
        inference.  Downstream that became ``drivable`` across the whole
        BEV footprint, so the classic-CV fallback was free to fire on
        grass, ``road_surface`` could never report ``off_road``, and the
        road-surface gate had nothing to contradict.  "No model" must read
        as "no evidence" - never as "all road".  ``road_mask_valid`` tells
        the two apart: an all-empty road mask from a healthy model is a
        measurement ("nothing here is pavement"), an all-empty one from a
        missing model is an absence of measurement, and callers that must
        fail closed key off this flag.
        """
        h, w = ctx.frame_rgb.shape[:2]
        road = np.zeros((h, w), dtype=bool)
        line = np.zeros((h, w), dtype=bool)
        out.meta["road_mask_valid"] = False
        seg = None
        _prob_maps = None
        prediction_ok = False
        _road_timing_before = _line_timing_before = None
        _line_ran = False
        stage_t = time.perf_counter()
        try:
            seg = self._get_segmenter()
            _road_timing_before = getattr(seg, "last_timing_ms", None)
            if ((SEG_PROB_GATE_ENABLED or SEG_ZONES_ENABLED)
                    and self.line_segmenter is None
                    and hasattr(seg, "predict_with_probs")):
                # one inference, both the pipeline masks and the class
                # probabilities (plan E1)
                road, line, _prob_maps = seg.predict_with_probs(ctx.frame_rgb)
            else:
                road, line = seg.predict(ctx.frame_rgb)
            if self.line_segmenter is not None and self.line_segmenter is not seg:
                _line_timing_before = getattr(
                    self.line_segmenter, "last_timing_ms", None)
                _line_ran = True
                _road_unused, line = self.line_segmenter.predict(ctx.frame_rgb)
                # those probabilities would belong to the OTHER model
                _prob_maps = None
            prediction_ok = True
            out.meta["road_mask_valid"] = True
        except Exception as exc:
            self.reset()
            out.meta.setdefault("line_errors", {})["predict"] = str(exc)
            # No trained model / inference error: the planner simply
            # has no sensor lane this frame (existing fallback), and no
            # road evidence either - see the docstring for why this is
            # zeros and not ones.
            road = np.zeros((h, w), dtype=bool)
            line = np.zeros((h, w), dtype=bool)
            out.meta["road_mask_valid"] = False
        finally:
            stage_ms["prediction"] = (time.perf_counter() - stage_t) * 1000.0
            # Copy only timings produced by THIS call, not a stub's old cache.
            details = {"road": None, "line": None}
            for name, model, previous, ran in (
                    ("road", seg, _road_timing_before, seg is not None),
                    ("line", self.line_segmenter, _line_timing_before, _line_ran)):
                value = getattr(model, "last_timing_ms", None)
                if ran and isinstance(value, dict) and value is not previous:
                    details[name] = {key: value.get(key) for key in (
                        "preprocess", "inference_decode", "postprocess",
                        "probabilities", "total")}
            out.meta["segmentation_ms"] = details
        return road, line, _prob_maps, prediction_ok, seg

    def _fuse_yellow(self, ctx, out, line, prediction_ok, stage_ms) -> tuple:
        """Union the HSV yellow prior into the learned line mask."""
        raw_line = line
        out.meta["line_pixels_raw"] = int(np.count_nonzero(raw_line))
        # US yellow centre paint: UNet is white-line biased; union the HSV
        # prior so pairing / evidence see yellow as LINE (east_coast).
        # BEAMNG_YELLOW_FUSION=0 disables for A/B.
        import os
        _yellow_prior = None
        if prediction_ok and os.environ.get("BEAMNG_YELLOW_FUSION", "1") != "0":
            stage_t = time.perf_counter()
            try:
                from ..yellow_line_mask import yellow_line_mask
                ym = yellow_line_mask(ctx.frame_rgb)
                if ym.shape == line.shape:
                    _yellow_prior = ym.astype(bool)
                    line = line | _yellow_prior
            except Exception as exc:
                out.meta.setdefault("line_errors", {})["yellow"] = str(exc)
            finally:
                stage_ms["yellow"] = (time.perf_counter() - stage_t) * 1000.0
        out.meta["line_pixels_yellow"] = int(
            np.count_nonzero(line) - np.count_nonzero(raw_line))
        return line, raw_line, _yellow_prior

    def _gate_probabilities(self, ctx, out, line, prob_maps, yellow_prior,
                            stage_ms) -> np.ndarray:
        """Apply the flat / zoned probability gate to the line mask."""
        if prob_maps is not None:
            stage_t = time.perf_counter()
            # Dual probability gate (plan E1) - or its per-zone form (plan
            # E2) when that switch is on.  Either way a line pixel must
            # clear the line threshold AND sit in road context; the zoned
            # form applies each band's own thresholds and additionally
            # requires HISTORY for the loose far band.  Applied to the
            # CURRENT frame's mask, before the temporal evidence fuse, so
            # the dropout survival that fuse provides is untouched, and the
            # gate can only REMOVE pixels.
            try:
                if SEG_ZONES_ENABLED:
                    _support = None
                    _ev = getattr(self, "_evidence", None)
                    if _ev is not None and ctx.cam is not None:
                        try:
                            _support = _ev.support_mask(
                                ctx.frame_rgb.shape[:2], ctx.cam, ctx.pos,
                                ctx.heading, ctx.ground_z)
                        except Exception:
                            _support = None
                    from ..seg_zones import gate_masks_zoned
                    _road_g, _line_g, _zstats = gate_masks_zoned(
                        prob_maps, extra_line=yellow_prior,
                        history_support=_support)
                    line = line & _line_g
                    out.meta["seg_gate_zones"] = _zstats.digest()
                    out.meta["seg_gate_mode"] = "zoned"
                else:
                    from ..seg_probs import gate_masks
                    _road_g, _line_g, _gate_stats = gate_masks(
                        prob_maps, extra_line=yellow_prior)
                    line = line & _line_g
                    out.meta["seg_gate"] = _gate_stats.digest()
                    out.meta["seg_gate_mode"] = "flat"
            except Exception as exc:
                out.meta.setdefault("line_errors", {})["seg_gate"] = str(exc)
            finally:
                stage_ms["probability_gate"] = (
                    time.perf_counter() - stage_t) * 1000.0
        return line

    def _fuse_evidence(self, ctx, out, line, yellow_prior, prediction_ok,
                       stage_ms) -> np.ndarray:
        """Fuse temporal evidence into the line mask (front camera only)."""
        if prediction_ok and self.enable_evidence and ctx.role == "front_main":
            stage_t = time.perf_counter()
            try:
                if self._evidence is None:
                    from ..line_evidence import LineEvidenceAccumulator
                    self._evidence = LineEvidenceAccumulator()
                # Provenance-aware fuse (plan phase E3): the mask keeps
                # the historical support, and the meta says how much of
                # it is a FRESH observation vs. held evidence, plus the
                # continuous-loss expiry state - a consumer must be able
                # to tell "seen now" from "remembered".  Duck-typed: an
                # accumulator that only implements ``fuse`` (test stubs,
                # alternate evidence sources) must keep working - losing
                # the whole evidence channel over a missing accessor
                # would be worse than not reporting the confidence.
                _fuse_conf = getattr(self._evidence, "fuse_with_confidence",
                                     None)
                if callable(_fuse_conf):
                    line, _ev_info = _fuse_conf(
                        line, ctx.cam, ctx.pos, ctx.heading, ctx.ground_z,
                        now=ctx.timestamp,
                        # Source identity (plan §3.2/T03): WHICH camera and
                        # WHICH capture produced this evidence.  Votes are
                        # per real observation, so a reprocessed frame adds
                        # none and two cameras at one instant do not
                        # double-count a single sighting.
                        source_id=str(getattr(ctx, "role", "") or "unknown"),
                        source_seq=getattr(ctx, "seq", None),
                        capture_t=getattr(ctx, "timestamp", None),
                        yellow_mask=yellow_prior)
                    out.meta["line_evidence"] = dict(_ev_info)
                else:
                    line = self._evidence.fuse(
                        line, ctx.cam, ctx.pos, ctx.heading, ctx.ground_z,
                        now=ctx.timestamp)
            except Exception as exc:
                if self._evidence is not None:
                    self._evidence.reset()
                out.meta.setdefault("line_errors", {})["evidence"] = str(exc)
            finally:
                stage_ms["evidence"] = (time.perf_counter() - stage_t) * 1000.0
        return line

    def _detect_markings(self, ctx, out, seg, line, road,
                         prediction_ok, stage_ms) -> list:
        """Extract world-space lane markings (learned mask + classic CV)."""
        markings: list = []
        if ctx.role == "front_main":
            stage_t = time.perf_counter()
            if prediction_ok:
                try:
                    _mark_seg = (self.line_segmenter
                                 if self.line_segmenter is not None else seg)
                    markings = _mark_seg.detect_lines(
                        ctx.frame_rgb, ctx.cam, ctx.pos, ctx.heading,
                        ground_z=ctx.ground_z, line_mask=line,
                        road_mask=road,
                        debug=out.meta.setdefault("line_candidates", {}),
                        # T05: the real measured attitude, not a level
                        # pose - the marking world geometry is what the
                        # lateral reference is built from
                        rotation=getattr(ctx, "rotation", None))
                    # Preserve the yellow prior's COLOR.  The bool union
                    # above is correct for segmentation, but passing that
                    # union as one mask to ``detect_lines`` labels the
                    # yellow centre paint as WHITE.  The pairing policy
                    # uses color to distinguish a centre line from a white
                    # edge; losing it was why the live base run exposed a
                    # centre candidate at med_lat~0.0 as white and could
                    # not build an own-lane frame.  Re-project the yellow
                    # prior separately and append it only when the extractor
                    # did not already return a yellow marking.
                    # The learned line mask can contain white edge-like
                    # fragments while the classic color detector still sees
                    # the US yellow centre paint.  Always add yellow classic
                    # candidates when the learned extractor returned none;
                    # waiting for ``not markings`` discarded the centreline
                    # precisely when a spurious white edge candidate was
                    # present, leaving pairing with only the wrong side.
                    if not any(getattr(m, "color", None) == "yellow"
                               for m in markings or ()):
                        try:
                            _classic_y = self._get_lanes().detect(
                                ctx.frame_rgb, ctx.cam, ctx.pos, ctx.heading,
                                ground_z=ctx.ground_z)
                            markings.extend([
                                m for m in (_classic_y or ())
                                if getattr(m, "color", None) == "yellow"
                            ])
                            if not any(getattr(m, "color", None) == "yellow"
                                       for m in markings or ()):
                                from ..yellow_line_mask import yellow_line_mask
                                from ..lanes import _mask_to_markings
                                _ym = yellow_line_mask(ctx.frame_rgb)
                                if _ym.any():
                                    markings.extend(_mask_to_markings(
                                        _ym.astype(np.uint8) * 255, "yellow",
                                        ctx.cam, ctx.pos, ctx.heading,
                                        ground_z=ctx.ground_z,
                                        rotation=getattr(ctx, "rotation",
                                                         None)))
                        except Exception as _cye:
                            out.meta.setdefault("line_errors", {})[
                                "yellow_classic"] = str(_cye)
                    if line.any():
                        for marking in markings:
                            if getattr(marking, "kind", None) == "unknown":
                                marking.kind = "thin"
                except Exception as exc:
                    out.meta.setdefault("line_errors", {})["markings"] = str(exc)
                    markings = []
            if not markings:
                # The learned mask can contain real paint while its
                # mask-to-polyline extractor returns no usable component
                # (short/faded US paint).  Classic CV is an independent
                # geometric fallback and must still get a chance; it does
                # not re-run segmentation or revive historical evidence.
                try:
                    markings = self._get_lanes().detect(
                        ctx.frame_rgb, ctx.cam, ctx.pos, ctx.heading,
                        ground_z=ctx.ground_z)
                    # The classic detector may call a small but bright paint
                    # fragment "unknown" because its geometry is short.  If
                    # the learned LINE mask also has evidence on this frame,
                    # promote only those fallback fragments to a conservative
                    # thin marking; pairing still applies all spatial gates.
                    if line.any():
                        for marking in markings:
                            if getattr(marking, "kind", None) == "unknown":
                                marking.kind = "thin"
                except Exception:
                    markings = []
            stage_ms["markings"] = (time.perf_counter() - stage_t) * 1000.0
        return markings

    def _classify_markings(self, ctx, out, markings, road, stage_ms) -> list:
        """Label marking classes and drop roadside artifacts."""
        # An all-empty road mask means "no road evidence", not "everything
        # is off the pavement" - feed the classifier None (unknown) in that
        # case instead of a mask whose every pixel reads False.
        if not out.meta.get("road_mask_valid", False):
            road = None
        if MARK_CLASS_ENABLED and markings:
            stage_t = time.perf_counter()
            # Plan E5: refine every candidate's class and keep the classes
            # that are not lane paint out of the geometry a lane may be
            # paired from.  A roadside artifact (reflector post, wall edge)
            # is dropped here; a CURB is kept but labelled, because the
            # AGENTS.md trust order allows a physical road edge as a
            # boundary while forbidding it as a painted line - the label
            # is what lets the pairing policy tell them apart.
            try:
                from ...lane.marking_class import (
                    MARK_ROADSIDE_ARTIFACT, classify_marking_object,
                )
                _kept = []
                _counts: dict = {}
                for _mk in markings:
                    # the drivable evidence the head already holds: project
                    # the marking's world points into the road mask.  When
                    # there is no camera or no mask the answer stays None,
                    # and the classifier treats unknown as "not
                    # contradicted" rather than as off-road.
                    _on_drivable = None
                    if ctx.cam is not None and road is not None:
                        try:
                            _w = np.asarray(
                                getattr(_mk, "world", None),
                                dtype=float)[:, :2]
                            if len(_w) >= 1:
                                _w3 = np.column_stack([
                                    _w, np.full(len(_w),
                                                float(ctx.ground_z))])
                                _u, _v, _ok = ctx.cam.project(
                                    _w3, np.asarray(ctx.pos, dtype=float),
                                    float(ctx.heading))
                                _ok = np.asarray(_ok, dtype=bool)
                                if _ok.any():
                                    _uu = np.asarray(_u, dtype=float)[_ok]                                         .astype(int)
                                    _vv = np.asarray(_v, dtype=float)[_ok]                                         .astype(int)
                                    _hh, _ww = road.shape
                                    _inb = ((_uu >= 0) & (_uu < _ww)
                                            & (_vv >= 0) & (_vv < _hh))
                                    if _inb.any():
                                        _on_drivable = bool(np.mean(
                                            road[_vv[_inb], _uu[_inb]]) >= 0.3)
                        except Exception:
                            _on_drivable = None
                    _cls = classify_marking_object(_mk,
                                                   on_drivable=_on_drivable)
                    try:
                        _mk.mark_class = _cls.mark_class
                        _mk.mark_class_reasons = list(_cls.reasons)
                    except AttributeError:
                        # 标记对象可能是只读/带 slots：贴不上分类标签是预期内的
                        # （统计仍走 _counts）。别的异常说明分类对象接口变了。
                        pass
                    _counts[_cls.mark_class] = _counts.get(_cls.mark_class, 0) + 1
                    if _cls.mark_class == MARK_ROADSIDE_ARTIFACT:
                        continue
                    _kept.append(_mk)
                markings = _kept
                out.meta["mark_class"] = _counts
            except Exception as exc:
                out.meta.setdefault("line_errors", {})["mark_class"] = str(exc)
            finally:
                stage_ms["classification"] = (
                    time.perf_counter() - stage_t) * 1000.0
        return markings

    def _finalize_markings(self, ctx, out, markings) -> list:
        """Optional final merge + lateral scope over the finished candidates."""
        from .. import line_scope
        if line_scope.merge_final_enabled() and markings:
            try:
                from ..segmentation import merge_close_candidates
                _dbg: dict = {}
                markings, _fin_merge = merge_close_candidates(
                    markings, pos=ctx.pos, heading=ctx.heading, debug=_dbg)
                # 分开记：不能覆盖提取器那次的 line_candidate_merge（两次的
                # in/out 不同，覆盖会让归因读到错的数）
                out.meta.setdefault("line_candidates", {})[
                    "line_candidate_merge_final"] = _fin_merge
            except Exception as _fme:                            # noqa: BLE001
                out.meta.setdefault("line_errors", {})[
                    "merge_final"] = str(_fme)
        # 候选集的**最后一步**：横向口径门（默认关，单因子开关）。
        # 位置很关键：黄臂补候选、经典回退都在上面发生，门必须落在**最终**
        # 候选集上——放在 detect_lines 里只覆盖一个贡献者（实测：门只丢 30/227，
        # 离线扫描应丢 100/227，差的就是这些后补候选）。
        try:
            from ..segmentation import scope_lateral_candidates
            markings, _lat_scope = scope_lateral_candidates(
                markings, pos=ctx.pos, heading=ctx.heading,
                debug=out.meta.setdefault("line_candidates", {}))
        except Exception as _lse:                             # noqa: BLE001
            out.meta.setdefault("line_errors", {})[
                "lat_scope"] = str(_lse)
        return markings

    def run(self, ctx: FrameContext) -> TaskOutput:
        started = time.perf_counter()
        out = TaskOutput()
        stage_ms = {name: None for name in (
            "prediction", "yellow", "probability_gate", "evidence",
            "markings", "classification", "total")}
        out.meta["semantic_ms"] = stage_ms
        road, line, prob_maps, prediction_ok, seg = self._predict_masks(
            ctx, out, stage_ms)
        line, raw_line, yellow_prior = self._fuse_yellow(
            ctx, out, line, prediction_ok, stage_ms)
        line = self._gate_probabilities(
            ctx, out, line, prob_maps, yellow_prior, stage_ms)
        line = self._fuse_evidence(
            ctx, out, line, yellow_prior, prediction_ok, stage_ms)
        out.meta["line_pixels_added"] = int(
            np.count_nonzero(line & ~raw_line))
        out.masks["road"] = road
        out.masks["line"] = line
        out.masks["offroad"] = ~road
        markings = self._detect_markings(
            ctx, out, seg, line, road, prediction_ok, stage_ms)
        markings = self._classify_markings(
            ctx, out, markings, road, stage_ms)
        markings = self._finalize_markings(ctx, out, markings)
        out.meta["markings"] = markings
        stage_ms["total"] = (time.perf_counter() - started) * 1000.0
        return out

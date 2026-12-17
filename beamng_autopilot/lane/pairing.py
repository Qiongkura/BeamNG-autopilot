"""Vision lane marking pairing: markings -> lane centre."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from .constants import (
    LANE_NEAR_STATION_STEP_M,
    AXIS_MERGE_MAX_M,
    LANE_BOUNDARY_JAG_MIN_DS_M,
    LANE_BOUNDARY_JAG_WINDOW_M,
    LANE_BOUNDARY_MAX_JAGGEDNESS,
    LANE_BOUNDARY_SPAN_M,
    LANE_EDGE_MAX_M,
    LANE_FAR_CENTER_PAIR_CONF_MAX,
    LANE_FAR_CENTER_PAIR_MIN_WIDTH_M,
    LANE_FAR_MIRROR_CONF_MAX,
    LANE_FAR_START_MAX_M,
    LANE_MIN_CONF,
    LANE_MIN_SPAN_M,
    LANE_OFF_CENTER_WIDTH_MAX_M,
    LANE_ONE_NEAR_FAR_START_MAX_M,
    LANE_PAIR_CENTER_MAX_M,
    LANE_PAIR_CENTER_PREFER_M,
    LANE_PAIR_MAX_LOCAL_ANGLE_DEG,
    LANE_PAIR_MIN_CONVERGENCE_M,
    LANE_PAIR_NEAR_CENTER_MAX_M,
    LANE_PAIR_NEAR_MAX_M,
    LANE_PAIR_OVERLAP_M,
    LANE_PAIR_WIDTH_MIN_M,
    LANE_PAIR_WIDTH_NEAR_M,
    LANE_RIDING_LINE_MAX_M,
    LANE_NEAR_STATION_MIN_EXTENT_M,
    LANE_SINGLE_MIRROR_MAX_M,
    LANE_SINGLE_MED_MIN_M,
    LANE_SINGLE_NEAR_MAX_M,
    LANE_SINGLE_NEAR_REQUIRE_M,
    LANE_VISION_MIRROR_CENTER_MAX_M,
    LANE_VISION_PAIR_WIDTH_MAX_M,
    LANE_VISION_RIGHT_MIRROR_CENTER_MAX_M,
    LANE_VISION_RIGHT_MIRROR_CONF_MAX,
    LANE_WIDTH_DEFAULT_M,
    LANE_WIDTH_MIN_M,
    MARKING_ALIGNMENT_MIN,
)
from beamng_autopilot.vision.lanes import LaneMarking


@dataclass(frozen=True)
class PairingResearchPolicy:
    """研究臂开关（预注册 T16_LANE_PAIRING_ROBUSTNESS_PREREG_20261104）。

    默认全部 False = **现行行为**，生产路径与安全检查语义不变。放行逻辑
    只在研究臂实验中接线；在此之前它们仅作为探针的运行记录（policy
    provenance），不改变任何配对决策。
    """

    far_thin_allow: bool = False         # H1: 远场 thin+thin 对按几何自洽放行
    thin_near_relax: bool = False        # H2: 细线近场站点计数放宽
    mirror_road_center_ok: bool = False  # H3: 镜像中心与路面中心一致时放行
    width_near_allow: bool = False       # 试车场：世界宽度只取近场站点

    def as_dict(self) -> dict:
        return {
            "far_thin_allow": bool(self.far_thin_allow),
            "thin_near_relax": bool(self.thin_near_relax),
            "mirror_road_center_ok": bool(self.mirror_road_center_ok),
            "width_near_allow": bool(self.width_near_allow),
        }

    def is_default(self) -> bool:
        return not any(self.as_dict().values())


DEFAULT_PAIRING_RESEARCH = PairingResearchPolicy()


@dataclass
class LaneFrame:
    """A local lane reference in world coordinates.

    ``center`` is the polyline the planner should follow (the middle of
    the detected lane / corridor).  ``left`` / ``right`` are the detected
    boundaries when both sides are available.
    """

    center: np.ndarray          # (N, 2) world points
    left: np.ndarray | None = None   # (M, 2) world points or None
    right: np.ndarray | None = None  # (M, 2) world points or None
    width: float = LANE_WIDTH_DEFAULT_M
    confidence: float = 0.0
    span_m: float = 0.0
    sources: tuple[str, ...] = ("vision",)
    paired: bool = True   # True when both lane edges are real detections
                         # (or a two-sided LiDAR corridor), False for a
                         # single-edge mirror fallback
    left_kind: str | None = None   # kind of the left boundary marking
    right_kind: str | None = None  # kind of the right boundary marking
    # At least one published side is NOT a measurement of this frame: the
    # missing side was mirrored or built from the lane-width contract (the
    # painted centre line is the common case - it sets ``paired=True``
    # because its own-lane geometry is trustworthy, while its right edge
    # is a prior).  Consumers that hand out steering authority must read
    # this, not ``paired`` alone (plan §2.2-A).
    inferred: bool = False
    # Which tick's sensor observation this frame carries.  A frame served
    # from the fusion hold / coast keeps the OLD sequence number, so
    # "survived several ticks" can never be mistaken for "observed again"
    # (plan §3.2: no new vote from a replayed measurement).
    obs_seq: int = 0

    @property
    def two_sided_measured(self) -> bool:
        """Both boundaries are real detections of one observation.

        This is the only shape that may earn full steering authority: a
        constructed centre (centre line, mirror, width prior) is a valid
        reference but not a two-sided measurement (plan §3.3-6).
        """
        return bool(self.paired and not self.inferred
                    and self.left is not None and self.right is not None)

def _unit_fwd(pos, heading: float, fwd=None) -> np.ndarray:
    if fwd is not None:
        f = np.asarray(fwd, dtype=float)[:2]
        n = float(np.linalg.norm(f))
        if n > 1e-9:
            return f / n
    return np.array([math.cos(heading), math.sin(heading)])


def _marking_axis(world: np.ndarray) -> tuple[np.ndarray, float]:
    pts = np.asarray(world, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 2 or len(pts) < 2:
        return np.array([1.0, 0.0]), 1.0
    d = pts[:, :2] - pts[:, :2].mean(axis=0)
    cov = d.T @ d
    vals, vecs = np.linalg.eigh(cov)
    axis = vecs[:, int(np.argmax(vals))]
    return axis, float(np.linalg.norm(axis))


def _marking_score(mk: LaneMarking, span_m: float) -> float:
    kind_w = {"solid": 1.0, "dashed": 0.9,
              "thin": 0.7, "unknown": 0.55}.get(
        mk.kind, 0.5)
    span_w = min(1.0, span_m / 10.0)
    return float(mk.confidence) * kind_w * (0.5 + 0.5 * span_w)


def _boundary_min_span(mk: LaneMarking, min_span: float) -> float:
    """Real lines may be short; unknown blobs need the caller's span."""
    if mk.kind in ("solid", "dashed", "thin"):
        return LANE_BOUNDARY_SPAN_M
    return min_span


def _boundary_projection(world, pos: np.ndarray, fwd: np.ndarray,
                         left: np.ndarray) -> np.ndarray:
    """Project a marking polyline onto the car frame as (s, lat) rows."""
    pts = np.asarray(world, dtype=float)[:, :2]
    rel = pts - pos
    s = rel @ fwd
    lat = rel @ left
    order = np.argsort(s)
    return np.column_stack([s[order], lat[order]])


def _interp_lat(proj: np.ndarray, stations: np.ndarray) -> np.ndarray:
    if proj is None or len(proj) < 2:
        return np.full(stations.shape, np.nan)
    s = proj[:, 0]
    lat = proj[:, 1]
    return np.interp(stations, s, lat, left=np.nan, right=np.nan)


def _overlap_stations(s_lo: float, s_hi: float,
                      station_step: float,
                      max_stations: int) -> np.ndarray:
    """Longitudinal samples across a candidate overlap.

    The fixed arc step would leave a short but real overlap (a couple of
    metres of painted line beside the car) with only two samples, which
    is not enough to interpolate a pair.  A short overlap is instead
    sampled with at least three stations spread over the whole interval;
    longer overlaps still follow ``station_step`` up to ``max_stations``.
    """
    overlap = float(s_hi - s_lo)
    count = max(3, int(round(overlap / station_step)) + 1)
    count = min(max_stations, count)
    return np.linspace(float(s_lo), float(s_hi), count)


@dataclass
class _LineCandidate:
    """A projected marking usable as a lane boundary."""

    proj: np.ndarray          # (N, 2) (s, lat) rows
    span: float
    conf: float
    kind: str
    color: str
    med_lat: float
    score: float
    world: np.ndarray | None = None   # (M, 2) original world polyline


def _merge_thin_fragments(markings, pos, fwd, left, need_span: float,
                          debug: dict | None = None) -> list:
    """研究臂：把同侧、共线、间隙 ≤2m 的 thin 碎段合并后重算 span。

    只处理 span < need_span 的 thin marking；同侧=近场横向同号，
    共线=横向中位差 ≤0.15m，纵向间隙 ≤2m（投影 s 区间）。
    合并后的世界折线重新投影并重算 span；仍不足则丢弃。
    返回可追加到候选列表的 ``_LineCandidate``（研究开关默认关）。
    """
    pos = np.asarray(pos, dtype=float)[:2]
    frags = []
    for mk in markings:
        if getattr(mk, "kind", "") != "thin":
            continue
        try:
            world = np.asarray(mk.world, dtype=float)[:, :2]
        except (TypeError, ValueError, IndexError):
            continue
        if len(world) < 2:
            continue
        proj = _boundary_projection(world, pos, fwd, left)
        span = float(proj[-1, 0] - proj[0, 0])
        if span >= need_span:
            continue
        frags.append({"mk": mk, "world": world, "proj": proj})
    if len(frags) < 2:
        return []
    used: set[int] = set()
    out = []
    for i, fi in enumerate(frags):
        if i in used:
            continue
        la = float(np.median(fi["proj"][:, 1]))
        cluster = [i]
        for j in range(i + 1, len(frags)):
            if j in used:
                continue
            fj = frags[j]
            lb = float(np.median(fj["proj"][:, 1]))
            if np.sign(la) != np.sign(lb):
                continue
            if abs(la - lb) > 0.15:
                continue
            a0, a1 = fi["proj"][0, 0], fi["proj"][-1, 0]
            b0, b1 = fj["proj"][0, 0], fj["proj"][-1, 0]
            gap = max(0.0, max(a0, b0) - min(a1, b1))
            if gap > 2.0:
                continue
            cluster.append(j)
        if len(cluster) < 2:
            continue
        for k in cluster:
            used.add(k)
        world = np.vstack([frags[k]["world"] for k in cluster])
        proj = _boundary_projection(world, pos, fwd, left)
        span = float(proj[-1, 0] - proj[0, 0])
        if span < need_span:
            continue
        med = float(np.median(proj[:, 1]))
        if abs(med) > LANE_EDGE_MAX_M:
            continue
        mk0 = frags[cluster[0]]["mk"]
        out.append(_LineCandidate(
            proj=proj, span=span,
            conf=float(np.mean([frags[k]["mk"].confidence
                                for k in cluster])),
            kind="thin", color=str(getattr(mk0, "color", "")),
            med_lat=med, score=_marking_score(mk0, span), world=world))
    if debug is not None and out:
        debug["merged_thin_spans"] = [round(float(c.span), 2) for c in out]
    return out


def _boundary_jaggedness(proj: np.ndarray,
                         window_m: float = LANE_BOUNDARY_JAG_WINDOW_M,
                         min_ds_m: float = LANE_BOUNDARY_JAG_MIN_DS_M
                         ) -> float | None:
    """Median ``|dlat/ds|`` of a projected boundary beside the car.

    Measures whether the boundary is a CONTINUOUS line in the car frame, or
    a scatter of vertices that happen to be ordered along ``s``.  The stage
    30 live runs exposed right boundaries whose lateral offset jumps 1.5-1.8
    m between vertices 0.2-1.9 m apart; every existing gate passed them (the
    length is fine, the endpoints are fine, and a one-line fit averages the
    jitter away), and the pair midpoint - the published lane reference -
    inherited the sawtooth.

    A MEDIAN over segments at least ``min_ds_m`` long is deliberate: a max
    would be dominated by a single 0.05 m segment, whose slope is really
    sub-pixel quantisation divided by a tiny denominator.  Only the first
    ``window_m`` of the line is measured because the far arc of a tight
    bend legitimately sweeps sideways in the car frame and is not noise.

    Returns ``None`` when there are too few usable segments to decide - the
    caller must treat that as "not judged", never as "clean".
    """
    p = np.asarray(proj, dtype=float)
    if p.ndim != 2 or p.shape[0] < 4 or p.shape[1] < 2:
        return None
    s = p[:, 0]
    lat = p[:, 1]
    order = np.argsort(s)
    s = s[order]
    lat = lat[order]
    keep = s <= float(window_m)
    s = s[keep]
    lat = lat[keep]
    if len(s) < 4:
        return None
    ds = np.diff(s)
    dlat = np.diff(lat)
    usable = ds >= float(min_ds_m)
    if int(np.count_nonzero(usable)) < 2:
        return None
    slope = np.abs(dlat[usable]) / ds[usable]
    return float(np.median(slope))


def _collect_candidates(markings, pos: np.ndarray, fwd: np.ndarray,
                        min_span: float,
                        debug: dict | None = None) -> list[_LineCandidate]:
    """Project every aligned marking into the car frame.

    ``debug`` (optional) records why a detected marking was NOT accepted as
    a lane-boundary candidate, keyed ``"<kind>:<reason>"`` and paired with
    the near-miss geometry in ``collect_stats``.  This is the second of the
    two places a real marking can be lost (the first is the mask->marking
    extractor), and it is where the 2026-09-07 town runs lose about 29% of
    their unpaired frames.
    """
    left = np.array([-fwd[1], fwd[0]])
    cands: list[_LineCandidate] = []
    drops = debug.setdefault("collect_drops", {}) if debug is not None else None
    stats = debug.setdefault("collect_stats", []) if debug is not None else None
    # Optional GT line mask (``debug["gt"]``): when present each rejected
    # marking also reports how much of its own pixel trace sits on
    # annotated paint, so "the gate dropped a real line" is measurable
    # rather than inferred from its lateral offset.
    _gt = debug.get("gt") if debug is not None else None

    def _drop(mk, reason: str, span: float = 0.0, align: float = 0.0,
              side: float = 0.0) -> None:
        if drops is None:
            return
        key = f"{getattr(mk, 'kind', '?')}:{reason}"
        drops[key] = int(drops.get(key, 0)) + 1
        if stats is not None and len(stats) < 4000:
            n_px = gt_px = 0
            if _gt is not None:
                pix = np.asarray(getattr(mk, "pixels", None), dtype=float)
                if pix.ndim == 2 and pix.shape[1] >= 2:
                    u = np.rint(pix[:, 0]).astype(int)
                    v = np.rint(pix[:, 1]).astype(int)
                    ok = ((u >= 0) & (u < _gt.shape[1])
                          & (v >= 0) & (v < _gt.shape[0]))
                    n_px = int(ok.sum())
                    if n_px:
                        gt_px = int(np.asarray(_gt)[v[ok], u[ok]].sum())
            stats.append((key, float(span), float(align), float(side),
                          n_px, gt_px))

    for mk in markings:
        # A dark pavement patch / tree shadow comes back as ``unknown``.
        # It may be long and confident, but it is not a painted lane line
        # and must never pair with a real line into a fake lane.
        if mk.kind not in ("solid", "dashed", "thin"):
            _drop(mk, "kind")
            continue
        world = np.asarray(mk.world, dtype=float)
        if world.ndim != 2 or world.shape[1] < 2 or len(world) < 2:
            _drop(mk, "world")
            continue
        # The LOCAL direction beside the car is the honest alignment on
        # a bend: the far arc of a tight curve swings around the car
        # frame, so the whole-line chord deviates from the travel
        # direction and would drop a real boundary below the gate.
        near_w = world[((world[:, :2] - pos) @ fwd)
                       <= LANE_SINGLE_NEAR_REQUIRE_M]
        axis, _ = _marking_axis(near_w if len(near_w) >= 2 else world)
        if float(axis @ fwd) < 0:
            axis = -axis
        align = abs(float(axis @ fwd))
        if align < MARKING_ALIGNMENT_MIN:
            _drop(mk, "align", align=align)
            continue
        proj = _boundary_projection(world, pos, fwd, left)
        if len(proj) < 2:
            _drop(mk, "proj")
            continue
        span = float(proj[-1, 0] - proj[0, 0])
        # 研究臂 S1（默认关）：thin 的最小跨度 1.5m -> 1.0m
        _span_need = _boundary_min_span(mk, min_span)
        _span_mode = os.environ.get("BEAMNG_THIN_SPAN", "abs")
        if _span_mode in ("relax", "relax2") and getattr(mk, "kind", "") == "thin":
            # relax=1.0m；relax2=0.8m（仅研究/合成试车场：无其他漆源，
            # span 门的幻影风险为零；不用于真实道路默认）
            _span_need = min(_span_need, 1.0 if _span_mode == "relax" else 0.8)
        if span < _span_need:
            _drop(mk, "span", span=span, align=align)
            continue
        med_lat = float(np.median(proj[:, 1]))
        # On a bend the WHOLE-line median swings metres outward as the
        # far arc curves around the car frame (a r<=13 centre line reads
        # lat ~5-7 even though it is only ~2 m beside the car).  The
        # near-field stations are the honest side read for the edge
        # gate; the far swing must not drop the boundary entirely.
        near_pts = proj[proj[:, 0] <= LANE_SINGLE_NEAR_REQUIRE_M]
        side_lat = (float(np.median(near_pts[:, 1]))
                    if len(near_pts) >= 2 else med_lat)
        if abs(side_lat) > LANE_EDGE_MAX_M:
            _drop(mk, "side", span=span, align=align, side=side_lat)
            continue
        # A RIGHT boundary that is a scatter of vertices rather than a
        # continuous line must not reach the pairer OR the single-side
        # mirror tail: the mirror re-selects from the same candidate list,
        # so dropping it here is the only place that closes both paths
        # (stage 31; see LANE_BOUNDARY_MAX_JAGGEDNESS for the calibration).
        # Gated on the right only - on the measured bad frames the LEFT
        # boundary is the smooth one (0.053 vs 0.219 median), so a
        # symmetric gate would keep the broken side and drop the good one.
        if side_lat < 0.0:
            _jag = _boundary_jaggedness(proj)
            if _jag is not None and _jag > LANE_BOUNDARY_MAX_JAGGEDNESS:
                _drop(mk, "jagged", span=span, align=align, side=side_lat)
                if debug is not None:
                    # a list, not a scalar: one frame can carry several bad
                    # right fragments and the last-wins scalar recorded only
                    # one of them.
                    debug.setdefault("jagged_right_m", []).append(
                        round(float(_jag), 3))
                continue
        cand_color = str(getattr(mk, "color", "") or "")
        # A low-confidence short dashed white candidate exactly at the
        # ego's near centre is often the yellow centre paint after the
        # segmentation head lost chroma.  Promote only this narrow shape;
        # long/solid white edges remain white and cannot become an inferred
        # centreline accidentally.
        if (cand_color == "white"
                and mk.kind == "dashed"
                and 1.5 <= span <= 3.5
                and float(mk.confidence) <= 0.55
                and abs(side_lat) <= 0.5):
            cand_color = "yellow"
        cands.append(_LineCandidate(
            proj=proj, span=span, conf=float(mk.confidence),
            kind=mk.kind, color=cand_color, med_lat=med_lat,
            score=_marking_score(mk, span), world=world[:, :2]))
    # 研究臂（默认关）：thin 共线碎段合并（预注册 T16_THIN_MERGE）
    if os.environ.get("BEAMNG_THIN_MERGE", "0") == "1":
        try:
            cands.extend(_merge_thin_fragments(
                markings, pos, fwd, left, LANE_BOUNDARY_SPAN_M, debug))
        except (TypeError, ValueError, IndexError, AttributeError) as _exc:
            # 研究臂失败不影响默认行为；失败原因留在 debug 里（不静默）。
            if debug is not None:
                debug["thin_merge_error"] = f"{type(_exc).__name__}: {_exc}"
    return cands


def _axis_candidates(cands: list[_LineCandidate], station_step: float,
                     max_stations: int,
                     debug: dict | None = None) -> list[_LineCandidate]:
    """Merge the two edges of a line straddled by the car into one axis.

    When the camera sees the left and right edge of the same painted line
    (the car is on or next to it), the pair is too narrow to be a lane.
    Averaging the edges gives the physical line position, which can then
    pair with the far edge of the lane on the other side.
    """
    axes: list[_LineCandidate] = []
    rejects: dict[str, int] = {}
    for i, ci in enumerate(cands):
        if ci.med_lat <= 0.08:
            continue
        for cj in cands:
            if cj.med_lat >= -0.08:
                continue
            if ci.med_lat - cj.med_lat > AXIS_MERGE_MAX_M:
                continue
            s_lo = max(0.0, float(ci.proj[0, 0]), float(cj.proj[0, 0]))
            s_hi = min(float(ci.proj[-1, 0]), float(cj.proj[-1, 0]))
            if s_hi - s_lo < LANE_PAIR_OVERLAP_M:
                rejects['overlap'] = rejects.get('overlap', 0) + 1
                continue
            stations = _overlap_stations(s_lo, s_hi, station_step,
                                         max_stations)
            la = _interp_lat(ci.proj, stations)
            lb = _interp_lat(cj.proj, stations)
            valid = ~(np.isnan(la) | np.isnan(lb))
            if int(np.sum(valid)) < 3:
                rejects['interp'] = rejects.get('interp', 0) + 1
                continue
            lat = 0.5 * (la + lb)
            axes.append(_LineCandidate(
                proj=np.column_stack([stations, lat]),
                span=s_hi - s_lo,
                conf=0.5 * (ci.conf + cj.conf),
                kind="axis",
                color="axis",
                med_lat=float(np.median(lat[valid])),
                score=0.5 * min(ci.score, cj.score)))
    if debug is not None:
        debug["axis_rejects"] = rejects
    return axes


def _polyline_arc_length(pts: np.ndarray) -> float:
    """Total arc length of a 2-D polyline (0.0 for a degenerate one)."""
    p = np.asarray(pts, dtype=float)
    if p.ndim != 2 or p.shape[0] < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


def _order_as_chains(lw: np.ndarray, rw: np.ndarray):
    """Order both boundary polylines monotonically along their own axis.

    Why not ``order_chain_points``: that helper is a greedy nearest-
    neighbour walk started at the vertex closest to the ego.  When the ego
    sits beside the MIDDLE of the paint, the walk reaches the near end
    first, then has to come back past its own start to reach the far end -
    leaving one step as long as the whole chain.  Measured on a 10-vertex
    straight chain: a hint in the middle produced a 5.4 m step on a 0.9 m
    grid.  It is the right tool for gluing fragments in image order, not
    for metring a published boundary.

    This orders by projection on the polyline's OWN principal axis.  A
    painted line is a curve, not a cloud, so its principal axis is the
    direction along the paint, and projection on it increases
    monotonically vertex by vertex for both a straight edge and a gentle
    bend.  No start point is involved, so the ego's position cannot flip
    the result.

    The one shape this cannot order is a boundary that turns more than 90
    degrees from its own principal axis - a hairpin, where the two arms
    project onto the same range of the axis.  A marking spanning one lane
    width around the ego does not do that, and a marking that does is
    rejected earlier by the span and jaggedness gates; if such a line ever
    reaches here it comes out interleaved, not silently mis-signed, since
    the sort is a permutation.

    Ordering is a pure permutation: it never drops a vertex and it never
    moves one - which is why it is safe to run on every published
    boundary.  A drop-on-stray rule was tried first (2026-12-01) and
    withdrawn: on ``s34_live_r2 i=13`` the "stray" it removed was the
    vertex with the SMALLEST along-track position (4.04 m, 4.28 m from the
    ego) and the smallest lateral offset (1.41 m) - the nearest real paint
    before a dash gap, exactly the point a consumer needs.  Sorting alone
    already takes every false crossing to 0.000 m with no vertex lost.
    Which END comes first is irrelevant downstream - the pairer matches by
    nearest point and ``_resample_polyline`` is direction-agnostic.
    """
    out = []
    for pts in (lw, rw):
        p = np.asarray(pts, dtype=float)[:, :2]
        if len(p) < 3:
            out.append(p)
            continue
        centred = p - p.mean(axis=0)
        # Principal axis of the point set; sign is arbitrary, which is
        # fine (see docstring) but the sort must use it consistently.
        evals, evecs = np.linalg.eigh(centred.T @ centred)
        axis = evecs[:, int(np.argmax(evals))]
        ordered = p[np.argsort(centred @ axis)]
        out.append(ordered)
    # ``eigh`` fixes each axis' SIGN independently, so the two boundaries
    # can come out walking in opposite directions.  Downstream matches
    # stations along the reference against arc positions on the other
    # line and requires them to advance together, so put the second chain
    # the same way round as the first.
    a, b = out
    if len(a) >= 2 and len(b) >= 2:
        if float((b[-1] - b[0]) @ (a[-1] - a[0])) < 0.0:
            b = b[::-1]
    return a, b


def _resample_polyline(pts: np.ndarray, step: float) -> np.ndarray:
    """Resample a polyline at a uniform ARC-LENGTH step.

    Vertex spacing in a detected marking is a property of the extractor,
    not of the paint: a ``thin`` skeleton carries one vertex per 0.036 m
    while a solid edge may carry one per 1.5 m.  Pairing two lines at
    matching stations compares geometry, so both must first be expressed
    on the same arc-length grid - otherwise a dense side's sub-pixel
    wobble is promoted into a metre-scale apparent zigzag.

    This is interpolation, not smoothing: a genuine bend is reproduced,
    a per-vertex wobble is sampled away.  Duplicate points (zero-length
    segments) are dropped first, since they would divide by a zero step
    in the arc-length inversion.
    """
    p = np.asarray(pts, dtype=float)[:, :2]
    if p.ndim != 2 or p.shape[0] < 2:
        return p
    keep = np.concatenate(
        [[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9])
    p = p[keep]
    if len(p) < 2:
        return p
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    total = float(np.sum(seg))
    if total <= 0.0 or step <= 0.0:
        return p
    # Never explode the vertex count for a very long line, and never
    # collapse a short one below the three stations the pairer needs.
    n = int(min(400, max(3, round(total / float(step)) + 1)))
    ticks = np.linspace(0.0, total, n)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    x = np.interp(ticks, arc, p[:, 0])
    y = np.interp(ticks, arc, p[:, 1])
    return np.column_stack([x, y])


def _monotone_match(pts: np.ndarray, pos_along: np.ndarray) -> np.ndarray:
    """Force a station-to-station match to advance along the line.

    ``pts`` are the matched points and ``pos_along`` each match's
    arc-length position on the other boundary.  A later reference station
    matching an EARLIER point implies the matcher jumped to a different
    branch of a noisy line; the fix is to hold the previous match until
    the arc position genuinely passes it.

    Each backward step is replaced by the previous point, so the output is
    non-decreasing in ``pos_along`` and a genuinely monotone input is
    returned unchanged.
    """
    p = np.asarray(pts, dtype=float)
    if p.ndim != 2 or len(p) < 2:
        return p
    a = np.asarray(pos_along, dtype=float)
    out = p.copy()
    for k in range(1, len(out)):
        if a[k] < a[k - 1]:
            out[k] = out[k - 1]
            a[k] = a[k - 1]
    return out


def _pair_world_geometry_legacy(l: _LineCandidate, r: _LineCandidate,
                                pos: np.ndarray, fwd: np.ndarray,
                                station_step: float,
                                max_stations: int):
    """Legacy station grid over the full reference arc (exact fallback).

    On a bend the car-frame forward axis is not the road axis: the two
    lines sampled at the same car-frame ``s`` sit at DIFFERENT road
    stations (the inner arc is shorter than the outer one), so
    averaging their lateral offsets builds a centre that drifts out of
    the lane.  Instead the longer boundary is used as the reference
    road arc and every reference station is paired with the NEAREST
    point on the other boundary (for a concentric painted pair that is
    the same road station across the lane); the lane centre is the
    midpoint of the two matched points and therefore keeps following
    the bend.

    Returns ``(s, center, left, right, valid)``:
      s      - car-frame along-track of each centre point (ascending)
      center - (N, 2) world lane-centre points
      left   - (N, 2) world left-boundary points at the same stations
      right  - (N, 2) world right-boundary points at the same stations
      valid  - bool mask: stations where BOTH lines genuinely cover the
               road (a reference station beyond the other line's ends is
               clamped to its endpoint and would pull the midpoint off
               the road)

    Returns ``None`` when a candidate has no world polyline (a merged
    axis built from the two edges of one straddled line); callers fall
    back to the car-frame reconstruction for those.
    """
    # Drop the third dimension, keep every vertex.  A marking's world
    # points arrive in detector order, which is not order along the paint:
    # the fragments of a chain are concatenated
    # (`vision/segmentation.py` `merge_close_candidates`) and the point set
    # keeps that arbitrary sequence.  Concatenating them left consecutive
    # vertices metres apart in an order that ran BACKWARDS along travel, so
    # ``_resample_polyline`` walked the same 3 m twice and the pairing
    # inherited a fold - which ``boundary_lateral`` then read as a sign
    # flip, turning an in-lane corner into a 0.291 m "crossing"
    # (T16_STAGE35_R2_OFFROAD_AUDIT_20261201).
    #
    # ``_order_as_chains`` is a PURE PERMUTATION: it fixes the walk without
    # discarding anything.  Deleting "outlier" vertices was tried and
    # withdrawn - see that function's docstring.
    lw = np.asarray(l.world, dtype=float)[:, :2]
    rw = np.asarray(r.world, dtype=float)[:, :2]
    if len(lw) < 2 or len(rw) < 2:
        return None
    lw, rw = _order_as_chains(lw, rw)
    la = _polyline_arc_length(lw)
    ra = _polyline_arc_length(rw)
    if la <= 0.0 or ra <= 0.0:
        return None
    # Reference = the LONGER ARC.  Vertex COUNT used to decide this, and a
    # thin skeleton (one vertex every 0.036 m) therefore beat a solid
    # line twice its length: the short skeleton became the reference arc
    # and the long painted edge got matched to it, inverting which side
    # defines the stations (stage 31 U-31-3).
    if la >= ra:
        ref, other, ref_is_left = lw, rw, True
    else:
        ref, other, ref_is_left = rw, lw, False
    # Uniformly resample the REFERENCE only.  A skeleton's 0.036 m vertex
    # spacing is finer than the segmentation noise, so without this the
    # station grid would inherit that spacing and the matched polyline
    # would carry a metre-scale zigzag the source line never had.  The
    # ``other`` side deliberately keeps its ORIGINAL vertices: the match
    # below is defined as the nearest point on that real polyline, and
    # resampling it would only move the answer by an amount that depends
    # on the resample phase.  The resample is an arc-length
    # interpolation, not a smoothing filter: a real bend survives it
    # (see tests/test_lane_pairing.py), a per-vertex wobble does not.
    ref = _resample_polyline(ref, station_step)
    if len(ref) < 2:
        return None
    seg = np.linalg.norm(np.diff(ref, axis=0), axis=1)
    total = float(np.sum(seg))
    if total <= 0.0:
        return None
    n = max(3, min(max_stations, int(round(total / station_step)) + 1))
    ticks = np.linspace(0.0, total, n)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    idx = np.searchsorted(arc, ticks)
    idx = np.clip(idx, 1, len(ref) - 1)
    w = (ticks - arc[idx - 1]) / np.maximum(
        arc[idx] - arc[idx - 1], 1e-12)
    ref_pts = ref[idx - 1] + w[:, None] * (ref[idx] - ref[idx - 1])
    dseg = other[1:] - other[:-1]
    oseg = np.linalg.norm(dseg, axis=1)
    oarc = np.concatenate([[0.0], np.cumsum(oseg)])
    olen2 = np.maximum(oseg * oseg, 1e-12)
    rel = ref_pts[:, None, :] - other[None, :-1, :]
    t = np.einsum("nki,ki->nk", rel, dseg) / olen2[None, :]
    t = np.clip(t, 0.0, 1.0)
    proj = other[None, :-1, :] + t[..., None] * dseg[None, :, :]
    d2 = np.sum((proj - ref_pts[:, None, :]) ** 2, axis=2)
    bi = np.argmin(d2, axis=1)
    rows = np.arange(n)
    other_pts = proj[rows, bi]
    other_pos = oarc[bi] + t[rows, bi] * oseg[bi]
    # Two boundaries of one lane are ordered along the road: as the
    # reference station advances, its match on the other line must
    # advance too.  An unconstrained argmin can walk BACKWARDS when two
    # teeth of a noisy line are equally close, which is what turned the
    # matched polyline into a sawtooth.  Enforce the order with a
    # cumulative maximum on the matched arc position and re-point each
    # station at the nearest vertex no earlier than its predecessor.
    other_pts = _monotone_match(other_pts, other_pos)
    # Only stations whose nearest point really sits ON the other line
    # (inside its arc span) are a true two-sided read.
    keep = (other_pos >= 0.5) & (other_pos <= float(oarc[-1]) - 0.5)
    if ref_is_left:
        left_w, right_w = ref_pts, other_pts
    else:
        left_w, right_w = other_pts, ref_pts
    center_w = 0.5 * (left_w + right_w)
    left_ax = np.array([-fwd[1], fwd[0]])
    s = (center_w - pos) @ fwd
    order = np.argsort(s)
    return (s[order], center_w[order], left_w[order], right_w[order],
            keep[order])


# Overlap-uniform station placement (T16 pairing geometry proposal,
# 2026-12-17).  All existing gates, thresholds and the 0.5 m keep margin
# remain untouched; only stations in the reference/other overlap are
# re-spaced.  Every guard below fails closed to ``_pair_world_geometry_legacy``.
_PAIR_OVERLAP_DENSE_STEP_MIN_M = 0.10
_PAIR_OVERLAP_DENSE_STEP_MAX_M = 0.25
_PAIR_OVERLAP_DENSE_STEP_DIVISOR = 6.0
_PAIR_OVERLAP_RUN_EPS_M = 1e-6
_PAIR_OVERLAP_STATION_INSET_M = 1e-4
_PAIR_OVERLAP_SPATIAL_EPS = 1e-9
_PAIR_OVERLAP_WINDING_MAX_RATIO = 2.0


def _overlap_spatial_extent(points: np.ndarray) -> float:
    """Rotation-invariant span along the point set's principal axis."""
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


def _overlap_other_geometry(polyline: np.ndarray):
    """Precompute segment vectors and arc coordinates for one boundary."""
    o = np.asarray(polyline, dtype=float)
    dseg = o[1:] - o[:-1]
    seg = np.linalg.norm(dseg, axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    seg2 = np.maximum(seg * seg, 1e-12)
    return o, dseg, seg, arc, seg2


def _overlap_nearest_arc_positions(points: np.ndarray,
                                   polyline: np.ndarray,
                                   prepared=None):
    """Nearest-segment arc positions without a (N, K, 2) broadcast tensor.

    Dense overlap detection only needs each dense station's position on
    the original other polyline; chunked 2-D arithmetic keeps the temporary
    arrays cache-sized for 15 Hz pairing.
    """
    p = np.asarray(points, dtype=float)
    if prepared is None:
        o, dseg, seg, arc, seg2 = _overlap_other_geometry(polyline)
    else:
        o, dseg, seg, arc, seg2 = prepared
    pos = np.empty(len(p), dtype=float)
    if len(p) == 0:
        return pos, arc
    k = max(len(dseg), 1)
    chunk = max(16, min(128, 19200 // k))
    xs = o[:-1, 0]
    ys = o[:-1, 1]
    sx = dseg[:, 0]
    sy = dseg[:, 1]
    for start in range(0, len(p), chunk):
        end = min(start + chunk, len(p))
        q = p[start:end]
        dx = q[:, 0:1] - xs[None, :]
        dy = q[:, 1:2] - ys[None, :]
        dot = dx * sx[None, :] + dy * sy[None, :]
        t = np.clip(dot / seg2[None, :], 0.0, 1.0)
        ex = dx - t * sx[None, :]
        ey = dy - t * sy[None, :]
        d2 = ex * ex + ey * ey
        bi = np.argmin(d2, axis=1)
        rows = np.arange(end - start)
        pos[start:end] = arc[bi] + t[rows, bi] * seg[bi]
    return pos, arc


def _overlap_contiguous_runs(mask: np.ndarray):
    """Inclusive (first, last) indices of contiguous True runs."""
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


def _overlap_allocate_run_counts(lengths, station_step: float,
                                 max_stations: int):
    """Deterministically distribute stations over valid overlap runs."""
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


def _sample_polyline_at_arc(polyline: np.ndarray, arc: np.ndarray,
                            ticks: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(arc, ticks)
    idx = np.clip(idx, 1, len(polyline) - 1)
    w = (ticks - arc[idx - 1]) / np.maximum(
        arc[idx] - arc[idx - 1], 1e-12)
    return polyline[idx - 1] + w[:, None] * (
        polyline[idx] - polyline[idx - 1])


def _match_stations_to_other(ref_pts: np.ndarray, other: np.ndarray,
                             prepared=None):
    """Nearest-segment match for the final (<= max_stations) stations."""
    p = np.asarray(ref_pts, dtype=float)
    if prepared is None:
        other, dseg, oseg, oarc, seg2 = _overlap_other_geometry(other)
    else:
        other, dseg, oseg, oarc, seg2 = prepared
    n = len(p)
    matched = np.empty((n, 2), dtype=float)
    other_pos = np.empty(n, dtype=float)
    if n == 0:
        return matched, other_pos, oarc
    k = max(len(dseg), 1)
    chunk = max(16, min(128, 19200 // k))
    xs = other[:-1, 0]
    ys = other[:-1, 1]
    sx = dseg[:, 0]
    sy = dseg[:, 1]
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        q = p[start:end]
        dx = q[:, 0:1] - xs[None, :]
        dy = q[:, 1:2] - ys[None, :]
        dot = dx * sx[None, :] + dy * sy[None, :]
        t = np.clip(dot / seg2[None, :], 0.0, 1.0)
        ex = dx - t * sx[None, :]
        ey = dy - t * sy[None, :]
        d2 = ex * ex + ey * ey
        bi = np.argmin(d2, axis=1)
        rows = np.arange(end - start)
        tb = t[rows, bi]
        matched[start:end] = other[bi] + tb[:, None] * dseg[bi]
        other_pos[start:end] = oarc[bi] + tb * oseg[bi]
    return matched, other_pos, oarc


def _assemble_pair_geometry(ref_pts, other_pts, keep, ref_is_left,
                            pos, fwd):
    if ref_is_left:
        left_w, right_w = ref_pts, other_pts
    else:
        left_w, right_w = other_pts, ref_pts
    center_w = 0.5 * (left_w + right_w)
    s = (center_w - pos) @ fwd
    order = np.argsort(s)
    return (s[order], center_w[order], left_w[order], right_w[order],
            keep[order])


def _pair_geometry_center_arc(geom) -> float:
    """Kept, ahead-of-ego centre arc length (monotonicity guard)."""
    s, center_w, _left_w, _right_w, valid = geom
    keep = valid & (np.asarray(s, dtype=float) >= 0.0)
    pts = np.asarray(center_w, dtype=float)[keep][:, :2]
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def _pair_world_geometry(l: _LineCandidate, r: _LineCandidate,
                         pos: np.ndarray, fwd: np.ndarray,
                         station_step: float,
                         max_stations: int):
    """World-space pair geometry with overlap-uniform station placement.

    The production pre-processing, reference selection, nearest-point
    matching, monotone match and 0.5 m keep margin are unchanged.  The
    station budget is concentrated over the arc interval(s) where the
    reference genuinely overlaps the other boundary instead of being
    spread over the whole reference.  All guards fall back to the exact
    legacy geometry so no pair frame changes mode/span/width branch and
    no centre polyline is shortened.

    The legacy pre-processing and match are built once from the same
    ordered boundaries and prepared other-segment arrays that the
    overlap-uniform path reuses; a fallback never recomputes geometry.
    """
    lw = np.asarray(l.world, dtype=float)[:, :2]
    rw = np.asarray(r.world, dtype=float)[:, :2]
    if len(lw) < 2 or len(rw) < 2:
        return None
    lw, rw = _order_as_chains(lw, rw)
    la = _polyline_arc_length(lw)
    ra = _polyline_arc_length(rw)
    if la <= 0.0 or ra <= 0.0:
        return None
    if la >= ra:
        ref, other, ref_is_left = lw, rw, True
        raw_ref_arc = la
    else:
        ref, other, ref_is_left = rw, lw, False
        raw_ref_arc = ra
    # Legacy station grid over the full reference arc.  This exact result
    # is still needed for the branch-preservation guard, the monotonicity
    # guard and every fail-closed fallback.
    ref_resampled = _resample_polyline(ref, station_step)
    if len(ref_resampled) < 2:
        return None
    seg = np.linalg.norm(np.diff(ref_resampled, axis=0), axis=1)
    total = float(np.sum(seg))
    if total <= 0.0:
        return None
    n = max(3, min(max_stations, int(round(total / station_step)) + 1))
    ticks = np.linspace(0.0, total, n)
    ref_arc = np.concatenate([[0.0], np.cumsum(seg)])
    idx = np.searchsorted(ref_arc, ticks)
    idx = np.clip(idx, 1, len(ref_resampled) - 1)
    w = (ticks - ref_arc[idx - 1]) / np.maximum(
        ref_arc[idx] - ref_arc[idx - 1], 1e-12)
    ref_pts_legacy = (ref_resampled[idx - 1]
                      + w[:, None] * (ref_resampled[idx]
                                      - ref_resampled[idx - 1]))
    other, dseg, oseg, oarc, olen2 = _overlap_other_geometry(other)
    rel = ref_pts_legacy[:, None, :] - other[None, :-1, :]
    t = np.einsum("nki,ki->nk", rel, dseg) / olen2[None, :]
    t = np.clip(t, 0.0, 1.0)
    proj = other[None, :-1, :] + t[..., None] * dseg[None, :, :]
    d2 = np.sum((proj - ref_pts_legacy[:, None, :]) ** 2, axis=2)
    bi = np.argmin(d2, axis=1)
    rows = np.arange(n)
    legacy_other_pts = proj[rows, bi]
    legacy_other_pos = oarc[bi] + t[rows, bi] * oseg[bi]
    # ``_monotone_match`` updates ``legacy_other_pos`` in place as well.
    legacy_other_pts = _monotone_match(
        legacy_other_pts, legacy_other_pos)
    legacy_keep = ((legacy_other_pos >= 0.5)
                   & (legacy_other_pos <= float(oarc[-1]) - 0.5))
    if ref_is_left:
        legacy_left, legacy_right = ref_pts_legacy, legacy_other_pts
    else:
        legacy_left, legacy_right = legacy_other_pts, ref_pts_legacy
    legacy_center = 0.5 * (legacy_left + legacy_right)
    legacy_s = (legacy_center - pos) @ fwd
    legacy_order = np.argsort(legacy_s)
    legacy_out = (legacy_s[legacy_order], legacy_center[legacy_order],
                  legacy_left[legacy_order], legacy_right[legacy_order],
                  legacy_keep[legacy_order])
    # Branch-preservation guard: production uses the car-frame branch
    # when legacy world geometry has fewer than three valid stations.
    if int(legacy_out[4].sum()) < 3:
        return legacy_out
    if (not math.isfinite(float(station_step))
            or float(station_step) <= 0.0 or int(max_stations) < 3):
        return legacy_out
    ref_extent = _overlap_spatial_extent(ref)
    other_extent = _overlap_spatial_extent(other)
    winding = raw_ref_arc / max(ref_extent, 1e-6)
    # Spatial-extent and winding guards: a dense sawtooth/skeleton must
    # never be re-gridded into a high-frequency centre.
    if (ref_extent + _PAIR_OVERLAP_SPATIAL_EPS < other_extent
            or winding > _PAIR_OVERLAP_WINDING_MAX_RATIO):
        return legacy_out
    dense_step = max(
        _PAIR_OVERLAP_DENSE_STEP_MIN_M,
        min(_PAIR_OVERLAP_DENSE_STEP_MAX_M,
            float(station_step) / _PAIR_OVERLAP_DENSE_STEP_DIVISOR))
    dense = _resample_polyline(ref_resampled, dense_step)
    if len(dense) < 2:
        return legacy_out
    dseg_dense = np.linalg.norm(np.diff(dense, axis=0), axis=1)
    darc = np.concatenate([[0.0], np.cumsum(dseg_dense)])
    if float(darc[-1]) <= 0.0:
        return legacy_out
    prepared_other = (other, dseg, oseg, oarc, olen2)
    dense_pos, other_arc = _overlap_nearest_arc_positions(
        dense, other, prepared_other)
    olen = float(other_arc[-1])
    if olen <= 1.0:
        return legacy_out
    valid = ((dense_pos >= 0.5 - _PAIR_OVERLAP_RUN_EPS_M)
             & (dense_pos <= olen - 0.5 + _PAIR_OVERLAP_RUN_EPS_M))
    runs = _overlap_contiguous_runs(valid)
    if not runs:
        return legacy_out
    lengths = [float(darc[j] - darc[i]) for i, j in runs]
    counts = _overlap_allocate_run_counts(
        lengths, float(station_step), int(max_stations))
    if counts is None:
        return legacy_out
    ref_parts = []
    for (i, j), count in zip(runs, counts):
        lo = float(darc[i]) + _PAIR_OVERLAP_STATION_INSET_M
        hi = float(darc[j]) - _PAIR_OVERLAP_STATION_INSET_M
        if hi <= lo:
            return legacy_out
        ticks = np.linspace(lo, hi, int(count))
        ref_parts.append(_sample_polyline_at_arc(dense, darc, ticks))
    ref_pts = np.vstack(ref_parts)
    other_pts, other_pos, _other_arc = _match_stations_to_other(
        ref_pts, other, prepared_other)
    other_pts = _monotone_match(other_pts, other_pos)
    keep = ((other_pos >= 0.5)
            & (other_pos <= float(oarc[-1]) - 0.5))
    if int(keep.sum()) < 3:
        return legacy_out
    uniform_out = _assemble_pair_geometry(
        ref_pts, other_pts, keep, ref_is_left, pos, fwd)
    if (_pair_geometry_center_arc(uniform_out) + _PAIR_OVERLAP_SPATIAL_EPS
            < _pair_geometry_center_arc(legacy_out)):
        return legacy_out
    return uniform_out


def _pair_carframe_geometry(l: _LineCandidate, r: _LineCandidate,
                            pos: np.ndarray, fwd: np.ndarray,
                            station_step: float,
                            max_stations: int):
    """Car-frame interpolation fallback (candidates without a world
    polyline, e.g. an ``axis`` merged from the two edges of one line).

    This is the original straight-road behaviour: both boundaries are
    sampled at common car-frame stations and the centre is their
    midpoint, reconstructed into world points along the ego frame.  On a
    bend this approximation drifts, which is exactly why the world-space
    matcher above is preferred whenever both boundaries carry real world
    polylines.
    """
    s_lo = max(0.0, float(l.proj[0, 0]), float(r.proj[0, 0]))
    s_hi = min(float(l.proj[-1, 0]), float(r.proj[-1, 0]))
    if s_hi - s_lo < LANE_PAIR_OVERLAP_M:
        return None
    stations = _overlap_stations(s_lo, s_hi, station_step, max_stations)
    left_lat = _interp_lat(l.proj, stations)
    right_lat = _interp_lat(r.proj, stations)
    valid = ~(np.isnan(left_lat) | np.isnan(right_lat))
    if int(np.sum(valid)) < 3:
        return None
    center_lat = 0.5 * (left_lat + right_lat)
    center, left, right = _frame_from_stations(
        pos, fwd, stations, center_lat, left_lat, right_lat)
    return stations, center, left, right, valid


def _yellow_right_ok(c: _LineCandidate) -> bool:
    """A yellow marking is only a right boundary when clearly on the
    right side of the car.

    Under right-hand traffic the centre line is usually the left edge of
    the current lane, so a yellow line sitting just to the right of the
    car is the middle of the road the car is riding, not the lane's right
    edge.  Mirroring it puts the centre across the car and drags the car
    left of the paint.  Only yellow lines well to the right can act as a
    genuine right boundary.
    """
    if c.color != "yellow":
        return True
    near = c.proj[c.proj[:, 0] <= LANE_SINGLE_NEAR_REQUIRE_M]
    if len(near) < 2:
        return False
    return float(np.median(near[:, 1])) <= -1.5


def _cand_side(c: _LineCandidate) -> float:
    """Lateral offset used for left/right side classification.

    On a bend the far end of a curved marking swings back toward the car,
    so the whole-polyline median can sit on the wrong side of the car even
    when the line next to the car is genuinely right/left of it.  The
    near-field median is the side of the line that defines the current
    lane, so prefer it and fall back to the whole-line median only when
    there is nothing reliable beside the car.
    """
    near = c.proj[c.proj[:, 0] <= LANE_SINGLE_NEAR_REQUIRE_M]
    if len(near) >= 2:
        return float(np.median(near[:, 1]))
    return float(c.med_lat)


def _thin_near_ok(c: "_LineCandidate") -> bool:
    """H2：thin 线在 0–8m 窗口至少 1 个可信站点即视为“有近场”。"""
    try:
        proj = np.asarray(c.proj, dtype=float)
        near = proj[(proj[:, 0] >= -1.0)
                    & (proj[:, 0] <= LANE_SINGLE_NEAR_REQUIRE_M)]
        return bool(len(near) >= 1 and np.isfinite(near[:, 1]).any())
    except (TypeError, ValueError, IndexError):
        return False


def _far_thin_pair_ok(l: "_LineCandidate", r: "_LineCandidate") -> bool:
    """H1：双侧远场 thin 对按几何自洽放行。

    条件（预注册）：重叠 ≥4m、隐含车道宽 2.5–4.5m、间距标准差 ≤0.35m。
    """
    try:
        p1 = np.asarray(l.proj, dtype=float)
        p2 = np.asarray(r.proj, dtype=float)
        if len(p1) < 2 or len(p2) < 2:
            return False
        lo = max(float(p1[0, 0]), float(p2[0, 0]))
        hi = min(float(p1[-1, 0]), float(p2[-1, 0]))
        if hi - lo < 4.0:
            return False
        stations = np.linspace(lo, hi, 24)
        a = _interp_lat(p1, stations)
        b = _interp_lat(p2, stations)
        ok = np.isfinite(a) & np.isfinite(b)
        if int(ok.sum()) < 8:
            return False
        w = a[ok] - b[ok]          # left - right（左正）
        width = float(np.median(w))
        return 2.5 <= width <= 4.5 and float(np.std(w)) <= 0.35
    except (TypeError, ValueError, IndexError):
        return False


def _near_stats(c: _LineCandidate) -> tuple[int, float | None]:
    """Number of valid near points and their median lateral offset.

    ``None`` for the median means the marking has no trustworthy points
    next to the car, so a far roadside line can still be used as a weak
    single boundary but must not by itself seed a paired lane.
    """
    near = c.proj[c.proj[:, 0] <= LANE_SINGLE_NEAR_REQUIRE_M]
    if len(near) < 2:
        return 0, None
    if not bool(np.all(np.abs(near[:, 1]) <= LANE_PAIR_NEAR_MAX_M)):
        return 0, None
    return int(len(near)), float(np.median(near[:, 1]))


def _cand_near_lat(c: _LineCandidate) -> float:
    """Lateral read of a marking from the stations NEXT TO THE CAR.

    On a bend the whole-line median swings metres outward as the far
    arc curves around the car frame, so it over-reports how far the
    line really is from the ego.  The near-field stations sit beside
    the car and are the honest side read; far-only reads (no valid
    near points) fall back to the whole-line median.
    """
    near = _near_stats(c)[1]
    return c.med_lat if near is None else near


def _pair_perspective_valid(left_proj: np.ndarray,
                             right_proj: np.ndarray,
                             min_convergence_m: float =
                             LANE_PAIR_MIN_CONVERGENCE_M,
                             max_angle_deg: float =
                             LANE_PAIR_MAX_LOCAL_ANGLE_DEG) -> tuple[bool, str]:
    """Check fixed-camera perspective for a proposed boundary pair.

    On one road, the two boundaries are locally related: their tangents
    should have similar angles, and their extrapolated intersection is a
    far vanishing point.  A near intersection means the pair crosses in
    front of the ego (typically a near line matched to a roadside/far line)
    and is not one lane.  This uses only the sensor-projected (s, lat)
    geometry; it never consults a map or route.
    """
    lp = np.asarray(left_proj, dtype=float)
    rp = np.asarray(right_proj, dtype=float)
    if lp.ndim != 2 or rp.ndim != 2 or len(lp) < 3 or len(rp) < 3:
        return True, "insufficient_points"
    s0 = max(0.0, float(lp[0, 0]), float(rp[0, 0]))
    s1 = min(float(lp[-1, 0]), float(rp[-1, 0]))
    if s1 <= s0 + 0.5:
        return True, "insufficient_overlap"
    def _fit(p):
        q = p[(p[:, 0] >= s0) & (p[:, 0] <= s1)]
        if len(q) < 3:
            q = p
        if len(q) < 2 or float(np.ptp(q[:, 0])) < 0.5:
            return None
        return np.polyfit(q[:, 0], q[:, 1], 1)
    fl = _fit(lp)
    fr = _fit(rp)
    if fl is None or fr is None:
        return True, "insufficient_fit"
    angle = abs(math.degrees(math.atan2(float(fl[0]), 1.0)
                                  - math.atan2(float(fr[0]), 1.0)))
    angle = min(angle, 180.0 - angle)
    if angle > float(max_angle_deg):
        return False, "perspective_angle"
    wl = float(np.polyval(fl, s0))
    wr = float(np.polyval(fr, s0))
    width0 = wl - wr
    slope_delta = float(fl[0] - fr[0])
    if width0 <= 0.0 or abs(slope_delta) < 1e-6:
        return True, "parallel_or_diverging"
    cross_s = s0 - width0 / slope_delta
    if 0.0 < cross_s < float(min_convergence_m):
        return False, "near_perspective_crossing"
    return True, "ok"


def _resolve_pair_world_geometry(l: _LineCandidate, r: _LineCandidate,
                                 pos: np.ndarray, fwd: np.ndarray,
                                 station_step: float, max_stations: int,
                                 default_width: float, *,
                                 near_width: bool = False,
                                 debug: dict | None = None):
    """Build world-space pair geometry and refine width when valid.

    ``near_width`` is the explicit research-policy arm; the legacy
    ``BEAMNG_PAIR_WIDTH_NEAR=1`` env switch stays supported so existing
    capture/probe invocations keep their behavior.
    """
    if not (l.world is not None and r.world is not None
            and len(l.world) >= 2 and len(r.world) >= 2):
        return None, default_width
    geom = _pair_world_geometry(l, r, pos, fwd, station_step, max_stations)
    if geom is None:
        return None, default_width
    gs, _cw, lw, rw, vg = geom
    if int(np.sum(vg)) < 3:
        return None, default_width
    dw = np.linalg.norm(lw - rw, axis=1)
    if near_width or os.environ.get("BEAMNG_PAIR_WIDTH_NEAR", "0") == "1":
        _nm = vg & (np.asarray(gs, dtype=float) <= LANE_PAIR_WIDTH_NEAR_M)
        _idx = np.flatnonzero(_nm)
        if len(_idx) < 3:
            _vidx = np.flatnonzero(vg)
            if len(_vidx) >= 3:
                _order = np.argsort(np.asarray(gs, dtype=float)[_vidx])
                _idx = _vidx[_order[:3]]
        if len(_idx) >= 3:
            width = float(np.median(dw[_idx]))
            if debug is not None:
                debug["pair_width_near_m"] = round(float(width), 3)
                debug["pair_width_near_n"] = int(len(_idx))
            return geom, width
    return geom, float(np.median(dw[vg]))


def _best_vision_pair(cands: list[_LineCandidate],
                      axes: list[_LineCandidate],
                      pos: np.ndarray, fwd: np.ndarray,
                      station_step: float, max_stations: int,
                      debug: dict | None = None,
                      research: "PairingResearchPolicy | None" = None):
    """Choose the most plausible single-lane boundary pair.

    Every left/right candidate combination is checked for a lane-like
    width.  The winning pair is the one that is confident, long, close to
    the car and centred on the car; this stops a far roadside line from
    beating the real edge of the current lane.  One exception is a far
    dashed/thin centre line paired with a real right line: when the two
    form a wide lane the midpoint is still the best read (run 84).

    The width / centre used for the checks and the score are read NEXT
    TO THE CAR (stations up to ``LANE_SINGLE_NEAR_REQUIRE_M``): on a bend
    the far end of a curved marking swings around in the car frame, so a
    whole-overlap median sits metres on the wrong side and drops a
    correct tight-curve pair (r<=20 runs 2026-09-04 - the paired centre
    was rejected and the mirror fallback drove over the centre line).
    Pairs with no near points (far two-sided reads, e.g. run 84) fall
    back to the whole-overlap median.

    The winning pair carries its geometry too (last tuple element): when
    BOTH boundaries have real world polylines the centre is matched by
    road station in world space (``_pair_world_geometry``) so it follows
    the bend, otherwise the car-frame straight reconstruction is used.
    """
    pol = research or DEFAULT_PAIRING_RESEARCH
    left_pool = [c for c in cands if _cand_side(c) > 0.08]
    left_pool += [a for a in axes if _cand_side(a) >= 0.0]
    right_pool = [c for c in cands if _cand_side(c) < -0.08]
    right_pool += [a for a in axes if _cand_side(a) < 0.0]
    right_pool = [c for c in right_pool if _yellow_right_ok(c)]
    # A paired lane usually has to start next to the car on at least one
    # side: real camera lines often begin a few metres ahead on one edge,
    # but a pair of far-away roadside lines must never be mistaken for the
    # current lane (run 57 solid-line false block).  A far centre-line
    # pair is handled per-candidate below.
    left_near = {id(c): _near_stats(c) for c in left_pool}
    right_near = {id(c): _near_stats(c) for c in right_pool}
    best = None
    best_spread = None
    best_score = 0.0
    # Per-combo rejection counters (debug only): which gate killed
    # every combination on frames that end up single-edge despite
    # both sides having candidates.
    rejects: dict[str, int] = {}
    for l in left_pool:
        ln, _ = left_near[id(l)]
        for r in right_pool:
            rn, _ = right_near[id(r)]
            if pol.thin_near_relax:
                # H2：thin 线近场像素稀疏时按“≥1 站点”计有近场
                if ln < 2 and l.kind == "thin" and _thin_near_ok(l):
                    ln = 2
                if rn < 2 and r.kind == "thin" and _thin_near_ok(r):
                    rn = 2
            if ln < 2 and rn < 2:
                # Two far thin lines are usually roadside / pavement
                # fragments, not a real lane pair: pairing them gives a
                # phantom centre that can drag the car across the road.
                if l.kind == "thin" and r.kind == "thin":
                    if not (pol.far_thin_allow and _far_thin_pair_ok(l, r)):
                        rejects['near_combo'] = rejects.get('near_combo', 0) + 1
                        continue
                # A wide lane whose centre line and right edge only become
                # visible ahead is still a real two-sided lane.  Without
                # this, run 84 mirrored the right edge and steered beside
                # the right paint instead of between the two lines.
                if not (l.kind in ("dashed", "thin")
                        and r.kind in ("solid", "dashed", "thin")
                        and l.proj[0, 0] <= LANE_FAR_START_MAX_M
                        and r.proj[0, 0] <= LANE_FAR_START_MAX_M):
                    rejects['far_kind'] = rejects.get('far_kind', 0) + 1
                    continue
            # The far member of a one-near pair has to look like a real
            # road line, not a short unknown pavement patch.
            if ln < 2 and (l.kind not in ("solid", "dashed", "thin")
                           or l.proj[0, 0] > LANE_FAR_START_MAX_M):
                continue
            if rn < 2 and (r.kind not in ("solid", "dashed", "thin")
                           or r.proj[0, 0] > LANE_FAR_START_MAX_M):
                continue
            # One edge beside the car plus an opposite edge that only
            # starts far ahead is not the current lane: the pair overlap
            # begins metres away and the planner would aim at a phantom
            # lane across the road (run 1786707239).  Keep the near edge
            # as a single-side mirror instead.
            if (ln < 2) != (rn < 2):
                far_c = l if ln < 2 else r
                if far_c.proj[0, 0] > LANE_ONE_NEAR_FAR_START_MAX_M:
                    rejects['one_near_far_start'] = rejects.get('one_near_far_start', 0) + 1
                    continue
            s_lo = max(0.0, float(l.proj[0, 0]), float(r.proj[0, 0]))
            s_hi = min(float(l.proj[-1, 0]), float(r.proj[-1, 0]))
            if s_hi - s_lo < LANE_PAIR_OVERLAP_M:
                continue
            perspective_ok, perspective_reason = _pair_perspective_valid(
                l.proj, r.proj)
            if not perspective_ok:
                rejects[perspective_reason] = rejects.get(
                    perspective_reason, 0) + 1
                continue
            stations = _overlap_stations(s_lo, s_hi, station_step,
                                         max_stations)
            left_lat = _interp_lat(l.proj, stations)
            right_lat = _interp_lat(r.proj, stations)
            valid = ~(np.isnan(left_lat) | np.isnan(right_lat))
            if int(np.sum(valid)) < 3:
                continue
            width_vals = left_lat[valid] - right_lat[valid]
            center_vals = 0.5 * (left_lat[valid] + right_lat[valid])
            near_mask = (stations[valid] <= LANE_SINGLE_NEAR_REQUIRE_M)
            if bool(np.any(near_mask)):
                width = float(np.median(width_vals[near_mask]))
                center = float(np.median(center_vals[near_mask]))
            else:
                width = float(np.median(width_vals))
                center = float(np.median(center_vals))
            # How much the two boundaries converge/diverge along the shared
            # overlap.  Two edges of ONE lane hold a near-constant spacing;
            # two lines seen at a shallow crossing angle (a near divider
            # paired with a far roadside line) do not.  Recorded for every
            # candidate so the threshold can be measured, not guessed.
            _wspread = float(width_vals.max() - width_vals.min())
            if abs(center) > LANE_PAIR_CENTER_PREFER_M \
                    and width > LANE_OFF_CENTER_WIDTH_MAX_M:
                rejects['center_prefer_width'] = rejects.get('center_prefer_width', 0) + 1
                continue
            min_w = (LANE_PAIR_WIDTH_MIN_M if abs(center) <= 0.5
                     else LANE_WIDTH_MIN_M)
            if not (min_w <= width <= LANE_VISION_PAIR_WIDTH_MAX_M):
                rejects['width'] = rejects.get('width', 0) + 1
                continue
            if ln < 2 and rn < 2 \
                    and width < LANE_FAR_CENTER_PAIR_MIN_WIDTH_M:
                rejects['far_width'] = rejects.get('far_width', 0) + 1
                continue
            # A paired lane whose centre is far from the car usually means
            # the camera paired a near line with a roadside line outside
            # the current lane (run 57).  Such a frame drags the car
            # across the road, so refuse it and let the single-side mirror
            # handle the near boundary instead.
            if abs(center) > LANE_PAIR_CENTER_MAX_M:
                rejects['center_max'] = rejects.get('center_max', 0) + 1
                continue
            span = s_hi - s_lo
            avg_conf = 0.5 * (l.conf + r.conf)
            if debug is not None:
                cands_seen = debug.setdefault("pair_candidates", [])
                if len(cands_seen) < 12:
                    cands_seen.append({
                        "l_med": round(float(l.med_lat), 2),
                        "r_med": round(float(r.med_lat), 2),
                        "l_kind": l.kind, "r_kind": r.kind,
                        "width": round(float(width), 2),
                        "width_spread": round(_wspread, 2),
                        "center": round(float(center), 2),
                        "span": round(float(span), 2),
                        "score_span_ok": round(
                            float(0.5 + 0.5 * min(1.0, span / 14.0)), 3),
                    })
            center_ok = math.exp(
                -0.5 * (center / LANE_PAIR_CENTER_PREFER_M) ** 2)
            near_ok = 1.0 / (1.0 + 0.35 * max(abs(_cand_near_lat(l)),
                                              abs(_cand_near_lat(r))))
            near_ok *= 0.55 if min(ln, rn) < 2 else 1.0
            if ln < 2 and rn < 2:
                near_ok *= 0.75
            width_ok = 1.0 - 0.25 * min(1.0, abs(width - 3.5) / 1.3)
            span_ok = 0.5 + 0.5 * min(1.0, span / 14.0)
            score = avg_conf * span_ok * center_ok * near_ok * width_ok
            if score > best_score:
                best_score = score
                best_spread = _wspread
                geom, width = _resolve_pair_world_geometry(
                    l, r, pos, fwd, station_step, max_stations, width,
                    near_width=pol.width_near_allow, debug=debug)
                best = (l, r, stations, valid, width, center, span,
                        avg_conf, score, geom)
    if debug is not None:
        debug["pair_rejects"] = rejects
        if best_spread is not None:
            debug["pair_width_spread"] = round(float(best_spread), 2)
    return best


def _best_single_boundary(cands: list[_LineCandidate],
                          side: int) -> _LineCandidate | None:
    """Best marking on one side for the mirror fallback.

    A far roadside line mirrored at one lane width would put the centre
    metres off the road, so the fallback only trusts lines close to the
    car and prefers the nearest one.  A long solid/dashed line that only
    becomes visible a few metres ahead is still accepted as a weak mirror
    so a real right paint can outrank the wall fallback.
    """
    best = None
    best_score = 0.0
    for c in cands:
        # A single-edge mirror has to be a real painted lane line.  A dark
        # pavement patch / tree shadow comes back as ``unknown`` and would
        # otherwise steer the car toward the roadside.
        if c.kind not in ("solid", "dashed", "thin"):
            continue
        if side > 0 and _cand_side(c) <= 0.08:
            continue
        if side < 0 and _cand_side(c) >= -0.08:
            continue
        # A mirror fallback assumes the line is the near edge of the lane.
        # A line whose median sits on top of the car (or on the far side
        # of it) is not the current lane edge, so it can never seed a
        # mirror centre.  The near-field read keeps a curved line whose
        # far arc swings out of the car frame from being rejected.
        near_lat = _cand_near_lat(c)
        if abs(near_lat) < LANE_SINGLE_MED_MIN_M:
            continue
        if abs(near_lat) > LANE_SINGLE_NEAR_MAX_M:
            continue
        proj = c.proj
        near = proj[proj[:, 0] <= LANE_SINGLE_NEAR_REQUIRE_M]
        # A ``thin`` line is the skeleton of a wide blob (pavement patch,
        # repair scar).  Far from the car it cannot define the current
        # lane edge by itself; only a thin line beside the car may mirror.
        if len(near) < 2 and c.kind == "thin":
            continue
        if len(near) < 2:
            if c.kind not in ("solid", "dashed", "thin"):
                continue
            if c.proj[0, 0] > LANE_FAR_START_MAX_M:
                continue
        else:
            # A blob whose near end crosses to the other side of the car
            # (or sits in the middle) is exactly the case that mirrors to
            # a bogus centre, so reject it before it can seed the tracker.
            #
            # The crossing test is MAJORITY-based, not "any point".  The
            # old ``np.any(near[:, 1] >= 0.2)`` killed a whole boundary for
            # ONE noisy vertex: a minimal repro shows an 11.9 m ``thin``
            # line whose near median is -1.28 m dropped outright when a
            # single vertex reads +0.21 instead of +0.19 - a 0.02 m change
            # at the same order as pixel quantisation.  Live s41 r1 lost
            # 59 consecutive frames that way while a candidate with
            # confidence 1.0 sat in the list (and a LiDAR-only fallback,
            # which strict never accepts, took over).
            #
            # A line that GENUINELY crosses the car still fails: its near
            # median lands on the wrong side, or more than half its
            # near-field points do.  Per-vertex noise cannot.
            if side > 0:
                _nl = near[:, 1]
                if (float(np.median(_nl)) <= 0.08
                        or float(np.count_nonzero(_nl <= -0.2))
                        > 0.5 * len(_nl)):
                    continue
            if side < 0:
                _nl = near[:, 1]
                if (float(np.median(_nl)) >= -0.08
                        or float(np.count_nonzero(_nl >= 0.2))
                        > 0.5 * len(_nl)):
                    continue
        if side < 0 and not _yellow_right_ok(c):
            continue
        if len(near) >= 2:
            near_factor = 1.0 / (1.0 + 0.6 * abs(near_lat))
        else:
            start_penalty = 1.0 / (1.0 + 0.12 * c.proj[0, 0])
            near_factor = 0.35 * start_penalty
        score = c.score * (0.4 + 0.6 * near_factor)
        if score > best_score:
            best_score = score
            best = c
    return best


def _frame_from_stations(pos: np.ndarray, fwd: np.ndarray, stations,
                         center_lat: np.ndarray,
                         left_lat: np.ndarray | None = None,
                         right_lat: np.ndarray | None = None):
    left = np.array([-fwd[1], fwd[0]])
    s = stations
    center = pos + s[:, None] * fwd + center_lat[:, None] * left
    left_pts = right_pts = None
    if left_lat is not None:
        left_pts = pos + s[:, None] * fwd + left_lat[:, None] * left
    if right_lat is not None:
        right_pts = pos + s[:, None] * fwd + right_lat[:, None] * left
    return center, left_pts, right_pts


def _cap_mirror_conf(conf: float, stations: np.ndarray,
                     center_lat: np.ndarray, side: int = 0) -> float:
    """Downgrade a mirror whose centre sits far from the car.

    A single painted line two or more metres away is usually the next
    lane's edge or a roadside line; mirroring it puts the centre far from
    the current lane.  Such frames are kept for diagnostics but must not
    be trusted enough to steer the car.

    A right painted line is the primary boundary under right-hand
    traffic, so it keeps a low-trust virtual lane instead of being
    thrown away when it sits closer to the car.
    """
    near = center_lat[stations <= LANE_SINGLE_NEAR_REQUIRE_M]
    near = near[np.isfinite(near)]
    if not len(near):
        return conf
    center = abs(float(np.median(near)))
    if side < 0:
        if center > LANE_VISION_RIGHT_MIRROR_CENTER_MAX_M:
            return min(conf, LANE_VISION_RIGHT_MIRROR_CONF_MAX)
        return conf
    if center > LANE_VISION_MIRROR_CENTER_MAX_M:
        return min(conf, LANE_MIN_CONF - 0.01)
    return conf


def _with_near_stations(proj, stations):
    """Keep a dense near-field sample when the projection really has one.

    ``_overlap_stations`` spreads ``max_stations`` over the WHOLE span, so
    a long line is sampled with a wide step: a 35 m edge at the default
    18 stations lands on a 2.06 m grid and ``s <= LANE_SINGLE_NEAR_REQUIRE_M``
    (6.0) keeps a single vertex.  ``_boundary_near_lat`` needs at least
    two readings and returns ``None`` otherwise, so every downstream gate
    that asks "is this edge beside the car?" - ``_trusted_thin_single``'s
    near-field requirement in particular - reads a 35 m painted line as
    unmeasurable and refuses it.  Measured on ``s36_live_r1``: i=30 had
    ``start_s=4.80``, ``span=35.0``, ``near_n=16`` raw points and only ONE
    station inside 6 m; i=50 (``span=14.3``) kept two and passed.

    The evidence requirement is the extent test: the raw projection must
    already cover ``LANE_NEAR_STATION_MIN_EXTENT_M`` inside the near
    window.  A line that merely clips the 6 m boundary has no such extent,
    so the refinement can reproduce a real reading but never manufacture
    one.

    Two boundaries the projection cannot cross:

    * the window is ``0.0 <= s <= LANE_SINGLE_NEAR_REQUIRE_M``, matching
      ``_overlap_stations``.  Without the lower bound a projection that
      starts behind the ego would tile stations under and behind the car,
      and ``_boundary_near_lat`` would read that as valid near-field
      evidence;
    * the skip test keeps at least TWO stations in the band
      (``max(2, len(near) - 1)``).  Plain ``len(near) - 1`` collapses to
      1 for a two-point near band (e.g. ``[4.5, 5.8]`` on a sparse 35 m
      line), so a single far-ish station there would look "already dense"
      and ``_boundary_near_lat`` would still return ``None``.
    """
    st = np.asarray(stations, dtype=float)
    if st.size < 2:
        return stations
    near = np.asarray(proj, dtype=float)
    near = near[(near[:, 0] >= 0.0)
                & (near[:, 0] <= LANE_SINGLE_NEAR_REQUIRE_M)]
    if len(near) < 2:
        # An empty or one-point slice has no extent to compare; bail out
        # before indexing it.
        return stations
    lo, hi = float(near[0, 0]), float(near[-1, 0])
    if hi - lo < LANE_NEAR_STATION_MIN_EXTENT_M:
        return stations
    if int(np.count_nonzero((st >= lo) & (st <= hi))) >= max(
            2, len(near) - 1):
        return stations
    # The refinement step cannot be the caller's ``station_step``: that is
    # the FAR-field grid, and on a 35 m edge it is what hid the near band
    # in the first place (2.06 m after the station cap).
    # ``LANE_NEAR_STATION_STEP_M`` is the resolution the near-field
    # readers were written against.
    dense = np.arange(lo, hi + 1e-9, float(LANE_NEAR_STATION_STEP_M))
    if dense.size == 0:
        return stations
    if dense[-1] < hi - 1e-9:
        dense = np.append(dense, hi)
    # Keep the existing far-field grid; the near band is the only part
    # being refined, and the endpoints are already in ``dense``.
    keep = st[st > hi]
    return np.concatenate([dense, keep])


def _single_mirror_frame(best, side: int, pos: np.ndarray,
                         fwd: np.ndarray, lane_width: float,
                         station_step: float, max_stations: int,
                         debug: dict | None) -> LaneFrame | None:
    """Mirror one painted edge at an assumed lane width.

    The camera saw only one usable boundary.  The other side is inferred
    at ``lane_width`` and the frame is deliberately a low/medium trust
    single-edge frame; it can still be upgraded later when a LiDAR edge
    on the opposite side arrives.
    """
    proj = best.proj
    span = best.span
    conf = best.conf
    stations = _overlap_stations(
        max(0.0, float(proj[0, 0])), float(proj[-1, 0]),
        station_step, max_stations)
    stations = _with_near_stations(proj, stations)
    edge_lat = _interp_lat(proj, stations)
    valid = ~np.isnan(edge_lat)
    if int(np.sum(valid)) < 3:
        return None
    # A painted line this close on the right is being ridden, not the
    # lane's right edge.  Mirroring it puts the centre across the road
    # (typically across the centre line), so let the LiDAR / wall
    # fallback supply the small correction instead.
    if side < 0:
        near = proj[proj[:, 0] <= LANE_SINGLE_NEAR_REQUIRE_M]
        if len(near) >= 2 and abs(float(np.median(near[:, 1]))) \
                <= LANE_RIDING_LINE_MAX_M:
            return None
    if side > 0:
        center_lat = edge_lat - lane_width / 2.0
        left_lat, right_lat = edge_lat, None
        mode = "mirror_left"
    else:
        center_lat = edge_lat + lane_width / 2.0
        left_lat, right_lat = None, edge_lat
        mode = "mirror_right"
    center_lat = np.clip(center_lat, -LANE_SINGLE_MIRROR_MAX_M,
                         LANE_SINGLE_MIRROR_MAX_M)
    conf = (0.42 + 0.22 * min(1.0, span / 14.0)) \
        * (0.6 + 0.4 * min(1.0, conf))
    conf = min(0.82, conf)
    conf = _cap_mirror_conf(conf, stations, center_lat, side)
    # A clear left painted edge that begins in the near field and mirrors to
    # a centre within one metre of the ego is enough perception evidence for
    # strict RHT control.  Keep the wider/far roadside cases below the strict
    # confidence gate instead of trusting them as a lane.
    if (side > 0 and float(proj[0, 0]) <= LANE_SINGLE_NEAR_REQUIRE_M
            and span >= LANE_MIN_SPAN_M
            and abs(float(np.nanmedian(center_lat)))
            <= LANE_VISION_MIRROR_CENTER_MAX_M):
        conf = max(conf, 0.50)
    # A clear right painted edge (solid or dashed) that begins in the near
    # field and mirrors to a centre within the own-lane corridor is strong
    # perception evidence for RHT (the outer road boundary).
    if (side < 0 and float(proj[0, 0]) <= LANE_SINGLE_NEAR_REQUIRE_M
            and span >= 2.0
            and getattr(best, "kind", None) in ("solid", "dashed")
            and abs(float(np.nanmedian(center_lat)))
            <= LANE_VISION_RIGHT_MIRROR_CENTER_MAX_M):
        conf = max(conf, 0.50)
    # A line that only becomes visible several metres ahead is a weak
    # read: it can still beat a wall fallback, but the planner must only
    # give it a small nudge instead of a full-lane correction.
    if float(proj[0, 0]) > LANE_SINGLE_NEAR_REQUIRE_M:
        conf = min(conf, LANE_FAR_MIRROR_CONF_MAX)
    if debug is not None:
        debug["mode"] = mode
        debug["boundary_med"] = round(float(best.med_lat), 2)
        debug["center0"] = round(float(center_lat[0]), 2)
        debug["conf"] = round(float(conf), 2)
        debug["span"] = round(float(span), 1)
        debug["mirror_ok"] = conf >= LANE_MIN_CONF
    center, left_pts, right_pts = _frame_from_stations(
        pos, fwd, stations, center_lat, left_lat, right_lat)
    return LaneFrame(center=center, left=left_pts, right=right_pts,
                     width=lane_width, confidence=conf, span_m=span,
                     sources=("vision",), paired=False,
                     left_kind=(best.kind if side > 0 else None),
                     right_kind=(best.kind if side < 0 else None),
                     # one measured edge + a mirrored partner
                     inferred=True)


def _mirror_contradicts_centre(cands, lane_width, side: int, edge_med: float) -> bool:
    """True when the mirrored lane puts the centre across the paint.

    A mirror claims the own-lane centre at ``edge +- width/2``; when a
    centre-paint candidate implies a different centre (under RHT it is
    ``paint - width/2``) and the mirror's centre lands on the oncoming
    side of that, the mirror is centring the car across the physical
    centre line (live 2026-09-19: mirror_right with the paint 1.88 m
    right of the car).
    """
    for c in cands:
        _is_centre = (str(getattr(c, "color", "")) == "yellow"
                      or str(getattr(c, "kind", "")) == "dashed")
        if not _is_centre:
            continue
        if not _has_paint_evidence(c):
            continue
        # ``edge_med`` arrives as ``_cand_side(best)`` - the NEAR-FIELD
        # median (<= LANE_SINGLE_NEAR_REQUIRE_M).  Comparing it against the
        # whole-line ``med_lat`` made a single CURVED line veto ITSELF: on
        # a bend the far arc swings the whole-line median more than 0.8 m
        # away from the near read, so the "skip the mirrored edge" test
        # stopped recognising the edge and the line was checked against
        # its own far half.  Reproduced: near -1.80 / whole-line -2.70 on
        # one yellow solid -> ``centre_contradiction(side=-1)``, no frame.
        # Both sides of this comparison must come from the same place.
        _m = _cand_side(c)
        if abs(_m) > 3.5:
            continue
        # skip the candidate that IS the mirrored edge
        if abs(_m - edge_med) <= 0.8:
            continue
        # The MIRRORED EDGE is ``edge_med``; ``_m`` is the independent
        # centre-paint candidate.  Using ``_m`` for both (pre-2026-12-02)
        # made this undecidable both ways: ``side < 0`` compared
        # ``_m + w/2 > _m - w/2 + 0.3``, true for EVERY right mirror
        # beside any other yellow/dashed paint, and ``side > 0``
        # compared ``_m - w/2 < _m - w/2 - 0.3``, never true - the left
        # guard was dead code.
        # A paint on the FAR side of the ego from the mirrored edge is
        # not this mirror's divider, so it cannot contradict it.  Live
        # shape (s37_live_r2 i=58): white edge at +0.71 on the left and a
        # 0.45-confidence yellow at -1.58 on the right - the yellow is a
        # separate (false) centre claim on the other side of the car, and
        # under the unified comparison below it vetoed a healthy left
        # mirror.  The offline validator pins the same shape ("yellow
        # right cannot shadow white left edge").
        # Only a paint on the mirrored side, or in the centre band, can be
        # the divider this mirror was supposed to stop at.  A paint
        # clearly on the OTHER side of the ego is a separate claim and is
        # skipped (it cannot veto).
        #
        # The two sides use different boundaries because their algebra
        # differs.  ``side < 0`` reduces ``c_mirror > c_paint + 0.3`` to
        # ``_m - edge_med < w - 0.3`` = 3.2 m, so admitting anything left
        # of the car would let a genuine divider at ``_m = +0.05`` be
        # killed by a lane merely 3.2 m wide - the right side keeps the
        # hard 0.0 line.  ``side > 0`` reduces to ``edge_med > _m + 0.3``
        # (width drops out), which is exactly "the left edge sits beyond
        # the divider", so the left side can safely widen its admitted
        # band to ``_centre_line_best``'s own centre band (``med >=
        # -0.25``).  Using 0.0 there made a paint drifting across lat 0
        # flip the veto on and off within centimetres.
        if side > 0 and _m < -0.25:
            continue
        if side < 0 and _m >= 0.0:
            continue
        c_mirror = (float(edge_med) - lane_width / 2.0 if side > 0
                    else float(edge_med) + lane_width / 2.0)
        c_paint = _m - lane_width / 2.0
        # ONE comparison for both sides.  ``c_mirror`` and ``c_paint`` are
        # both LANE-CENTRE coordinates, not line coordinates: ``lat`` is
        # +left, so under RHT the oncoming lane is the larger-latitude
        # region and "this mirror centres the car across the paint" is
        # ``c_mirror > c_paint`` no matter which edge produced the mirror.
        # The domain filter above and this comparison are BOTH required:
        # the comparison alone vetoed healthy mirrors against a paint on
        # the far side of the car (678 scanned geometries, plus the
        # offline validator's "yellow right cannot shadow white left
        # edge"); the domain filter alone would never veto anything.
        if c_mirror > c_paint + 0.3:
            return True
    return False


def _centre_line_best(axes, cands):
    """The centre-paint candidate that may define the own lane, or None.

    ``axes`` (two edges of one straddled line merged) and ``cands`` are
    both considered: the previous code iterated ONLY ``axes`` when the
    merge produced any axis, so a real, un-straddled yellow centre line
    in ``cands`` was skipped outright (``axes`` non-empty is the common
    case, not the exception).

    Among the eligible candidates the one with NEAR-FIELD evidence wins
    (``near_n`` > 0), then the higher ``conf``.  A far-only fragment
    (``start_s`` > ``LANE_ONE_NEAR_FAR_START_MAX_M``) needs an explicit
    confident solid/dashed kind - on the s37 shoulder the classic CV edge
    of the pavement came back as a 0.44-0.59 confidence yellow at
    ``start_s`` 10.4-11.6 m, and promoting that to ``paired=True`` dragged
    the car further onto the shoulder instead of back to the real line.
    """
    pool = list(axes) + list(cands)
    best = None
    best_key = None
    for c in pool:
        med = float(getattr(c, "med_lat", 99.0))
        _is_yellow = str(getattr(c, "color", "")) == "yellow"
        _is_dash = str(getattr(c, "kind", "")) == "dashed"
        # An AXIS is already the midpoint of two self-consistent edges of
        # ONE straddled line, so it carries no colour/kind of its own
        # (``_axis_candidates`` stamps kind=color="axis").  Requiring
        # yellow/dashed here skipped EVERY axis unconditionally, which
        # killed the whole ``axes`` half of this pool: the straddle case -
        # exactly when the merged axis is the only centre-paint evidence -
        # fell through to the mirror tail.
        _is_axis = str(getattr(c, "kind", "")) == "axis"
        # The centre line sits at or LEFT of the ego (med_lat >= -0.25):
        # a line 2 m to the right of the car is a lane edge, and taking it
        # as the divider fabricates a reference on the grass.
        if med < -0.25:
            continue
        if abs(med) > 1.2 and not (_is_yellow and abs(med) <= 2.5):
            continue
        if not (_is_axis or _is_yellow or _is_dash):
            continue
        proj = np.asarray(getattr(c, "proj", ()), dtype=float)
        if proj.ndim != 2 or len(proj) < 3:
            continue
        near_n = int(np.count_nonzero(proj[:, 0] <= LANE_SINGLE_NEAR_REQUIRE_M))
        conf = float(getattr(c, "conf", 0.0) or 0.0)
        if not _has_paint_evidence(c):
            continue
        key = (1 if near_n else 0, conf)
        if best_key is None or key > best_key:
            best, best_key = c, key
    return best


def _has_paint_evidence(c) -> bool:
    """Whether a centre-paint claim carries enough evidence to act on.

    Shared by ``_centre_line_best`` and the mirror contradiction guard so
    the two cannot disagree about what counts as paint.  A fragment with
    NO near-field point that starts beyond
    ``LANE_ONE_NEAR_FAR_START_MAX_M`` needs an explicit, confident kind -
    on the s37 shoulder the classic-CV edge of the pavement came back as
    a 0.44-0.59 confidence yellow at ``start_s`` 10.4-11.6 m, and acting
    on it dragged the car further onto the shoulder (and, inside the
    guard, vetoed the real mirror).
    """
    proj = np.asarray(getattr(c, "proj", ()), dtype=float)
    if proj.ndim != 2 or len(proj) < 3:
        return False
    if int(np.count_nonzero(proj[:, 0] <= LANE_SINGLE_NEAR_REQUIRE_M)) > 0:
        return True
    if float(proj[0, 0]) <= LANE_ONE_NEAR_FAR_START_MAX_M:
        return True
    kind = str(getattr(c, "kind", ""))
    return (kind in ("solid", "dashed")
            and float(getattr(c, "conf", 0.0) or 0.0) >= 0.70)


def _centre_line_own_lane(cand, pos, fwd, lane_width: float,
                          station_step: float = 1.5,
                          max_stations: int = 18) -> LaneFrame | None:
    """Single painted centre line (US yellow / double as one blob).

    Own lane sits ``lane_width/2`` to the RIGHT of the paint (RHT).
    A short but explicit centre-paint fragment is still useful: on the
    live east_coast start the visible dashed centre fragment was 2.1 m
    long, while the old 4.0 m floor rejected it and strict mode had no
    lane.  Keep the short relaxation limited to yellow/centre-paint
    candidates with a real solid/dashed kind and confidence >= 0.40;
    generic white/unknown fragments remain at the conservative floor.
    """
    if cand is None:
        return None
    _min_span = LANE_MIN_SPAN_M
    if (str(getattr(cand, "color", "")) == "yellow"
            and getattr(cand, "kind", None) in ("solid", "dashed")
            and float(getattr(cand, "conf", 0.0) or 0.0) >= 0.40):
        _min_span = 2.0
    if float(cand.span) < _min_span:
        return None
    if abs(float(cand.med_lat)) > 1.2:
        # A far yellow centre line can sit outside the near 1.2 m band
        # before the vehicle reaches the junction.  Its own-lane midpoint
        # remains close after the RHT half-lane shift, so allow only explicit
        # yellow paint in a wider 2.5 m band; white/unknown edges stay strict.
        if (str(getattr(cand, "color", "")) != "yellow"
                or abs(float(cand.med_lat)) > 2.5):
            return None
    proj = np.asarray(cand.proj, dtype=float)
    if proj.ndim != 2 or proj.shape[0] < 3:
        return None
    s0, s1 = float(proj[0, 0]), float(proj[-1, 0])
    n = int(max(3, min(max_stations, int((s1 - s0) / max(station_step, 0.1)) + 1)))
    stations = np.linspace(max(0.0, s0), s1, n)
    line_lat = _interp_lat(proj, stations)
    if not np.isfinite(line_lat).any():
        return None
    # lat +left; own-lane centre is half-lane to the right of the paint
    center_lat = line_lat - 0.5 * float(lane_width)
    center_lat = np.where(np.isfinite(center_lat), center_lat, np.nan)
    left_lat = line_lat
    center, left_pts, _right = _frame_from_stations(
        pos, fwd, stations, center_lat, left_lat, None)
    conf = min(0.75, 0.35 + 0.03 * float(cand.span)
               + 0.2 * min(1.0, float(cand.conf)))
    # Yellow centre paint is the authoritative own-lane cue on US maps;
    # allow a slightly higher cap so lane_frame_usable accepts short spans.
    if str(getattr(cand, "color", "")) == "yellow":
        conf = min(0.85, conf + 0.08)
    return LaneFrame(center=center, left=left_pts, right=None,
                     width=float(lane_width), confidence=conf,
                     span_m=float(cand.span), sources=("vision",),
                     paired=True, left_kind=cand.kind, right_kind=None,
                     # own lane to the RIGHT of the paint by a width
                     # prior: the left edge is measured, the right is not
                     inferred=True)


def _cand_summary(c: _LineCandidate) -> dict:
    near = c.proj[c.proj[:, 0] <= 6.0]
    return {
        "med_lat": round(float(c.med_lat), 2),
        "span": round(float(c.span), 1),
        "conf": round(float(c.conf), 2),
        "kind": c.kind,
        "color": c.color,
        "score": round(float(c.score), 3),
        "start_s": round(float(c.proj[0, 0]), 1),
        "near_n": int(len(near)),
        "near_med": (round(float(np.median(near[:, 1])), 2)
                     if len(near) else None),
    }


def pair_lane_markings(
    markings,
    pos,
    heading: float,
    fwd=None,
    lane_width: float = LANE_WIDTH_DEFAULT_M,
    min_span: float = LANE_MIN_SPAN_M,
    station_step: float = 1.5,
    max_stations: int = 18,
    debug: dict | None = None,
    research: "PairingResearchPolicy | None" = None,
    memory: dict | None = None,
) -> LaneFrame | None:
    """Pair detected markings into a lane frame and return its centre.

    Markings are projected into a car-relative frame whose forward axis
    follows ``fwd`` (or the vehicle heading) and whose lateral axis is
    positive to the left of travel.  The best marking on each side is
    chosen, resampled onto common longitudinal stations, and the centre
    is the midpoint of the two boundaries.  When only one side is
    visible the other side is mirrored at ``lane_width``.

    When both paired boundaries carry real world polylines the centre is
    matched by ROAD STATION in world space instead of by car-frame ``s``:
    on a bend the same car-frame forward distance sits at different road
    stations on the inner and outer arcs, so averaging car-frame lateral
    offsets builds a centre that drifts across the road.  Road-station
    matching keeps the centre on the bend (the ego lane centre).

    ``memory`` (optional, caller-owned dict) makes the mirror-side choice
    STICKY across frames.  Without it the fallback tries the right edge
    first every single frame, so as soon as the right line dips under the
    candidate threshold for one observation the reference jumps to a
    mirror of the left edge - about a lane width away - and back the next
    frame.  Measured live (s42 r3) the two modes alternated five times
    inside a few frames.  Keeping the previous side is only a PREFERENCE:
    if that side has no usable candidate this frame the other one is still
    tried, so this cannot force a mirror onto a boundary that is not
    there.
    """
    if not markings:
        return None
    pos = np.asarray(pos, dtype=float)[:2]
    fwd = _unit_fwd(pos, heading, fwd)
    cands = _collect_candidates(markings, pos, fwd, min_span, debug=debug)
    if not cands:
        if debug is not None:
            debug["mode"] = "none"
        return None
    axes = _axis_candidates(cands, station_step, max_stations,
                            debug=debug)
    if debug is not None:
        debug["cands"] = [_cand_summary(c) for c in cands]
        debug["axes"] = [_cand_summary(a) for a in axes]
    pair = _best_vision_pair(cands, axes, pos, fwd,
                             station_step, max_stations, debug=debug,
                             research=research)
    if pair is not None:
        l, r, stations, valid, width, center, span, avg_conf, _, geom = pair
        left_lat = _interp_lat(l.proj, stations)
        right_lat = _interp_lat(r.proj, stations)
        center_lat = 0.5 * (left_lat + right_lat)
        # A paired frame whose centre sits far from the car, or whose
        # width covers a whole road, is a wrong pairing: a near right
        # line was matched with a far left line / roadside edge.  Drop
        # the pair and let the single-boundary fallback use the near
        # right line instead.
        near = center_lat[stations <= LANE_SINGLE_NEAR_REQUIRE_M]
        near = near[np.isfinite(near)]
        near_center = (float(np.median(near)) if len(near) else 0.0)
        if (abs(near_center) > LANE_PAIR_NEAR_CENTER_MAX_M
                or width > LANE_VISION_PAIR_WIDTH_MAX_M):
            pair = None
    if pair is not None:
        l, r, stations, valid, width, center, span, avg_conf, _, geom = pair
        left_lat = _interp_lat(l.proj, stations)
        right_lat = _interp_lat(r.proj, stations)
        center_lat = 0.5 * (left_lat + right_lat)
        conf = (0.55 + 0.25 * min(1.0, span / 14.0)) \
            * (0.6 + 0.4 * min(1.0, avg_conf))
        conf = min(0.95, conf)
        left_near_n = int(np.sum(l.proj[:, 0] <= LANE_SINGLE_NEAR_REQUIRE_M))
        right_near_n = int(np.sum(r.proj[:, 0] <= LANE_SINGLE_NEAR_REQUIRE_M))
        if left_near_n < 2 and right_near_n < 2:
            conf = min(conf, LANE_FAR_CENTER_PAIR_CONF_MAX)
        if geom is not None:
            s_g, center_w, left_w, right_w, valid_g = geom
            keep = (valid_g & (s_g >= 0.0)
                    & np.isfinite(center_w).all(axis=1))
            center_pts = center_w[keep]
            left_pts = left_w[keep]
            right_pts = right_w[keep]
        else:
            center_pts, left_pts, right_pts = _frame_from_stations(
                pos, fwd, stations, center_lat, left_lat, right_lat)
        if debug is not None:
            debug["mode"] = "pair"
            if left_near_n < 2 and right_near_n < 2:
                debug["far_center_pair"] = True
            if geom is not None and len(center_pts):
                left_ax = np.array([-fwd[1], fwd[0]])
                debug["center0"] = round(float(
                    (center_pts[0] - pos) @ left_ax), 2)
            else:
                debug["center0"] = round(float(center_lat[0]), 2)
            debug["width"] = round(float(width), 2)
            debug["conf"] = round(float(conf), 2)
            debug["span"] = round(float(span), 1)
            debug["left_med"] = round(float(l.med_lat), 2)
            debug["right_med"] = round(float(r.med_lat), 2)
        return LaneFrame(center=center_pts, left=left_pts, right=right_pts,
                         width=width, confidence=conf, span_m=span,
                         sources=("vision",), paired=True,
                         left_kind=l.kind, right_kind=r.kind)

    # No lane-like pair (one side missing, a whole road wide, or the
    # candidate edges are the same painted line): mirror one side.
    # Under right-hand traffic the painted right line is the stronger
    # boundary, so try it first; a short left blob must not shadow a
    # longer, trusted right line.
    # US centre paint (yellow / double) near the ego is enough to define
    # the own lane as half-lane to the RIGHT — do this BEFORE the
    # unpaired single-edge mirror so strict sensor mode can lead.
    if not axes:
        axes = _axis_candidates(cands, station_step, max_stations)
    _best = _centre_line_best(axes, cands)
    if _best is not None:
        cfr = _centre_line_own_lane(
            _best, pos, fwd, lane_width, station_step, max_stations)
        if cfr is not None:
            if debug is not None:
                debug["mode"] = "centre_line_own_lane"
                debug["paired"] = True
            return cfr
    # A single far yellow centre line can define the RHT own lane, but only
    # on the positive/left side; a near right yellow line is not a centre
    # line and must stay on the protected mirror path.  An explicit DASHED
    # candidate in the centre band counts too - live evidence 2026-09-19:
    # the centre dash sat at med_lat ~0.0 (the car ON the paint) and, read
    # as white, fell through to a right-edge mirror that "centred" the car
    # in an imagined lane while it drove the wrong side of the paint.
    left_best = _best_single_boundary(cands, 1)
    right_best = _best_single_boundary(cands, -1)
    if left_best is None and right_best is None:
        return None

    # Right edge first by default (RHT: the painted right line is the
    # stronger boundary), but reuse the side chosen last frame when it is
    # still available - see the ``memory`` note in the docstring.
    #
    # The order is built from ``held`` explicitly.  The previous code kept
    # the default order and called ``order.reverse()`` whenever the held
    # side was available, which is only right for ``held == 1``: with
    # ``held == -1`` (the default side) it put the LEFT edge first, so a
    # left line that became visible took over and the memory never returned
    # to the right.
    held = None if memory is None else memory.get("mirror_side")
    if held == 1 and left_best is not None:
        order = [(left_best, 1), (right_best, -1)]
    else:
        order = [(right_best, -1), (left_best, 1)]
    if held in (-1, 1) and (left_best if held > 0 else right_best) is not None:
        if debug is not None:
            debug["mirror_sticky"] = int(held)
    for best, side in order:
        if best is None:
            continue
        if _mirror_contradicts_centre(cands, lane_width, side, _cand_side(best)):
            if debug is not None:
                debug["mirror_reject"] = (
                    f"centre_contradiction(side={side})")
            continue
        frame = _single_mirror_frame(
            best, side, pos, fwd, lane_width, station_step,
            max_stations, debug)
        if frame is not None:
            if memory is not None:
                memory["mirror_side"] = int(side)
            return frame
    if debug is not None:
        # ``mode`` staying None here was indistinguishable from "the frame
        # build never ran" and cost hours of s37 triage (48 stopped r2
        # frames read as "no candidates" when the candidate list was full).
        debug["mode"] = "none_unpaired"
    return None

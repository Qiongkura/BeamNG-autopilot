"""Lane tracking constants."""

from __future__ import annotations

import os

LANE_WIDTH_DEFAULT_M = 3.5
LANE_WIDTH_MIN_M = 2.2
LANE_PAIR_WIDTH_MIN_M = 1.5
LANE_WIDTH_MAX_M = 6.5
LANE_VISION_PAIR_WIDTH_MAX_M = 6.5
LANE_FUSION_WIDTH_MAX_M = 6.5
LANE_MIN_SPAN_M = 4.0
LANE_BOUNDARY_SPAN_M = 1.5
LANE_PAIR_OVERLAP_M = 1.5
# 世界系配对宽度取近场的上限（米）。远场回投误差随距离放大：试车场
# 40m 实线在 s>25m 的宽度读到 5.1-6.7m（GT 3.8m），全线中位数被带偏。
# 10m 仍属"车旁"，且保证有 >=3 个站点可算中位数（2026-11-05 实测）。
LANE_PAIR_WIDTH_NEAR_M = 10.0
# Two road edges should be locally parallel in the fixed camera view and
# may only meet at a far vanishing point.  A pair whose fitted rays meet
# in front of the car is a near crossing (wrong edge/roadside combination),
# not a lane.  The constraint is perception-only: no map geometry.
LANE_PAIR_MIN_CONVERGENCE_M = 12.0
LANE_PAIR_MAX_LOCAL_ANGLE_DEG = 25.0
LANE_FRAME_MIN_SPAN_M = 3.0
# A short two-sided US paint pair is trusted only when both boundaries have
# explicit solid/dashed kinds and the confidence gate passes.
LANE_SHORT_PAIRED_SPAN_M = 1.5
# A single visible US centre stripe is a real own-lane authority: the
# missing right boundary is inferred by the RHT lane-width contract, but
# the paint itself is physical.  Live east_coast frames expose only about
# 2.1-2.6 m of dashed centre paint before the camera/curve changes; the
# generic 4 m floor rejected it and strict mode stopped despite a marked
# lane.
LANE_CENTER_PAINT_MIN_SPAN_M = 2.0
# How long a vision pair / vision+LiDAR overlap must be before it may
# replace the nav route as the driving centre.  Deliberately strict even
# for a two-sided painted pair: a 3.2 m pair can have its centre metres
# off the route while every point is "near" the car, which dragged the
# car sideways in runs 42/47/52 (lane-guard checks in
# m5_offline_validate.py).  Measured over 654 shadow frames this rejects
# almost every vision pair on the 2026-09-07 town runs - that is the
# intended behaviour; the fix is a longer detected line, not a lower floor.
LANE_PAIRED_VISION_MIN_SPAN_M = 6.0
LANE_EDGE_MAX_M = 5.0
LANE_SINGLE_MIRROR_MAX_M = 3.5
LANE_SINGLE_LIDAR_CENTER_MAX_M = 0.35
LANE_SINGLE_NEAR_MAX_M = 4.0
LANE_SINGLE_NEAR_REQUIRE_M = 6.0
# Minimum extent the RAW near-field projection must already cover before
# the station grid is refined inside it.  A vertex that merely clips the
# 6 m boundary is not near-field evidence, so the refinement may reproduce
# a real reading but never manufacture one.
LANE_NEAR_STATION_MIN_EXTENT_M = 0.5
# Resolution of the near-field station grid.  The far-field grid spreads
# ``max_stations`` over the whole span (2.06 m on a 35 m edge), which is
# coarser than any near-field reader's window, so the near band keeps its
# own step rather than inheriting the far one.
LANE_NEAR_STATION_STEP_M = 0.5
LANE_SINGLE_MED_MIN_M = 0.08
LANE_SINGLE_RIGHT_EDGE_MIN_M = 0.4
LANE_RIDING_LINE_MAX_M = 0.6
# How far ahead a right line may START and still be mirrored as the lane
# edge, when no two-sided pair exists.
#
# A 2026-09-11 attempt widened this from 3.0 to 8.0 m, because the town
# right line starts a median 3.76 m ahead and the old window rejected all
# 410 unpaired right-edge frames (len(near)==0: not one point beside the
# car).  That measurement was correct about WHERE frames are lost, and it
# was reverted the same hour because losing them is protective: under the
# required in-lane constraint (centre within 1.2 m of the ego-lane centre)
# accepting more single-edge frames raises availability from 81.1% to
# 82.2% while the share of laterally-correct centres stays at ~11% - a
# single-edge mirror infers the centre from an assumed width, so the fusion
# guards are the lateral-correctness layer, not a redundant second owner
# (docs/HANDOFF_20260911.md, commit 3272db9).
#
# The lever is the two-sided PAIRED rate (26.2% offline), where the centre
# is the midpoint of two real boundaries and no width assumption is
# involved - i.e. detection/segmentation, not this window.
LANE_RIGHT_MIRROR_NEAR_M = 3.0
LANE_ONE_NEAR_FAR_START_MAX_M = 8.0
LANE_PAIR_NEAR_MAX_M = 5.5
LANE_PAIR_CENTER_MAX_M = 1.75
LANE_PAIR_NEAR_CENTER_MAX_M = 1.75
LANE_OFF_CENTER_WIDTH_MAX_M = 5.8
AXIS_MERGE_MAX_M = 0.9
LANE_PAIR_CENTER_PREFER_M = 0.7
LANE_MIN_CONF = 0.30
VISION_TRUST_CONF = 0.40
LANE_FUSION_AGREE_MAX_M = 1.5
LANE_FUSION_CENTER_CONT_MAX_M = 0.6
LANE_FUSION_PAIRED_CONF_MAX = 0.62
FUSION_WALL_SAFE_MARGIN_M = 0.45
LANE_VISION_MIRROR_CENTER_MAX_M = 1.0
LANE_VISION_RIGHT_MIRROR_CENTER_MAX_M = 1.75
LANE_VISION_RIGHT_MIRROR_CONF_MAX = 0.45
LANE_FAR_MIRROR_CONF_MAX = 0.42
# --- trusted thin single edge (stage 33) ------------------------------------
# A ``thin`` skeleton is usually the outline of a dark pavement patch, not
# paint, which is why the fusion single-edge branch whitelists only
# ``solid``/``dashed``.  A LONG and CONFIDENT thin line is the exception: on
# s32 live run r2 a 39.9 m thin line at confidence 0.64 sat beside the car
# for 38 consecutive frames while fusion picked an unpaired LiDAR corridor
# instead, and strict reference selection - which WOULD have accepted that
# thin edge - never saw it because the fused frame carried no ``vision``
# source.  The car was published as perception-unavailable for 38 frames
# with a real painted boundary in view.
#
# The bars are deliberately set above "any thin frame" and below the
# measured r2 shape (span 39.9 m, conf 0.64), so a short or marginal
# skeleton still loses to the LiDAR corridor as before.  The 2026-09-11
# measurement that put a single-edge right mirror's lateral-correct share
# at ~11% was taken over TOWN frames, where the visible line starts a
# median 3.76 m ahead and spans a few metres - exactly what these floors
# keep rejecting.
LANE_THIN_TRUST_MIN_SPAN_M = 10.0
LANE_THIN_TRUST_MIN_CONF = 0.45
LANE_FAR_CENTER_PAIR_CONF_MAX = 0.52
LANE_FAR_CENTER_PAIR_MIN_WIDTH_M = 4.5
LANE_FAR_START_MAX_M = 22.0
LANE_FUSION_HOLD_FRAMES = 3
LANE_FUSION_PAIRED_HOLD_FRAMES = 4
# 检测间隙容忍：跨地图（US 标线）实测配对间隙达 5-17 帧（east_coast
# junction 实车 2026-09-13），4 帧的默认值罩不住 → sensor/P 闪烁。
# env 覆盖供实车 A/B，不设维持原口径。
LANE_FUSION_HOLD_NONE_FRAMES = int(
    os.environ.get("BEAMNG_LANE_HOLD_NONE_FRAMES", "4"))
# 中心漆"延长保持 / 前推"要求车确实在动（m/s）。这条延长的理由是车沿刚测到的
# 车道继续前进；车停住时把旧帧按 1.0 m/s 继续前推就是凭空生成从未测量过的
# 车道，还会把 6 帧滑行窗口在静止中耗光。实测：state["speed"] 全代码库无人
# 写入，恒定回退 1.0 m/s，停车帧也每帧推 0.15 m。
CENTRE_HOLD_MIN_SPEED_MPS = float(
    os.environ.get("BEAMNG_CENTRE_HOLD_MIN_SPEED", "0.30"))
MARKING_ALIGNMENT_MIN = 0.65
# --- boundary longitudinal continuity (stage 31) ---------------------------
# A paired lane is only as good as its WORST boundary.  The 2026-11-30/12-01
# stage-30 live runs exposed a right boundary that is not a continuous line:
# its car-frame lateral offset jumps 1.5-1.8 m between vertices 0.2-1.9 m
# apart, while the left boundary beside it is smooth.  The pair still passed
# every existing gate (a 1.5-6.5 m width, a long span, and a one-line fit
# that cannot see vertex-to-vertex jitter), so its midpoint - the published
# lane reference - inherited the sawtooth and sat 0.95 m left of where the
# healthy single-side read put it.  The controller chased it and the car
# stopped.
#
# Measured over the three s30 runs (158 telemetry frames; the independent
# quality label is ref_lat, and only frames whose probe carried a real right
# boundary are counted):
#
#   group                    side   n    p50    p90    max
#   healthy |ref_lat|<=0.25   R      6  0.135  0.182  0.223
#   bad     ref_lat<=-0.8     R     23  0.773  2.112  2.113
#   healthy |ref_lat|<=0.25   L      4  0.219  0.234  0.239
#   bad     ref_lat<=-0.8     L     20  0.053  0.123  0.141
#
# The metric is the MEDIAN of |dlat/ds| over segments at least
# LANE_BOUNDARY_JAG_MIN_DS_M long, measured only within
# LANE_BOUNDARY_JAG_WINDOW_M of the ego.  A median (not a max) keeps pixel
# quantisation on unevenly spaced vertices from dominating; the ds floor
# stops a 0.05 m segment from dividing a sub-pixel wobble into a huge slope;
# the 12 m window keeps the far arc of a tight bend - which legitimately
# sweeps sideways in the car frame - out of the statistic.
#
# Only the RIGHT boundary is gated.  The left boundary reads LOWER on the
# bad frames (0.053 vs 0.219), so a symmetric gate would reject exactly the
# healthy side and keep the broken one.
LANE_BOUNDARY_MAX_JAGGEDNESS = 0.45
LANE_BOUNDARY_JAG_WINDOW_M = 12.0
LANE_BOUNDARY_JAG_MIN_DS_M = 0.25
LIDAR_MAX_DIST_M = 24.0
LIDAR_STATION_M = 1.5
LIDAR_MAX_LAT_M = 6.0
LIDAR_EDGE_MIN_M = 0.5
TRACK_MAX_DIST_M = 20.0
TRACK_STATION_M = 1.5
TRACK_JUMP_MAX_M = 1.2
TRACK_REJECT_MATCH_M = 0.6
TRACK_REJECT_WINDOW_S = 2.5
TRACK_STALE_S = 3.0
TRACK_STALE_M = 10.0

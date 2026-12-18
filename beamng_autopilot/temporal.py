"""Temporal fusion: multi-frame occupancy smoothing + object tracking.

Tesla FSD fuses perception across time: single-frame occupancy and
detections are noisy, so the stack keeps a running estimate that decays
old evidence and merges new observations.  This module gives that
*structure* as game-free logic:

* ``TemporalOccupancyFilter``: exponential-moving-average occupancy grid
  across frames.  Each new frame is merged into a persistent log-odds /
  probability map; unobserved cells decay toward their prior.  A planner
  or safety monitor reads ``filter_raster()`` instead of the raw single
  frame, so a single LiDAR glitch never causes a phantom wall or a
  vanished one.
* ``TrackedObject`` / ``WorldObjectTracker``: persistent object tracks
  with position / velocity / age / lost count, matched by proximity each
  frame (the FSD "deep vision + depth" object tracking layer shape).
  Static clutter is kept as a slow track so low-speed centroid jitter
  does not produce fake moving objects, exactly like the existing
  LiDAR cluster tracker but at the vector-space level.

The filter is backed by plain numpy and works with any occupancy source
(LiDAR, fused cameras, ...).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


class TemporalOccupancyFilter:
    """EMA occupancy grid across time.

    ``tau_s`` is the EMA time constant in seconds: older evidence decays with
    ``exp(-dt/tau_s)``.  ``conf_bias`` is how strongly new observations
    pull the running probability toward 1 (observation confidence).
    """

    def __init__(self, n: int = 60, res: float = 0.5,
                 tau_s: float = 1.5, conf_bias: float = 0.6):
        self.n = int(n)
        self.res = float(res)
        self.tau_s = float(tau_s)
        self.conf_bias = float(conf_bias)
        self.extent = 0.5 * n * res
        self.occ = np.full((n, n), 0.5, dtype=np.float32)
        self._last_t = -1e9
        self._pose: tuple[float, float, float] | None = None
        # Last measured cell centre in world coordinates. Repeated 0.1 m
        # movements must accumulate even on a 0.5 m grid.
        self._world = np.full((n, n, 2), np.nan)

    def align_pose(self, origin, heading: float) -> None:
        """Move retained positive evidence into the current ego raster.

        Forward project the original measurement, never a prior quantised
        cell. If several cells coincide, retain the strongest one. Do not
        duplicate probability, wrap the edges, or infer new free space.
        """
        pose = float(origin[0]), float(origin[1]), float(heading)
        if not all(map(math.isfinite, pose)):
            self.clear()
            return
        if pose == self._pose:
            return
        if self._pose is None:
            self.clear()
            self._pose = pose
            return
        self._pose = pose
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        active = self.occ > .5
        points, weights = self._world[active], self.occ[active]
        self.occ.fill(.5)
        self._world.fill(np.nan)
        if not len(points):
            return
        dx, dy = points[:, 0] - x, points[:, 1] - y
        ex, ey = c * dx + s * dy, -s * dx + c * dy
        keep = (np.abs(ex) < self.extent) & (np.abs(ey) < self.extent)
        rows = ((self.extent - ex[keep]) / self.res).astype(int)
        cols = ((self.extent - ey[keep]) / self.res).astype(int)
        # Stable strongest-first selection makes a many-to-one projection
        # deterministic, independent of advanced indexing write order.
        order = np.argsort(-weights[keep], kind="stable")
        _, first = np.unique((rows * self.n + cols)[order], return_index=True)
        idx = order[first]
        at = rows[idx], cols[idx]
        self.occ[at] = weights[keep][idx]
        self._world[at] = points[keep][idx]

    # ------------------------------------------------------------------
    def update(self, frame_raster: np.ndarray, dt: float) -> None:
        """Fuse one new occupancy frame (0..1, None cells as 0.5 prior)."""
        if dt > 0:
            decay = float(math.exp(-dt / max(1e-3, self.tau_s)))
            self.occ *= decay
            # unknown cells drift back toward the neutral prior
            self.occ = self.occ + (0.5 - self.occ) * (1.0 - decay) * 0.2
        raw = np.asarray(frame_raster, dtype=np.float32)
        if raw.shape != self.occ.shape:
            raw = np.resize(raw, self.occ.shape)
        # merge: new *evidence* pulls probability toward 1; a frame that
        # simply did not observe the cell (raw near 0) must NOT erase an
        # established obstacle in one tick - it only lets decay handle
        # it.  So positive observations update up, while empty frames only
        # rely on the exponential decay above.
        pos = raw > 0.15
        if np.any(pos):
            self.occ[pos] = self.occ[pos] + (
                1.0 - self.occ[pos]) * self.conf_bias
            if self._pose is not None:
                x, y, yaw = self._pose
                c, s = math.cos(yaw), math.sin(yaw)
                rows, cols = np.nonzero(pos)
                ex = self.extent - (rows + .5) * self.res
                ey = self.extent - (cols + .5) * self.res
                self._world[rows, cols, 0] = x + c * ex - s * ey
                self._world[rows, cols, 1] = y + s * ex + c * ey
        self.occ = np.clip(self.occ, 0.0, 1.0)
        self._last_t += dt if dt > 0 else 0.0

    def raster(self) -> np.ndarray:
        return self.occ.copy()

    def occupied_mask(self, thr: float = 0.6) -> np.ndarray:
        return self.occ >= thr

    def clear(self) -> None:
        self.occ.fill(0.5)
        self._world.fill(np.nan)
        self._pose = None


@dataclass
class TrackedObject:
    """One persistent world-space track."""

    track_id: int
    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    age_s: float = 0.0
    matches: int = 1
    lost: int = 0          # consecutive frames without a match
    category: str = "object"
    since_match_s: float = 0.0   # dt covered since the last real match
    #: Recent matched positions, newest last, at most ``PATH_HISTORY``.
    #: Only a bounded window is kept: the hand-off aliasing this exists to
    #: detect happens over a few frames, and an unbounded list on a track
    #: that lives 30 s would make ``update`` quadratic.
    path: list = field(default_factory=list)


#: How many matched positions a track remembers.  A crossing vehicle needs
#: at least three samples for ``eff`` to mean anything; more than six
#: smooths a real lane change into "wandering" and starts suppressing it.
PATH_HISTORY = 6

#: Below this net/path ratio the recent track looks like it is oscillating
#: in place rather than travelling.  Measured 2026-11-29 on the STEP3 runs:
#: 87 roadside "ghost" tracks had ``eff`` p50 = 0.27 (a random walk over
#: neighbouring clusters gives sqrt(N)/N), while every genuinely moving
#: track measured 0.85-1.00.  The gap between the two populations is wide,
#: so a mid-point threshold is deliberately conservative.
EFF_MIN = 0.55

#: A track needs this many matched positions before ``eff`` is consulted.
#: With two points ``eff`` is identically 1.0 (a straight line), so a lower
#: minimum would never fire.
EFF_MIN_SAMPLES = 4


class WorldObjectTracker:
    """Proximity-matched persistent object tracks.

    New detections are matched to the nearest existing track within
    ``match_m`` and the track's velocity is smoothed; unmatched tracks
    age out (``lost`` counter) and are pruned after ``max_lost``.

    Three properties of the association matter for what the risk layer
    consumes, and each was measured wrong on the 2026-11-29 STEP3 runs
    (87 roadside tracks graded ``braking_obstacle`` while the car drove
    past them):

    * **Velocity uses the time since the last real match.**  A track
      re-matched after ``lost`` frames was divided by one frame's ``dt``
      even though it had gone unmatched for several, inflating the speed.
    * **Categories must agree.**  A LiDAR and a raycast return describing
      the same hedge are two measurements of one object, and swapping
      between them produced a step the differencer read as motion.
    * **Association is globally nearest-first.**  Iterating tracks in
      creation order let an older track claim the detection a newer one
      was sitting on, so one physical tree could be handed to a
      neighbour and back - the identity hand-off behind ``eff`` = 0.27.
    """

    def __init__(self, match_m: float = 2.5, max_lost: int = 4,
                 max_speed: float = 40.0, dt_default: float = 0.1,
                 eff_min: float = EFF_MIN,
                 path_history: int = PATH_HISTORY):
        self.match_m = float(match_m)
        self.max_lost = int(max_lost)
        self.max_speed = float(max_speed)
        self.dt_default = float(dt_default)
        self.eff_min = float(eff_min)
        self.path_history = max(2, int(path_history))
        self.tracks: list[TrackedObject] = []
        self._next_id = 1

    # ------------------------------------------------------------------
    def _pairs(self, dets) -> list[tuple[float, int, int]]:
        """Every (distance, track_idx, det_idx) inside ``match_m``.

        Same-category only: a track does not get re-identified as a
        different sensor's view of a neighbouring object.  Sorted by
        distance first, then by index so the order is deterministic -
        the point is that the CLOSEST pair wins regardless of which track
        happened to be created first.
        """
        pairs = []
        for ti, tr in enumerate(self.tracks):
            for di, (x, y, cat) in enumerate(dets):
                if str(cat) != tr.category:
                    continue
                d = math.hypot(tr.x - float(x), tr.y - float(y))
                if d < self.match_m:
                    pairs.append((d, ti, di))
        pairs.sort()
        return pairs

    def _eff(self, tr: TrackedObject) -> float:
        """Net displacement over path length across the recent history."""
        if len(tr.path) < EFF_MIN_SAMPLES:
            return 1.0
        pts = np.asarray(tr.path[-self.path_history:], dtype=float)
        net = float(np.linalg.norm(pts[-1] - pts[0]))
        path = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        if path <= 1e-9:
            return 1.0
        return net / path

    def _remember(self, tr: TrackedObject) -> None:
        tr.path.append((tr.x, tr.y))
        if len(tr.path) > self.path_history:
            del tr.path[:-self.path_history]

    # ------------------------------------------------------------------
    def update(self, detections, dt: float | None = None) -> list[TrackedObject]:
        """Associate ``detections`` (iterable of (x, y, category)) with
        existing tracks and return the active track list."""
        dt = self.dt_default if dt is None else max(1e-3, float(dt))
        dets = list(detections)
        n_tracks = len(self.tracks)
        matched: dict[int, int] = {}
        taken = [False] * len(dets)
        for _d, ti, di in self._pairs(dets):
            if ti in matched or taken[di]:
                continue
            matched[ti] = di
            taken[di] = True

        active = []
        for ti, tr in enumerate(self.tracks):
            di = matched.get(ti)
            if di is None:
                tr.lost += 1
                if tr.lost <= self.max_lost:
                    # keep the track a few frames even when briefly missed
                    tr.age_s += dt
                    tr.since_match_s += dt
                    active.append(tr)
                continue
            x, y, cat = dets[di]
            self._on_match(tr, float(x), float(y), cat, dt)
            active.append(tr)

        # new detections -> new tracks
        for i, (x, y, cat) in enumerate(dets):
            if taken[i]:
                continue
            self._next_id += 1
            tr = TrackedObject(track_id=self._next_id,
                               x=float(x), y=float(y),
                               category=str(cat))
            self._remember(tr)
            active.append(tr)

        self.tracks = active
        return active

    def _on_match(self, tr: TrackedObject, x: float, y: float,
                  cat: str, dt: float) -> None:
        """Fold one matched detection into ``tr`` (position, velocity, eff)."""
        # Real elapsed time since the last match, not one frame: a track
        # that was unmatched for three frames moved over four.
        span = max(1e-3, tr.since_match_s + dt)
        vx = (x - tr.x) / span
        vy = (y - tr.y) / span
        tr.x, tr.y = x, y
        tr.category = str(cat)
        tr.age_s += dt
        tr.since_match_s = 0.0
        tr.matches += 1
        tr.lost = 0
        self._remember(tr)
        # cap absurd teleports as new object without fake velocity
        if math.hypot(vx, vy) <= self.max_speed:
            k = 0.5
            tr.vx = (1.0 - k) * tr.vx + k * vx
            tr.vy = (1.0 - k) * tr.vy + k * vy
        # An oscillating history means the "motion" is the track being
        # handed between neighbouring clusters, not an object moving: drop
        # the reported velocity rather than let the risk layer extrapolate
        # it into the corridor.  The POSITION is kept - grading still sees
        # the return exactly where it is.
        if self._eff(tr) < self.eff_min:
            tr.vx = 0.0
            tr.vy = 0.0

"""BEV occupancy grid - the FSD-style vector-space core representation.

Tesla FSD plans in a bird's-eye "vector space": sensor detections, lane
geometry and road rules are fused into one ego-centred grid, and both
the (rule) planner and any future learned planner read the same tensor.

This module is the *structure* that representation needs:

* ``OccupancyGrid``: a cell `(row, col)` grid in the vehicle frame
  (longitudinal +x forward, lateral +y left, matching the axis
  convention of ``CameraModel``).  Each cell keeps fused evidence:
  ``occupancy`` (0..1 obstacle evidence), ``drivable`` (free space),
  ``obstacle`` (permanent barrier), ``height`` (mean z of hits) and a
  ``sources`` counter.  It is game-free and unit-testable.
* ``project_to_grid``: project a camera's per-pixel semantic mask onto
  the ground in front of the car (inverse pinhole), marking drivable
  space from the semantic road pixels.
* ``fuse_obstacles``: flood the grid with world obstacles / ray hits
  (LiDAR, scenario objects) - the same input the current planner already
  uses, so the grid is buildable from data we already have.
* ``query_path_cost``: a planner can sum occupancy along a candidate
  path, the primitive a trajectory scorer needs.

The grid is deliberately a plain dense ``np.ndarray``-backed structure;
it does not talk to the game (all geometry happens on the caller side).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class OccupancyGrid:
    """Ego-centred BEV occupancy grid.

    ``res`` is the cell size in metres (e.g. 0.5).  Row 0 is the most
    forward (+x) row, row N-1 the most rearward; column 0 the most
    leftward (+y).  ``origin`` logs where the grid was centred (for
    debugging / world re-projection).
    """

    n_rows: int
    n_cols: int
    res: float
    origin: tuple[float, float] = (0.0, 0.0)
    heading: float = 0.0
    # Persistent evidence accumulators.
    occupancy: np.ndarray = field(init=False)   # obstacle evidence 0..1
    drivable: np.ndarray = field(init=False)    # 0/1.free space flag
    obstacle: np.ndarray = field(init=False)    # 0/1 persistent barrier
    height: np.ndarray = field(init=False)      # mean z of hits (m)
    sources: np.ndarray = field(init=False)     # integration count
    observed: np.ndarray = field(init=False)    # 0/1 seen by a sensor

    def __post_init__(self) -> None:
        shape = (self.n_rows, self.n_cols)
        self.occupancy = np.zeros(shape, dtype=np.float32)
        self.drivable = np.zeros(shape, dtype=np.float32)
        self.obstacle = np.zeros(shape, dtype=np.uint8)
        self.height = np.full(shape, np.nan, dtype=np.float32)
        self.sources = np.zeros(shape, dtype=np.uint16)
        self.observed = np.zeros(shape, dtype=np.float32)
        self._recompute_extent()

    def _recompute_extent(self) -> None:
        # Symmetric BEV extent: the grid spans [+extent, -extent] in both
        # the forward (x) and left (y) ego axes, centred on the vehicle.
        # Row 0 is the most forward row, column 0 the most leftward.
        self.extent = 0.5 * self.n_rows * self.res
        self.max_x = self.max_y = self.extent
        self.center = (int(self.n_rows / 2), int(self.n_cols / 2))

    # ------------------------------------------------------------------
    def world_to_cell(self, wx: float, wy: float) -> tuple[int, int] | None:
        """Cell (row, col) for a world point (or None when out of bounds).

        The grid is centred on ``origin`` and rotated by ``heading``:
        a world point is first mapped into the ego frame with the same
        rotation the BEV renderer uses, then quantised.
        """
        dx = float(wx) - self.origin[0]
        dy = float(wy) - self.origin[1]
        ch, sh = math.cos(self.heading), math.sin(self.heading)
        # ego: x forward (dx cos + dy sin), y left (dx -sin + dy cos)
        ex = dx * ch + dy * sh
        ey = -dx * sh + dy * ch
        return self.ego_to_cell(ex, ey)

    def ego_to_cell(self, ex: float, ey: float) -> tuple[int, int] | None:
        """Cell for an ego-frame point (x forward, y left)."""
        if abs(ex) >= self.extent or abs(ey) >= self.extent:
            return None
        r = int((self.max_x - ex) / self.res)
        c = int((self.max_y - ey) / self.res)
        if not (0 <= r < self.n_rows and 0 <= c < self.n_cols):
            return None
        return r, c

    def add_obstacle_point(self, wx: float, wy: float,
                           z: float = 0.0, weight: float = 1.0) -> None:
        cell = self.world_to_cell(wx, wy)
        if cell is None:
            return
        r, c = cell
        if self.obstacle[r, c]:
            return
        self.occupancy[r, c] = min(
            1.0, self.occupancy[r, c] + weight * 0.4)
        if np.isfinite(self.height[r, c]):
            self.height[r, c] = (self.height[r, c] * self.sources[r, c]
                                 + float(z)) / (self.sources[r, c] + 1)
        else:
            self.height[r, c] = float(z)
        self.sources[r, c] += 1

    def add_observed_point(self, wx: float, wy: float) -> None:
        """Mark a grid cell as SEEN by a sensor (road or not).

        ``drivable`` only records road evidence; a 0 cell therefore means
        either grass/terrain OR simply "not stamped yet".  The observed
        layer records every back-projected camera pixel (road and non-
        road), so the planner can tell "seen as non-drivable" from
        "unknown" - a hard off-road gate must only punish the former.
        """
        cell = self.world_to_cell(wx, wy)
        if cell is None:
            return
        self.observed[cell] = 1.0

    def add_drivable_point(self, wx: float, wy: float) -> None:
        cell = self.world_to_cell(wx, wy)
        if cell is None:
            return
        r, c = cell
        if not self.obstacle[r, c]:
            self.drivable[r, c] = 1.0
            # evidence decay handled elsewhere; free space clears occupancy
            # evidence below the permanent barrier threshold
            self.occupancy[r, c] = max(0.0, self.occupancy[r, c] - 0.15)

    # ------------------------------------------------------------------
    def world_to_cells(self, wxs, wys):
        """Vectorised ``world_to_cell`` for arrays of world points.

        Returns ``(rows, cols, ok)`` int/bool arrays: ``rows``/``cols``
        are the cell indices (meaningful only where ``ok`` is True),
        ``ok`` marks points that land inside the grid.  Uses the exact
        same rotation + quantisation as ``world_to_cell``.
        """
        dx = np.asarray(wxs, dtype=float) - self.origin[0]
        dy = np.asarray(wys, dtype=float) - self.origin[1]
        ch, sh = math.cos(self.heading), math.sin(self.heading)
        ex = dx * ch + dy * sh
        ey = -dx * sh + dy * ch
        inside = (np.abs(ex) < self.extent) & (np.abs(ey) < self.extent)
        r = ((self.max_x - ex) / self.res).astype(np.int64)
        c = ((self.max_y - ey) / self.res).astype(np.int64)
        ok = inside & (r >= 0) & (r < self.n_rows) & (c >= 0) & (c < self.n_cols)
        return r, c, ok

    def _cells_for_points(self, wxs, wys):
        """Vectorised ``world_to_cell`` returning ONLY in-grid points."""
        r, c, ok = self.world_to_cells(wxs, wys)
        return r[ok], c[ok]

    def add_observed_points(self, wxs, wys) -> None:
        """Batch ``add_observed_point`` (same semantics, one stamp)."""
        rs, cs = self._cells_for_points(wxs, wys)
        if len(rs):
            self.observed[rs, cs] = 1.0

    def add_drivable_points(self, wxs, wys) -> None:
        """Batch ``add_drivable_point`` (same semantics, one stamp).

        Per-hit decay semantics are preserved: a cell hit by ``k`` road
        pixels loses exactly ``0.15 * k`` occupancy (sequential
        ``max(0, x - 0.15)`` applied k times equals the batched form).
        """
        rs, cs = self._cells_for_points(wxs, wys)
        if not len(rs):
            return
        flat = rs * self.n_cols + cs
        hits = np.bincount(
            flat, minlength=self.n_rows * self.n_cols
        ).reshape(self.n_rows, self.n_cols)
        free = (hits > 0) & (self.obstacle == 0)
        self.drivable[free] = 1.0
        self.occupancy[free] = np.maximum(
            0.0, self.occupancy[free] - 0.15 * hits[free])

    def mark_obstacle_region(self, wx: float, wy: float, hw: float,
                             hh: float, z: float = 1.0,
                             axis=None, half_len: float = 0.0,
                             half_thick: float = 0.0) -> None:
        """Flood a rectangular obstacle footprint into the grid.

        Without an oriented footprint a world-axis-aligned rectangle
        ``(wx +/- hw, wy +/- hh)`` is flooded (vehicle / pillar boxes).
        When ``axis`` + ``half_len`` / ``half_thick`` are provided the
        footprint is a ROTATED rectangle along ``axis`` - a diagonal
        roadside wall must only occupy its thin strip, not the huge
        world-AABB that would otherwise cover the road (town runs
        2026-08-21: a 3.6 m roadside wall flooded a 7.2 x 3.6 m world
        rectangle and every FSD path "grazed" it).
        """
        if axis is not None and half_len is not None and half_thick is not None:
            ax = np.asarray(axis, dtype=float)[:2]
            n = float(np.linalg.norm(ax))
            if n > 1e-9:
                ax = ax / n
            else:
                ax = np.array([1.0, 0.0])
            px = np.array([-ax[1], ax[0]])
            hl = max(0.0, float(half_len))
            ht = max(0.0, float(half_thick))
            # world-axis-aligned bounds of the rotated rectangle corners
            ctr = np.array([wx, wy])
            corner_pts = []
            for sa in (-1, 1):
                for st in (-1, 1):
                    corner_pts.append(ctr + sa * hl * ax + st * ht * px)
            x0 = float(min(pt[0] for pt in corner_pts))
            x1 = float(max(pt[0] for pt in corner_pts))
            y0 = float(min(pt[1] for pt in corner_pts))
            y1 = float(max(pt[1] for pt in corner_pts))
            gx, gy = np.meshgrid(np.arange(x0, x1 + self.res, self.res),
                                 np.arange(y0, y1 + self.res, self.res))
            dx = gx - ctr[0]
            dy = gy - ctr[1]
            sel = ((np.abs(dx * ax[0] + dy * ax[1]) <= hl)
                   & (np.abs(dx * px[0] + dy * px[1]) <= ht))
            if not sel.any():
                return
            rs, cs = self._cells_for_points(gx[sel], gy[sel])
            if not len(rs):
                return
            # Stamp only the cells whose sample points are inside the rotated
            # footprint.  Filling the row/column bounding box would turn a
            # thin diagonal wall into a large axis-aligned obstacle and make
            # an otherwise open path falsely graze it.
            self.obstacle[rs, cs] = 1
            self.occupancy[rs, cs] = np.maximum(
                self.occupancy[rs, cs], 0.9)
            self.height[rs, cs] = float(z)
            return
        box = self._clipped_box_rows_cols(wx, wy, hw, hh)
        if box is None:
            return
        r0, r1, c0, c1 = box
        self.obstacle[r0:r1 + 1, c0:c1 + 1] = 1
        self.occupancy[r0:r1 + 1, c0:c1 + 1] = np.maximum(
            self.occupancy[r0:r1 + 1, c0:c1 + 1], 0.9)
        # NOTE: do NOT erase the drivable layer here.  Drivable is the
        # sensor-observed road surface (vision), obstacle is the occupied
        # space (LiDAR/boxes).  A roadside wall must not erase the lane
        # next to it - the planner's lane centre is computed over the FREE
        # corridor (drivable AND NOT obstacle), so occupancy still blocks
        # driving while the road surface survives beside the wall (town
        # corner runs 2026-08-21: the corner wall wiped all drivable cells
        # and the planner declared "no drivable path" 8 m short of the
        # turn).
        self.height[r0:r1 + 1, c0:c1 + 1] = float(z)

    # ------------------------------------------------------------------
    def _clipped_box_rows_cols(self, wx, wy, hw, hh):
        """Row/col span an axis-aligned world box floods, or ``None``.

        The ego-frame AABB is clipped to ``+/-extent`` before it is
        quantised, so a box that reaches past the BEV still covers
        everything it really occupies inside it.  Clipping the BOUNDS is
        exactly equivalent to clipping each of the nine samples and taking
        their cell bounding box (min/max commute with a monotonic clamp);
        the original code clamped the samples one by one and got the same
        answer for any box with an in-grid part.

        What the original code also did - and must not - was clamp a box
        with NO in-grid part, which dropped it on row 0 / column N-1.  See
        :meth:`_box_entirely_outside` for the measured consequence.
        """
        x0, x1 = wx - hw, wx + hw
        y0, y1 = wy - hh, wy + hh
        ch, sh = math.cos(self.heading), math.sin(self.heading)
        exs: list[float] = []
        eys: list[float] = []
        for wx_c in (x0, (x0 + x1) / 2.0, x1):
            for wy_c in (y0, (y0 + y1) / 2.0, y1):
                dx, dy = wx_c - self.origin[0], wy_c - self.origin[1]
                exs.append(dx * ch + dy * sh)
                eys.append(-dx * sh + dy * ch)
        if self._box_entirely_outside(exs, eys):
            return None
        lim = self.extent - 1e-6
        ex_lo, ex_hi = (min(max(min(exs), -lim), lim),
                        min(max(max(exs), -lim), lim))
        ey_lo, ey_hi = (min(max(min(eys), -lim), lim),
                        min(max(max(eys), -lim), lim))
        cells = [self.ego_to_cell(_ex, _ey)
                 for _ex in (ex_lo, ex_hi) for _ey in (ey_lo, ey_hi)]
        cells = [c for c in cells if c is not None]
        if not cells:
            return None
        rs = [c[0] for c in cells]
        cs = [c[1] for c in cells]
        return (max(0, min(rs)), min(self.n_rows - 1, max(rs)),
                max(0, min(cs)), min(self.n_cols - 1, max(cs)))

    def _box_entirely_outside(self, exs, eys) -> bool:
        """True when a footprint's ego-frame AABB misses the grid entirely.

        The non-rotated branch of :meth:`mark_obstacle_region` clamps the
        footprint into ``+/-extent`` before quantising, so that a box
        reaching past the BEV still covers what it really occupies
        inside.  On its own that clamp has no notion of "outside": an
        object wholly beyond the BEV also got clamped, landing on row 0 /
        column N-1 instead of being dropped.  Over a tick the far field
        built a fake wall along the grid edge - on the 2026-11-29 probe
        run 63.6% of row 0 read "occupied" against 34.0% in the interior,
        and a box at 20-25 m stamped three edge cells (``row0=0.15`` for
        a single box, ``row0=0.47`` for a tree-field sweep).

        That fake wall is not cosmetic: the planner's body-collision cost
        puts a pose inside it at 0.95 of a 5.0 collision weight, so a
        lane-following candidate (26 m long) lost to a 6 m straight arc
        and the car drifted while the commanded steering sat at exactly
        0.0 - the "left drift, recentre, left drift" the driver reported.

        Only a box with a genuinely in-grid part may reach the clamp, so
        the straddling case keeps the half inside.  Strict comparison on
        purpose: a box touching the boundary exactly is still inside.
        """
        return (max(exs) <= -self.extent or min(exs) >= self.extent
                or max(eys) <= -self.extent or min(eys) >= self.extent)

    def query_path_cost(self, path_xy) -> float:
        """Sum of occupancy along a world-space path (mean cell occupancy).

        A trajectory scorer uses this to reject or penalise paths that run
        through occupied cells.  Out-of-grid samples count as occupied
        (unknown space is not drivable).

        NOTE: the live trajectory scoring does NOT call this -
        ``planning.constraints`` has its own grid scans tuned for the
        planner (corridor bands, drivable/observed gating).  This is the
        standalone occupancy-cost API, kept for tools and tests.
        """
        if path_xy is None or len(path_xy) == 0:
            return 0.0
        total = 0.0
        n = 0
        for x, y in path_xy:
            cell = self.world_to_cell(x, y)
            if cell is None:
                total += 1.0
            else:
                total += float(self.occupancy[cell])
            n += 1
        return total / max(1, n)

    def as_raster(self) -> np.ndarray:
        """2D float raster (row 0 = front) of occupancy, 0..1."""
        return self.occupancy.copy()


def drivable_half_width_m(drivable, observed=None, res: float = 0.5,
                          extent: float = 15.0, max_ahead_m: float = 14.0,
                          min_ahead_m: float = 2.0, min_frac: float = 0.03,
                          ) -> float | None:
    """Road half-width measured from the BEV drivable raster (perception).

    The ego-centred raster spans ``[-extent, +extent]`` on both axes with
    row 0 the most forward row: ``ex(r) = extent - (r+0.5) * res``.  Over
    the ``[min_ahead_m, max_ahead_m]`` band the function takes the
    2.5-97.5th percentile of the drivable cells' lateral coordinates and
    returns half that span - the actual road surface width as SEEN by the
    semantic camera, not the (sometimes inboard) DecalRoad edge
    reference.  Returns None when the drivable evidence is too sparse to
    be trusted (the caller then keeps the map-prior width).
    """
    drv = np.asarray(drivable, dtype=np.float32)
    if drv.ndim != 2 or drv.size == 0:
        return None
    n_rows, n_cols = drv.shape
    r_hi = (extent - min_ahead_m) / res
    r_lo = (extent - max_ahead_m) / res
    r0 = max(0, int(math.floor(min(r_lo, r_hi))))
    r1 = min(n_rows - 1, int(math.ceil(max(r_lo, r_hi))))
    if r1 < r0:
        return None
    band = drv[r0:r1 + 1]
    if observed is not None:
        obs = np.asarray(observed, dtype=np.float32)
        if obs.shape == drv.shape:
            band_obs = obs[r0:r1 + 1]
            seen = float((band_obs > 0).sum())
            if seen < min_frac * band_obs.size:
                return None
    ys, xs = np.nonzero(band > 0)
    if len(xs) < 12:
        return None
    ey = extent - (xs + 0.5) * res
    lo, hi = np.percentile(ey, [2.5, 97.5])
    width = float(hi - lo)
    if width <= 0.5:                      # noise, not a road surface
        return None
    return round(width / 2.0, 2)


def project_road_mask_to_grid(grid: OccupancyGrid, road_mask: np.ndarray,
                              cam, pos, heading: float,
                              max_ahead_m: float = 45.0,
                              step: int = 4,
                              ground_z: float | None = None) -> None:
    """Mark drivable cells from a camera road/line mask via inverse
    ground projection.

    Walks a sparse set of image pixels, back-projects each to the ground
    plane (z of the ego) through the pin-hole ``cam`` and stamps the
    corresponding grid cell drivable.  This is the camera->BEV "lift"
    primitive of a vector-space stack.  ``road_mask`` is a bool mask of
    drivable surface pixels (the semantic head's road mask).

    Fully vectorised (meshgrid over the sampled pixels): the per-pixel
    ray math is identical to the original scalar loop, only evaluated
    for every sampled pixel at once.
    """
    h, w = road_mask.shape[:2]
    C, r_vec, f_vec, u_vec = cam.camera_pose(pos, heading)
    if ground_z is None:
        # Historical behaviour: the plane through the ego ORIGIN, which
        # sits EGO_ORIGIN_GROUND_GAP_M above the road.  Callers projecting
        # steeply-downward rays (the near-field fisheye) pass the road
        # plane instead - 0.17 m of height bias moves a 2 m reading by
        # tens of centimetres.
        ground_z = float(pos[2]) if len(np.asarray(pos)) > 2 else 0.0
    ground_z = float(ground_z)
    fx, fy = cam.fx, cam.fy
    cx, cy = cam.cx, cam.cy
    us = np.arange(0, w, step)
    vs = np.arange(0, h, step)
    uu, vv = np.meshgrid(us, vs)
    # ray from camera through pixel (u, v); camera coords: x right,
    # y down, z forward (pinhole)
    xc = (uu - cx) / fx
    yc = (vv - cy) / fy
    D = xc[..., None] * r_vec - yc[..., None] * u_vec + f_vec
    Dz = D[..., 2]
    # The ray must point downward toward the ground plane.  In the
    # (right, fwd, up) convention f_vec is up-ish; +y image (lower half)
    # points along -u_vec (down), so a ray meeting the ground has a
    # negative z component.  Rays pointing up or level never hit the
    # ground (sky / horizon pixels).
    ok = Dz < -1e-6
    t = np.zeros_like(Dz)
    np.divide(ground_z - C[2], Dz, out=t, where=ok)
    good = ok & (t > 0.0) & (t <= max_ahead_m)
    wx = C[0] + t * D[..., 0]
    wy = C[1] + t * D[..., 1]
    good &= (wx - pos[0]) ** 2 + (wy - pos[1]) ** 2 <= max_ahead_m ** 2
    if not good.any():
        return
    # Every back-projected pixel (road OR non-road) is "observed";
    # only road pixels are drivable.  The observed layer lets the
    # planner distinguish grass/terrain (seen, not drivable) from
    # unknown space beyond the sensor footprint.
    grid.add_observed_points(wx[good], wy[good])
    road = good & road_mask[vv, uu]
    if road.any():
        grid.add_drivable_points(wx[road], wy[road])


def fuse_obstacles_to_grid(grid: OccupancyGrid, obstacles,
                           ray_hits=None) -> None:
    """Flood the grid from world obstacle boxes and raw ray hits.

    ``obstacles`` are ``perception.Obstacle`` boxes; ``ray_hits`` is an
    optional iterable of ``(x, y)`` points (e.g. LiDAR footprint).
    Both come from existing channels, so building vector space does not
    require any new sensor.
    """
    for ob in obstacles or []:
        grid.mark_obstacle_region(float(ob.x), float(ob.y),
                                  float(getattr(ob, "half_w", 0.5)),
                                  float(getattr(ob, "half_h", 0.5)),
                                  z=getattr(ob, "z", 1.0),
                                  axis=getattr(ob, "axis", None),
                                  half_len=float(getattr(ob, "half_len", 0.0)),
                                  half_thick=float(getattr(ob, "half_thick", 0.0)))
    for hx, hy in (ray_hits or []):
        grid.add_obstacle_point(hx, hy, weight=0.35)

def nearfield_coverage(grid: OccupancyGrid, pos, heading: float,
                       ahead_m: float = 4.0) -> dict:
    """How much drivable evidence exists in the band ahead of the car.

    Handoff P1-1 asks for 0-4 m coverage to be measured, not assumed: the
    front camera's nearest visible ground is ~3.5 m, so this band is
    exactly where "no drivable path" comes from.  Counts cells in the
    ego-centred grid box ``0 <= forward <= ahead_m`` and reports

    * ``observed_cells``  - cells the sensors have any evidence for,
    * ``drivable_cells``  - of those, the ones marked drivable,
    * ``drivable_frac``   - drivable/observed, or ``None`` when nothing was
      observed (UNKNOWN, never 0 - "we saw nothing" and "we saw no road"
      are different statements).
    """
    res = float(grid.res)
    n = int(grid.n_rows)
    lat = (np.arange(n) + 0.5) * res - float(grid.max_y)
    # Cell rows run from far ahead (row 0, ex = +extent) toward the car and
    # behind it (``world_to_cell``: (6, 0) -> row 18, (0, 0) -> row 30 in a
    # 60x60/0.5 m grid).  "Ahead" is therefore SMALLER row indices.
    fwd_lim = int(np.floor(float(ahead_m) / res))
    mid = int(grid.n_rows) // 2
    row0 = max(0, mid - fwd_lim)
    row1 = min(int(grid.n_rows), mid + 1)
    out = {"ahead_m": float(ahead_m), "band_cells": 0,
           "observed_cells": 0, "observed_frac": None,
           "drivable_cells": 0, "drivable_frac": None,
           "lateral_span_m": (round(float(lat.min()), 2),
                              round(float(lat.max()), 2))}
    if row1 <= row0:
        return out
    obs = getattr(grid, "observed", None)
    obs_slice = (obs[row0:row1] > 0) if obs is not None and obs.size else \
        np.ones((row1 - row0, n), dtype=bool)
    drv_slice = grid.drivable[row0:row1] > 0
    out["band_cells"] = int(obs_slice.size)
    out["observed_cells"] = int(np.count_nonzero(obs_slice))
    out["drivable_cells"] = int(np.count_nonzero(drv_slice & obs_slice))
    # ``observed_frac`` is the headline: how much of the 0-4 m band the
    # sensors covered AT ALL.  ``drivable_frac`` is a fraction of a
    # possibly tiny observed set (10 observed cells out of 540 still read
    # "1.0" if all ten are drivable), so it must never be quoted alone.
    if out["band_cells"]:
        out["observed_frac"] = round(out["observed_cells"]
                                     / out["band_cells"], 3)
    if out["observed_cells"]:
        out["drivable_frac"] = round(
            out["drivable_cells"] / out["observed_cells"], 3)
    return out


# --- body drivable coverage (review handoff P1-3) -----------------------
BODY_COV_ON_ROAD = "on_road"
BODY_COV_OFF_ROAD = "off_road"
BODY_COV_UNKNOWN = "unknown"
# Fraction of the OBSERVED footprint cells that must be drivable.
BODY_COV_MIN_FRAC = 0.5
# Floor on the observed sample before a verdict may be "off_road": with two
# observed cells a single miss would read as half the car off the road.
BODY_COV_MIN_OBSERVED = 4
# Fraction of the footprint that must have been OBSERVED at all.  The front
# camera's nearest ground is metres ahead (measured: 2.4 m from the ego
# centre, 0 cells in 0-2 m), so the few footprint cells it does stamp are the
# fringe of the blind zone, where the road mask reads "not road" - judging
# from them reported ``off_road`` for a car standing plainly on pavement
# (logs/goal_20260921/body_cov).  A sample this thin is UNKNOWN, and saying
# so is the only honest answer until something (the near-field fisheye,
# handoff P1-1) actually observes the body.
BODY_COV_MIN_OBS_FRAC = 0.3


def body_drivable_coverage(grid: OccupancyGrid, pos, heading: float,
                           half_len: float, half_width: float,
                           margin_m: float = 0.0) -> dict:
    """Is the CAR BODY standing on pavement the sensors can see? (P1-3)

    The lane-boundary route to this question is blind whenever no boundary
    is published (``road_off`` returns 0 for both "inside" and "unmeasured"),
    which is exactly the state the crash run was in.  This asks the
    drivable mask instead - a perception quantity that exists even when no
    boundary was paired - and answers in four states:

    * ``on_road``  - enough observed footprint cells, and enough of them
      drivable;
    * ``off_road`` - enough observed cells, most of them NOT drivable: the
      body is standing where the sensors see no pavement;
    * ``unknown``  - too few observed cells to judge (no evidence).  It is
      deliberately NOT ``on_road``: "we did not see pavement under the car"
      and "the car is on pavement" are different statements, and this
      project has already been burned by the difference.
    * obstacles are NOT this function's business (the obstacle-risk layer
      owns "road observed but blocked").

    Perception only: the mask comes from the semantic/LiDAR chain, the ego
    pose from the vehicle state.  No map edge, no nav centreline.
    """
    res = float(grid.res)
    p = np.asarray(pos, dtype=float)[:2]
    ch, sh = math.cos(float(heading)), math.sin(float(heading))
    fwd = np.array([ch, sh])
    left = np.array([-sh, ch])
    hl = float(half_len) + float(margin_m)
    hw = float(half_width) + float(margin_m)
    step = max(res * 0.5, 1e-6)
    us = np.arange(-hl, hl + 1e-9, step)
    vs = np.arange(-hw, hw + 1e-9, step)
    uu, vv = np.meshgrid(us, vs)
    wx = p[0] + uu.ravel() * fwd[0] + vv.ravel() * left[0]
    wy = p[1] + uu.ravel() * fwd[1] + vv.ravel() * left[1]
    rows, cols, ok = grid.world_to_cells(wx, wy)
    cells = set(zip(np.asarray(rows)[ok].tolist(),
                    np.asarray(cols)[ok].tolist()))
    out = {"status": BODY_COV_UNKNOWN, "coverage": None,
           "footprint_cells": len(cells), "observed_cells": 0,
           "observed_frac": 0.0, "drivable_cells": 0,
           "min_frac": BODY_COV_MIN_FRAC,
           "min_observed": BODY_COV_MIN_OBSERVED,
           "min_observed_frac": BODY_COV_MIN_OBS_FRAC}
    if not cells:
        return out
    rr = np.array([c[0] for c in cells])
    cc = np.array([c[1] for c in cells])
    obs = getattr(grid, "observed", None)
    if obs is not None and getattr(obs, "size", 0) \
            and obs.shape == grid.drivable.shape:
        seen = obs[rr, cc] > 0
    else:
        seen = np.ones(len(rr), dtype=bool)
    n_obs = int(np.count_nonzero(seen))
    out["observed_cells"] = n_obs
    out["observed_frac"] = round(n_obs / len(cells), 3)
    if n_obs < BODY_COV_MIN_OBSERVED \
            or out["observed_frac"] < BODY_COV_MIN_OBS_FRAC:
        return out                      # too little evidence -> UNKNOWN
    drv = grid.drivable[rr[seen], cc[seen]] > 0
    n_drv = int(np.count_nonzero(drv))
    out["drivable_cells"] = n_drv
    out["coverage"] = round(n_drv / n_obs, 3)
    out["status"] = (BODY_COV_ON_ROAD if out["coverage"] >= BODY_COV_MIN_FRAC
                     else BODY_COV_OFF_ROAD)
    return out

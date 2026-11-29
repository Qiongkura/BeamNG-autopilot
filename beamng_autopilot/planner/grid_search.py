"""Car-local occupancy grid search for the planner's A* detour.

Extracted verbatim from ``planner/core.py`` on 2026-11-11.  The grid
frame, obstacle rasterisation and the 8-connected search depend only on
geometry and constants; ``LocalPlanner`` keeps the sequencing in
``_grid_path`` and injects its roadside-wall policy as callables, so this
module never imports the planner (no cycle).
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from .constants import (
    CAR_HALF_WIDTH, DEV_PENALTY, GRID_AHEAD, GRID_ANTICIPATE, GRID_BEHIND,
    GRID_HALF_W, GRID_RES, LIDAR_PATH_CLEAR_M,
)
from .obstacles import _obstacle_oriented


class _GridFrame:
    """Car-local occupancy grid frame (x = heading, y = left).

    Pure geometry for :meth:`LocalPlanner._grid_path`: frame transforms,
    grid extent, and cell/world conversions.  Keeping it out of the
    planner lets the planning methods carry only planning logic.
    """

    __slots__ = ("hx", "hy", "lx", "ly", "ox", "oy", "res", "rows", "cols",
                 "x0", "y0")

    def __init__(self, pos, heading: float) -> None:
        self.hx = math.cos(heading)
        self.hy = math.sin(heading)
        self.lx = -self.hy
        self.ly = self.hx
        self.ox, self.oy = float(pos[0]), float(pos[1])
        self.res = GRID_RES
        self.rows = int(math.ceil((GRID_AHEAD + GRID_BEHIND) / self.res))
        self.cols = int(math.ceil(2.0 * GRID_HALF_W / self.res))
        self.x0 = -GRID_BEHIND
        self.y0 = -GRID_HALF_W

    def to_local(self, wx: float, wy: float) -> tuple[float, float]:
        dx, dy = wx - self.ox, wy - self.oy
        return dx * self.hx + dy * self.hy, dx * self.lx + dy * self.ly

    def cell_index(self, wx: float, wy: float) -> tuple[int, int]:
        f, s = self.to_local(wx, wy)
        return (int(round((f - self.x0) / self.res)),
                int(round((s - self.y0) / self.res)))

    def start_cell(self) -> tuple[int, int]:
        r, c = self.cell_index(self.ox, self.oy)
        return (int(np.clip(r, 0, self.rows - 1)),
                int(np.clip(c, 0, self.cols - 1)))

    def goal_cell(self, point) -> tuple[int, int]:
        f, s = self.to_local(float(point[0]), float(point[1]))
        return (int(np.clip(round((f - self.x0) / self.res), 0, self.rows - 1)),
                int(np.clip(round((s - self.y0) / self.res), 0, self.cols - 1)))

    def cells_to_world(self, cells) -> np.ndarray:
        world = []
        for r, c in cells:
            f = self.x0 + (r + 0.5) * self.res
            s = self.y0 + (c + 0.5) * self.res
            world.append((self.ox + f * self.hx + s * self.lx,
                          self.oy + f * self.hy + s * self.ly))
        return np.asarray(world, dtype=float)

def grid_occupancy(frame, pts, obstacles, i0: int, i1: int,
                   margin: float, *, is_roadside_wall,
                   obstacle_route_profile, right_bias):
    """Mark inflated obstacles and build the A* cost grid.

    Extracted verbatim from ``_grid_path`` (2026-11-11 refactor).
    Returns ``(occ, cost, start)``, or ``None`` when the car's own cell
    is buried and no nearby free cell exists.
    """
    r_start, c_start = frame.start_cell()
    start = (r_start, c_start)
    # Mark inflated obstacle boxes as occupied (with a 1-cell pad).
    # Each blocking box is extended toward the car by GRID_ANTICIPATE so
    # the detour starts steering well before the obstacle instead of
    # swerving at the last moment.  Only boxes clearly ahead get the
    # extension (a box beside/behind the car must not reach in front of
    # it).
    occ = np.zeros((frame.rows, frame.cols), dtype=bool)
    pad = int(math.ceil(CAR_HALF_WIDTH / frame.res)) + 1
    anticipate_cells = int(math.ceil(GRID_ANTICIPATE / frame.res))
    for ob in obstacles:
        # Obstacle inflation = car half width (the pad below) plus a
        # net clearance gap.  LIDAR_PATH_CLEAR_M already includes the
        # car half width, so subtracting CAR_HALF_WIDTH avoids double
        # counting - before this fix a lidar box in a 7 m street ate
        # 4.4 m and left no drivable lane.  Raycast/vehicle obstacles
        # keep the original SAFETY_MARGIN behaviour (the offline
        # grove scenes are calibrated against it).
        if ob.category == "lidar":
            m = max(0.0, LIDAR_PATH_CLEAR_M - CAR_HALF_WIDTH)
        elif is_roadside_wall(
                ob, obstacle_route_profile(ob, pts, i0, i1),
                pts=pts):
            # Roadside boundary (tree row / wall lining the road):
            # the car legitimately drives beside it, so plan with a
            # tight pad (car half width + 0.5 m) instead of the full
            # margin; the final no-contact check still enforces the
            # physical clearance.
            m = CAR_HALF_WIDTH + 0.5
        else:
            m = margin
        if _obstacle_oriented(ob):
            ux, uy = float(ob.axis[0]), float(ob.axis[1])
            vx, vy = -uy, ux
            hu = ob.half_len + m
            hv = max(0.0, ob.half_thick) + m
            corners = [
                frame.to_local(ob.x + ux * hu + vx * hv,
                               ob.y + uy * hu + vy * hv),
                frame.to_local(ob.x + ux * hu - vx * hv,
                               ob.y + uy * hu - vy * hv),
                frame.to_local(ob.x - ux * hu + vx * hv,
                               ob.y - uy * hu + vy * hv),
                frame.to_local(ob.x - ux * hu - vx * hv,
                               ob.y - uy * hu - vy * hv),
            ]
        else:
            hw = ob.half_w + m
            hh = ob.half_h + m
            corners = [
                frame.to_local(ob.x - hw, ob.y - hh),
                frame.to_local(ob.x + hw, ob.y - hh),
                frame.to_local(ob.x + hw, ob.y + hh),
                frame.to_local(ob.x - hw, ob.y + hh),
            ]
        rxs = [c[0] for c in corners]
        rys = [c[1] for c in corners]
        near_r = int(math.floor(
            (min(rxs) - frame.x0) / frame.res)) - pad
        if near_r > r_start + 12:
            # Obstacle is well ahead: pull its near edge toward the car.
            near_r -= anticipate_cells
        r0 = max(0, near_r)
        r1 = min(frame.rows - 1, int(math.floor(
            (max(rxs) - frame.x0) / frame.res)) + pad)
        c0 = max(0, int(math.floor(
            (min(rys) - frame.y0) / frame.res)) - pad)
        c1 = min(frame.cols - 1, int(math.floor(
            (max(rys) - frame.y0) / frame.res)) + pad)
        if r1 >= r0 and c1 >= c0:
            occ[r0:r1 + 1, c0:c1 + 1] = True

    # Lateral-deviation cost per cell: prefer hugging the global route,
    # but allow real detours when the corridor is blocked.
    dev = np.zeros((frame.rows, frame.cols), dtype=float)
    path_p = pts[max(0, i0 - 5): i1 + 1]
    if len(path_p):
        f_vals = frame.x0 + (np.arange(frame.rows) + 0.5) * frame.res
        s_vals = frame.y0 + (np.arange(frame.cols) + 0.5) * frame.res
        wx = (frame.ox + f_vals[:, None] * frame.hx
              + s_vals[None, :] * frame.lx)
        wy = (frame.oy + f_vals[:, None] * frame.hy
              + s_vals[None, :] * frame.ly)
        cell_xy = np.stack([wx, wy], axis=-1)
        d2 = ((cell_xy[:, :, None, :]
               - path_p[None, None, :, :]) ** 2).sum(-1)
        dev = np.sqrt(d2.min(axis=2))
    # Small keep-right preference in the A* cost (local y is left of
    # the car): when both sides of a blocker are reachable the planner
    # chooses the right-hand side instead of cutting left.
    s_vals = frame.y0 + (np.arange(frame.cols) + 0.5) * frame.res
    left_cost = np.maximum(0.0, s_vals[None, :])
    cost = (np.ones((frame.rows, frame.cols), dtype=float)
            + dev * DEV_PENALTY
            + right_bias * left_cost)
    cost[occ] = np.inf

    if occ[start]:
        nudge = None
        for rr in range(max(0, r_start - 5), min(frame.rows, r_start + 6)):
            for cc in range(max(0, c_start - 5),
                            min(frame.cols, c_start + 6)):
                if not occ[rr, cc]:
                    nudge = (rr, cc)
                    break
            if nudge:
                break
        if nudge is None:
            return None
        start = nudge
    return occ, cost, start

def grid_astar(frame, occ, cost, start, goal):
    """8-connected A* over the occupancy grid.

    Extracted verbatim from ``_grid_path`` (2026-11-11 refactor).
    Returns ``(path_cells, reached_goal)``; ``path_cells`` is ``None``
    when neither the horizon nor any best-reachable cell was found.
    """
    import heapq

    r_goal, c_goal = goal
    open_heap: list[tuple[float, tuple[int, int]]] = [(0.0, start)]
    g_cost = {start: 0.0}
    came: dict[tuple[int, int], tuple[int, int]] = {}
    closed: set[tuple[int, int]] = set()
    found = False
    while open_heap:
        _, cur = heapq.heappop(open_heap)
        if cur == goal:
            found = True
            break
        if cur in closed:
            continue
        closed.add(cur)
        r, c = cur
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if not (0 <= nr < frame.rows and 0 <= nc < frame.cols):
                    continue
                if occ[nr, nc]:
                    continue
                if dr != 0 and dc != 0:
                    # no corner cutting between diagonally-touching walls
                    if occ[r + dr, c] or occ[r, c + dc]:
                        continue
                step = math.hypot(dr, dc)
                ncost = g_cost[cur] + cost[nr, nc] * step
                if ncost < g_cost.get((nr, nc), float("inf")):
                    g_cost[(nr, nc)] = ncost
                    came[(nr, nc)] = cur
                    h = math.hypot((nr - r_goal) * frame.res,
                                   (nc - c_goal) * frame.res)
                    heapq.heappush(open_heap, (ncost + h, (nr, nc)))

    if not found:
        # No route to the horizon: keep the best reachable cell (lowest
        # cost + distance to the goal) so we can at least inch forward.
        best = None
        best_score = float("inf")
        for cell, gc in g_cost.items():
            if occ[cell]:
                continue
            h = math.hypot((cell[0] - r_goal) * frame.res,
                           (cell[1] - c_goal) * frame.res)
            score = gc + h
            if score < best_score:
                best_score = score
                best = cell
        if best is None or best == start:
            return None, False
        goal = best
        reached_goal = False
    else:
        reached_goal = True

    path_cells = []
    cur = goal
    while True:
        path_cells.append(cur)
        if cur == start:
            break
        nxt = came.get(cur)
        if nxt is None:
            return None, False
        cur = nxt
    path_cells.reverse()
    return path_cells, reached_goal

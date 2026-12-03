"""Offline tests for the BEV occupancy grid (vector-space representation)."""

from __future__ import annotations

import numpy as np
import pytest

from beamng_autopilot.occupancy import (
    OccupancyGrid,
    fuse_obstacles_to_grid,
    project_road_mask_to_grid,
)
from beamng_autopilot.perception import Obstacle
from beamng_autopilot.vision.projection import CameraModel


def _grid(res=0.5, n=20):
    return OccupancyGrid(n, n, res)


def test_grid_origin_centred() -> None:
    g = _grid(res=0.5, n=20)
    assert abs(g.extent - 5.0) < 1e-9
    assert g.center == (10, 10)
    assert g.occupancy.shape == (20, 20)


def test_ego_to_cell_front_left_maps_to_row0_col0() -> None:
    g = _grid(res=0.5, n=20)
    assert g.max_x == 5.0 and g.max_y == 5.0
    r, c = g.ego_to_cell(4.75, 4.75)
    assert (r, c) == (0, 0)
    # ego centre maps to the grid centre
    r, c = g.ego_to_cell(0.0, 0.0)
    assert (r, c) == (10, 10)
    # far rear-right corner
    r, c = g.ego_to_cell(-4.75, -4.75)
    assert (r, c) == (19, 19)
    # out of bounds
    assert g.ego_to_cell(50.0, 0.0) is None
    assert g.ego_to_cell(0.0, -50.0) is None


def test_world_to_cell_respects_origin_and_heading() -> None:
    g = OccupancyGrid(20, 20, 0.5, origin=(100.0, 200.0), heading=0.0)
    # a point 1 m ahead (+x) of the origin at the right lateral (-y)
    r, c = g.world_to_cell(101.0, 199.0)
    assert (r, c) is not None
    ex = (101.0 - 100.0)
    ey = (199.0 - 200.0)
    rr, cc = g.ego_to_cell(ex, ey)
    assert (r, c) == (rr, cc)


def test_obstacle_point_accumulates_and_decays() -> None:
    g = _grid(res=0.5, n=40)  # 10 m extent so 5 m samples fit
    g.origin = (0.0, 0.0)
    g.add_obstacle_point(5.0, 0.0, z=1.0)
    cell = g.world_to_cell(5.0, 0.0)
    assert cell is not None
    assert g.occupancy[cell] > 0.0
    assert g.sources[cell] == 1
    assert np.isfinite(g.height[cell])
    # free space decays the obstacle evidence
    g.add_drivable_point(5.0, 0.0)
    assert g.occupancy[cell] < 0.4
    # permanent barrier never cleared by free space
    g.mark_obstacle_region(0.0, 0.0, 1.5, 1.0)
    cell2 = g.world_to_cell(0.0, 0.0)
    assert g.obstacle[cell2] == 1
    g.add_drivable_point(0.0, 0.0)
    assert g.obstacle[cell2] == 1


def test_obstacle_region_floods() -> None:
    g = _grid(res=0.5, n=40)
    g.origin = (0.0, 0.0)
    g.mark_obstacle_region(4.0, 0.0, 1.0, 1.0)
    # all samples of the box centre line become obstacles
    for x in (4.0,):
        cell = g.world_to_cell(x, 0.0)
        assert cell is not None
        assert g.obstacle[cell] == 1
    # a cell well away stays drivable
    far = g.world_to_cell(-4.0, 0.0)
    assert g.obstacle[far] == 0


def test_rotated_obstacle_region_does_not_fill_bounding_box() -> None:
    g = _grid(res=0.5, n=60)
    g.origin = (0.0, 0.0)
    g.mark_obstacle_region(6.0, 6.0, 0.0, 0.0,
                           axis=np.array([1.0, 1.0]),
                           half_len=4.0, half_thick=0.25)

    # The centreline is occupied, but a corner of its axis-aligned bounding
    # box is outside the thin rotated rectangle and must stay clear.
    assert g.obstacle[g.world_to_cell(6.0, 6.0)] == 1
    assert g.obstacle[g.world_to_cell(2.0, 10.0)] == 0
    assert int(g.obstacle.sum()) < 40


def test_query_path_cost_penalises_occupied() -> None:
    g = _grid(res=0.5, n=40)
    g.origin = (0.0, 0.0)
    g.mark_obstacle_region(4.0, 0.0, 1.0, 1.0)
    clean = [(x, 0.0) for x in np.linspace(-5, -1, 10)]
    blocked = [(x, 0.0) for x in np.linspace(2, 8, 10)]
    assert g.query_path_cost(clean) < 0.1
    # the path through the box is penalised (occupancy carries weight even
    # after averaging in the far, free end)
    assert g.query_path_cost(blocked) >= 0.3
    # a path sampled exactly inside the barrier is dominated by it
    in_box = [(4.0, 0.0), (4.0, 0.0), (4.0, 0.0)]
    assert g.query_path_cost(in_box) >= 0.5
    # out-of-grid samples count as occupied (unknown != drivable)
    assert g.query_path_cost([(100.0, 100.0)]) == 1.0


def test_project_road_mask_marks_drivable() -> None:
    from beamng_autopilot.vision.projection import CameraModel

    g = _grid(res=0.5, n=40)
    g.origin = (0.0, 0.0)
    w, h = 160, 120
    # A real front camera pitches down slightly (like the calibrated one),
    # so its lower-half rays actually meet the ground plane.
    cam = CameraModel(np.array([0.0, 1.0, 1.4]),
                      np.array([0.0, 0.9999, -0.02]),
                      np.array([0.0, 0.02, 0.9999]), 65.0, w, h)
    # a full-road mask: everything in the lower half projects to the road
    mask = np.zeros((h, w), dtype=bool)
    mask[h // 2:] = True
    project_road_mask_to_grid(g, mask, cam, np.array([0.0, 0.0, 0.0]),
                              0.0, step=6)
    # the front camera stamps drivable space forward of the car
    n_drv = int(g.drivable.sum())
    assert n_drv > 20, f"only {n_drv} drivable cells"
    # some forward cell (a few metres ahead) is marked drivable
    rr, cc = np.nonzero(g.drivable)
    xs = [(g.max_x - (r + 0.5) * g.res) for r in rr]
    assert any(2.0 <= x <= 8.0 for x in xs), f"forward drift missing: {xs}"
    # nothing behind the car should be stamped by the front camera
    assert g.drivable[g.ego_to_cell(-2.0, 0.0)] == 0.0


def test_fuse_obstacles_to_grid_boxes() -> None:
    g = _grid(res=0.5, n=40)
    g.origin = (0.0, 0.0)
    obs = Obstacle(x=3.0, y=0.0, half_w=1.0, half_h=1.0, category="lidar")
    fuse_obstacles_to_grid(g, [obs])
    cell = g.world_to_cell(3.0, 0.0)
    assert g.obstacle[cell] == 1
    assert g.query_path_cost([(3.0, 0.0)]) >= 0.5


def test_ray_hits_fuse_as_soft_evidence() -> None:
    g = _grid(res=0.5, n=40)
    g.origin = (0.0, 0.0)
    fuse_obstacles_to_grid(g, [], ray_hits=[(6.0, -1.0), (6.0, 1.0)])
    cell = g.world_to_cell(6.0, 0.0)  # between the two hits
    assert g.sources[cell] == 0  # soft hits are sparse; fine

# ---------------------------------------------------------------------------
# Obstacles outside the BEV must not be dragged onto the grid edge.
#
# The non-rotated branch used to clamp every corner into +/-extent, so an
# object beyond the grid was flattened onto row 0 / column N-1.  Over a
# tick the far field accumulated a fake wall: on the 2026-11-29 probe run
# 63.6% of row 0 read "occupied" against 34.0% in the interior.  That wall
# fed the planner's body-collision cost (one pose inside it is worth 0.95
# of a 5.0 collision weight), a lane-following candidate lost to a 6 m
# straight arc, and the car drifted with the commanded steering at
# exactly 0.0.
#
# Measured directly against the pre-fix implementation:
#   ORIGINAL  n=20 extent=5  dx=25 -> 3 cells, row0=0.15
#   FIXED     n=20 extent=5  dx=25 -> 0 cells, row0=0.00
# ---------------------------------------------------------------------------

def _edge_fractions(g):
    ob = g.obstacle
    return {
        "row0": float(ob[0].mean()),
        "rowN": float(ob[-1].mean()),
        "col0": float(ob[:, 0].mean()),
        "colN": float(ob[:, -1].mean()),
        "interior": float(ob[2:-2, 2:-2].mean()),
    }


@pytest.mark.parametrize("dx, dy, edge", [
    (25.0, 0.0, "row0"),      # far ahead  -> front edge
    (-25.0, 0.0, "rowN"),     # far behind -> rear edge
    (0.0, 25.0, "col0"),      # far left   -> left edge
    (0.0, -25.0, "colN"),     # far right  -> right edge
])
def test_an_obstacle_outside_the_bev_stamps_nothing(dx, dy, edge) -> None:
    """A box wholly outside the grid must not touch any cell.

    The 20x20 grid has extent 5.0 m, so 25 m out is well past the horizon.
    """
    g = OccupancyGrid(20, 20, 0.5)
    g.origin = (0.0, 0.0)
    g.mark_obstacle_region(dx, dy, 0.5, 0.5)
    fracs = _edge_fractions(g)
    assert fracs[edge] == 0.0, fracs
    assert int(g.obstacle.sum()) == 0, fracs


def test_a_far_field_sweep_leaves_the_edges_clean() -> None:
    """The failure is cumulative: many far objects across one tick.

    Stamping a fan of boxes 16-40 m ahead - the range LiDAR returns trees
    at - used to fill row 0.  Measured: ORIGINAL row0=0.47, FIXED 0.00.
    """
    g = OccupancyGrid(60, 60, 0.5)     # extent 15 m
    g.origin = (0.0, 0.0)
    for d in np.arange(16.0, 41.0, 1.0):
        for lat in np.arange(-6.0, 6.5, 1.0):
            g.mark_obstacle_region(float(d), float(lat), 0.6, 0.6)
    fracs = _edge_fractions(g)
    assert fracs["row0"] == 0.0, fracs
    assert int(g.obstacle.sum()) == 0, fracs


def test_a_box_straddling_the_boundary_keeps_its_in_grid_part() -> None:
    """The fix must not blind an obstacle sitting ON the horizon."""
    g = OccupancyGrid(60, 60, 0.5)     # extent 15 m
    g.origin = (0.0, 0.0)
    g.mark_obstacle_region(12.0, 0.0, 1.0, 1.0)
    assert g.obstacle[g.world_to_cell(12.0, 0.0)] == 1

    g2 = OccupancyGrid(60, 60, 0.5)
    g2.origin = (0.0, 0.0)
    g2.mark_obstacle_region(14.5, 0.0, 1.0, 1.0)
    assert int(g2.obstacle.sum()) > 0, "straddling box must not be dropped"
    assert g2.obstacle[g2.world_to_cell(14.0, 0.0)] == 1


def test_a_box_exactly_at_the_edge_is_kept() -> None:
    """The guard is strict (<= / >=): touching the boundary is inside."""
    g = OccupancyGrid(60, 60, 0.5)     # extent 15 m
    g.origin = (0.0, 0.0)
    g.mark_obstacle_region(14.6, 0.0, 0.4, 0.4)   # spans 14.2..15.0
    assert int(g.obstacle.sum()) > 0


def test_a_wall_bigger_than_the_grid_fills_it() -> None:
    """Rejecting out-of-grid boxes must not shrink a box that swamps the BEV.

    A 50 x 50 m wall has all nine samples outside a 30 x 30 m grid.  An
    implementation that quantises only the *in-grid* samples therefore
    sees nothing and stamps nothing - the wall vanishes and the planner
    happily drives through it.  Measured: the early "drop anything with no
    in-grid sample" version left ``obstacle.sum() == 0`` here; clipping
    the AABB to the grid stamps all 3600 cells.
    """
    g = OccupancyGrid(60, 60, 0.5)     # extent 15 m, 30 x 30 m
    g.origin = (0.0, 0.0)
    g.mark_obstacle_region(3.0, 0.0, 50.0, 50.0)
    assert int(g.obstacle.sum()) == g.n_rows * g.n_cols
    assert float(g.obstacle[0].mean()) == 1.0
    assert float(g.obstacle[-1].mean()) == 1.0
    assert float(g.obstacle[:, 0].mean()) == 1.0
    assert float(g.obstacle[:, -1].mean()) == 1.0


def test_a_box_past_the_far_edge_still_covers_its_in_grid_part() -> None:
    """A box straddling ONE edge must cover the full span it holds inside.

    This footprint spans x 12..24 with its centre 18 m out, so only the
    half from 12 m to the 15 m front edge is inside.  Quantising only the
    in-grid samples stamps a couple of cells near the middle sample;
    clipping the AABB covers the whole in-grid footprint (every row from
    12 m to the edge, and the full -5..5 m lateral span).
    """
    g = OccupancyGrid(60, 60, 0.5)     # extent 15 m
    g.origin = (0.0, 0.0)
    g.mark_obstacle_region(18.0, 0.0, 6.0, 5.0)   # x 12..24, y -5..5
    assert int(g.obstacle.sum()) > 0
    # full lateral span at the front edge: ~20 of 60 columns
    fwd_row = g.obstacle[0]
    assert int(fwd_row.sum()) >= 18, int(fwd_row.sum())
    # and it reaches back to where the box starts (12 m -> ~6 rows)
    rows_hit = np.flatnonzero(g.obstacle.any(axis=1))
    assert len(rows_hit) >= 5, len(rows_hit)


def test_empty_road_mask_stamps_no_drivable_cells() -> None:
    """空路面掩码 -> 只留"观测到",不得产出任何可行驶格。

    2026-12-03 现场根因：语义头在无模型时返回 ``road = ones(h, w)``,
    经本投影后整片 BEV 变成 ``drivable``，``road_surface`` 因此永远读不到
    off_road，草地上的经典 CV 候选也不会被铺装面否决。这条锁的是投影层：
    掩码为空就必须"看见了、但没有路"，绝不允许凭空造出可行驶区。
    """
    from beamng_autopilot.vision.projection import CameraModel

    g = _grid(res=0.5, n=40)
    g.origin = (0.0, 0.0)
    w, h = 160, 120
    cam = CameraModel(np.array([0.0, 1.0, 1.4]),
                      np.array([0.0, 0.9999, -0.02]),
                      np.array([0.0, 0.02, 0.9999]), 65.0, w, h)
    project_road_mask_to_grid(g, np.zeros((h, w), dtype=bool), cam,
                              np.array([0.0, 0.0, 0.0]), 0.0, step=6)
    assert int(g.drivable.sum()) == 0, "空路面掩码不得伪造可行驶区"
    assert int(g.observed.sum()) > 0, "但地面确实被观测到了(未知≠没看见)"

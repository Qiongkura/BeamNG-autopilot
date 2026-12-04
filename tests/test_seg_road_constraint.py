"""路面约束不得把标线芯挖空（predict 后处理回归）。"""

from __future__ import annotations

import numpy as np

from beamng_autopilot.vision.segmentation import (
    constrain_line_to_road, fill_interior_holes,
)


def _stripe(shape, x0: int, width: int, y0: int = 10, y1: int = 30):
    m = np.zeros(shape, dtype=bool)
    m[y0:y1, x0:x0 + width] = True
    return m


def test_fill_interior_holes_fills_enclosed_only():
    road = np.zeros((20, 20), dtype=bool)
    road[2:18, 2:18] = True
    road[8:12, 8:12] = False          # enClosed hole
    filled = fill_interior_holes(road)
    assert filled[9, 9]              # hole filled
    assert not filled[0, 0]          # outside border stays outside
    assert not filled[19, 19]


def test_paint_enclosed_by_road_survives_the_constraint():
    """The model calls bright paint NOT road, so the road mask carries a
    hole exactly along the marking.  The marking must still come through
    whole, not as a hollow outline."""
    road = np.ones((40, 60), dtype=bool)
    road[10:30, 26:34] = False       # the paint is a hole in the road
    line = _stripe((40, 60), 26, 8)

    kept = constrain_line_to_road(line, road)
    assert int(kept.sum()) == int(line.sum())
    assert np.array_equal(kept, line)


def test_wide_paint_is_not_eroded_to_its_border():
    """A marking wider than the 7 px dilation tolerance lost its core
    before (measured: 56.8% of every marking).  The centre column must
    survive."""
    road = np.ones((40, 60), dtype=bool)
    road[10:30, 20:40] = False
    line = _stripe((40, 60), 20, 20)

    kept = constrain_line_to_road(line, road)
    assert kept[20, 30]             # dead centre of the marking
    assert int(kept.sum()) == int(line.sum())


def test_line_outside_the_road_is_still_rejected():
    """Grass / wall / stone false lines sit OUTSIDE the road region - the
    case this constraint exists for."""
    road = np.zeros((40, 60), dtype=bool)
    road[:, :20] = True
    line = _stripe((40, 60), 45, 8)

    kept = constrain_line_to_road(line, road)
    assert not kept.any()


def test_empty_line_mask_is_returned_untouched():
    road = np.ones((10, 10), dtype=bool)
    kept = constrain_line_to_road(np.zeros((10, 10), dtype=bool), road)
    assert not kept.any()


# --- T01: the off-switch and the legacy arm -------------------------------
def test_elongated_frac_none_disables_the_second_tier():
    """``None`` is the off-switch; ``0.0`` is NOT (it lets everything pass).

    Pinned because the four-arm report used ``elongated_frac=0.0`` while
    describing the arm as "constraint without the elongated fallback" - a
    stroke lying almost entirely off the road survived the tier it was
    supposed to be excluded from (plan T01).
    """
    road = np.zeros((40, 60), dtype=bool)
    road[:, :20] = True
    line = _stripe((40, 60), 40, 8)      # 40 px right of the road region

    assert not constrain_line_to_road(
        line, road, elongated_frac=None).any()      # tier off -> dropped
    assert constrain_line_to_road(
        line, road, elongated_frac=0.0).any()       # 0.0 -> tier keeps it


def test_the_legacy_pixel_constraint_is_not_a_bare_intersection():
    """The two differ on exactly the road-mask holes paint sits in."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from m5_seg_stage_eval import legacy_pixel_road_constraint

    road = np.zeros((40, 60), dtype=bool)
    road[5:35, 5:55] = True
    road[18:22, 25:35] = False           # a hole (the paint the model calls
    line = np.zeros((40, 60), dtype=bool)  # "not asphalt")
    line[18:22, 25:35] = True
    bare = line & road
    legacy = legacy_pixel_road_constraint(line, road)
    assert not bare.any()
    assert legacy.any(), "the legacy version fills the hole first"


def test_a_line_running_off_the_bottom_keeps_its_whole_stroke():
    """出画的标线不能被当成路外假线删掉（s43 真因回归）。

    实测（40 帧 proving，40 帧里 38 条被删的真线全都是这一类）：标线在
    路面掩膜里是一条非路面的沟，相机朝前看，这条沟必然从画面**底边**
    出画。四边补洞时洪水从底边倒灌回沟里，洞永远补不上，7px 膨胀只够
    渗透 3px，粗线（半宽可达 17px）的 inside 只有 0.34-0.42 < 0.5 就被
    整块删除。现行实现因此把 line IoU 从 0.55 砸到 0.15、召回 0.91 砍到
    0.18，而 precision 还更差。封底后同批真线 inside 全部变 1.00。

    这里造的就是那个几何：路面占满上半部，中间一条竖直的漆线沟，一路
    通到画面底边。
    """
    h, w = 60, 120
    road = np.zeros((h, w), dtype=bool)
    road[10:, :] = True                  # ground runs to the bottom edge
    road[20:, 40:70] = False             # groove: open at the bottom only
    line = np.zeros((h, w), dtype=bool)
    line[20:, 40:70] = True              # 30 px wide: wider than the 7 px
                                         # dilation tolerance, like the real
                                         # near-field marking (half-width 17)

    kept = constrain_line_to_road(line, road)
    # the stroke is a single component, judged whole: it must survive intact
    assert int(kept.sum()) == int(line.sum()), (
        "a line leaving the frame at the bottom is paint, not an off-road blob")


def test_a_blob_off_the_side_of_the_road_is_still_dropped():
    """封底不能把"长在路外"的假线一起放进来（同一改动的负例）。"""
    h, w = 60, 80
    road = np.zeros((h, w), dtype=bool)
    road[10:, 20:60] = True              # road is a band, not the whole width
    blob = np.zeros((h, w), dtype=bool)
    blob[20:50, 62:74] = True            # sits outside the road's right edge

    kept = constrain_line_to_road(blob, road)
    assert int(kept.sum()) == 0, "off-road blobs must still be rejected"


def test_sealing_the_bottom_does_not_change_the_default_fill():
    """``seal_bottom`` 是可选臂，默认语义必须逐位不变。"""
    road = np.zeros((20, 20), dtype=bool)
    road[2:18, 2:18] = True
    road[8:12, 8:12] = False
    assert np.array_equal(fill_interior_holes(road),
                          fill_interior_holes(road, seal_bottom=False))

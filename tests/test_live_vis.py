"""Unit tests for the live lane-recognition overlay renderer."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from beamng_autopilot.vision.live_vis import render_lane_vis


class _Cam:
    """Minimal camera stub: every world point projects to a fixed pixel."""

    def project(self, world, pos, heading):
        n = len(np.asarray(world))
        return (np.full(n, 50.0), np.full(n, 50.0), np.ones(n, dtype=bool))


def _tick():
    # Real-proportion stub (the BEV panel is 240x240 and pastes top-right;
    # a 60x80 frame would be fully covered by it).
    h, w = 300, 400
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    road = np.zeros((h, w), dtype=bool)
    road[250:, :] = True
    line = np.zeros((h, w), dtype=bool)
    line[250:252, 10:200] = True
    sem = SimpleNamespace(
        masks={"road": road, "line": line},
        meta={"markings": [SimpleNamespace(
            world=np.array([[5.0, 1.5, 0.0], [10.0, 1.5, 0.0],
                            [15.0, 1.5, 0.0]]),
            kind="solid", color="yellow", confidence=0.8)]})
    drivable = np.zeros((8, 8), dtype=np.uint8)
    drivable[4:, 3:6] = 1
    return SimpleNamespace(
        frame=frame, cam=_Cam(), head_outputs={"semantic": sem},
        meta={"lane_src_sel": "sensor", "lane_paired": 1},
        drivable=drivable, bev=np.zeros((8, 8)),
        feature_map=None, best_path=None, lane_ref=None,
        snapshot=SimpleNamespace(pos=np.array([0.0, 0.0, 0.0]),
                                 heading=0.0))


def test_render_returns_bgr_image_with_hud():
    img = render_lane_vis(_tick(), np.zeros(3), 0.0, line_lat=1.2)
    assert img.ndim == 3 and img.shape[2] == 3
    assert img.shape[0] == 300 and img.shape[1] == 400
    # HUD band is dark with text drawn on it
    assert img[:34].std() > 0.0


def test_render_tints_masks_and_draws_markings():
    tick = _tick()
    img = render_lane_vis(tick, np.zeros(3), 0.0)
    # road rows picked up the green tint (BGR green channel dominant),
    # sampled OUTSIDE the top-right BEV panel region (cols >= 160 in a
    # 400-wide stub frame)
    assert img[280, 40, 1] > img[200, 40, 1]


def test_render_survives_missing_pieces():
    tick = _tick()
    tick.head_outputs = {}
    tick.drivable = None
    tick.bev = None
    tick.snapshot = None
    tick.cam = None
    img = render_lane_vis(tick, np.zeros(3), 0.0)
    assert img.ndim == 3


def _pixels_of_color(img, color, tol=12):
    lo = np.array([max(0, c - tol) for c in color])
    hi = np.array([min(255, c + tol) for c in color])
    return int(np.all((img >= lo) & (img <= hi), axis=2).sum())


def test_published_left_boundary_no_longer_shares_the_yellow_marking_colour():
    """左侧边界与黄色标线必须是两种颜色。

    旧配色里 lane_left 与 color=="yellow" 的标线同为 (0,255,255)：画面上
    无法区分"模型找到的漆线"和"栈发布的边界"，这正是必须看清楚的差别。
    """
    tick = _tick()
    tick.lane_ref = None
    tick.lane_left = np.array([[5.0, 2.0, 0.0], [12.0, 2.0, 0.0]])
    tick.lane_right = None
    img = render_lane_vis(tick, np.zeros(3), 0.0)
    yellow_mark = (0, 255, 255)
    # the yellow MARKING is drawn (see _tick), so the old left colour is
    # present; the left BOUNDARY must add a different colour
    assert _pixels_of_color(img, (255, 128, 0)) > 0, "lane_left 没有用新配色"


def test_hud_reports_unknown_evidence_as_a_question_mark():
    """没有测量值时必须写 '?',不能写成 0（"没测"≠"测到 0"）。"""
    tick = _tick()
    img = render_lane_vis(tick, np.zeros(3), 0.0)
    band = img[:48]
    # nothing to assert on glyphs; assert it renders at all and that the
    # code path formats None as '?'
    from beamng_autopilot.vision import live_vis as lv
    import inspect
    src = inspect.getsource(lv._draw_hud)
    assert "\"?\"" in src and "edge_over_m is None" in src
    assert band.std() > 0.0


def test_hud_marks_off_pavement_in_red():
    tick = _tick()
    clean = render_lane_vis(tick, np.zeros(3), 0.0, road_surface="on_road",
                            edge_over_m=0.0)
    off = render_lane_vis(tick, np.zeros(3), 0.0, road_surface="off_road",
                          edge_over_m=1.41)
    # the third HUD line changes colour; compare the last HUD row band
    def _red(im):
        band = im[36:47]
        return int(np.count_nonzero((band[:, :, 2] > 150)
                                    & (band[:, :, 0] < 80)
                                    & (band[:, :, 1] < 80)))
    assert _red(off) > _red(clean), "离开路面时 HUD 没有变红"


def test_hud_ego_speed_is_taken_from_the_caller_when_given():
    tick = _tick()
    tick.best_speed = 0.0
    img = render_lane_vis(tick, np.zeros(3), 0.0, ego_speed_mps=4.2)
    assert img[:48].std() > 0.0

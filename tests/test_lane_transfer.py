"""Small, synthetic fixtures for the real-road evaluation. No external data."""
import cv2
import numpy as np
import pytest

from beamng_autopilot.experiments.labels import (
    A2D2_IGNORE, A2D2_PAINT, IGNORE as UNKNOWN, LaneView as View, PaintPalette, RLMD_PAINT,
    lane_counts, lane_rates, roadside_pairs,
)


def palette():
    colours = tuple((i, 255 - i, 3 * i) for i in range(25))
    return PaintPalette(colours, RLMD_PAINT, (24,))


def test_exact_rgb_and_unknown_including_reversed_channels():
    p = palette()
    a = np.array([[*p.colours, (63, 50, 50)]], np.uint8)
    actual = p.decode(a)
    assert actual.tolist() == [[*range(25), 255]]
    assert np.all(p.decode(a[:, :, ::-1])[:, 1:] == UNKNOWN)
    gt, valid = p.truth(actual)
    assert np.flatnonzero(gt).tolist() == [4, 5, 7, 8, 9, 10]
    assert np.flatnonzero(~valid).tolist() == [24, 25]
    assert valid[0, 6] and not gt[0, 6]  # red line
    assert valid[0, 11] and not gt[0, 11]  # arrow


def test_audi_names_explicitly_distinguish_signs_and_ignored_classes():
    names = ("Painted driv. instr.", "Dashed line", "Rain dirt", "Solid line",
             "Curbstone", "Blurred area")
    p = PaintPalette(tuple((i, i, i) for i in range(len(names))),
                     tuple(map(names.index, A2D2_PAINT)), tuple(map(names.index, A2D2_IGNORE)))
    truth, valid = p.truth(np.arange(6, dtype=np.uint8).reshape(1, 6))
    assert np.flatnonzero(truth).tolist() == [1, 3]
    assert np.flatnonzero(~valid).tolist() == [2, 5]


@pytest.mark.parametrize("colours,paint,skip", [
    ((), (0,), ()), (((1, 1, 1),) * 2, (0,), ()), (((0, -1, 0),), (0,), ()),
    (((0, 0, 256),), (0,), ()), (((1, 1, 1),), (0,), (0,)),
    (((1, 1, 1),), (1,), ()), (((1, 1, 1),), (), ()),
])
def test_invalid_palette_fails(colours, paint, skip):
    with pytest.raises(ValueError):
        PaintPalette(colours, paint, skip)


def histogram(x):
    return np.bincount(x.ravel(), minlength=256)


def test_histogram_equivalence_including_empty_or_unobservable_images():
    p = palette()
    rng = np.random.default_rng(84)
    for choices in ([0], [255], [24, 255], [6, 11, 12], [4, 7, 9], [*range(25), 255]):
        ids = rng.choice(choices, size=(45, 67)).astype(np.uint8)
        gt, valid = p.truth(ids)
        for pred in (gt, ~gt, rng.random(size=gt.shape) < 0.12, np.zeros_like(gt)):
            expected = lane_counts(gt, pred, valid=valid)
            actual = p.counts(histogram(ids), histogram(ids[pred]))
            assert actual.pop("ignored_hits") == int((pred & ~valid).sum())
            assert actual == expected
            if not np.any(gt | (pred & valid)):
                assert lane_rates(actual["tp"], actual["fp"], actual["fn"])["iou"] is None


def test_masks_and_histograms_fail_closed():
    p = palette()
    with pytest.raises(ValueError):
        p.decode(np.zeros((2, 2, 4), np.uint8))
    with pytest.raises(ValueError):
        p.truth(np.zeros((2, 2), np.float32))
    with pytest.raises(ValueError):
        p.truth(np.array([[31]], dtype=np.uint8))
    h = histogram(np.array([0, 1, 2, 3, 4]))
    for bad in (h[:-1], h * 2, -h, np.roll(h, 50), h.astype(float)):
        with pytest.raises(ValueError):
            p.counts(h, bad)


def test_padding_is_removed_before_linear_logit_resampling():
    v = View((1, 4), (5, 2))
    a = np.full((1, 4, 3), 29, dtype=np.uint8)
    x = v.prepare(a)
    assert x.shape == (5, 2, 3)
    assert np.all(x[2] == 29) and not x[[0, 1, 3, 4]].any()
    z = np.zeros((5, 2, 3), dtype=np.float32)
    z[:, :, 2] = 100
    z[2, :, 2] = [-1, 5]
    # Class interpolation would yield two hits. Logit interpolation yields three.
    assert v.paint_mask(z).tolist() == [[False, True, True, True]]
    z[2, :, 2] = 0
    assert not v.paint_mask(z).any()
    z[2, :, 1] = 1
    z[2, :, 2] = 1
    assert not v.paint_mask(z).any()


@pytest.mark.parametrize("shape,canvas,stretch", [
    ((1080, 1920), (403, 536), False), ((51, 11), (24, 25), False),
    ((19, 7), (17, 13), True), ((3, 6), (3, 6), False),
])
def test_view_matches_three_channel_argmax(shape, canvas, stretch):
    v = View(shape, canvas, stretch)
    rng = np.random.default_rng(1822)
    scores = rng.normal(size=(*canvas, 3)).astype(np.float32)
    crop = scores[v.crop]
    reference = cv2.resize(crop, shape[::-1], interpolation=cv2.INTER_LINEAR)
    np.testing.assert_array_equal(v.paint_mask(scores), reference.argmax(-1) == 2)
    if stretch:
        assert crop.shape[:2] == canvas
    if shape == (1080, 1920):
        assert v.crop == (slice(50, 352), slice(0, 536))


def test_invalid_view_and_corrupt_logits_fail():
    with pytest.raises(ValueError):
        View((0, 100))
    v = View((3, 3), (5, 5))
    with pytest.raises(ValueError):
        v.prepare(np.zeros((3, 4, 3), np.uint8))
    for x in (np.zeros((3, 5, 5), np.float32), np.zeros((5, 5, 3), np.int32),
              np.full((5, 5, 3), np.nan, np.float32)):
        with pytest.raises(ValueError):
            v.paint_mask(x)


def make_pairs(rows, r):
    a = np.array([list(row) for row in rows])
    return roadside_pairs(a == ".", a == "#", a == "x", radius=r)


def test_pairs_respect_left_right_borders_gaps_and_dual_short_run():
    assert tuple(t.tolist() for t in make_pairs(["#......"], 2)) == ([1, 2], [5, 6])
    assert tuple(t.tolist() for t in make_pairs(["......#"], 2)) == ([5, 4], [1, 0])
    for row in ("#..-...", "#.....", ".......", "#......#", "------", "#"):
        assert not any(t.size for t in make_pairs([row], 2))
    near, far = make_pairs(["#............#"], 2)
    assert set(zip(near, far)) == {(1, 5), (2, 6), (12, 8), (11, 7)}
    assert np.unique(np.r_[near, far]).size == 8


def test_real_line_halo_drops_the_partner_too():
    near, far = make_pairs(["#.........", "-------x--"], 2)
    assert near.tolist() == [1] and far.tolist() == [5]
    assert not any(t.size for t in make_pairs(["#.........", "--x-------"], 2))


def test_random_pair_audit_against_independent_loop():
    rng = np.random.default_rng(81)
    for r in (1, 2, 3, 4):
        a = rng.choice(4, size=(64, 90), p=(0.84, 0.09, 0.01, 0.06))
        paint = np.argwhere(a == 2)
        n, f = roadside_pairs(a == 0, a == 1, a == 2, radius=r)
        expected = []
        for y, x in np.argwhere(a == 1):
            for dx in (1, -1):
                t = x + dx
                seq = []
                while 0 <= t < a.shape[1] and a[y, t] == 0:
                    seq.append(t)
                    t += dx
                dual = 0 <= t < a.shape[1] and a[y, t] == 1
                if len(seq) < (6 if dual else 3) * r:
                    continue
                for i in range(r):
                    pair = (seq[i], seq[i + 2 * r])
                    if all(np.all(((paint - [y, u]) ** 2).sum(axis=1) > r * r) for u in pair):
                        expected.append(tuple(y * a.shape[1] + u for u in pair))
        assert sorted(zip(n.tolist(), f.tolist())) == sorted(expected)
        assert len(set(n).union(f)) == 2 * len(expected)


def test_invalid_road_masks_fail():
    a = np.zeros((3, 4), bool)
    for near, curb, paint, radius in [
        (a, a, a, 0), (~a, ~a, a, 1), (a, a[1:], a, 1), (a.astype(np.uint8), a, a, 1)
    ]:
        with pytest.raises(ValueError):
            roadside_pairs(near, curb, paint, radius=radius)

"""Stage 8 I/O refactor equivalence tests.

The Stage 8 speed fix touched two things that can silently change training:

1. ``decode_comma10k_mask_rgb`` replaced ``np.isin`` with ``is_r | is_bg``.
   That is only acceptable if the produced ``(road, line, sub)`` triple is
   bit-identical, so the old expression is kept here verbatim and compared
   against the new one on real comma10k frames plus adversarial palettes.
2. ``cache_in_ram=False`` must not change what a sample decodes to. It may only
   stop the per-process dict from being populated -- otherwise the six-worker
   run is training on different data than the single-process run it replaces.

Both tests are cheap; the frame test skips when the dataset is absent.
"""
from __future__ import annotations

import numpy as np
import pytest

from road_perception.datasets import (
    IGNORE_INDEX,
    ROAD_BACKGROUND,
    ROAD_PAVED,
    SUB_NONE,
    SUB_SOLID_WHITE,
    SUB_SOLID_YELLOW,
    Comma10KDataset,
    decode_comma10k_mask_rgb,
)

REAL = r"I:\projects\beamng-autopilot\data\real_datasets\stage8_realfull\comma10k"


def _reference_decode(rgb: np.ndarray, mask_rgb: np.ndarray):
    """The pre-refactor implementation, kept as the oracle.

    Copied from ``decode_comma10k_mask_rgb`` before the ``np.isin`` removal, so
    any behavioural drift shows up as a mismatch rather than as a passing test.
    """
    m = np.asarray(mask_rgb, dtype=np.int32)
    codes = (m[:, :, 0] << 16) | (m[:, :, 1] << 8) | m[:, :, 2]

    c_road = (64 << 16) | (32 << 8) | 32
    c_line = (255 << 16) | (0 << 8) | 0
    c_undriv = (128 << 16) | (128 << 8) | 96
    c_mov = (0 << 16) | (255 << 8) | 102
    c_ego = (204 << 16) | (0 << 8) | 255

    known = np.isin(codes, (c_road, c_line, c_undriv, c_mov, c_ego))
    road = np.full(codes.shape, IGNORE_INDEX, dtype=np.uint8)
    line = np.full(codes.shape, IGNORE_INDEX, dtype=np.uint8)
    sub = np.full(codes.shape, IGNORE_INDEX, dtype=np.uint8)

    is_r = (codes == c_road) | (codes == c_line)
    is_l = codes == c_line
    is_bg = (codes == c_undriv) | (codes == c_mov) | (codes == c_ego)

    road[is_r] = ROAD_PAVED
    road[is_bg] = ROAD_BACKGROUND
    line[known & ~is_l] = 0
    line[is_l] = 1
    sub[known & ~is_l] = SUB_NONE

    if np.any(is_l):
        r_ch = rgb[:, :, 0].astype(np.float32)
        g_ch = rgb[:, :, 1].astype(np.float32)
        b_ch = rgb[:, :, 2].astype(np.float32)
        rb = r_ch - b_ch
        chroma = np.maximum(np.maximum(r_ch, g_ch), b_ch) - np.minimum(
            np.minimum(r_ch, g_ch), b_ch)
        sure_white = is_l & (chroma <= 22.0) & (rb <= 12.0)
        sure_yellow = is_l & (rb >= 32.0) & (r_ch >= 90.0)
        sub[sure_white] = SUB_SOLID_WHITE
        sub[sure_yellow] = SUB_SOLID_YELLOW
    return road, line, sub


PALETTE = {
    "road": (64, 32, 32),
    "line": (255, 0, 0),
    "undrivable": (128, 128, 96),
    "movable": (0, 255, 102),
    "ego": (204, 0, 255),
}


def _assert_identical(got, want, label: str) -> None:
    road_g, line_g, sub_g = got
    road_w, line_w, sub_w = want
    np.testing.assert_array_equal(road_g, road_w, err_msg=f"{label}: road")
    np.testing.assert_array_equal(line_g, line_w, err_msg=f"{label}: line")
    np.testing.assert_array_equal(sub_g, sub_w, err_msg=f"{label}: sub")


@pytest.mark.parametrize("name", sorted(PALETTE))
def test_single_palette_colour_is_unchanged(name: str):
    rgb = np.full((32, 48, 3), 100, dtype=np.uint8)
    mask = np.zeros((32, 48, 3), dtype=np.uint8)
    mask[...] = PALETTE[name]
    _assert_identical(decode_comma10k_mask_rgb(rgb, mask),
                      _reference_decode(rgb, mask), name)


def test_unknown_rgb_yields_full_ignore():
    """Unlisted colours must stay IGNORE in all three channels."""
    rgb = np.full((8, 8, 3), 7, dtype=np.uint8)
    mask = np.zeros((8, 8, 3), dtype=np.uint8)
    mask[...] = (1, 2, 3)  # not in the palette
    road, line, sub = decode_comma10k_mask_rgb(rgb, mask)
    for arr, nm in ((road, "road"), (line, "line"), (sub, "sub")):
        assert np.all(arr == IGNORE_INDEX), nm
    _assert_identical((road, line, sub), _reference_decode(rgb, mask), "unknown")


def test_mixed_palette_matches_reference():
    """A frame with every class present, including white and yellow lines."""
    rng = np.random.default_rng(0)
    h, w = 40, 60
    mask = np.zeros((h, w, 3), dtype=np.uint8)
    names = sorted(PALETTE)
    pick = rng.integers(0, len(names), size=(h, w))
    for i, nm in enumerate(names):
        mask[pick == i] = PALETTE[nm]
    # Some pixels deliberately off-palette.
    mask[rng.random((h, w)) < 0.05] = (9, 9, 9)
    rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    _assert_identical(decode_comma10k_mask_rgb(rgb, mask),
                      _reference_decode(rgb, mask), "mixed")
    # Line pixels must actually exist, otherwise the test proves nothing.
    assert np.count_nonzero(mask[:, :, 0] == 255) > 0


def test_white_and_yellow_subclass_split_still_applies():
    """The subclass heuristic runs only on line pixels; keep it pinned."""
    mask = np.zeros((4, 4, 3), dtype=np.uint8)
    mask[...] = PALETTE["line"]
    white = np.full((4, 4, 3), 200, dtype=np.uint8)          # neutral -> white
    yellow = np.zeros((4, 4, 3), dtype=np.uint8)
    yellow[...] = (220, 200, 60)                            # r-b large -> yellow

    _s_white = decode_comma10k_mask_rgb(white, mask)[2]
    _s_yellow = decode_comma10k_mask_rgb(yellow, mask)[2]
    assert np.all(_s_white == SUB_SOLID_WHITE)
    assert np.all(_s_yellow == SUB_SOLID_YELLOW)


def test_real_frames_match_reference():
    """Bit-exact on real comma10k frames, at full resolution."""
    import cv2
    from pathlib import Path

    img_dir = Path(REAL) / "images" / "train"
    lab_dir = Path(REAL) / "labels" / "train"
    if not img_dir.is_dir():
        pytest.skip(f"dataset absent: {img_dir}")
    stems = sorted(p.stem for p in img_dir.glob("*.png"))[:6]
    checked = 0
    for stem in stems:
        bgr = cv2.imread(str(img_dir / f"{stem}.png"), cv2.IMREAD_COLOR)
        mrg = cv2.imread(str(lab_dir / f"{stem}.png"), cv2.IMREAD_COLOR)
        if bgr is None or mrg is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mask = cv2.cvtColor(mrg, cv2.COLOR_BGR2RGB)
        _assert_identical(decode_comma10k_mask_rgb(rgb, mask),
                          _reference_decode(rgb, mask), stem)
        checked += 1
    assert checked >= 4, f"too few frames compared: {checked}"


def test_cache_in_ram_false_decodes_identically():
    """Disabling the RAM cache must not change a single sample value."""
    from pathlib import Path

    if not (Path(REAL) / "images" / "train").is_dir():
        pytest.skip("dataset absent")
    kw = dict(out_h=448, out_w=448, cache_max_side=768)
    on = Comma10KDataset(REAL, "train", cache_in_ram=True, **kw)
    off = Comma10KDataset(REAL, "train", cache_in_ram=False, **kw)
    assert len(on) == len(off) and len(on) >= 2

    for idx in (0, len(on) - 1):
        a = on[idx]
        b = off[idx]
        for key in ("image", "road", "line", "subclass", "qual_mask"):
            np.testing.assert_array_equal(
                a[key].numpy(), b[key].numpy(), err_msg=f"{key} idx={idx}")
        assert a["source_id"] == b["source_id"]
        assert a["domain"] == b["domain"]


def test_cache_in_ram_false_populates_nothing():
    """The whole point of the flag: no per-process dict in worker processes."""
    from pathlib import Path

    if not (Path(REAL) / "images" / "train").is_dir():
        pytest.skip("dataset absent")
    off = Comma10KDataset(REAL, "train", out_h=448, out_w=448,
                          cache_max_side=768, cache_in_ram=False)
    for idx in range(min(3, len(off))):
        off[idx]
    assert off._cache == {}, f"cache_in_ram=False still cached {len(off._cache)} items"

    on = Comma10KDataset(REAL, "train", out_h=448, out_w=448,
                         cache_max_side=768, cache_in_ram=True)
    on[0]
    on[0]
    assert len(on._cache) == 1, "cache_in_ram=True must still memoise"

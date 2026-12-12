"""Augmentation geometry must keep colour and label pixel-aligned."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from m5_train_seg import _augment  # noqa: E402


def _frame():
    rng = np.random.default_rng(0)
    colour = rng.integers(0, 256, (403, 536, 3), dtype=np.uint8)
    label = np.zeros((403, 536), dtype=np.uint8)
    label[:, :100] = 1
    label[180:220, 200:260] = 2
    return colour, label


def test_scale_shrink_never_pads_label_width():
    """The old row-pad ``(pad,)`` padded BOTH axes, shifting labels sideways."""
    colour, label = _frame()
    for seed in range(150):
        out = _augment((colour, label), np.random.default_rng(seed),
                       scale_jitter=0.15, white_line_aug=0.35)
        aug_colour, aug_label = out[0], out[1]
        assert aug_colour.shape == (403, 536, 3), seed
        assert aug_label.shape == (403, 536), seed
        assert set(np.unique(aug_label)) <= {0, 1, 2}, seed

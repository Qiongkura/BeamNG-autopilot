"""Both yellow extraction call sites look pixels up inside each component.

``_mask_to_markings`` used to scan the whole label image once per component.
``component_roi=True`` confines that lookup to the component's own rectangle
and returns bit-identical markings (see the equivalence test in
``test_dashed_recovery``).  The white call site already used it; these tests
pin the two yellow call sites to it as well.
"""
from __future__ import annotations

import numpy as np

import beamng_autopilot.vision.lanes as lanes
import beamng_autopilot.vision.segmentation as seg
from beamng_autopilot.vision.heads.semantic import SemanticHead
from beamng_autopilot.vision.hydra import FrameContext
from beamng_autopilot.vision.projection import default_camera


class _NoLine:
    """A segmenter that sees pavement everywhere and no line paint.

    ``detect_lines`` is replaced so the learned extractor returns nothing
    and the head falls through to its classic yellow fallback.
    """

    def predict(self, frame):
        return (np.ones(frame.shape[:2], bool),
                np.zeros(frame.shape[:2], bool))

    def detect_lines(self, *args, **kwargs):
        return []


class _NoClassic:
    """A classic detector that finds no marking."""

    def detect(self, *args, **kwargs):
        return []


def _yellow_frame():
    """A dark frame holding one long slanted yellow stroke."""
    cam = default_camera(536, 403)
    pos = np.array([24.0, -50.0, 3.0])
    rgb = np.zeros((403, 536, 3), dtype=np.uint8)
    for row in range(200, 400):
        col = 250 + (row - 200) // 6
        rgb[row, col:col + 6] = (200, 180, 20)
    return rgb, cam, pos


def _spy(monkeypatch):
    """Record (colour, component_roi) of every extraction call."""
    real = lanes._mask_to_markings
    seen = []

    def spy(*args, **kwargs):
        seen.append((args[1], kwargs.get("component_roi", False)))
        return real(*args, **kwargs)

    monkeypatch.setattr(lanes, "_mask_to_markings", spy)
    return seen


def test_learned_yellow_arm_looks_pixels_up_per_component(monkeypatch):
    rgb, cam, pos = _yellow_frame()
    seen = _spy(monkeypatch)
    yellow = np.zeros(rgb.shape[:2], dtype=bool)
    yellow[:, 250:330] = True
    kept = seg._yellow_arm_candidates(
        yellow, np.zeros_like(yellow), None, cam, pos, 0.7, pos[2],
        None, "off", {})
    assert kept, "the frame must yield a yellow candidate"
    assert seen == [("yellow", True)], seen


def test_classic_yellow_fallback_looks_pixels_up_per_component(monkeypatch):
    rgb, cam, pos = _yellow_frame()
    seen = _spy(monkeypatch)
    head = SemanticHead(segmenter=_NoLine(), lane_detector=_NoClassic(),
                        enable_evidence=False)
    ctx = FrameContext(frame_rgb=rgb, cam=cam, pos=pos, heading=0.7,
                       ground_z=float(pos[2]), role="front_main")
    out = head.run(ctx)
    assert not out.meta.get("line_errors"), out.meta.get("line_errors")
    assert out.meta.get("markings"), "the fallback must yield a yellow marking"
    assert all(m.color == "yellow" for m in out.meta["markings"])
    yellow_calls = [roi for color, roi in seen if color == "yellow"]
    assert len(yellow_calls) == 1, seen
    assert yellow_calls == [True], yellow_calls

"""斑驳树影增强（T16 §8.65）。

部署的识别模型把有树影的路面判成了背景：路面上一部分亮、一部分暗的细碎
起伏，在它见过的 125 帧训练画面里没有出现过（车道正前方那块区域的细碎
起伏最大 7.8，停车处约 10）。训练脚本原有的光照扰动都是整幅画面同一个
变换，造不出这种起伏。这些测试盯住四件事：开关关着时什么都不变；开着时
只改像素、不改标签；阴影确实是"一部分亮、一部分暗"，而不是整幅变暗；
合成出来的阴影与停车帧上量到的真实树影是同一种形态。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from scripts import m5_train_seg as tr

ROOT = Path(__file__).resolve().parents[1]


def _flat_frame(h=24, w=32, grey=120, seed=0):
    """A picture of one even grey with a road stripe, and its label."""
    rng = np.random.default_rng(seed)
    colour = np.clip(grey + rng.normal(0, 1.5, (h, w, 3)), 0, 255).astype(np.uint8)
    label = np.zeros((h, w), np.uint8)
    label[h // 2:, :] = 1
    label[h // 2:, w // 2] = 2
    return colour, label


class TestDappledShadowSwitch:
    def test_switch_off_never_draws_a_shadow(self, monkeypatch):
        """With the switch off the shadow function must not run at all.  A stand-in
        that fails when called stands in for it."""
        def _must_not_run(*_args, **_kwargs):
            raise AssertionError("the shadow was drawn although the switch is off")

        monkeypatch.setattr(tr, "_augment_dappled_shadow", _must_not_run)
        for i in range(40):
            colour, label = _flat_frame(seed=i)
            for kwargs in ({}, {"scale_jitter": 0.15}, {"lowlight": True},
                           {"white_line_aug": 0.3}, {"line_morph": True}):
                tr._augment((colour, label, None), np.random.default_rng(7), **kwargs)

    def test_the_drawn_shadow_is_reproducible_from_the_seed(self):
        """Two runs from the same seed must give the same shadowed picture, and
        a different seed a different one: the shadow's randomness comes from the
        generator the training passes in, so a run can be repeated."""
        colour, label = _flat_frame(seed=5)
        frame = (colour, label, None)
        first = tr._augment(frame, np.random.default_rng(21), dappled_shadow=True)[0]
        again = tr._augment(frame, np.random.default_rng(21), dappled_shadow=True)[0]
        np.testing.assert_array_equal(first, again)
        changed = 0
        for seed in range(40):
            other = tr._augment(frame, np.random.default_rng(seed),
                                dappled_shadow=True)[0]
            changed += int(not np.array_equal(first, other))
        assert changed >= 30

    def test_the_shadow_itself_never_touches_the_label(self):
        """The shadow step is handed the picture only.  Inside ``_augment`` the
        older geometric steps do move labels (a crop moves every pixel); what
        must hold is that the shadow adds no change of its own."""
        for i in range(30):
            colour, label = _flat_frame(seed=100 + i)
            _out = tr._augment_dappled_shadow(colour, np.random.default_rng(i))
            frame = (colour, label, None)
            off = tr._augment(frame, np.random.default_rng(i))
            on = tr._augment(frame, np.random.default_rng(i), dappled_shadow=True)
            np.testing.assert_array_equal(on[1], off[1])

    def test_switch_on_keeps_valid_pictures(self):
        for i in range(30):
            colour, label = _flat_frame(seed=200 + i)
            out = tr._augment((colour, label, None), np.random.default_rng(i),
                              dappled_shadow=True)[0]
            assert out.dtype == np.uint8
            assert out.shape == colour.shape

    def test_the_shadow_is_local_and_only_darkens(self):
        """Some of the ground must stay sunlit while some is darker; nothing may
        get brighter, because a shadow only removes light."""
        darker = lighter = 0
        both = 0
        for i in range(60):
            colour, label = _flat_frame(h=48, w=64, seed=300 + i)
            out = tr._augment_dappled_shadow(colour, np.random.default_rng(i))
            assert int(out.max()) <= int(colour.max()) + 1
            road = label == 1
            drop = colour[road].astype(int) - out[road].astype(int)
            dark_share = float((drop > 30).mean())
            lit_share = float((drop <= 1).mean())
            darker += int(dark_share > 0.1)
            lighter += int(lit_share > 0.2)
            both += int(dark_share > 0.1 and lit_share > 0.2)
        assert darker >= 20, "the shadow must reach the road in most draws"
        assert both >= 12, ("in most shadowed draws part of the road must stay "
                           "in full sun next to the shaded part", both)

    def test_the_sky_is_left_alone(self):
        """The shadow fades in from the top of the picture and reaches full
        strength at 30 % of the height.  In the training pictures the road
        first appears at about half the height (median 0.51 of 84 frames), so
        the fade protects the sky and lets the shadow reach the roadside.
        At the very top it must be practically absent."""
        worst_top, worst_rest = 0, 0
        for i in range(60):
            colour, _label = _flat_frame(h=48, w=64, seed=400 + i)
            out = tr._augment_dappled_shadow(colour, np.random.default_rng(i))
            drop = colour.astype(int) - out.astype(int)
            worst_top = max(worst_top, int(drop[:5].max()))        # top 10 %
            worst_rest = max(worst_rest, int(drop[30:].max()))     # below 62 %
        assert worst_top <= 14, worst_top
        assert worst_rest >= 60, "the shadow must be strong on the ground"


class TestDappledShadowShape:
    """The synthetic shadow next to the real one, measured the same way."""

    REAL = {"brightness_ratio": 2.13, "variation_coefficient": 0.24,
            "half_width_rows": 3, "half_width_cols": 6}

    @staticmethod
    def _grey(colour):
        return colour.astype(np.float32).mean(axis=2)

    @staticmethod
    def _shape(grey):
        import cv2
        high = grey - cv2.blur(grey, (21, 21))
        high = high - high.mean()
        f = np.fft.rfft2(high, s=(256, 256))
        ac = np.fft.fftshift(np.fft.irfft2(f * np.conj(f), s=(256, 256)).real)
        ac = ac / ac[128, 128]

        def half_width(profile):
            return next((i for i in range(1, len(profile)) if profile[i] < 0.5),
                        len(profile))

        return half_width(ac[128:, 128]), half_width(ac[128, 128:])

    def test_synthetic_shadow_matches_the_measured_real_one(self):
        """Enlarged to the size the model sees (536 x 403) the way training
        enlarges pictures, the shadow must have the contrast and the patch size
        that were measured on the stopped frame."""
        import cv2
        ratios, coeffs, rows, cols = [], [], [], []
        for i in range(80):
            small = np.full((144, 192, 3), 120, np.uint8)
            rng = np.random.default_rng(i)
            out = tr._augment_dappled_shadow(small, rng)
            big = cv2.resize(out, (536, 403), interpolation=cv2.INTER_AREA)
            # the part of the picture that shows the own lane 5..9 m ahead
            grey = self._grey(big)[256:330, 178:357]
            if grey.std() < 5:            # this draw put no shadow there
                continue
            ratios.append(float(np.percentile(grey, 95) / np.percentile(grey, 5)))
            coeffs.append(float(grey.std() / grey.mean()))
            r, c = self._shape(grey)
            rows.append(r)
            cols.append(c)
        assert len(ratios) >= 40, len(ratios)
        assert abs(float(np.median(ratios)) - self.REAL["brightness_ratio"]) < 0.5
        assert abs(float(np.median(coeffs)) - self.REAL["variation_coefficient"]) < 0.08
        assert abs(float(np.median(rows)) - self.REAL["half_width_rows"]) <= 1
        assert abs(float(np.median(cols)) - self.REAL["half_width_cols"]) <= 2


def test_the_shadow_switch_is_recorded_in_the_checkpoint(tmp_path) -> None:
    """Both checkpoints must say whether the shadow was on: checkpoints whose
    record lacks the switch cannot tell an experimental arm from its control
    (measured 2026-11-16: five arms with no record of their switches)."""
    import os
    import torch
    d = tmp_path / "runs" / "front_main"
    d.mkdir(parents=True, exist_ok=True)
    for i in range(4):
        colour = np.full((16, 20, 3), 40 + i * 5, np.uint8)
        label = np.zeros((16, 20), np.uint8)
        label[4:12, :] = 1
        np.savez(d / f"frame_{i:05d}.npz", colour=colour, label=label)
    env = dict(os.environ)
    env["BEAMNG_LOGS_DIR"] = str(tmp_path / "logs")
    common = [sys.executable, str(ROOT / "scripts" / "m5_train_seg.py"),
              "--runs", str(d), "--split", "tail", "--val-frac", "0.5",
              "--epochs", "1", "--batch", "2", "--device", "cpu",
              "--ignore-line-class", "--line-tversky-weight", "0",
              "--line-cldice-weight", "0"]
    for name, extra, expected in (("out_off", [], False),
                                  ("out_on", ["--aug-dappled-shadow"], True)):
        out = tmp_path / name
        r = subprocess.run(common + ["--out", str(out), "--metrics-run", name] + extra,
                           capture_output=True, text=True, env=env, timeout=900)
        assert r.returncode == 0, r.stdout[-800:] + r.stderr[-400:]
        for ckpt in ("checkpoint_last.pt", "best.pt"):
            blob = torch.load(out / ckpt, map_location="cpu", weights_only=True)
            assert blob["train_args"]["aug_dappled_shadow"] is expected, (name, ckpt)

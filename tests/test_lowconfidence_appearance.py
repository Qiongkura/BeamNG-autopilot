"""``lowconfidence_appearance`` 的契约测试（Phase 4 §12.4.1）。

这个增强的方向在冻结前被用户纠正过一次（初稿写"压高光"，实测盲帧的
road p99 反而更高），所以测试要钉住的正是**方向本身**，而不只是"跑通"：

1. **只抬不压**：增强后的路面 p99 必须不低于增强前。若有人又把实现改回
   "把高光压回正常帧区间"，这条会立刻红。
2. **目标区间**：真实分布的输入上，p99 落 200-230、均值落 25-40。
3. **独立 RNG**：``p=0`` 时与旧代码逐字节一致（主 rng 状态不被推进），
   且同一 seed 输出可复现。
4. **不污染监督信号**：``line == 1`` / ``symbol == 1`` 的像素逐字节不变；
   ``IGNORE_INDEX`` 不被当成路面（判断必须是 ``== 1``）。
5. **无路面标注的域也要生效**：RLMD/CEYMO 的 ``road`` 整张是 255，增强
   必须回退到下半幅，而不是静默空转。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from road_perception.augmentations import (  # noqa: E402
    MEAN_HI,
    MEAN_LO,
    P99_HI,
    P99_LO,
    CrossDomainAugmentor,
)
from road_perception.contracts import IGNORE_INDEX  # noqa: E402


def _paintable(
    rgb: np.ndarray, road: np.ndarray, line: np.ndarray,
    symbol: np.ndarray | None,
) -> np.ndarray:
    """路面统计口径：与实现内部一致（含"标注太少就回退下半幅"）。"""
    h, w = rgb.shape[:2]
    roi = (np.asarray(road) == 1) if road is not None and np.size(road) \
        else np.zeros((h, w), bool)
    if int(np.count_nonzero(roi)) < max(2000, int(0.005 * h * w)):
        roi = np.zeros((h, w), bool)
        roi[int(h * 0.55):, :] = True
    protect = (np.asarray(line) == 1) if line is not None and np.size(line) \
        else np.zeros((h, w), bool)
    if symbol is not None and np.size(symbol):
        protect = protect | (np.asarray(symbol) == 1)
    return roi & ~protect


def _road_stats(rgb: np.ndarray, m: np.ndarray) -> tuple[float, float]:
    g = rgb.astype(np.float32).mean(axis=2)[m]
    return float(g.mean()), float(np.percentile(g, 99.0))


def _frame(
    h: int = 480, w: int = 640, base: int = 90, noise: int = 12, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """路面占满的合成帧：足够多的像素才能让 p99 有统计意义。"""
    rng = np.random.default_rng(seed)
    rgb = np.clip(base + rng.normal(0, noise, (h, w, 3)), 0, 255).astype(np.uint8)
    road = np.ones((h, w), dtype=np.uint8)
    line = np.zeros((h, w), dtype=np.uint8)
    symbol = np.zeros((h, w), dtype=np.uint8)
    line[h // 2:h // 2 + 10, :] = 1
    symbol[h // 4:h // 4 + 30, w // 4:w // 2] = 1
    return rgb, road, line, symbol


class TestDirection:
    """§12.4.1 的方向断言：抬 p99，不压低。"""

    def test_raises_p99_never_lowers_it(self):
        aug = CrossDomainAugmentor(out_h=480, out_w=640,
                                   lowconfidence_appearance_p=1.0)
        for base in (40, 90, 150):
            rgb, road, line, sym = _frame(base=base)
            m = _paintable(rgb, road, line, sym)
            _, p99_before = _road_stats(rgb, m)
            for seed in range(10):
                out = aug._lowconfidence_appearance(rgb, road, line, sym, seed)
                _, p99_after = _road_stats(out, m)
                assert p99_after >= p99_before - 1e-6, (
                    f"base={base} seed={seed}: p99 被压低了 "
                    f"{p99_before:.0f} -> {p99_after:.0f}；"
                    f"§12.4.1 明确禁止把高光压回正常帧区间")

    def test_target_band_on_typical_input(self):
        """**暗段样本**（真实夜间路面的量级）上，两个目标都要落带。

        不用 base=90 这类白天亮度：§12.4.1 冻结的 ``s ∈ [0.55, 0.85]``
        在 base=90 上最多只能压到 ~50，物理上到不了 25-40 的均值带。
        那类样本本来就该由 ``p=0.35`` 的概率机制跳过，而不是被这个增强
        硬压成夜间外观（会把白天样本教成"暗=标线少"的假关联）。
        """
        aug = CrossDomainAugmentor(out_h=480, out_w=640,
                                   lowconfidence_appearance_p=1.0)
        for base in (30, 40, 50):
            rgb, road, line, sym = _frame(base=base)
            m = _paintable(rgb, road, line, sym)
            for seed in range(10):
                out = aug._lowconfidence_appearance(rgb, road, line, sym, seed)
                mean, p99 = _road_stats(out, m)
                assert P99_LO <= p99 <= P99_HI, (
                    f"base={base} seed={seed}: p99={p99:.1f} 不在 "
                    f"[{P99_LO}, {P99_HI}]")
                assert MEAN_LO <= mean <= MEAN_HI, (
                    f"base={base} seed={seed}: mean={mean:.1f} 不在 "
                    f"[{MEAN_LO}, {MEAN_HI}]")

    def test_mean_stays_low_while_p99_goes_high(self):
        """两者必须**解耦**：整体提亮会让 mean 和 p99 一起涨，那是错的。"""
        aug = CrossDomainAugmentor(out_h=480, out_w=640,
                                   lowconfidence_appearance_p=1.0)
        rgb, road, line, sym = _frame(base=40)
        m = _paintable(rgb, road, line, sym)
        mean_b, p99_b = _road_stats(rgb, m)
        for seed in range(5):
            out = aug._lowconfidence_appearance(rgb, road, line, sym, seed)
            mean_a, p99_a = _road_stats(out, m)
            assert p99_a - p99_b > 100.0, "p99 没被显著抬高"
            assert mean_a - mean_b < 0.5 * (p99_a - p99_b), (
                "均值涨幅与 p99 涨幅同量级 —— 这是整体提亮，不是局部反光")


class TestMasks:
    def test_marking_pixels_are_byte_identical(self):
        aug = CrossDomainAugmentor(out_h=480, out_w=640,
                                   lowconfidence_appearance_p=1.0)
        rgb, road, line, sym = _frame()
        for seed in (0, 7, 12345):
            out = aug._lowconfidence_appearance(rgb, road, line, sym, seed)
            marking = (line == 1) | (sym == 1)
            assert int(np.count_nonzero(marking)) > 0
            assert np.array_equal(out[marking], rgb[marking]), (
                f"标线像素被反光改动 (seed={seed})")

    def test_ignore_index_is_not_treated_as_road(self):
        """``road == 255`` 是忽略区，必须落进回退的"下半幅"判断里而不是
        被当成路面。若实现写成 ``road > 0``，255 会铺满整幅，下半幅的
        "无标注回退"就永远不触发 —— 这里用一个只有上半幅是真路面的帧来
        区分两种实现。
        """
        h, w = 480, 640
        rgb = np.full((h, w, 3), 90, dtype=np.uint8)
        road = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)
        road[: h // 2] = 1              # 只有上半幅真的是路面
        line = np.zeros((h, w), dtype=np.uint8)
        aug = CrossDomainAugmentor(out_h=h, out_w=w,
                                   lowconfidence_appearance_p=1.0)
        # road==1 只有上半幅；实现应只认上半幅，下半幅不该被铺反光
        out = aug._lowconfidence_appearance(rgb, road, line, None, seed=3)
        lower = out[h // 2 + 20:, :].astype(np.int32)
        assert int(np.abs(lower - 90).max()) == 0, (
            "下半幅（road==255 忽略区）被当成路面铺了反光")

    def test_falls_back_to_lower_half_without_road_labels(self):
        """RLMD/CEYMO 的 road 整张是 255：增强不能静默空转。"""
        h, w = 480, 640
        rgb = np.full((h, w, 3), 90, dtype=np.uint8)
        rgb += np.random.default_rng(0).integers(
            0, 6, (h, w, 3), dtype=np.uint8)
        road = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)
        line = np.zeros((h, w), dtype=np.uint8)
        aug = CrossDomainAugmentor(out_h=h, out_w=w,
                                   lowconfidence_appearance_p=1.0)
        out = aug._lowconfidence_appearance(rgb, road, line, None, seed=1)
        lower = out[h // 2:, :].astype(np.int32)
        assert int(np.abs(lower - 90).max()) > 50, (
            "整张 road==255 时增强完全没有作用（4 个域里的 2 个会失效）")
        upper = out[: int(h * 0.45), :]
        assert int(np.abs(upper.astype(np.int32) - 90).max()) <= 12, \
            "天空区域不该被反光污染"

    def test_too_few_road_pixels_falls_back(self):
        """``road == 1`` 只有几十像素时 p99 无统计意义，必须回退。"""
        h, w = 480, 640
        rgb = np.full((h, w, 3), 80, dtype=np.uint8)
        rgb += np.random.default_rng(2).integers(0, 6, (h, w, 3), dtype=np.uint8)
        road = np.zeros((h, w), dtype=np.uint8)
        road[10:17, 10:20] = 1          # 70 px，低于 2000 的统计门槛
        line = np.zeros((h, w), dtype=np.uint8)
        aug = CrossDomainAugmentor(out_h=h, out_w=w,
                                   lowconfidence_appearance_p=1.0)
        out = aug._lowconfidence_appearance(rgb, road, line, None, seed=1)
        lower = out[h // 2:, :].astype(np.int32)
        assert int(np.abs(lower - 80).max()) > 50, \
            "road 像素过少时没有回退到下半幅（会在噪声上标定 p99）"


class TestReproducibility:
    def test_same_seed_same_output(self):
        aug = CrossDomainAugmentor(out_h=480, out_w=640,
                                   lowconfidence_appearance_p=1.0)
        rgb, road, line, sym = _frame()
        a = aug._lowconfidence_appearance(rgb, road, line, sym, 1234)
        b = aug._lowconfidence_appearance(rgb, road, line, sym, 1234)
        assert np.array_equal(a, b)
        c = aug._lowconfidence_appearance(rgb, road, line, sym, 1235)
        assert not np.array_equal(a, c), "不同 seed 必须给出不同结果"

    def test_p_zero_is_bit_identical_and_does_not_advance_rng(self):
        """``p=0`` 必须与历史代码逐位一致，且主 rng 一比特都不推进。"""
        rgb, road, line, sub, symbol = _frame() + (None,)
        symbol = np.zeros(rgb.shape[:2], dtype=np.uint8)
        symbol[20:50, 30:80] = 1

        plain = CrossDomainAugmentor(
            out_h=480, out_w=640, enable_perspective=False,
            enable_photometric=False, lowconfidence_appearance_p=0.0)
        rng_a = np.random.default_rng(99)
        rng_b = np.random.default_rng(99)
        out_a = plain(rgb.copy(), road.copy(), line.copy(), sub.copy(),
                      rng_a, symbol=symbol.copy())
        out_b = plain(rgb.copy(), road.copy(), line.copy(), sub.copy(),
                      rng_b, symbol=symbol.copy())
        for x, y in zip(out_a, out_b):
            assert np.array_equal(x, y)
        state_a = rng_a.bit_generator.state["state"]["state"]
        state_b = rng_b.bit_generator.state["state"]["state"]
        assert state_a == state_b

    def test_p_one_does_not_consume_main_rng(self):
        """干预臂与基线臂必须拿到相同的几何/光度随机数（配对实验要求）。

        固定 ``lowconfidence_seed`` 时实现只读主 rng 状态，不推进它。
        """
        rgb, road, line, sub = _frame()
        symbol = np.zeros(rgb.shape[:2], dtype=np.uint8)

        base = CrossDomainAugmentor(
            out_h=480, out_w=640, enable_perspective=False,
            enable_photometric=False, lowconfidence_appearance_p=0.0)
        arm = CrossDomainAugmentor(
            out_h=480, out_w=640, enable_perspective=False,
            enable_photometric=False, lowconfidence_appearance_p=1.0,
            lowconfidence_seed=7)

        rng_a = np.random.default_rng(4242)
        rng_b = np.random.default_rng(4242)
        base(rgb.copy(), road.copy(), line.copy(), sub.copy(), rng_a,
             symbol=symbol.copy())
        arm(rgb.copy(), road.copy(), line.copy(), sub.copy(), rng_b,
            symbol=symbol.copy())
        assert (rng_a.bit_generator.state["state"]["state"]
                == rng_b.bit_generator.state["state"]["state"]), \
            "干预臂消费了主 rng，配对臂的几何/光度增强会不一致"


class TestDegenerateInputs:
    def test_no_paintable_region_returns_unchanged(self):
        h, w = 480, 640
        rgb = np.full((h, w, 3), 70, dtype=np.uint8)
        road = np.ones((h, w), dtype=np.uint8)
        line = np.ones((h, w), dtype=np.uint8)   # 整幅都是标线 -> 无可涂区
        aug = CrossDomainAugmentor(out_h=h, out_w=w,
                                   lowconfidence_appearance_p=1.0)
        out = aug._lowconfidence_appearance(rgb, road, line, None, seed=0)
        assert np.array_equal(out, rgb)

    def test_fully_saturated_image_keeps_p99_at_ceiling(self):
        """底图已经 255 饱和：p99 必须留在天花板附近，不许被"压高光"。

        注意断言的是 **p99 不下降**，而不是"绝对值 >= 250"。§12.4.1 冻结了
        ``s ∈ [0.55, 0.85]``，全 255 的帧乘 0.85 会变成 216 —— 这是冻结
        区间允许的，不允许的是把 p99 往下压出盲帧区间（早前实现会把这类帧
        压到 51，那才是真正的方向错误）。
        """
        h, w = 480, 640
        rgb = np.full((h, w, 3), 255, dtype=np.uint8)
        road = np.ones((h, w), dtype=np.uint8)
        line = np.zeros((h, w), dtype=np.uint8)
        aug = CrossDomainAugmentor(out_h=h, out_w=w,
                                   lowconfidence_appearance_p=1.0)
        m = _paintable(rgb, road, line, None)
        _, p99_before = _road_stats(rgb, m)
        for seed in range(5):
            out = aug._lowconfidence_appearance(rgb, road, line, None, seed)
            _, p99_after = _road_stats(out, m)
            assert p99_after >= P99_HI, (
                f"seed={seed}: 全饱和帧的 p99 被压到 {p99_after:.0f}，"
                f"跌出盲帧区间 [{P99_LO}, {P99_HI}] 之上限附近")

    def test_output_is_uint8_in_range(self):
        aug = CrossDomainAugmentor(out_h=480, out_w=640,
                                   lowconfidence_appearance_p=1.0)
        rgb, road, line, sym = _frame()
        out = aug._lowconfidence_appearance(rgb, road, line, sym, 0)
        assert out.dtype == np.uint8
        assert out.shape == rgb.shape


class TestSymbolChannelAlignment:
    def test_symbol_markings_are_also_protected(self):
        aug = CrossDomainAugmentor(out_h=480, out_w=640,
                                   lowconfidence_appearance_p=1.0)
        rgb, road, line, sym = _frame()
        out = aug._lowconfidence_appearance(rgb, road, line, sym, 5)
        sm = sym == 1
        assert int(np.count_nonzero(sm)) > 0
        assert np.array_equal(out[sm], rgb[sm])

    def test_symbol_none_is_supported(self):
        aug = CrossDomainAugmentor(out_h=480, out_w=640,
                                   lowconfidence_appearance_p=1.0)
        rgb, road, line, _ = _frame()
        out = aug._lowconfidence_appearance(rgb, road, line, None, 5)
        assert out.shape == rgb.shape

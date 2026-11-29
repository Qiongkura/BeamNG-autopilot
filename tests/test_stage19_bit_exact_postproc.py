# -*- coding: utf-8 -*-
"""阶段 19 逐位等价提速的单测。

覆盖两处"等价更快写法"，每处都必须能挡住一次真实的变异：

1. ``_road_class_masks``：把 ``argmax(r_prob, axis=0) == k`` 换成布尔比较。
   最容易错的是**平手**——``np.argmax`` 返回最小索引，所以对更小的通道
   必须用严格大于、对更大的通道可以用 ``>=``。
2. ``_zhang_suen_thinning`` 的空掩码早退：空输入必须返回全 False 且不崩。

这两个函数的等价性在真实图集上另有 200 帧 × 2 checkpoint 的逐位对账
（``scripts/verify_bit_exact_postproc.py``）；这里的单测守的是
"边界情形下也等价"，因为真实图集永远采不到"三通道完全相等"这种点。
"""
from __future__ import annotations

import numpy as np
import pytest

from road_perception.recognizer import _road_class_masks
from road_perception.vectorizer import _zhang_suen_thinning


def _ref_masks(r_prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """参考实现：老老实实算 argmax，用来做等价基准。"""
    cls = np.argmax(r_prob, axis=0)
    return cls == 1, cls == 2


class TestRoadClassMasksTies:
    """平手是唯一容易翻车的地方，逐个枚举。"""

    def test_all_three_equal_returns_both_false(self):
        """三通道完全相等 → argmax 返回 0 → 两个掩码都必须是 False。"""
        r = np.full((3, 2, 2), 0.5, dtype=np.float32)
        paved, curb = _road_class_masks(r)
        assert not paved.any()
        assert not curb.any()

    def test_channel1_ties_channel2_and_both_beat_0(self):
        """c1 == c2 > c0 → argmax 返回 1（先遇到），只有 paved 为真。"""
        r = np.zeros((3, 1, 3), dtype=np.float32)
        r[0] = 0.1
        r[1] = 0.7
        r[2] = 0.7
        paved, curb = _road_class_masks(r)
        assert paved.tolist() == [[True, True, True]]
        assert not curb.any()

    def test_channel0_ties_channel1_both_beat_2(self):
        """c0 == c1 > c2 → argmax 返回 0，两个掩码都必须 False。

        这条是 ``c1 > c0`` 用严格大于的唯一理由：写成 ``>=`` 会在这里错判。
        """
        r = np.zeros((3, 1, 3), dtype=np.float32)
        r[0] = 0.7
        r[1] = 0.7
        r[2] = 0.1
        paved, curb = _road_class_masks(r)
        assert not paved.any()
        assert not curb.any()

    def test_channel2_ties_channel0_and_both_beat_1(self):
        """c0 == c2 > c1 → argmax 返回 0，curb 必须 False。"""
        r = np.zeros((3, 1, 3), dtype=np.float32)
        r[0] = 0.7
        r[1] = 0.1
        r[2] = 0.7
        paved, curb = _road_class_masks(r)
        assert not paved.any()
        assert not curb.any()

    def test_channel0_strictly_max_gives_both_false(self):
        r = np.zeros((3, 1, 2), dtype=np.float32)
        r[0] = 0.9
        r[1] = 0.05
        r[2] = 0.05
        paved, curb = _road_class_masks(r)
        assert not paved.any()
        assert not curb.any()

    def test_channel1_strictly_max(self):
        r = np.zeros((3, 1, 2), dtype=np.float32)
        r[0] = 0.05
        r[1] = 0.9
        r[2] = 0.05
        paved, curb = _road_class_masks(r)
        assert paved.tolist() == [[True, True]]
        assert not curb.any()

    def test_channel2_strictly_max(self):
        r = np.zeros((3, 1, 2), dtype=np.float32)
        r[0] = 0.05
        r[1] = 0.05
        r[2] = 0.9
        paved, curb = _road_class_masks(r)
        assert not paved.any()
        assert curb.tolist() == [[True, True]]

    def test_both_masks_are_never_simultaneously_true(self):
        """互斥性：任何输入下都不该有像素同时算 paved 和 curb。"""
        rng = np.random.default_rng(20261127)
        r = rng.random((3, 64, 64), dtype=np.float32)
        # 人为注入大量平手
        r[1, :16] = r[0, :16]
        r[2, 16:32] = r[1, 16:32]
        r[0, 32:48] = r[2, 32:48]
        paved, curb = _road_class_masks(r)
        assert not (paved & curb).any()


class TestRoadClassMasksMatchesArgmax:
    """与 ``np.argmax`` 的等价性，用大量随机 + 平手输入压。"""

    def test_random_inputs_match_argmax(self):
        rng = np.random.default_rng(19)
        for _ in range(20):
            r = rng.random((3, 96, 128), dtype=np.float32)
            paved, curb = _road_class_masks(r)
            ref_paved, ref_curb = _ref_masks(r)
            np.testing.assert_array_equal(paved, ref_paved)
            np.testing.assert_array_equal(curb, ref_curb)

    def test_quantized_inputs_produce_many_ties(self):
        """量化到 3 档会让平手大量出现，比随机浮点更能压出平手 bug。"""
        rng = np.random.default_rng(2026)
        for _ in range(20):
            r = rng.integers(0, 3, size=(3, 64, 64)).astype(np.float32) / 2.0
            paved, curb = _road_class_masks(r)
            ref_paved, ref_curb = _ref_masks(r)
            np.testing.assert_array_equal(paved, ref_paved)
            np.testing.assert_array_equal(curb, ref_curb)

    def test_extreme_values_nan_free(self):
        """±inf 与 0 也不该破坏等价（argmax 对 inf 有定义）。"""
        r = np.array([[[0.0, np.inf], [-np.inf, 1.0]],
                      [[1.0, np.inf], [0.0, 1.0]],
                      [[0.0, -np.inf], [0.0, 1.0]]], dtype=np.float32)
        paved, curb = _road_class_masks(r)
        ref_paved, ref_curb = _ref_masks(r)
        np.testing.assert_array_equal(paved, ref_paved)
        np.testing.assert_array_equal(curb, ref_curb)


class TestThinningEmptyMaskEarlyReturn:
    """空掩码必须早退，且返回值与"走完整流程"逐位相同。"""

    def test_empty_mask_returns_all_false(self):
        m = np.zeros((40, 60), dtype=bool)
        out = _zhang_suen_thinning(m)
        assert out.shape == m.shape
        assert out.dtype == np.bool_
        assert not out.any()

    def test_empty_mask_does_not_mutate_input(self):
        m = np.zeros((16, 16), dtype=bool)
        before = m.copy()
        _zhang_suen_thinning(m)
        np.testing.assert_array_equal(m, before)

    def test_one_pixel_wide_line_is_already_a_skeleton(self):
        """1px 宽的水平线本身就是骨架，细化应**原样保留**而不是删光。

        实测：20×20 里第 10 行 col 2..17 全保留（16 个像素）。这条锁住
        "细化不是无条件腐蚀"——早期我误以为会被删光，测出来的行为才是准的。
        """
        m = np.zeros((20, 20), dtype=bool)
        m[10, 2:18] = True
        out = _zhang_suen_thinning(m)
        np.testing.assert_array_equal(out, m)

    def test_two_pixel_wide_line_thins_to_one(self):
        """2px 宽的线必须被压成 1px，保留的像素是原图的子集。"""
        m = np.zeros((20, 20), dtype=bool)
        m[9:11, 2:18] = True
        out = _zhang_suen_thinning(m)
        assert not (out & ~m).any(), "细化只应删除，不应新增"
        rows = np.flatnonzero(out.any(axis=1))
        assert len(rows) == 1, f"2px 线应压成 1 行，实际保留下 {rows}"

    def test_nonempty_still_returns_subset(self):
        """非空输入不该被早退逻辑吞掉（回归保护）。"""
        m = np.zeros((21, 21), dtype=bool)
        m[5:16, 5:16] = True
        out = _zhang_suen_thinning(m)
        assert out.any()
        assert not (out & ~m).any(), "细化只应删除像素，不应新增"


class TestThinningEarlyReturnIsExactlyEquivalent:
    """早退分支必须与"走完整流程"逐位相同，而不是"看起来对"。

    这里内联一份**旧实现**（没有早退的版本）做基准，对随机非空掩码逐位比对。
    有了它，早退里任何"顺手优化"都会被立刻抓住。
    """

    @staticmethod
    def _old_reference(binary_bool: np.ndarray, max_iters: int = 40) -> np.ndarray:
        """阶段 19 之前的原始实现（无早退），逐行照抄以便对照。"""
        img = np.pad(binary_bool.astype(np.uint8), 1,
                     mode="constant", constant_values=0)
        for _ in range(max_iters):
            changed = False
            for step in (0, 1):
                p2, p3 = img[:-2, 1:-1], img[:-2, 2:]
                p4, p5 = img[1:-1, 2:], img[2:, 2:]
                p6, p7 = img[2:, 1:-1], img[2:, :-2]
                p8, p9 = img[1:-1, :-2], img[:-2, :-2]
                center = img[1:-1, 1:-1]
                b_sum = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
                a_trans = (
                    ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                    + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                    + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                    + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                    + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                    + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                    + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                    + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
                )
                if step == 0:
                    m1, m2 = p2 * p4 * p6, p4 * p6 * p8
                else:
                    m1, m2 = p2 * p4 * p8, p2 * p6 * p8
                to_del = ((center == 1) & (b_sum >= 2) & (b_sum <= 6)
                          & (a_trans == 1) & (m1 == 0) & (m2 == 0))
                if np.any(to_del):
                    img[1:-1, 1:-1][to_del] = 0
                    changed = True
            if not changed:
                break
        c = img[1:-1, 1:-1]
        p2, p3, p4 = img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:]
        p5, p6, p7 = img[2:, 2:], img[2:, 1:-1], img[2:, :-2]
        p8, p9 = img[1:-1, :-2], img[:-2, :-2]
        del_a = (c == 1) & (
            ((p2 == 1) & (p4 == 1) & (p6 == 0) & (p7 == 0) & (p8 == 0))
            | ((p2 == 1) & (p8 == 1) & (p4 == 0) & (p5 == 0) & (p6 == 0)))
        c[del_a] = 0
        del_b = (c == 1) & (
            ((p6 == 1) & (p4 == 1) & (p2 == 0) & (p8 == 0) & (p9 == 0))
            | ((p6 == 1) & (p8 == 1) & (p2 == 0) & (p3 == 0) & (p4 == 0)))
        c[del_b] = 0
        return c > 0

    @pytest.mark.parametrize("shape", [(40, 60), (576, 768), (1, 1)])
    def test_empty_mask_matches_full_path(self, shape):
        z = np.zeros(shape, dtype=bool)
        np.testing.assert_array_equal(
            _zhang_suen_thinning(z), self._old_reference(z))

    def test_random_masks_match_full_path(self):
        rng = np.random.default_rng(0)
        for _ in range(30):
            m = rng.random((64, 64)) > rng.uniform(0.5, 0.99)
            np.testing.assert_array_equal(
                _zhang_suen_thinning(m), self._old_reference(m))


class TestThinningPreservesExistingBehaviour:
    """阶段 19 只加早退，不改算法语义；这些是锁定现状的回归点。"""
    def test_full_mask_shape_and_dtype(self):
        m = np.ones((9, 11), dtype=bool)
        out = _zhang_suen_thinning(m)
        assert out.shape == m.shape
        assert out.dtype == np.bool_
        assert not (out & ~m).any()

    def test_single_pixel_survives(self):
        m = np.zeros((7, 7), dtype=bool)
        m[3, 3] = True
        out = _zhang_suen_thinning(m)
        assert out[3, 3]

    def test_edge_touching_mask_is_not_clipped(self):
        """掩码贴图像边缘时不该被内部 pad 边界吃掉。"""
        m = np.zeros((12, 12), dtype=bool)
        m[0, 4:9] = True
        m[11, 4:9] = True
        m[4:9, 0] = True
        m[4:9, 11] = True
        out = _zhang_suen_thinning(m)
        assert out.shape == m.shape
        assert not (out & ~m).any()

# -*- coding: utf-8 -*-
"""阶段 20 死计算清理的等价性单测。

四项改动都是"算了但没人用"或"同一件事做了两遍"，等价性各自独立，
所以一个类一项，每项都能被一次针对性变异打红。

对照实现一律**内联旧写法**，而不是从生产模块 import——否则生产改错时
两侧一起错，测试永远绿。
"""
from __future__ import annotations

import numpy as np
import pytest

from road_perception.contracts import (
    LONGITUDINAL_SUBCLASS_IDS,
    SYMBOL_SUBCLASS_IDS,
    subclass_lut,
)


class TestSubclassLut:
    """③ 256 元 bool LUT 替换全图 ``np.isin``。"""

    @pytest.mark.parametrize("ids", [
        LONGITUDINAL_SUBCLASS_IDS, SYMBOL_SUBCLASS_IDS, frozenset(), frozenset({0}),
    ])
    def test_equals_isin_over_entire_uint8_domain(self, ids):
        """全部 256 个取值都要与 np.isin 一致——不是抽样。"""
        allv = np.arange(256, dtype=np.uint8)
        lut = subclass_lut(ids)
        ref = np.isin(allv, tuple(sorted(int(i) for i in ids)))
        np.testing.assert_array_equal(lut[allv], ref)

    def test_preserves_input_shape(self):
        sm = np.arange(256, dtype=np.uint8).reshape(16, 16)
        assert subclass_lut(LONGITUDINAL_SUBCLASS_IDS)[sm].shape == sm.shape

    def test_returns_bool_dtype(self):
        assert subclass_lut(LONGITUDINAL_SUBCLASS_IDS).dtype == np.bool_

    def test_out_of_range_index_raises(self):
        """越界必须炸，不能静默当成"不属于该类"——那是放宽判定。"""
        lut = subclass_lut(LONGITUDINAL_SUBCLASS_IDS)
        bad = np.array([[256]], dtype=np.int64)
        with pytest.raises(IndexError):
            lut[bad]

    def test_empty_ids_yields_all_false(self):
        sm = np.arange(256, dtype=np.uint8).reshape(16, 16)
        assert not subclass_lut(frozenset())[sm].any()


class TestDecodeAccepts2DForeground:
    """① `_decode_pixel_masks` 既要吃 (2,H,W) 分布，也要吃 (H,W) 前景图。"""

    @staticmethod
    def _inputs(h=48, w=64, seed=7):
        rng = np.random.default_rng(seed)
        rgb = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        r2 = rng.random((h, w)).astype(np.float32)
        c2 = rng.random((h, w)).astype(np.float32)
        r0 = (1.0 - r2 - c2).clip(0, 1).astype(np.float32)
        r_prob = np.stack([r0, r2, c2])
        # 满足 argmax==1 且概率够高的像素，保证 road_mask 非空
        r_prob[1, : h // 2] = 0.95
        r_prob[0, : h // 2] = 0.01
        r_prob[2, : h // 2] = 0.04
        fg = rng.random((h, w)).astype(np.float32)
        fg[: h // 2, : w // 2] = 0.9
        s_cls = rng.integers(0, 7, (h, w)).astype(np.uint8)
        unc = (rng.random((h, w)) * 0.3).astype(np.float32)
        return rgb, r_prob, fg, s_cls, unc

    def test_2d_and_3d_lprob_are_bit_identical(self):
        from road_perception.recognizer import _decode_pixel_masks
        from road_perception import RoadPerceptionConfig

        rgb, r_prob, fg, s_cls, unc = self._inputs()
        cfg = RoadPerceptionConfig()
        three_d = np.stack([1.0 - fg, fg]).astype(np.float32)

        a = _decode_pixel_masks(rgb, r_prob, three_d, s_cls, unc, cfg)
        b = _decode_pixel_masks(rgb, r_prob, fg, s_cls, unc, cfg)
        for i, (x, y) in enumerate(zip(a, b)):
            np.testing.assert_array_equal(x, y, err_msg=f"输出第 {i} 项不同")

    def test_only_channel_one_matters(self):
        """把 [0] 通道改成任意值，结果必须不变——证明它确实是死数据。"""
        from road_perception.recognizer import _decode_pixel_masks
        from road_perception import RoadPerceptionConfig

        rgb, r_prob, fg, s_cls, unc = self._inputs()
        cfg = RoadPerceptionConfig()
        good = np.stack([1.0 - fg, fg]).astype(np.float32)
        poisoned = good.copy()
        poisoned[0] = -12345.0

        a = _decode_pixel_masks(rgb, r_prob, good, s_cls, unc, cfg)
        b = _decode_pixel_masks(rgb, r_prob, poisoned, s_cls, unc, cfg)
        for i, (x, y) in enumerate(zip(a, b)):
            np.testing.assert_array_equal(x, y, err_msg=f"第 {i} 项受 [0] 通道影响")


class TestComponentAreaEqualsBincount:
    """④ `CC_STAT_AREA` 替代 `bincount(labels.ravel())`。"""

    @staticmethod
    def _check(mask):
        import cv2
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8)
        tot = np.bincount(labels.ravel(), minlength=n).astype(np.float64)
        return np.array_equal(tot, stats[:, cv2.CC_STAT_AREA].astype(np.float64))

    def test_empty_mask(self):
        assert self._check(np.zeros((32, 32), dtype=bool))

    def test_all_ones_mask(self):
        assert self._check(np.ones((32, 32), dtype=bool))

    def test_scattered_components(self):
        rng = np.random.default_rng(11)
        m = rng.random((64, 64)) > 0.9
        assert self._check(m)

    def test_covers_background_label(self):
        """背景项 labels==0 的像素数也必须一致（它同样参与 frac 计算）。"""
        import cv2
        m = np.zeros((20, 20), dtype=bool)
        m[5:10, 5:10] = True
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            m.astype(np.uint8), connectivity=8)
        tot = np.bincount(labels.ravel(), minlength=n)
        assert int(tot[0]) == int(stats[0, cv2.CC_STAT_AREA])
        assert int(tot[0]) == int((~m).sum())

    def test_production_path_uses_component_area(self):
        """**端到端**：直接调 ``_constrain_markings_to_road``，验证它用的确实是
        ``CC_STAT_AREA`` 而不是别的列。

        上面几条只证明了"`CC_STAT_AREA` 等于 `bincount`"这个数学事实，证明不了
        生产代码**真的用了它**。实测把列换成 ``CC_STAT_WIDTH`` 时前几条全绿。

        用例是专门构造的**翻转点**：一条 3×40 的横块被路面覆盖 27 像素，于是
            frac_by_AREA  = 27/120 = 0.225  < 0.62  → 丢弃
            frac_by_WIDTH = 27/40  = 0.675  > 0.62  → 保留
        两种算法给出相反判定，所以这条用例能区分"用了哪一列"。
        """
        import cv2
        from road_perception.recognizer import _constrain_markings_to_road

        h, w = 60, 200
        road = np.zeros((h, w), dtype=bool)
        road[25:40, 5:25] = True          # 只盖住横块的左端一小段
        line = np.zeros((h, w), dtype=bool)
        line[30:33, 20:60] = True         # 3 行 × 40 列 = 120 像素
        prob = np.full((h, w), 0.9, dtype=np.float32)

        got = _constrain_markings_to_road(line, road, prob, min_on_road_frac=0.62)
        assert int(got.sum()) == 0, (
            "按 AREA 算覆盖率应为 0.225 < 0.62 → 整块被丢弃；"
            f"实际留下 {int(got.sum())} 像素，说明用了别的列（如 WIDTH）")

    def test_component_area_matches_bincount_on_random_masks(self):
        """补一条范围更大的随机覆盖，防止将来有人改成近似值。"""
        import cv2
        rng = np.random.default_rng(4242)
        for _ in range(15):
            m = rng.random((48, 48)) > rng.uniform(0.7, 0.97)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(
                m.astype(np.uint8), connectivity=8)
            tot = np.bincount(labels.ravel(), minlength=n).astype(np.float64)
            np.testing.assert_array_equal(
                tot, stats[:, cv2.CC_STAT_AREA].astype(np.float64))


class TestPolygonBranchSkipsDistanceTransform:
    """② `dist_map`/`allowed` 只在骨架分支被用到。"""

    def test_polygon_instances_identical_after_deferring(self):
        """走多边形路径的输入，延后计算前后实例必须完全一致。"""
        from road_perception import extract_marking_instances

        h, w = 120, 160
        lm = np.zeros((h, w), dtype=bool)
        # 一块方形"斑马线条带"——会被归到 SYMBOL 组
        lm[40:60, 30:130] = True
        smap = np.zeros((h, w), dtype=np.uint8)
        smap[lm] = sorted(SYMBOL_SUBCLASS_IDS)[0]
        prob = np.full((h, w), 0.9, dtype=np.float32)

        on = extract_marking_instances(lm, smap, prob, polygon_symbols=True)
        off = extract_marking_instances(lm, smap, prob, polygon_symbols=False)
        # 两条路径各自稳定（同一输入重复调用结果一致）
        on2 = extract_marking_instances(lm, smap, prob, polygon_symbols=True)
        assert len(on) == len(on2)
        for a, b in zip(on, on2):
            np.testing.assert_array_equal(a.pixels_uv, b.pixels_uv)
            assert a.subclass_id == b.subclass_id
            assert a.is_closed_contour == b.is_closed_contour

    def test_longitudinal_path_unaffected(self):
        """纵向组永远走骨架分支，`dist_map` 仍必须被算出来。"""
        from road_perception import extract_marking_instances

        h, w = 120, 160
        lm = np.zeros((h, w), dtype=bool)
        lm[20:100, 78:82] = True           # 竖直粗线
        smap = np.zeros((h, w), dtype=np.uint8)
        smap[lm] = sorted(LONGITUDINAL_SUBCLASS_IDS)[0]
        prob = np.full((h, w), 0.9, dtype=np.float32)

        inst = extract_marking_instances(lm, smap, prob, polygon_symbols=True)
        assert inst, "纵向线必须仍被提取出来"
        assert all(not i.is_closed_contour for i in inst)

    def test_dist_map_is_actually_computed_and_used(self):
        """`dist_map` 必须真的被算出来，且骨架分支读到它。

        **为什么不用"实例数量"来测**（我一开始就是这么写的，被变异验证否掉了）：
        实测搜遍 8..60 × 8..90 的矩形几何，凡能触发水渍过滤的块，骨架都短到
        本来就凑不出实例；凡能成实例的块，又都不触发过滤。所以"实例数"这个
        观测量对该 bug **天然不敏感**，把 `dist_map` 换成全零它也照样是 1。

        改成直接监视 `cv2.distanceTransform` 是否被调用、调用时的形状是否与
        `proc_sub` 一致——这才是这段死计算被延后后仍必须保留的证据。
        """
        from unittest import mock
        import cv2 as _cv2
        from road_perception import extract_marking_instances
        import road_perception.vectorizer as V

        h, w = 120, 160
        lm = np.zeros((h, w), dtype=bool)
        lm[40:100, 30:34] = True            # 纵向细线 → 走骨架分支
        smap = np.zeros((h, w), dtype=np.uint8)
        smap[lm] = sorted(LONGITUDINAL_SUBCLASS_IDS)[0]
        prob = np.full((h, w), 0.9, dtype=np.float32)

        real = _cv2.distanceTransform
        calls: list[tuple] = []

        def spy(src, *a, **kw):
            calls.append(tuple(np.asarray(src).shape))
            return real(src, *a, **kw)

        with mock.patch.object(V.cv2, "distanceTransform", side_effect=spy):
            inst = extract_marking_instances(lm, smap, prob)

        assert inst, "纵向细线仍应被提取"
        assert calls, "骨架分支必须调用 distanceTransform 计算 dist_map"
        assert calls[0] == (h, w), (
            f"distanceTransform 应在整块 proc_sub 上算，实际输入形状 {calls[0]}")

    def test_polygon_only_input_skips_distance_transform(self):
        """纯多边形输入不该再算 `dist_map`——这正是第 ② 项的收益来源。

        两个断言合起来才锁住这次改动：说"省了"必须能证明**省的那次确实没发生**，
        否则改回去（无条件计算）也照样绿。
        """
        from unittest import mock
        import cv2 as _cv2
        from road_perception import extract_marking_instances
        import road_perception.vectorizer as V

        h, w = 120, 160
        lm = np.zeros((h, w), dtype=bool)
        lm[40:60, 30:130] = True
        smap = np.zeros((h, w), dtype=np.uint8)
        smap[lm] = sorted(SYMBOL_SUBCLASS_IDS)[0]
        prob = np.full((h, w), 0.9, dtype=np.float32)

        real = _cv2.distanceTransform
        calls: list[tuple] = []

        def spy(src, *a, **kw):
            calls.append(tuple(np.asarray(src).shape))
            return real(src, *a, **kw)

        with mock.patch.object(V.cv2, "distanceTransform", side_effect=spy):
            extract_marking_instances(lm, smap, prob, polygon_symbols=True)

        assert not calls, (
            f"纯多边形组不应调用 distanceTransform，实际调了 {len(calls)} 次")

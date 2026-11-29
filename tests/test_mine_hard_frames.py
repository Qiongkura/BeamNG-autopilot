"""``scripts/mine_hard_frames.py`` 的判据单测。

重点不是覆盖 CLI，而是钉住三件事：

1. 判据能**自动**把"内部信心崩塌"的帧排在前面（这是 2026-11-24 实拍
   验收要求：能否把 src 295-415 排进 Top 难帧）。
2. 首版那个 bug 不再复发：**绝对**亮度阈值会把整段夜间片全判成难帧
   （544/550 帧），难帧工具等于失效。必须用**相对本片分布**的判据。
3. 三条判据是并集而不是加权和 —— 不同失效模式不该互相稀释。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "mine_hard_frames", ROOT / "scripts" / "mine_hard_frames.py")
mhf = importlib.util.module_from_spec(_SPEC)
sys.modules["mine_hard_frames"] = mhf
_SPEC.loader.exec_module(mhf)


def _rec(frame: int, px: int, gray_mean: float, edge: float = 6.0) -> dict:
    return {"frame": frame, "px": px, "gray_mean": gray_mean, "edge": edge}


class TestRollingMedian:
    def test_excludes_the_frame_itself(self):
        """塌陷判据的分子是"这一帧"，分母必须是**不含这一帧**的邻域中位数。

        如果分母把当前帧算进去，一个孤立的 0 会把分母拉到接近 0，
        ratio 变成 0/0 附近的假象，判据就永远触发不了。
        用**奇数**窗口才暴露这个差别：窗口内元素为 [100,100,0,100,100]，
        含自身时中位数仍是 100（因为 0 落在正中间），所以这里特地
        选一个"含自身会改变结果"的窗口。
        """
        # 窗口 win=2 -> 覆盖索引 0..4 中的 3 个；构造含自身时结果不同：
        # vals = [10, 10, 0, 10]，索引 1、win=1 -> 窗口 [10,10,0]
        #   排除自身 -> median([10,0]) = 5.0
        #   含自身   -> median([10,10,0]) = 10.0
        vals = [10, 10, 0, 10]
        assert mhf._rolling_median(vals, 1, win=1) == 5.0

    def test_isolated_single_frame(self):
        assert mhf._rolling_median([42], 0) == 42.0

    def test_uses_only_the_window(self):
        vals = [999] * 50 + [10, 10, 10, 10, 10]
        # 索引 52 的窗口只覆盖尾部，不该被很远的 999 拖高
        assert mhf._rolling_median(vals, 52, win=2) == 10.0


class TestRelativeDarkCriterion:
    """首版 bug 的回归：整段夜间片都暗，绝对阈值会全判难帧。"""

    def test_uniformly_dark_clip_does_not_mark_every_frame(self):
        # 一段亮度高度一致、检出正常的夜间片：不该有任何低照度难帧
        recs = [_rec(i, 12000 + (i % 3) * 100, gray_mean=28.0 + 0.2 * (i % 5))
                for i in range(60)]
        scored = mhf.score_frames(recs)
        n_hard = sum(1 for r in scored if r["score"] > 0)
        assert n_hard == 0, (
            f"亮度一致的正常片被判了 {n_hard}/60 帧难帧 —— "
            f"说明又退回了绝对阈值判据（首版 544/550 就是这个 bug）")

    def test_relatively_darker_frame_is_flagged(self):
        recs = [_rec(i, 12000, gray_mean=30.0) for i in range(30)]
        recs[15] = _rec(15, 12000, gray_mean=20.0)   # 比本片中位数暗 33%
        scored = mhf.score_frames(recs)
        flagged = [r for r in scored if r["score"] > 0]
        assert [r["frame"] for r in flagged] == [15]
        assert "lowlight_blind" in scored[15]["reasons"][0]

    def test_dark_frame_without_edge_structure_is_not_flagged(self):
        # 纯黑无纹理（真的没标线）：不该被当成"低照度失明"
        recs = [_rec(i, 12000, gray_mean=30.0) for i in range(30)]
        recs[15] = _rec(15, 12000, gray_mean=10.0, edge=0.5)
        scored = mhf.score_frames(recs)
        assert not any("lowlight_blind" in r for r in scored[15]["reasons"])


class TestCollapseCriterion:
    def test_zero_detection_against_healthy_neighbours_is_top_ranked(self):
        recs = [_rec(i, 15000, gray_mean=30.0) for i in range(40)]
        for f in (18, 19, 20):
            recs[f] = _rec(f, 0, gray_mean=31.0)
        scored = mhf.score_frames(recs)
        top3 = [r["frame"] for r in sorted(
            scored, key=lambda r: -r["score"])[:3]]
        assert sorted(top3) == [18, 19, 20]

    def test_gradual_change_is_not_a_collapse(self):
        # 缓慢下降（场景真的在变）不算塌陷：比值始终 > COLLAPSE_RATIO
        recs = [_rec(i, max(9000, 15000 - i * 150), gray_mean=30.0)
                for i in range(40)]
        scored = mhf.score_frames(recs)
        collapse = [r for r in scored
                    if any("detect_collapse" in x for x in r["reasons"])]
        assert collapse == []


class TestUnionsNotWeightedSum:
    def test_multiple_reasons_are_all_listed_and_score_is_max(self):
        recs = [_rec(i, 15000, gray_mean=30.0) for i in range(40)]
        # 同时命中：相对偏暗 + 零检出
        recs[20] = _rec(20, 0, gray_mean=20.0)
        scored = mhf.score_frames(recs)
        r = scored[20]
        assert r["score"] == max(x["score"] for x in scored)
        names = " ".join(r["reasons"])
        assert "detect_collapse" in names and "zero_detect" in names

    def test_多判据命中不等于分数相加(self):
        """并集语义的**严格**断言。

        改成 `sum` 时前两版断言都漏网（一次是 `>= 0.6` 松弛下界，一次是
        上界算错）。这里改成对"只命中单条判据"的对照帧做差分：
        在**同样的邻域**下，把一条判据关掉，分数必须**不变**（因为取 max）
        或被更高那条覆盖，绝不可能是"两条相加"。
        """
        # 构造：第 20 帧零检出（命中 collapse + zero），第 10 帧正常
        recs = [_rec(i, 15000, gray_mean=30.0) for i in range(40)]
        recs[20] = _rec(20, 0, gray_mean=30.0)     # 亮度正常，只命中检出类判据
        scored = mhf.score_frames(recs)
        r = scored[20]

        # 该帧命中 collapse(0.6+1.0=1.6) 与 zero(0.4)。并集 -> 1.6；求和 -> 2.0
        assert abs(r["score"] - 1.6) < 1e-6, (
            f"score={r['score']}，并集应为 1.6（取较大者），"
            f"求和会是 2.0 —— 判据被相加了")

    def test_单判据帧分数等于该判据(self):
        """只有零检出、邻域也是零检出时，不该有塌陷加成。"""
        recs = [_rec(i, 0, gray_mean=30.0) for i in range(10)]
        scored = mhf.score_frames(recs)
        # 邻域全是 0 -> median 0 -> ratio 视为 1.0 -> 只有 zero_detect
        assert all(abs(r["score"] - 0.4) < 1e-6 for r in scored), (
            f"预期全部 0.4，实际 {[r['score'] for r in scored]}")

    def test_scores_are_monotone_in_severity(self):
        """同样命中 lowlight_blind，越暗的帧分数越高。"""
        recs = [_rec(i, 12000, gray_mean=30.0) for i in range(30)]
        recs[10] = _rec(10, 12000, gray_mean=24.0)
        recs[20] = _rec(20, 12000, gray_mean=18.0)
        scored = mhf.score_frames(recs)
        assert scored[20]["score"] > scored[10]["score"]


class TestRoadRoi:
    def test_roi_is_the_lower_part_of_the_frame(self):
        g = np.zeros((100, 80), np.uint8)
        ys, xs = mhf._road_roi(g)
        assert ys.start >= 50 and ys.stop == 100
        assert xs.start == 0 and xs.stop == 80

    def test_roi_does_not_depend_on_model_output(self):
        """难帧挖掘必须在"模型完全失败"的帧上也能工作。

        如果 ROI 来自模型自己的 road_mask，那模型全丢时 ROI 会变空，
        反而判不出难帧 —— 循环论证。这里只钉住签名：只吃灰度图。
        """
        import inspect
        sig = inspect.signature(mhf._road_roi)
        assert list(sig.parameters) == ["gray"]


class TestEdgeStrength:
    def test_flat_region_has_near_zero_edge(self):
        g = np.full((100, 80), 30, np.uint8)
        assert mhf._edge_strength(g, mhf._road_roi(g)) < 0.5

    def test_textured_region_has_higher_edge(self):
        rng = np.random.default_rng(0)
        flat = np.full((100, 80), 30, np.uint8)
        noisy = np.clip(30 + rng.normal(0, 25, (100, 80)), 0, 255).astype(np.uint8)
        roi = mhf._road_roi(flat)
        assert (mhf._edge_strength(noisy, roi)
                > 5 * mhf._edge_strength(flat, roi))


class TestImagePoolHasNoCollapseCriterion:
    """图片池没有时序，``detect_collapse`` 必须被显式关掉。

    ``--images`` 加进来是为了在 holdout 图片池上挖难帧。该判据拿
    ``_rolling_median`` 比"时间邻域"，图片池里相邻的只是文件名排序，
    算出来的 ratio 没有物理意义，可能凭空造出难帧，也可能掩盖真难帧。
    所以 ``score_frames(use_collapse=False)`` 必须彻底不产生该 reason。
    """

    def test_collapse_reason_absent_when_disabled(self):
        # 构造一个"某帧检出骤降"的序列：开判据时它会命中 collapse
        recs = [_rec(i, 12000, gray_mean=60.0) for i in range(10)]
        recs[5] = _rec(5, 0, gray_mean=60.0)   # 亮度正常、检出归零
        on = mhf.score_frames(recs, use_collapse=True)
        assert any("detect_collapse" in " ".join(r["reasons"]) for r in on)

        off = mhf.score_frames(recs, use_collapse=False)
        assert not any("detect_collapse" in " ".join(r["reasons"])
                       for r in off)

    def test_zero_detect_still_fires_when_disabled(self):
        """关掉 collapse 不等于关掉整个判据：零检出必须还在。

        这两条判据不同源——collapse 是相对邻域，zero_detect 是绝对像素数。
        只关前者，后者保留，图片池才不会漏掉"完全看不见"的帧。
        """
        recs = [_rec(i, 12000, gray_mean=60.0) for i in range(10)]
        recs[5] = _rec(5, 0, gray_mean=60.0)
        off = mhf.score_frames(recs, use_collapse=False)
        assert "zero_detect" in off[5]["reasons"][0] or any(
            "zero_detect" in x for x in off[5]["reasons"])
        assert off[5]["score"] > 0

    def test_lowlight_still_fires_when_disabled(self):
        recs = [_rec(i, 12000, gray_mean=30.0) for i in range(30)]
        recs[15] = _rec(15, 12000, gray_mean=20.0)
        off = mhf.score_frames(recs, use_collapse=False)
        flagged = [r for r in off if r["score"] > 0]
        assert [r["frame"] for r in flagged] == [15]
        assert "lowlight_blind" in off[15]["reasons"][0]

    def test_scores_identical_to_old_behaviour_when_enabled(self):
        """默认参数必须与加参数前逐位一致——不能悄悄改了视频路径。"""
        recs = [_rec(i, 12000 - i * 100, gray_mean=60.0 - i * 0.5)
                for i in range(20)]
        recs[7] = _rec(7, 0, gray_mean=40.0)
        a = mhf.score_frames(recs)
        b = mhf.score_frames(recs, use_collapse=True)
        assert [r["score"] for r in a] == [r["score"] for r in b]
        assert [r["reasons"] for r in a] == [r["reasons"] for r in b]


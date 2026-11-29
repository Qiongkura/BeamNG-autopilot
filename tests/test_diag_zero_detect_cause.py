"""``scripts/diag_zero_detect_cause.py`` 的判据单测。

锁住四件事，每一件都对应一个**已经犯过的错**：

1. **路面通道必须是 ``ROAD_PAVED``**。``road_p`` 是 3 通道
   （``0=背景, 1=ROAD_PAVED, 2=ROAD_CURB_SIDEWALK``），取 ``[-1]`` 会落到
   路缘/防撞墙上。第一版就是这么错的，于是把"整条沥青路被屏蔽掉"误读成
   "模型整片盲区"。
2. **ROI 面积过小必须拒绝下结论**。当时 ``road_roi_px`` 只占全图 0.06%
   也没有被拦下，结论才被伪证污染。这条是硬闸门。
3. **训练几何 ≠ 拉伸 ≠ 灰边方形画布**。三者必须真的不同，否则"用训练
   几何复测"这件事没有意义。
4. **死因判据的方向**：p99 极低判盲区，p99 高判阈值截断。

注意：单测只测纯函数/几何，不加载权重——这些脚本的价值在于判据正确，
不在于跑通 CLI。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "diag_zero_detect_cause", ROOT / "scripts" / "diag_zero_detect_cause.py")
dzc = importlib.util.module_from_spec(_SPEC)
sys.modules["diag_zero_detect_cause"] = dzc
_SPEC.loader.exec_module(dzc)


class TestRoadChannelSelection:
    def test_paved_is_channel_one_not_last(self):
        """真实通道语义：1=沥青路面，2=路缘/防撞墙。"""
        from road_perception.contracts import ROAD_CURB_SIDEWALK, ROAD_PAVED
        assert ROAD_PAVED == 1
        assert ROAD_CURB_SIDEWALK == 2, (
            "若路缘不再是 2，本文件的通道假设失效，必须回来重看")

    def test_select_road_channel_picks_paved_not_last(self):
        """``select_road_channel`` 必须返回通道 1，不是通道 2。

        变异锚点：把返回值改成 ``arr[-1]``，本测立即失败。
        """
        from road_perception.contracts import ROAD_CURB_SIDEWALK, ROAD_PAVED
        road = np.zeros((3, 4, 5), np.float32)
        road[0] = 0.11          # 背景
        road[ROAD_PAVED] = 0.22  # 沥青
        road[ROAD_CURB_SIDEWALK] = 0.33  # 路缘
        got = dzc.select_road_channel(road)
        assert np.allclose(got, 0.22), (
            f"应取通道 {ROAD_PAVED}（0.22），实际取到 {got[0, 0]}")

    def test_select_road_channel_passes_through_2d(self):
        """二维输入（已单通道）原样返回，不报错。"""
        a = np.arange(12, dtype=np.float32).reshape(3, 4)
        assert np.array_equal(dzc.select_road_channel(a), a)

    def test_roi_rejects_curb_when_paved_is_used(self):
        """用 ROAD_PAVED 建 ROI 时，路缘区域不得被当成路面。

        构造一张只有右下角有沥青、左侧全是路缘的概率图：正确选通道
        时 ROI 只覆盖右下角；选错通道（取 2）会盖住左边。
        """
        from road_perception.contracts import ROAD_CURB_SIDEWALK, ROAD_PAVED
        h, w = 40, 40
        road = np.zeros((3, h, w), np.float32)
        road[0] = 0.1
        road[ROAD_PAVED, 20:, 20:] = 0.9      # 右下角沥青
        road[ROAD_CURB_SIDEWALK, :, :20] = 0.9  # 左侧路缘

        roi = dzc._road_roi_mask(road[ROAD_PAVED], thr=0.5)
        assert roi[30, 30], "右下角沥青应在 ROI 内"
        assert not roi[30, 5], "左侧路缘不应被算作路面"

        wrong = dzc._road_roi_mask(road[-1], thr=0.5)   # 旧 bug：取 [-1]
        assert wrong[30, 5], "取 [-1] 确实会覆盖到路缘——这正是旧 bug"


class TestRoiGateIsHard:
    def test_tiny_roi_share_is_declared_invalid(self):
        """ROI 面积占比低于 MIN_ROAD_ROI_SHARE 时，必须判 ``invalid_roi``。

        这是把"通道选错"从"模型失明"里区分出来的唯一闸门。
        """
        assert dzc.MIN_ROAD_ROI_SHARE > 0.0
        # 全图 331776 像素里只有 205 个路面像素（0.06%），正是当时的实测值
        assert 205 / 331776 < dzc.MIN_ROAD_ROI_SHARE

    def test_tiny_roi_wins_over_blind_verdict(self):
        """**闸门优先级**：ROI 不合格时，即使 p99 很低也不能报盲区。

        这条是变异验证的锚点。把 ``classify_cause`` 里的 ROI 分支删掉、
        或挪到盲区判定之后，本测立即失败——因为那时会返回 ``3_blind``。
        第一版脚本缺的就是这道闸门：``road_roi_px`` 只占 0.06% 却照样
        给出了"真盲区"结论。
        """
        # p99 极低（本该判盲区），但 ROI 只有 0.06%
        assert dzc.classify_cause(
            p99=0.0, roi_share=205 / 331776) == "invalid_roi"
        # 同样的 p99，ROI 正常时才是盲区
        assert dzc.classify_cause(p99=0.0, roi_share=0.25) == "3_blind"

    def test_invalid_roi_cause_is_distinct_from_blind(self):
        """``invalid_roi`` 不能与 ``3_blind`` 混为同一个标签。"""
        src = (ROOT / "scripts" / "diag_zero_detect_cause.py").read_text(
            encoding="utf-8")
        assert 'invalid_roi' in src
        # 闸门必须先于盲区判定出现在函数体里
        body = src.split("def classify_cause", 1)[1]
        body = body.split("\ndef ", 1)[0]
        assert body.index('invalid_roi') < body.index('3_blind'), (
            "ROI 闸门被排到了盲区判定之后——那正是第一版的错误顺序")


class TestClassifyCauseDirection:
    def test_blind_band(self):
        assert dzc.classify_cause(p99=0.001, roi_share=0.3) == "3_blind"
        assert dzc.classify_cause(
            p99=dzc.BLIND_P99 - 1e-6, roi_share=0.3) == "3_blind"

    def test_threshold_band(self):
        assert dzc.classify_cause(
            p99=dzc.TRUNC_P99, roi_share=0.3) == "2_threshold"
        assert dzc.classify_cause(p99=0.9, roi_share=0.3) == "2_threshold"

    def test_indeterminate_band(self):
        mid = (dzc.BLIND_P99 + dzc.TRUNC_P99) / 2.0
        assert dzc.classify_cause(p99=mid, roi_share=0.3) == "indeterminate"

    def test_boundaries_are_not_mixed_up(self):
        """两条线的方向不能反：盲区线低于截断线。"""
        assert dzc.BLIND_P99 < dzc.TRUNC_P99


class TestGeometriesAreDistinct:
    def test_train_geom_differs_from_stretch(self):
        """训练几何（等比 + 零填充）与生产拉伸（改宽高比）必须不同。"""
        rgb = np.random.default_rng(0).integers(
            0, 255, (720, 1280, 3), dtype=np.uint8)
        out_h, out_w = 448, 768

        train_canvas, sc, pad = dzc._train_geom(rgb, out_h, out_w)
        assert train_canvas.shape == (out_h, out_w, 3)
        # 1280x720 等比进 768x448：横向是限制边 -> nw=768, nh=432
        assert sc == pytest.approx(768 / 1280, abs=1e-6)
        top, left = pad
        assert top > 0 and left == 0, "短边（纵向）应留上下黑边"

        import cv2
        stretch = cv2.resize(rgb, (out_w, out_h),
                             interpolation=cv2.INTER_AREA)
        assert stretch.shape == (out_h, out_w, 3)
        # 两者必须真的不一样，否则"用训练几何复测"没有意义
        assert not np.array_equal(train_canvas, stretch)

    def test_train_geom_pads_with_zero_not_gray(self):
        """训练填充值是 0（``BORDER_CONSTANT value=(0,0,0)``），不是 114。

        114 是 caffe 式的灰边，训练里从没出现过；拿它当对照组等于
        喂分布外输入，会把数字抬得虚高。

        **尺寸要选对才测得到填充**：等比因子是 ``min(out_h/h, out_w/w)``。
        200x100 进 256x128 两边都是 1.28，正好铺满、不留边（本测第一版
        就写错了）。这里用 200x100 进 256x256：纵向 2.56、横向 1.28，
        受横向限制，缩成 128x256 后在纵向留出 128 行填充。
        """
        rgb = np.full((100, 200, 3), 200, np.uint8)
        canvas, _sc, (top, _left) = dzc._train_geom(rgb, 256, 256)
        assert top > 0, "该尺寸纵向应有填充，否则这条断言测不到东西"
        assert canvas[0, 0, 0] == 0, "训练填充应为 0"
        assert canvas[255, 255, 0] == 0, "底部填充也应为 0"

    def test_letterbox_uses_gray_and_square_canvas(self):
        """``_letterbox`` 是早期版本的几何：114 灰 + 正方形画布。"""
        rgb = np.full((100, 200, 3), 200, np.uint8)
        canvas, _sc, _pad = dzc._letterbox(rgb, 128)
        assert canvas.shape == (128, 128, 3)
        assert canvas[0, 0, 0] == 114


class TestCauseDirection:
    def test_blind_threshold_below_trunc_threshold(self):
        """判据方向不能反：盲区线必须低于截断线，否则中间区间无意义。"""
        assert dzc.BLIND_P99 < dzc.TRUNC_P99

    def test_pcts_reports_tail_not_just_mean(self):
        """必须报 p99/max——只看均值会掩盖"极少数像素有高概率"。

        **尾巴要够大才能被 p99 看见**：0.5%（5/1000）落在第 99.5 百分位，
        p99 取不到它。这里用 2%（20/1000），p99 才落在高值区。
        这个细节正是本测第一版写错的地方（断言 p99>0 而实际是 0）。
        """
        a = np.zeros(1000, np.float32)
        a[:20] = 0.9                     # 2% 的像素很高
        s = dzc._pcts(a)
        assert s["mean"] < 0.05          # 均值被稀释
        assert s["max"] == pytest.approx(0.9, abs=1e-6)
        assert s["p99"] == pytest.approx(0.9, abs=1e-6), (
            "2% 的尾巴必须被 p99 看见；取不到说明百分位口径写错了")

    def test_pcts_sees_thin_tail_at_p999(self):
        """0.5% 这种更细的尾巴要靠 p999/max 才能看见。"""
        a = np.zeros(1000, np.float32)
        a[:5] = 0.9
        s = dzc._pcts(a)
        assert s["p99"] == 0.0, "0.5% 的尾巴 p99 本就取不到，这是预期行为"
        assert s["max"] == pytest.approx(0.9, abs=1e-6), "但 max 必须能看见"

    def test_pcts_handles_empty(self):
        assert dzc._pcts(np.zeros((0,), np.float32)) == {"n": 0}

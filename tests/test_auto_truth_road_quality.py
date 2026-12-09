"""路面真值的三条质量规则（``auto_truth.road_truth_quality``）及其接入。

背景（2026-12-08，原训练池 71 个目录 218 帧的全池核查）：导出器的路面门槛
只有「每帧路面像素不少于 200 个」。一帧有 480–800 个路面像素、占画面不到 3%
的帧能过这个门槛；标注成点阵的帧路面像素更多，也能过。这些帧的凭证写着
``ROAD=measured``，训练脚本把它们当完好的路面真值用。

这里钉住：

1. 三条规则各自抓住自己那一类坏帧，数值写进结果；
2. 正常好帧（合成批次）三条都不命中；
3. 缺标注 / 缺天空类时看天规则**查不了**，不当作通过；
4. 接入 ``verify_batch`` → ``channel_eligibility``：命中规则的帧不算路面合格的
   帧，批次的 ROAD 是 ``unknown``，原因里写明哪一帧命中了哪条规则；好批次的
   ROAD 仍是 ``measured``；
5. 原有的像素个数门槛保留（规则是加强，不是替换）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beamng_autopilot.experiments import auto_truth as at  # noqa: E402

H, W = 144, 192
ASPHALT = (128, 128, 128)
SKY = (128, 196, 255)
NATURE = (128, 255, 128)
#: 带类名的调色板（采集报告的形态）；合成批次的类名是小写的 ``sky``。
PALETTE = {"version": "beamng_get_annotations_v1",
           "classes": {"ASPHALT": list(ASPHALT), "SKY": list(SKY),
                       "NATURE": list(NATURE)},
           "road": [list(ASPHALT)], "line": [[255, 196, 128]]}
PALETTE["sha"] = at.palette_sha(PALETTE)


def _good_frame() -> tuple[np.ndarray, np.ndarray]:
    """下半幅是路面、上面是天空和景物的正常帧。"""
    label = np.zeros((H, W), np.uint8)
    label[72:] = 1
    ann = np.zeros((H, W, 3), np.uint8)
    ann[:48] = SKY
    ann[48:72] = NATURE
    ann[72:] = ASPHALT
    return label, ann


def _empty_frame() -> tuple[np.ndarray, np.ndarray]:
    """画面里几乎没有铺装路面，但路面像素的个数过了 200。

    按真实坏帧的数值构造（原训练池里两个被剔除的目录：每帧 479–794 个
    路面像素、占画面 1.7%–2.7%）：这里是一条 8 行 × 75 列的路面，
    600 个像素、占画面 2.2%。
    """
    label, ann = _good_frame()
    label[:] = 0
    label[136:, 58:133] = 1
    ann[:] = NATURE
    ann[:70] = SKY
    ann[136:, 58:133] = ASPHALT
    return label, ann


def _sky_frame() -> tuple[np.ndarray, np.ndarray]:
    """相机在朝天看：65% 的画面是天空色，画面底部还有一成多的路面。

    只命中看天这一条规则（路面占画面 12%，高于 5% 的线）。
    """
    label, ann = _good_frame()
    label[:] = 0
    label[128:] = 1
    ann[:] = NATURE
    ann[:94] = SKY
    ann[128:] = ASPHALT
    return label, ann


def _checker_frame() -> tuple[np.ndarray, np.ndarray]:
    """路面标注在两种类色之间逐像素交替：转换后路面成点阵。"""
    label, ann = _good_frame()
    ann[:] = NATURE
    ann[:48] = SKY
    checker = ((np.indices((H, W)).sum(axis=0) + 1) % 3 == 0)
    road = np.zeros((H, W), bool)
    road[48:] = True
    label[:] = 0
    label[road & checker] = 1
    ann[road & checker] = ASPHALT
    return label, ann


_NO_PALETTE = object()


def _batch(frames, palette=_NO_PALETTE, **scene):
    """``channel_eligibility`` / ``verify_batch`` 要的批次（只带规则用到的字段）。

    ``palette=None`` 表示批次没有调色板（看天规则查不了）；不传则用带类名的。
    """
    return {"frames": [{"frame_id": f"f{i:02d}", "label": lab, "annotation": ann}
                       for i, (lab, ann) in enumerate(frames)],
            "palette": PALETTE if palette is _NO_PALETTE else palette,
            "scene": {"label_source": "engine_verified", "road_defined": True, **scene}}


# ── 1. 三类坏帧 ─────────────────────────────────────────────────────────────
def test_an_almost_empty_road_is_caught_with_its_share():
    label, ann = _empty_frame()
    q = at.road_truth_quality(label, ann, PALETTE)
    assert q["empty"] is True and q["bad"] == ["empty"] and q["ok"] is False
    assert q["road_frac"] < at.ROAD_EMPTY_FRAC
    # 这样的帧能过原有的像素个数门槛：规则补的正是这个漏洞
    assert int((label == 1).sum()) == 8 * 75
    assert int((label == 1).sum()) >= at.ROAD_MIN_PX


def test_a_frame_that_looks_at_the_sky_is_caught():
    label, ann = _sky_frame()
    q = at.road_truth_quality(label, ann, PALETTE)
    assert q["sky"] is True and q["bad"] == ["sky"] and q["ok"] is False
    assert q["sky_frac"] > at.SKY_FRAC
    assert q["sky_checked"] is True
    assert q["empty"] is False and q["checker"] is False


def test_a_checkerboard_road_label_is_caught():
    label, ann = _checker_frame()
    q = at.road_truth_quality(label, ann, PALETTE)
    assert q["checker"] is True and q["bad"] == ["checker"] and q["ok"] is False
    assert q["checker_frac"] > at.ROAD_CHECKER_FRAC
    assert q["empty"] is False and q["sky"] is False


# ── 2. 正常好帧 ─────────────────────────────────────────────────────────────
def test_a_normal_frame_passes_all_three_rules():
    label, ann = _good_frame()
    q = at.road_truth_quality(label, ann, PALETTE)
    assert q["bad"] == [] and q["ok"] is True
    assert q["road_frac"] > at.ROAD_EMPTY_FRAC
    assert q["sky_frac"] < at.SKY_FRAC and q["sky_checked"] is True
    assert q["checker_frac"] < at.ROAD_CHECKER_FRAC


def test_the_synthetic_test_batch_is_a_good_frame_for_the_rules():
    """已有单测都用合成批次：它在三条规则下必须离阈值很远。"""
    batch = at.make_synthetic_batch(with_line=True, n_frames=2)
    palette = batch["palette"]
    for fr in batch["frames"]:
        q = at.road_truth_quality(fr["label"], fr["annotation"], palette)
        assert q["ok"] is True, q
        assert q["sky_checked"] is True          # 合成调色板的天空类名是 ``sky``
        assert q["road_frac"] > 0.4 and q["sky_frac"] < 0.4 and q["checker_frac"] < 0.1


def test_the_salt_share_counts_road_pixels_with_a_non_road_neighbour():
    block = np.zeros((5, 5), bool)
    block[1:4, 1:4] = True
    # 3x3 的块：8 个边缘像素有非路面邻居，中心没有
    assert abs(at.road_salt_share(block) - 8 / 9) < 1e-12
    assert at.road_salt_share(np.zeros((3, 3), bool)) == 0.0


# ── 3. 查不了不等于通过 ─────────────────────────────────────────────────────
def test_without_an_annotation_the_sky_rule_is_unchecked_not_passed():
    label, ann = _sky_frame()
    q = at.road_truth_quality(label, None, PALETTE)
    assert q["sky_checked"] is False and q["sky_frac"] is None and q["sky"] is False
    # 另外两条规则只看标签，照常检查：这一帧路面够、不成点阵，所以两条都没
    # 命中。看天查不了，结果里必须看得出这一点（而不是悄悄当作通过）
    assert q["empty"] is False and q["checker"] is False
    assert q["ok"] is True and q["sky_checked"] is False


def test_without_a_sky_class_the_sky_rule_is_unchecked_not_passed():
    label, ann = _sky_frame()
    palette = {"classes": {"ASPHALT": list(ASPHALT)}, "road": [list(ASPHALT)]}
    palette["sha"] = at.palette_sha(palette)
    assert at.sky_color(palette) is None
    q = at.road_truth_quality(label, ann, palette)
    assert q["sky_checked"] is False and q["sky_frac"] is None


def test_a_frame_with_good_road_cannot_be_fully_checked_without_a_sky_class():
    """好帧在缺天空类时 ok 为真，但调用方必须能看到看天没有查。"""
    label, ann = _good_frame()
    q = at.road_truth_quality(label, ann, None)
    assert q["ok"] is True and q["sky_checked"] is False


def test_the_sky_colour_comes_from_the_palette():
    """同一种颜色不是天空时不算天空：调色板说了算。"""
    label, ann = _sky_frame()
    other = (88, 144, 216)
    palette = {"classes": {"ASPHALT": list(ASPHALT), "SKY": list(other)},
               "road": [list(ASPHALT)]}
    palette["sha"] = at.palette_sha(palette)
    q = at.road_truth_quality(label, ann, palette)
    assert at.sky_color(palette) == other
    assert q["sky_checked"] is True and q["sky_frac"] == 0.0 and q["sky"] is False


def test_a_label_that_is_not_an_image_is_not_road_truth():
    for bad in (None, np.zeros(10, np.uint8), np.zeros((0, 0), np.uint8)):
        q = at.road_truth_quality(bad, None, PALETTE)
        assert q["ok"] is False and "empty" in q["bad"]


# ── 4. 接入批次判定 ─────────────────────────────────────────────────────────
def test_a_batch_with_one_bad_frame_has_an_unknown_road_channel():
    frames = [_good_frame(), _checker_frame()]
    road = at.channel_eligibility(_batch(frames))["ROAD"]
    assert road["status"] == "unknown"
    assert road["n"] == 1                       # 只有第一帧是路面合格的帧
    assert "f01: checkerboard" in road["why"] and "1 frame(s) hit" in road["why"]


def test_a_batch_of_good_frames_keeps_a_measured_road_channel():
    road = at.channel_eligibility(_batch([_good_frame(), _good_frame()]))["ROAD"]
    assert road["status"] == "measured" and road["n"] == 2


def test_the_rule_names_in_the_reason_follow_the_frame():
    frames = [_empty_frame(), _sky_frame(), _checker_frame()]
    why = at.channel_eligibility(_batch(frames))["ROAD"]["why"]
    assert "f00: empty road" in why
    assert "f01: sky" in why
    assert "f02: checkerboard" in why


def test_the_reason_says_when_the_sky_rule_could_not_be_checked():
    frames = [_empty_frame()]
    why = at.channel_eligibility(_batch(frames, palette=None))["ROAD"]["why"]
    assert "the sky rule could not be checked on 1 frame(s)" in why


def test_verify_batch_passes_the_frame_verdicts_to_the_channels():
    """导出器走的是 verify_batch：帧的结果经它传给批次判定。

    第二帧的路面标签改成点阵（图像和标注不动，所以投影、翻转、调色板等
    其它检查不受影响），批次的 ROAD 必须是 unknown，LINE 仍是 measured。
    """
    batch = at.make_synthetic_batch(with_line=True, n_frames=2)
    frame = batch["frames"][1]
    frame["label"] = _checker_frame()[0]
    frame["source_image_sha"], frame["label_sha"] = at.frame_content_shas(
        frame["rgb"], frame["label"])
    rep = at.verify_batch(batch)
    # 标签哈希与改过的标签一致：这一批没有因篡改被拒，ROAD 降级只来自规则
    assert "LABEL_TAMPERED" not in {r["code"] for r in rep["rejections"]}
    assert rep["channels"]["ROAD"]["status"] == "unknown"
    assert rep["channels"]["ROAD"]["n"] == 1
    assert rep["channels"]["LINE"]["status"] == "measured"
    assert [q["ok"] for q in rep["stats"]["road_quality"]] == [True, False]
    assert rep["stats"]["road_quality"][1]["bad"] == ["checker"]


def test_verify_batch_reports_the_road_quality_of_every_frame():
    batch = at.make_synthetic_batch(with_line=True, n_frames=2)
    rep = at.verify_batch(batch)
    assert rep["channels"]["ROAD"]["status"] == "measured"
    per_frame = rep["stats"]["road_quality"]
    assert len(per_frame) == 2
    assert all(q["ok"] for q in per_frame)
    assert all(q["sky_checked"] for q in per_frame)


def test_verify_batch_does_not_crash_when_the_rules_cannot_be_computed(monkeypatch):
    """规则计算抛异常：校验不崩，记一条拒绝，路面通道不是 measured。

    这一帧的结果必须写下来（标明是算不出来），不能留空：留空的话批次判定
    会把它再算一遍，同一个异常会在那里第二次抛出。
    """
    batch = at.make_synthetic_batch(with_line=True, n_frames=2)

    def boom(*_args, **_kw):
        raise RuntimeError("injected failure")

    monkeypatch.setattr(at, "road_truth_quality", boom)
    rep = at.verify_batch(batch)
    codes = {r["code"] for r in rep["rejections"]}
    assert "UNKNOWN_CLASS" in codes
    assert any("injected failure" in r.get("detail", "") for r in rep["rejections"])
    road = rep["channels"]["ROAD"]
    assert road["status"] == "unknown" and road["n"] == 0
    assert "could not be computed on 2 frame(s)" in road["why"]
    assert "hit a road quality rule: " not in road["why"]   # 不是「命中规则」
    assert [q.get("road_quality_failed") for q in rep["stats"]["road_quality"]] == [True, True]
    assert rep["ok"] is False


def test_a_frame_whose_rules_failed_is_not_reported_as_a_rule_hit():
    """一批里一帧命中规则、另一帧算不出来：原因里两者分开写。"""
    label, ann = _checker_frame()
    batch = _batch([(label, ann), _good_frame()])
    info = {0: {}, 1: {"road_quality": at._road_quality_failed()}}
    at._attach_road_quality(batch, info, [], {})
    info[1] = {"road_quality": at._road_quality_failed()}   # 第二帧：算不出来
    why = at.channel_eligibility(batch, frame_info=info)["ROAD"]["why"]
    assert "1 frame(s) hit a road quality rule: f00: checkerboard" in why
    assert "could not be computed on 1 frame(s)" in why
    assert "f01" not in why


# ── 5. 原有的像素个数门槛保留 ───────────────────────────────────────────────
def test_the_pixel_count_threshold_still_applies():
    """路面占比过 5% 但像素个数不够：规则没命中，原有的门槛仍然拦。"""
    label, ann = _good_frame()
    label[:] = 0
    # 2% 的画面在 144x192 上是 553 个像素，过 5% 线要 1383 个像素；
    # 用一张更小的图让「占比够、个数不够」可以同时成立
    small_lab = np.zeros((24, 24), np.uint8)
    small_lab[16:] = 1                      # 192 个像素 = 33%，但少于 200
    small_ann = np.zeros((24, 24, 3), np.uint8)
    small_ann[16:] = ASPHALT
    q = at.road_truth_quality(small_lab, small_ann, PALETTE)
    assert q["ok"] is True
    road = at.channel_eligibility(_batch([(small_lab, small_ann)]))["ROAD"]
    assert road["status"] == "unknown" and road["n"] == 0


def test_the_pixel_count_threshold_alone_let_a_near_empty_frame_through():
    """这条测试记录修复前的漏洞：只有像素个数门槛时，一帧 6x4 的路面能过。"""
    label, _ann = _empty_frame()
    assert int((label == 1).sum()) >= at.ROAD_MIN_PX


def test_the_rule_thresholds_are_the_screened_values():
    assert at.ROAD_EMPTY_FRAC == 0.05
    assert at.SKY_FRAC == 0.60
    assert at.ROAD_CHECKER_FRAC == 0.40


if __name__ == "__main__":
    raise SystemExit("run with pytest")

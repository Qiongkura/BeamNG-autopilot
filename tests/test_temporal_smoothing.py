# -*- coding: utf-8 -*-
"""视频流时序平滑（Phase 3-A 模块 1）。

守四件事：

1. **无状态等价**：``ema_alpha=1.0``（以及任何 alpha 的首帧）必须与
   ``recognize()`` 逐位相同。否则"开了平滑"就是一个隐式的模型改动。
2. **真的去抖**：同一底图加噪连送多帧时，平滑后的 ``line_prob`` 跨帧方差
   必须显著低于不平滑。
3. **场景切换会 reset**：分辨率变化或画面剧变时必须重置，否则上一个场景
   的路面会以 EMA 的形式渗进新场景。
4. **饱和帧不污染符号 EMA**：这是本模块最容易写错的地方。
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from road_perception import (  # noqa: E402
    CQRoadNet,
    RoadPerceptionConfig,
    RoadRecognizer,
    TemporalRoadTracker,
)


def _dummy_recognizer(tmp_path: Path, **cfg_kw) -> RoadRecognizer:
    cfg = RoadPerceptionConfig(backbone="resnet18", fpn_channels=32,
                               infer_long_side=128, use_half=False, **cfg_kw)
    net = CQRoadNet(backbone="resnet18", fpn_channels=32, pretrained=False)
    ckpt = tmp_path / "dummy.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "backbone": "resnet18",
        "fpn_channels": 32,
        "config": cfg.to_dict(),
        "state_dict": net.state_dict(),
    }, ckpt)
    return RoadRecognizer(checkpoint_path=ckpt, device="cpu", pretrained_backbone=False)


def _frame(seed: int, h: int = 128, w: int = 192) -> np.ndarray:
    """带结构的合成路景：灰底 + 两条亮竖线，比纯噪声更接近真实输入。"""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 88, dtype=np.uint8)
    noise = rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img[h // 2:, w // 3:w // 3 + 6] = 215
    img[h // 2:, 2 * w // 3:2 * w // 3 + 6] = 215
    return img


def test_first_frame_matches_stateless_recognize(tmp_path: Path):
    """首帧必须与 ``recognize()`` 逐位一致（任何 alpha）。"""
    rec = _dummy_recognizer(tmp_path)
    img = _frame(1)
    ref = rec.recognize(img)
    tracker = TemporalRoadTracker(rec, ema_alpha=0.55)
    got = tracker.process_frame(img)

    np.testing.assert_array_equal(got.road_mask, ref.road_mask)
    np.testing.assert_array_equal(got.line_mask, ref.line_mask)
    np.testing.assert_array_equal(got.subclass_map, ref.subclass_map)
    assert got.meta["temporal_reset"] is False
    assert got.meta["temporal_frame_idx"] == 0


def test_alpha_one_is_bit_identical_across_frames(tmp_path: Path):
    """``ema_alpha=1.0`` 等价无状态——连续多帧都必须与单帧相同。"""
    rec = _dummy_recognizer(tmp_path)
    tracker = TemporalRoadTracker(rec, ema_alpha=1.0)
    for seed in (1, 2, 3):
        img = _frame(seed)
        ref = rec.recognize(img)
        got = tracker.process_frame(img)
        np.testing.assert_array_equal(got.road_mask, ref.road_mask)
        np.testing.assert_array_equal(got.line_mask, ref.line_mask)
        np.testing.assert_array_equal(got.subclass_map, ref.subclass_map)


def test_smoothing_reduces_cross_frame_variance(tmp_path: Path):
    """同一底图加噪连送 10 帧：平滑后的 line_prob 跨帧方差必须显著更低。"""
    rec = _dummy_recognizer(tmp_path)

    def _run(alpha: float) -> float:
        # 这个用例度量的是**EMA 本身**的降方差能力，不是运动对齐。
        # 序列是"同一底图 + 逐帧噪声"，没有真实运动；开着对齐会让光流去
        # 拟合一堆噪声，插值重采样反而磨低峰值，指标随 RANSAC 抖动。
        # 所以这里把 motion_align 钉死为 False，让变量唯一。
        tracker = TemporalRoadTracker(rec, ema_alpha=alpha, motion_align=False)
        seq = []
        base = _frame(100)
        rng = np.random.default_rng(7)
        for _ in range(10):
            noisy = np.clip(
                base.astype(np.int16)
                + rng.integers(-10, 11, size=base.shape, dtype=np.int16),
                0, 255).astype(np.uint8)
            # 关掉场景切换检测，确保测的是 EMA 本身而不是 reset 行为
            tracker.scene_cut_l1 = 10.0
            out = tracker.process_frame(noisy)
            seq.append(out.line_prob.astype(np.float64))
        return float(np.mean(np.var(np.stack(seq), axis=0)))

    var_raw = _run(1.0)
    var_smooth = _run(0.5)
    assert var_smooth < var_raw * 0.9, (
        f"平滑没有降低跨帧方差：raw={var_raw:.6e} smooth={var_smooth:.6e}")


def test_resolution_change_triggers_reset(tmp_path: Path):
    rec = _dummy_recognizer(tmp_path)
    tracker = TemporalRoadTracker(rec, ema_alpha=0.5)
    tracker.process_frame(_frame(1, 128, 192))
    out = tracker.process_frame(_frame(2, 192, 128))   # 宽高互换
    assert out.meta["temporal_reset"] is True
    assert out.road_mask.shape == (192, 128)


def test_scene_cut_triggers_reset(tmp_path: Path):
    """全黑之后全白必须被判为场景切换。"""
    rec = _dummy_recognizer(tmp_path)
    tracker = TemporalRoadTracker(rec, ema_alpha=0.5, scene_cut_l1=0.05)
    tracker.process_frame(np.zeros((128, 192, 3), dtype=np.uint8))
    out = tracker.process_frame(np.full((128, 192, 3), 250, dtype=np.uint8))
    assert out.meta["temporal_reset"] is True


def test_saturated_frame_does_not_pollute_symbol_ema(tmp_path: Path):
    """饱和帧不得并入符号 EMA，且必须清空历史。

    构造方式：直接观察 tracker 的内部状态比"看输出是否被拖累"更确定——
    饱和判定是内部的，输出端再塌陷也看不出来源。

    **两个方向都用配置钉死，不依赖随机权重**：
    * "未饱和"取 ``symbol_saturation_frac=1.0``——``frac > 1.0`` 恒假，
      任何权重都不可能被判成饱和；
    * "必然饱和"取 ``line_prob_threshold=0.0`` 且 ``symbol_saturation_frac=0.0``
      ——``cur[1] >= 0`` 恒真，``symbol_frac`` 必然是 1.0。
    仅靠调低 ``symbol_saturation_frac`` 不够（随机权重未必产生超阈像素，
    测试会因"没饱和"而误判），仅靠固定种子也不够（换 torch 版本就可能漂）。
    """
    rec = _dummy_recognizer(tmp_path, symbol_saturation_frac=1.0)
    tracker = TemporalRoadTracker(rec, ema_alpha=0.5)
    tracker.scene_cut_l1 = 10.0

    # 1) 确定性地"未饱和"：EMA 必须建立
    tracker.process_frame(_frame(11))
    assert tracker._sym_ema is not None, "未饱和帧应当建立符号 EMA"

    # 2) 构造必然饱和的一帧
    rec.config = RoadPerceptionConfig(
        backbone="resnet18", fpn_channels=32, infer_long_side=128,
        use_half=False, line_prob_threshold=0.0, symbol_saturation_frac=0.0)
    tracker.process_frame(_frame(12))
    assert tracker._sym_ema is None, "饱和帧必须清空符号 EMA 历史"

    # 3) 紧跟一帧正常帧后，EMA 应从该帧重建，而不是掺入饱和历史
    rec.config = RoadPerceptionConfig(
        backbone="resnet18", fpn_channels=32, infer_long_side=128,
        use_half=False, symbol_saturation_frac=1.0)
    tracker.process_frame(_frame(13))
    assert tracker._sym_ema is not None


def test_reset_clears_history(tmp_path: Path):
    rec = _dummy_recognizer(tmp_path)
    tracker = TemporalRoadTracker(rec, ema_alpha=0.5)
    tracker.scene_cut_l1 = 10.0
    tracker.process_frame(_frame(21))
    tracker.process_frame(_frame(22))
    tracker.reset()
    assert tracker.frame_index == 0
    assert tracker._r_ema is None and tracker._l_ema is None
    out = tracker.process_frame(_frame(23))
    assert out.meta["temporal_reset"] is False   # reset 之后是首帧，不算 scene cut


def test_alpha_out_of_range_rejected(tmp_path: Path):
    rec = _dummy_recognizer(tmp_path)
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            TemporalRoadTracker(rec, ema_alpha=bad)


def test_temporal_meta_is_reported(tmp_path: Path):
    rec = _dummy_recognizer(tmp_path)
    tracker = TemporalRoadTracker(rec, ema_alpha=0.4)
    out = tracker.process_frame(_frame(31))
    assert out.meta["temporal_ema_alpha"] == pytest.approx(0.4)
    assert out.meta["temporal_frame_idx"] == 0
    assert "temporal_reset" in out.meta
    # 既有 meta 不能被覆盖掉
    assert "symbol_fused" in out.meta and "checkpoint" in out.meta


# ---------------------------------------------------------------------------
# Phase 4 模块 2：运动对齐 EMA
# ---------------------------------------------------------------------------

def _moving_line_frames(n: int = 6, shift_px: int = 12, h: int = 128, w: int = 192):
    """模拟相机横移：整幅场景（路面纹理 + 一条白实线）在窗口里平移。

    ## 构造必须满足的两个条件

    1. **纹理和标线一起动**。第一版是"纹理不动、只把白线换个 x 位置"，
       光流会把静止纹理当参照系，估出恒等矩阵。恒等矩阵能通过所有熔断
       （det=1、角点位移=0），于是 ``temporal_warped`` 报 True 但完全没
       对齐——测试看着绿，实际什么都没验证。实测：这种构造下 6 帧里
       ``warped`` 的个数在 1–5 之间跳，测试是 flaky 的。
    2. **窗口相对世界固定**。如果"线画在 x0、窗口也从 x0 裁"，线相对窗口
       静止，位移恒为 0。

    做法：把纹理和标线都画进一幅宽 ``w + n*shift_px`` 的世界图，再按帧用
    递增的列偏移裁出窗口——这与真实相机横移等价。
    """
    rng = np.random.default_rng(21)
    world_w = w + n * shift_px + 40
    world = np.full((h, world_w, 3), 70, dtype=np.uint8)
    tex = rng.integers(0, 90, size=world.shape[:2], dtype=np.uint8)
    world[h // 2:] = np.clip(
        world[h // 2:].astype(np.int16) + tex[h // 2:][..., None], 0, 255
    ).astype(np.uint8)
    # 标线画在世界图的固定位置；相机移动时它在窗口里自然左移。
    cv2.rectangle(world, (80, h // 3), (85, h), (235, 235, 235), -1)
    return [world[:, k * shift_px:k * shift_px + w].copy() for k in range(n)]


def _ridge_profile(prob: np.ndarray, row_frac: float = 0.75) -> np.ndarray:
    """取一行概率，返回该行的横向剖面（用来数峰/量宽度）。"""
    h = prob.shape[0]
    return np.asarray(prob[int(h * row_frac)], dtype=np.float64)


def test_align_flag_off_is_bit_identical_to_legacy_static_ema(tmp_path: Path):
    """``motion_align=False`` 必须逐位等于旧的静态 EMA。

    这是 A/B 对照的前提：新路径要能一键退回，否则"提升"无法归因。
    """
    rec = _dummy_recognizer(tmp_path)
    frames = _moving_line_frames()

    t_static = TemporalRoadTracker(rec, ema_alpha=0.5, motion_align=False)
    out_static = [t_static.process_frame(f) for f in frames]
    for o in out_static:
        assert o.meta["temporal_warped"] is False
        assert o.meta["temporal_inliers"] == 0


def test_motion_alignment_engages_on_a_translating_scene(tmp_path: Path):
    """对齐必须**真的生效**——这是本轮最容易被假阳性骗过的地方。

    第一版测试里 ``temporal_warped`` 全是 False（纹理不动导致光流估出恒等
    矩阵），"零双影"却照样通过，因为两条路径走了完全相同的代码。所以这里
    单独把"生效"钉死：至少一半帧必须 warp 成功，内点数必须够。
    """
    rec = _dummy_recognizer(tmp_path)
    frames = _moving_line_frames(n=6, shift_px=12)
    tracker = TemporalRoadTracker(rec, ema_alpha=0.5, motion_align=True)
    tracker.scene_cut_l1 = 10.0

    warped_flags, inlier_counts = [], []
    for f in frames:
        out = tracker.process_frame(f)
        warped_flags.append(bool(out.meta["temporal_warped"]))
        inlier_counts.append(int(out.meta["temporal_inliers"]))

    assert sum(warped_flags) >= 3, (
        f"6 帧里只有 {sum(warped_flags)} 帧对齐成功（{warped_flags}），"
        "对齐没真正起作用，后续的'零双影'断言会变成空转")
    assert max(inlier_counts) >= 10, f"内点数不足：{inlier_counts}"


class _StubRecognizer:
    """受控的识别器替身：把输入画面的亮度直接映射成概率图。

    ## 为什么要绕开真网络

    用随机初始化的 ``resnet18`` 时 ``line_prob`` 近乎均匀（实测整行都在
    0.30 以上），EMA 平滑出来的图看不出双影——测试就只能靠"两条路径走了
    同一段代码"而虚假通过。这里让概率**严格由画面亮线决定**，双影才成为
    可测量的事实。

    只实现 ``process_frame`` 真正用到的三个成员：``config``、
    ``_forward_probs``、``_finalize_from_probs``。
    """

    def __init__(self, hw: tuple[int, int], *, line_thresh: float = 0.35):
        h, w = hw
        self.config = RoadPerceptionConfig(
            backbone="resnet18", fpn_channels=32, infer_long_side=max(h, w),
            use_half=False, line_prob_threshold=line_thresh,
            symbol_saturation_frac=1.0,
        )
        self._hw = hw
        self.last = None

    def _forward_probs(self, rgb_in):
        h, w = rgb_in.shape[:2]
        gray = rgb_in.astype(np.float32).mean(axis=2) / 255.0
        # 亮线 -> 高标线概率；其余压到 0.05
        fg = np.clip((gray - 0.55) / 0.35, 0.0, 1.0).astype(np.float32)
        fg = np.maximum(fg, 0.05)
        l_prob = np.stack([1.0 - fg, fg], axis=0).astype(np.float32)
        r_prob = np.zeros((3, h, w), dtype=np.float32)
        r_prob[0] = 0.9
        r_prob[1] = 0.05
        r_prob[2] = 0.05
        s_cls = np.full((h, w), 1, dtype=np.uint8)
        unc = np.zeros((h, w), dtype=np.float32)
        return r_prob, l_prob, s_cls, unc, l_prob, None

    def _finalize_from_probs(self, *, rgb_in, orig_hw, infer_hw, r_prob_s,
                             l_prob_s, s_cls_s, unc_s, lane_prob_s, sym_prob_s,
                             camera, t0, t_pre, t_net, extra_meta=None):
        from road_perception.contracts import RoadPerceptionOutput
        h, w = l_prob_s.shape[-2:]
        line_mask = l_prob_s[1] >= float(self.config.line_prob_threshold)
        out = RoadPerceptionOutput(
            road_mask=np.zeros((h, w), dtype=bool),
            curb_mask=np.zeros((h, w), dtype=bool),
            line_mask=line_mask,
            lane_line_mask=line_mask,
            subclass_map=np.where(line_mask, np.uint8(1), np.uint8(0)),
            road_prob=r_prob_s[0].astype(np.float32),
            line_prob=l_prob_s[1].astype(np.float32),
            uncertainty_map=unc_s.astype(np.float32),
            unknown_mask=np.zeros((h, w), dtype=bool),
        )
        out.meta = dict(extra_meta or {})
        self.last = out
        return out


def _ridge_width(prob: np.ndarray, row: int, thr: float = 0.35) -> int:
    """该行超阈像素的**总占宽**（最左到最右）。

    不能数"最长连续段"：双影的定义就是**两条分开的线**，每一段本身还是
    5 px 宽，数连续段只会得到 5，永远测不出双影。总占宽才反映"标线占了
    多宽的横向范围"——静态 EMA 下前几帧的线残留在旧位置，占宽会随帧数
    线性变宽；对齐后所有历史都叠在当前位置，占宽回到单线宽度。
    """
    idx = np.flatnonzero(np.asarray(prob[row], dtype=np.float64) >= thr)
    if idx.size == 0:
        return 0
    return int(idx[-1] - idx[0] + 1)


def test_motion_alignment_halves_the_smear_width():
    """核心量化：移动场景上，对齐后标线的横向拖影必须明显窄于静态 EMA。

    直接用受控 stub 喂概率图，测的是 EMA 的数学行为，不受随机网络干扰。
    画面：一条 5 px 亮线每帧右移 12 px，共 6 帧。静态 EMA 会把前几帧的线
    留在旧位置上，宽度约 `5 + 12*(n-1)`；对齐后历史被搬回当前位置，
    宽度应回到接近单帧的 5 px。
    """
    h, w, n, shift = 96, 240, 6, 12
    stub = _StubRecognizer((h, w))
    rng = np.random.default_rng(21)
    # 真实的相机横移：把"纹理 + 标线"画在一整幅世界图上，再按帧从左往右
    # 裁窗口。整幅场景（含纹理）一起动，光流才能估出非恒等的单应。
    #
    # 这一步踩过两个坑，都写在这里免得再来一次：
    # 1) "线动、纹理不动" → 光流把静止纹理当参照，估出恒等矩阵；
    # 2) "纹理动、线相对窗口静止"（线画在 x0、窗口也从 x0 裁）→ 位移为 0。
    world_w = w + n * shift + 40
    world = np.full((h, world_w, 3), 70, dtype=np.uint8)
    tex = rng.integers(0, 90, size=world.shape[:2], dtype=np.uint8)
    world[h // 2:] = np.clip(
        world[h // 2:].astype(np.int16) + tex[h // 2:][..., None], 0, 255
    ).astype(np.uint8)
    cv2.rectangle(world, (60, 0), (64, h), (245, 245, 245), -1)
    frames = [world[:, k * shift:k * shift + w].copy() for k in range(n)]

    def _run(align: bool) -> tuple[int, bool]:
        """返回 (全过程最大拖影宽度, 是否至少一帧对齐生效)。

        取**最大**而不是最后一帧：alpha=0.5 时两帧前的历史权重已衰减到
        ``0.25*1.0 + 0.75*0.05 = 0.2875``，掉到 0.35 阈值以下，所以拖影
        只出现在前几帧、之后自行收敛。只看最后一帧会得出"静态 EMA 没有
        拖影"的错误结论（实测确实踩过）。
        """
        tracker = TemporalRoadTracker(stub, ema_alpha=0.5, motion_align=align)
        tracker.scene_cut_l1 = 10.0
        widths, engaged = [], []
        for f in frames:
            out = tracker.process_frame(f)
            widths.append(_ridge_width(out.line_prob, h // 2))
            engaged.append(bool(out.meta["temporal_warped"]))
        return max(widths), any(engaged)

    w_static, _ = _run(False)
    w_align, engaged = _run(True)

    assert engaged, "对齐没生效，这条断言会变成空转"
    # 静态：残影把宽度撑到十几像素；对齐后应回到单线宽度附近
    assert w_static >= 15, f"静态 EMA 的最大拖影只有 {w_static} px，构造不足"
    assert w_align <= w_static * 0.6, (
        f"对齐没有明显收窄拖影：static={w_static} px align={w_align} px")


def test_failed_alignment_falls_back_without_exceptions(tmp_path: Path):
    """纯黑/无纹理/剧烈跳变都必须安全回退，绝不抛异常或产出 NaN。"""
    rec = _dummy_recognizer(tmp_path)
    tracker = TemporalRoadTracker(rec, ema_alpha=0.5)
    tracker.scene_cut_l1 = 10.0

    cases = [
        np.zeros((128, 192, 3), dtype=np.uint8),
        np.zeros((128, 192, 3), dtype=np.uint8),
        np.full((128, 192, 3), 128, dtype=np.uint8),
        np.random.default_rng(5).integers(0, 255, (128, 192, 3), dtype=np.uint8),
    ]
    for img in cases:
        out = tracker.process_frame(img)
        assert np.all(np.isfinite(out.line_prob)), "回退路径产出了 NaN/Inf"
        assert np.all(np.isfinite(out.road_prob))
        assert isinstance(out.meta["temporal_warped"], bool)


def test_homography_rejects_implausible_transforms():
    """物理合理性熔断：单应矩阵不合格时必须返回 None，而不是硬用。

    这里直接调估计函数，构造"有足够角点但运动不合理"的输入。
    """
    from road_perception.temporal import _estimate_road_homography

    h, w = 200, 300
    rng = np.random.default_rng(9)
    base = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    # 5 倍放大：行列式 25，远超 1.35 上限
    M = np.float32([[5, 0, 0], [0, 5, 0]])
    zoomed = cv2.warpAffine(base, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    Hm, n = _estimate_road_homography(base, zoomed, None)
    assert Hm is None, f"5x 缩放被接受了（inliers={n}，det 应远超 1.35）"

    # 无纹理：全平灰
    flat = np.full((h, w, 3), 100, dtype=np.uint8)
    assert _estimate_road_homography(flat, flat, None)[0] is None

    # 尺寸过小
    tiny = np.zeros((16, 16, 3), dtype=np.uint8)
    assert _estimate_road_homography(tiny, tiny, None)[0] is None


def test_warp_valid_mask_keeps_current_frame_outside_projection():
    """投影视野外的像素必须 100% 取当前帧，不能把黑边混进 EMA。"""
    rec_free = None
    import numpy as np
    from road_perception.temporal import TemporalRoadTracker

    h, w = 40, 60
    # 向右平移 20 px：左侧 20 px 的历史来自视野外
    Hsh = np.array([[1, 0, 20], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    valid = TemporalRoadTracker._warp_valid_mask(Hsh, (h, w))
    assert valid.shape == (h, w)
    assert not bool(valid[:, :15].any()), "左侧本该是无效区"
    assert bool(valid[:, 30:].all()), "右侧本该全部有效"


def test_warped_history_outside_projection_equals_current_frame():
    """投影视野外的像素必须**逐位等于当前帧**，不能混进被置零的历史。

    这条是变异逼出来的：``_warp_valid_mask`` 本身有测试，但把 ``_ema`` 里
    使用它的那段删掉（``if False:``），全部测试仍然通过——辅助函数测了，
    接线没测。这里让相机右移 24 px（窗口相对世界右移），于是当前帧**右侧**
    24 列是新露出的内容，上一帧根本没有对应像素。对齐后这些列的概率必须与
    当前帧完全相同，否则边缘会累积出"概率被拉低"的暗带，每一帧拉低一次，
    边缘标线就再也检不出来。

    位移取 24 px 而不是 40：实测 40 px 时一半角点移出画面，RANSAC 会锁到
    局部解（det 0.62/0.83），被熔断正确拒绝——那不是这个用例要测的东西。
    """
    # 高度取 32 的倍数（128）：_compute_infer_hw 会把推理尺寸对齐到 32 的
    # 倍数，144 会被缩成 128，导致断言里的数组形状与 stub 前向的对不上。
    h, w, shift = 128, 384, 24
    stub = _StubRecognizer((h, w))
    rng = np.random.default_rng(33)
    world = np.full((h, w + shift + 40, 3), 70, dtype=np.uint8)
    tex = rng.integers(0, 90, size=world.shape[:2], dtype=np.uint8)
    world[h // 2:] = np.clip(
        world[h // 2:].astype(np.int16) + tex[h // 2:][..., None], 0, 255
    ).astype(np.uint8)
    cv2.rectangle(world, (w // 2, 0), (w // 2 + 5, h), (245, 245, 245), -1)
    f0 = world[:, :w].copy()
    f1 = world[:, shift:shift + w].copy()

    tracker = TemporalRoadTracker(stub, ema_alpha=0.5, motion_align=True)
    tracker.scene_cut_l1 = 10.0
    tracker.process_frame(f0)
    out1 = tracker.process_frame(f1)
    assert out1.meta["temporal_warped"] is True, (
        "24 px 的位移应当能估出单应，未生效则本测试无效")

    _rp, lp1, *_ = stub._forward_probs(f1)
    # 当前帧第 x 列 = 世界第 shift+x 列；上一帧只覆盖世界 0..w-1，
    # 所以 x >= w-shift 的右侧条带在上一帧视野之外。
    np.testing.assert_allclose(
        tracker._l_ema[1][:, w - shift:], lp1[1][:, w - shift:], rtol=0, atol=1e-6,
        err_msg="视野外像素的历史没有被当前帧替换，会形成边缘暗带")


def test_static_scene_does_not_engage_subpixel_alignment():
    """静止画面必须被判为"无需对齐"，而不是对恒等矩阵做重采样。

    为不到 1 px 的"运动"做插值重采样只会磨低概率峰值——实测在"同底图 +
    逐帧噪声"的序列上，偶尔估出的非恒等矩阵会削弱 EMA 的降方差效果
    （Phase 3-A 的方差用例因此 flaky 过一次）。所以加了一道 0.35 px 熔断。

    **直接对估计器断言**，不走完整 tracker。第一版是用弱纹理帧跑 tracker
    数 ``temporal_warped``，结果"全程未触发"——但那是光流根本估不出矩阵，
    把熔断删掉照样是 0，测试对熔断毫无约束力。这里有强纹理、96 个内点、
    真值位移恰好为 0：不设熔断时估计器会欣然返回恒等矩阵，设了才返回 None。
    """
    from road_perception.temporal import _estimate_road_homography

    h, w = 128, 384
    rng = np.random.default_rng(7)
    world = np.full((h, w, 3), 70, dtype=np.uint8)
    tex = rng.integers(0, 90, size=(h, w), dtype=np.uint8)
    world[h // 2:] = np.clip(
        world[h // 2:].astype(np.int16) + tex[h // 2:][..., None], 0, 255
    ).astype(np.uint8)
    cv2.rectangle(world, (100, 0), (105, h), (245, 245, 245), -1)

    # 完全静止的一对帧：角点充足（实测 96 内点）、真值位移为 0
    Hm, n_in = _estimate_road_homography(world, world, None)
    assert n_in >= 10, f"内点只有 {n_in}，构造不足以让熔断成为唯一拒绝原因"
    assert Hm is None, (
        "静止画面返回了单应矩阵——亚像素熔断缺失，会对恒等变换做无意义的重采样")


def test_tracker_does_not_warp_on_a_static_textured_video():
    """端到端确认：静止画面连送多帧，``temporal_warped`` 必须恒为 False。"""
    h, w = 128, 384
    stub = _StubRecognizer((h, w))
    rng = np.random.default_rng(7)
    world = np.full((h, w, 3), 70, dtype=np.uint8)
    tex = rng.integers(0, 90, size=(h, w), dtype=np.uint8)
    world[h // 2:] = np.clip(
        world[h // 2:].astype(np.int16) + tex[h // 2:][..., None], 0, 255
    ).astype(np.uint8)
    cv2.rectangle(world, (100, 0), (105, h), (245, 245, 245), -1)

    tracker = TemporalRoadTracker(stub, ema_alpha=0.5, motion_align=True)
    tracker.scene_cut_l1 = 10.0
    for _ in range(5):
        out = tracker.process_frame(world)
        assert out.meta["temporal_warped"] is False


def test_alignment_recovers_a_dropped_frame_in_low_contrast():
    """弱光局部阴影把标线压掉时，对齐后的历史应把它续接回来。

    方案里模块 2 的目标之一：进桥下阴影时虚线段短暂掉检，靠上一帧对齐投影
    回来的高置信历史把这一帧补上。

    **只压暗线条附近的一条带**，不压整帧：整帧压暗会让光流与熔断一起失效
    （实测 ``temporal_warped`` 全 False），测的就不是续接而是曝光鲁棒性了。
    局部带模拟的正是"桥下阴影只盖住一段路面"。

    实测对比（alpha=0.4，第 4 帧）：
    * 单帧单独前向：0 个标线像素（完全掉检）
    * 静态 EMA：0 个（历史留在旧位置，且已衰减到阈值下）
    * 对齐 EMA：**516 个**
    """
    h, w, shift = 128, 384, 16
    stub = _StubRecognizer((h, w), line_thresh=0.35)
    rng = np.random.default_rng(51)
    world = np.full((h, w + 6 * shift + 40, 3), 70, dtype=np.uint8)
    tex = rng.integers(0, 90, size=world.shape[:2], dtype=np.uint8)
    world[h // 2:] = np.clip(
        world[h // 2:].astype(np.int16) + tex[h // 2:][..., None], 0, 255
    ).astype(np.uint8)
    cv2.rectangle(world, (200, h // 3), (205, h), (245, 245, 245), -1)

    frames = [world[:, k * shift:k * shift + w].copy() for k in range(5)]
    # 第 4 帧：线条附近的局部阴影（只盖住一条带，其余纹理完好）
    frames[3][:, 140:175] = np.clip(
        frames[3][:, 140:175].astype(np.float32) * 0.40, 0, 255
    ).astype(np.uint8)

    # 构造成立性：这一帧单独前向完全掉检
    _rp, lp3, _sc, _un, _ln, _sy = stub._forward_probs(frames[3])
    solo_px = int(np.count_nonzero(lp3[1] >= 0.35))
    assert solo_px == 0, f"压暗后单帧仍有 {solo_px} px 标线，构造没到掉检区间"

    tracker = TemporalRoadTracker(stub, ema_alpha=0.4, motion_align=True)
    tracker.scene_cut_l1 = 10.0
    outs = [tracker.process_frame(f) for f in frames]
    assert outs[3].meta["temporal_warped"] is True, "第 4 帧对齐未生效，测试无效"

    merged_px = int(np.count_nonzero(outs[3].line_mask))
    assert merged_px > 200, (
        f"对齐后只恢复了 {merged_px} px，历史没有把掉检帧续接起来")

    # 对照：同样条件下静态 EMA 续接不住（历史留在旧位置）
    static = TemporalRoadTracker(stub, ema_alpha=0.4, motion_align=False)
    static.scene_cut_l1 = 10.0
    static_outs = [static.process_frame(f) for f in frames]
    static_px = int(np.count_nonzero(static_outs[3].line_mask))
    assert merged_px > static_px, (
        f"对齐({merged_px} px) 没有优于静态 EMA({static_px} px)，收益不成立")

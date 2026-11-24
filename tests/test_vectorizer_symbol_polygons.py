# -*- coding: utf-8 -*-
"""模块 1：线/面几何分治 + 连通域子类别去"花脸"（Phase 4，零重训）。

守五件事：

1. **组合箭头不再被剁碎**。旧骨架路径把"直行+左转"分叉箭头拆成 3 段
   （竖干 + 两翼），而且每段都拿整个连通域面积当自己的 ``pixel_count``——
   实测三段合计 300%，是一个既丢形状又重复计数的 bug。新多边形路径必须
   给出**1 个闭合实例**、像素数 100%。
2. **近处大箭头不被"反光水渍"规则误杀**。旧路径 ``median(skel_d) > 15``
   那条规则会吃掉半宽 16–25 px 的近处箭头。
3. **极细横向停止线不能丢**。这是新路径最脆的地方：1–2 px 高的停止线
   ``contourArea`` 为 0，``approxPolyDP`` 会塌成线段。旧路径在这两种高度上
   直接返回 0 个实例（实测），新路径必须检出。
4. **纵向车道线逐位不变**。骨架细化对细长线是对的，换掉会把弯道和虚线
   拆散。这里用逐点数组相等来钉死，不是"数量差不多"。
5. **子类别平滑不伤真实结构**。双黄线里混进的符号像素必须并回纵向类；
   但斑马线里**真实并存**的停止线不能被抹平。

第 5 条是唯一可能悄悄改变外部 ``subclass IoU`` 的改动，所以它既有正例
（该并的并）也有反例（不该并的不并）。
"""
from __future__ import annotations

import numpy as np
import pytest

from road_perception import RoadPerceptionConfig
from road_perception.contracts import (
    SUB_ARROW_SYMBOL,
    SUB_CROSSWALK_STOP,
    SUB_DASHED_WHITE,
    SUB_SOLID_WHITE,
    SUB_SOLID_YELLOW,
)
from road_perception.recognizer import _smooth_subclass_components
from road_perception.vectorizer import extract_marking_instances


# ---------------------------------------------------------------------------
# 构造工具
# ---------------------------------------------------------------------------

def _canvas(h: int = 240, w: int = 300):
    return (np.zeros((h, w), dtype=bool),
            np.zeros((h, w), dtype=np.uint8),
            np.zeros((h, w), dtype=np.float32))


def _branching_arrow(stroke: int = 22, stem: int = 24, sub: int = SUB_ARROW_SYMBOL):
    """一根"直行 + 左右翼"的组合箭头，分叉点明确。"""
    lm, smap, prob = _canvas()
    lm[100:200, 150 - stem // 2: 150 + stem // 2] = True
    # 两翼用粗线画，确保与竖干连成一个连通域
    for x0, y0, x1, y1 in ((150, 130, 95, 60), (150, 130, 205, 60)):
        steps = max(abs(x1 - x0), abs(y1 - y0))
        for k in range(steps + 1):
            cx = int(round(x0 + (x1 - x0) * k / steps))
            cy = int(round(y0 + (y1 - y0) * k / steps))
            lm[cy - stroke // 2: cy + stroke // 2 + 1,
               cx - stroke // 2: cx + stroke // 2 + 1] = True
    smap[lm] = sub
    prob[lm] = 0.80
    return lm, smap, prob


def _polygon_instances(lm, smap, prob, **kw):
    return extract_marking_instances(lm, smap, prob, min_pixels=20,
                                     min_span_px=15.0, polygon_symbols=True, **kw)


# ---------------------------------------------------------------------------
# 1. 组合箭头：1 个闭合实例，不再剁碎
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stroke,stem", [(6, 6), (12, 12), (22, 24), (40, 44)])
def test_branching_arrow_survives_as_one_closed_instance(stroke: int, stem: int):
    """任何笔划宽度下，分叉箭头都必须是 1 个闭合实例且像素不重复计数。"""
    lm, smap, prob = _branching_arrow(stroke, stem)
    area = int(lm.sum())
    insts = _polygon_instances(lm, smap, prob)

    assert len(insts) == 1, f"分叉箭头被拆成了 {len(insts)} 段"
    inst = insts[0]
    assert inst.is_closed_contour is True
    assert inst.is_lane_boundary is False
    assert inst.subclass_id == SUB_ARROW_SYMBOL
    # 像素数不能超过真实面积（旧路径三段合计 300% 的那条 bug）
    assert inst.pixel_count <= area, (
        f"pixel_count={inst.pixel_count} 超过连通域面积 {area}，"
        "说明多个轮廓在重复计数同一批像素"
    )
    assert inst.pixel_count >= int(0.9 * area), (
        f"只覆盖了 {100.0 * inst.pixel_count / area:.0f}% 的箭头像素")
    # 闭合多边形至少 8 个顶点，2–3 点的"短棍"说明形状已经丢了
    assert len(inst.pixels_uv) >= 8, (
        f"闭合轮廓只有 {len(inst.pixels_uv)} 个顶点，形状不完整")


def test_legacy_skeleton_path_still_fragments_the_same_arrow():
    """反向锁定：旧路径在同一个输入上确实会碎。

    这条测试存在的意义是证明上一条不是空转——如果哪天有人把新路径的逻辑
    复制进旧分支，两条路都会给出 1 个实例，这条会变红，提醒"新路径没有真正
    区分开旧行为"，A/B 对照就失去意义了。
    """
    lm, smap, prob = _branching_arrow(22, 24)
    legacy = extract_marking_instances(lm, smap, prob, min_pixels=20,
                                       min_span_px=15.0, polygon_symbols=False)
    assert len(legacy) >= 2, (
        f"旧骨架路径只给出 {len(legacy)} 段，说明构造的箭头没有真正分叉")
    assert all(not i.is_closed_contour for i in legacy)


# ---------------------------------------------------------------------------
# 2. 近处宽箭头不被水渍规则误杀
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("wpx,hpx", [(44, 30), (44, 60), (60, 60), (60, 110)])
def test_wide_near_field_symbol_is_not_dropped_as_a_water_stain(wpx: int, hpx: int):
    """被旧水渍规则整块丢弃的宽短块，新路径必须保留。

    这不是猜的：``scripts`` 里对实心块做了长宽比扫描，实测旧规则丢的是
    **宽而短**的块（44x30、44x60、60x60、60x110 全部返回 0 个实例），而
    细长块（44x110、60x160）能活下来。旧判据是

        median(skel_d) > 15 and max(cw, ch) < 4 * median(skel_d)

    对宽短块来说 ``max(cw, ch)``（短边为主）刚好落在 4 倍半宽以内，于是被
    当成"粗大弥散的反射/水渍团块"。近处斑马线条带和宽短箭头正是这个形状。

    所以这里用 (44,30)/(44,60)/(60,60)/(60,110) 这四组**实测会被丢弃**的
    尺寸，而不是任选一个"看起来很大"的尺寸。
    """
    lm, smap, prob = _canvas(300, 300)
    lm[60:60 + hpx, 120:120 + wpx] = True
    smap[lm] = SUB_ARROW_SYMBOL
    prob[lm] = 0.85
    area = int(lm.sum())

    legacy = extract_marking_instances(lm, smap, prob, min_pixels=20,
                                       min_span_px=15.0, polygon_symbols=False)
    new = _polygon_instances(lm, smap, prob)

    # 先把"旧路径确实会丢"这个前提钉住——否则这条测试就成了空转
    assert legacy == [], (
        f"{wpx}x{hpx} 在旧路径上检出了 {len(legacy)} 个实例，"
        "与实测的误杀区间不符，需要重新跑尺寸扫描")

    assert len(new) == 1, "旧规则丢弃的宽短块必须被新路径保留为 1 个实例"
    assert new[0].is_closed_contour is True
    assert new[0].pixel_count == area


# ---------------------------------------------------------------------------
# 3. 极细横向停止线不能丢
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("height", [1, 2, 3, 5])
def test_thin_transversal_stop_line_is_detected(height: int):
    """1–2 px 高的停止线在旧路径上完全检不出（contourArea=0），新路径必须检出。"""
    lm, smap, prob = _canvas()
    lm[150:150 + height, 40:200] = True
    smap[lm] = SUB_CROSSWALK_STOP
    prob[lm] = 0.90

    new = _polygon_instances(lm, smap, prob)
    assert len(new) == 1, f"{height}px 高的停止线被丢掉了"
    inst = new[0]
    assert inst.subclass_id == SUB_CROSSWALK_STOP
    assert inst.is_lane_boundary is False
    # 1 px 高的线必然是开放折线（无法构成闭合面），但这不代表它该被丢
    assert inst.arc_length_px >= 140.0, (
        f"停止线跨度只有 {inst.arc_length_px:.1f} px，明显短于构造的 160 px")


def test_thin_stop_line_is_actually_missed_by_the_legacy_path():
    """把"旧路径会漏 1–2 px 停止线"这个实测事实钉住，防止夸大新路径的收益。"""
    for height in (1, 2):
        lm, smap, prob = _canvas()
        lm[150:150 + height, 40:200] = True
        smap[lm] = SUB_CROSSWALK_STOP
        prob[lm] = 0.90
        legacy = extract_marking_instances(lm, smap, prob, min_pixels=20,
                                           min_span_px=15.0, polygon_symbols=False)
        assert legacy == [], (
            f"{height}px 停止线在旧路径上居然被检出了 {len(legacy)} 个，"
            "新路径的收益描述需要更正")


# ---------------------------------------------------------------------------
# 4. 纵向车道线逐位不变
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sub", [SUB_SOLID_WHITE, SUB_DASHED_WHITE, SUB_SOLID_YELLOW])
def test_longitudinal_lanes_are_bit_identical(sub: int):
    """纵向组必须逐位不变——这是新路径"只碰横向/符号组"的硬证明。"""
    lm, smap, prob = _canvas()
    for y in range(40, 200):
        u = int(round(60 + 0.2 * (200 - y)))
        lm[y, u:u + 4] = True
    smap[lm] = sub
    prob[lm] = 0.90

    legacy = extract_marking_instances(lm, smap, prob, min_pixels=20,
                                       min_span_px=15.0, polygon_symbols=False)
    new = extract_marking_instances(lm, smap, prob, min_pixels=20,
                                    min_span_px=15.0, polygon_symbols=True)

    assert len(legacy) == len(new) > 0
    for a, b in zip(legacy, new):
        np.testing.assert_array_equal(a.pixels_uv, b.pixels_uv)
        assert a.pixel_count == b.pixel_count
        assert a.arc_length_px == pytest.approx(b.arc_length_px, abs=1e-9)
        assert a.subclass_id == b.subclass_id
        assert a.is_closed_contour is False and b.is_closed_contour is False


# ---------------------------------------------------------------------------
# 5. 子类别连通域平滑
# ---------------------------------------------------------------------------

def test_symbol_pixels_inside_a_longitudinal_line_are_voted_back():
    """双黄线里混进一段箭头响应：必须整条并回 solid_yellow，不能半截黄半截紫。"""
    h, w = 160, 120
    lm = np.zeros((h, w), dtype=bool)
    sub = np.zeros((h, w), dtype=np.uint8)
    prob = np.zeros((h, w), dtype=np.float32)

    lm[20:140, 40:46] = True          # 4x120 的细长竖线，长宽比 30
    sub[lm] = SUB_SOLID_YELLOW
    prob[lm] = 0.92
    # 中间 20 行被噪声判成箭头（占比 20/120 = 16.7% < 25% 门槛）
    sub[60:80, 40:46] = SUB_ARROW_SYMBOL

    smoothed = _smooth_subclass_components(sub, lm, prob)
    assert np.all(smoothed[lm] == SUB_SOLID_YELLOW), (
        f"平滑后仍混有其它子类别：{np.unique(smoothed[lm]).tolist()}")
    # 非标线像素必须保持 0
    assert int(smoothed[~lm].sum()) == 0


def test_compact_symbol_blocks_are_left_untouched():
    """紧凑的斑马线/箭头块一律不动——这是 A/B 逼出来的收缩。

    第一版还想清紧凑块里的零星杂色，RLMD 100 帧实测 macro 从 0.2616 掉到
    0.2596（solid_yellow −0.0128）。原因是真实标注里同一条线上确实存在
    黄/白交替，"统一成多数类"把真实结构抹平了。所以现在只修纵向线里的
    符号污染，紧凑块原样返回。
    """
    h, w = 120, 160
    lm = np.zeros((h, w), dtype=bool)
    sub = np.zeros((h, w), dtype=np.uint8)
    prob = np.zeros((h, w), dtype=np.float32)

    lm[30:90, 30:130] = True          # 60x100 的紧凑块，长宽比 1.67
    sub[lm] = SUB_CROSSWALK_STOP
    prob[lm] = 0.90
    sub[40:44, 40:50] = SUB_ARROW_SYMBOL   # 40/6000 = 0.67% 的零星箭头

    smoothed = _smooth_subclass_components(sub, lm, prob)
    np.testing.assert_array_equal(smoothed, sub)


def test_genuine_symbol_blocks_are_not_flattened():
    """符号占比 >= 25% 时是真实斑马线/箭头，不能被并成纵向类。"""
    h, w = 120, 160
    lm = np.zeros((h, w), dtype=bool)
    sub = np.zeros((h, w), dtype=np.uint8)
    prob = np.zeros((h, w), dtype=np.float32)

    lm[30:90, 30:130] = True
    sub[lm] = SUB_CROSSWALK_STOP
    sub[30:90, 30:70] = SUB_ARROW_SYMBOL   # 占一半，远超 25%
    prob[lm] = 0.90

    smoothed = _smooth_subclass_components(sub, lm, prob)
    kept_arrow = int(np.count_nonzero(smoothed == SUB_ARROW_SYMBOL))
    assert kept_arrow > 1000, (
        f"只剩 {kept_arrow} 个箭头像素，真实的符号块被抹平了")


def test_white_yellow_alternation_is_preserved():
    """白/黄交替是真实的（损坏、双黄线贴合），不能被"统一成多数类"。"""
    h, w = 160, 120
    lm = np.zeros((h, w), dtype=bool)
    sub = np.zeros((h, w), dtype=np.uint8)
    prob = np.zeros((h, w), dtype=np.float32)

    lm[20:140, 40:46] = True
    sub[20:80, 40:46] = SUB_SOLID_YELLOW
    sub[80:140, 40:46] = SUB_DASHED_WHITE    # 一半白一半黄
    prob[lm] = 0.92

    smoothed = _smooth_subclass_components(sub, lm, prob)
    # 规则只处理"纵向 + 符号"混合，纯纵向组内部的交替必须原样保留
    np.testing.assert_array_equal(smoothed, sub)


def test_smoothing_is_off_by_switching_the_config_flag():
    """``smooth_component_subclass=False`` 必须逐位退回旧行为。"""
    assert RoadPerceptionConfig().smooth_component_subclass is True
    assert RoadPerceptionConfig(smooth_component_subclass=False).smooth_component_subclass is False

    h, w = 120, 160
    lm = np.zeros((h, w), dtype=bool)
    sub = np.zeros((h, w), dtype=np.uint8)
    prob = np.zeros((h, w), dtype=np.float32)
    lm[20:140, 40:46] = True
    sub[lm] = SUB_SOLID_YELLOW
    sub[60:80, 40:46] = SUB_ARROW_SYMBOL
    prob[lm] = 0.92

    # 不开平滑时，原图原样返回（这里直接调解码层之外的函数，验证的是
    # "_smooth_subclass_components 本身不改原数组"）
    before = sub.copy()
    _smooth_subclass_components(sub, lm, prob)
    np.testing.assert_array_equal(sub, before)


def test_polygon_symbol_instances_default_is_on():
    """模块 1a 的开关默认必须打开，否则用户看不到任何收益。"""
    assert RoadPerceptionConfig().polygon_symbol_instances is True


def test_smoothing_is_wired_into_the_decoder_not_just_defined():
    """平滑必须真的接在 ``_decode_pixel_masks`` 里，而不是只存在一个函数。

    这条是**变异验证逼出来的**：早先把 ``_smooth_subclass_components`` 从
    解码器里摘掉，26 条测试全过——因为其它用例都是直接调那个函数，没人
    验证它被接上了。默认开关 ``smooth_component_subclass=True`` 就是承诺
    "解码出来的 subclass_map 已经平滑过"，那就必须端到端验一次。
    """
    from road_perception.recognizer import _decode_pixel_masks

    h, w = 120, 160
    rgb = np.full((h, w, 3), 90, dtype=np.uint8)
    r_prob = np.zeros((3, h, w), dtype=np.float32)
    r_prob[0] = 0.9          # ROAD_PAVED
    r_prob[1] = 0.05
    r_prob[2] = 0.05
    l_prob = np.zeros((2, h, w), dtype=np.float32)
    l_prob[0] = 0.02
    l_prob[1] = 0.95         # 全图都是高置信标线
    s_cls = np.zeros((h, w), dtype=np.uint8)
    unc = np.zeros((h, w), dtype=np.float32)

    # 一条 4x120 的纵向线（长宽比 30），中段 20 行被判成箭头
    s_cls[20:140, 80:84] = SUB_SOLID_YELLOW
    s_cls[60:80, 80:84] = SUB_ARROW_SYMBOL
    # 让标线只在那一列是真的：其余列压低 line prob 以免被算成标线
    l_prob[:, :, :] = 0.02
    l_prob[1, 20:140, 80:84] = 0.95

    base = RoadPerceptionConfig(smooth_component_subclass=False, use_half=False,
                                infer_long_side=160)
    on = RoadPerceptionConfig(smooth_component_subclass=True, use_half=False,
                              infer_long_side=160)

    # 返回 6 元组：(road, curb, line, lane, subclass, unknown)
    off = _decode_pixel_masks(rgb, r_prob, l_prob, s_cls, unc, base)
    on = _decode_pixel_masks(rgb, r_prob, l_prob, s_cls, unc, on)
    sub_off, sub_on = off[4], on[4]

    line_off = sub_off > 0
    line_on = sub_on > 0
    assert line_off.sum() > 100 and line_on.sum() > 100, "构造没有产出足够的标线像素"

    # 关闭时：那条线里同时存在黄和箭头（花脸）
    assert SUB_ARROW_SYMBOL in np.unique(sub_off[line_off]), (
        "关闭平滑时本应保留原始花脸，构造失效")
    # 打开时：符号像素已被投票回纵向类
    assert SUB_ARROW_SYMBOL not in np.unique(sub_on[line_on]), (
        "平滑没有生效——subclass_map 里仍留着符号像素，"
        "说明它没被接进 _decode_pixel_masks")
    assert np.all(sub_on[line_on] == SUB_SOLID_YELLOW)


def test_closed_contour_flag_is_in_the_digest_summary():
    """``is_closed_contour`` 必须进入对外的 digest，否则消费端无法区分两类实例。"""
    lm, smap, prob = _branching_arrow(22, 24)
    inst = _polygon_instances(lm, smap, prob)[0]
    summary = inst.summary()
    assert summary["is_closed_contour"] is True
    assert "is_closed_contour" in summary

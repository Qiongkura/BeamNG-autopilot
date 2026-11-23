"""V4 夜间黄线干预：``_yellow_paint``（白漆 -> 国标暖黄漆）。

这个增强是为三张实拍图暴露的短板做的（预注册 §11.3）：中国城市道路黄线
覆盖率高（车道分隔黄实/虚、路侧禁停黄线、路口导向黄网格），而训练主力
comma10k 几乎无黄线，模型把夜间黄线读成低置信白线甚至漏检；第三张实拍图
里左侧黄线还被标成了白色。

本文件守住五件事，按事故严重性排序：

1. ``IGNORE_INDEX=255`` 绝不污染（旋转/填充黑边不是标线，染黄会造假标签）；
2. 不推进主 rng——否则 ``yellow_paint_p=0`` 与 ``0.25`` 两臂的几何/光度
   增强会取到不同随机数，配对实验失效；
3. 子类同步：白实->黄实、白虚->黄虚，斑马线/箭头/``SUB_NONE`` 一个都不动；
4. 过渡带覆盖：夜间黄线的抗锯齿边落在沥青里，只染核心会留一圈白边，
   等于把"黄线旁边必有白边"教给模型；
5. ``line == 0`` 的沥青不被染色（把沥青刷黄就是伪造标注）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from road_perception.augmentations import CrossDomainAugmentor  # noqa: E402
from road_perception.contracts import (  # noqa: E402
    IGNORE_INDEX,
    SUB_ARROW_SYMBOL,
    SUB_CROSSWALK_STOP,
    SUB_DASHED_WHITE,
    SUB_DASHED_YELLOW,
    SUB_NONE,
    SUB_SOLID_WHITE,
    SUB_SOLID_YELLOW,
)


def _scene() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """白漆线 + 沥青 + 一处旋转黑边(255) + 斑马线 + 箭头。"""
    h, w = 64, 96
    rgb = np.full((h, w, 3), 70, dtype=np.uint8)        # 深灰沥青
    line = np.zeros((h, w), dtype=np.uint8)
    sub = np.full((h, w), SUB_NONE, dtype=np.uint8)

    # 一条纵向白实线（核心近中性偏冷）
    rgb[8:56, 40:44] = (238, 240, 245)
    line[8:56, 40:44] = 1
    sub[8:56, 40:44] = SUB_SOLID_WHITE

    # 一条横向白虚线
    rgb[12:16, 6:20] = (236, 238, 243)
    line[12:16, 6:20] = 1
    sub[12:16, 6:20] = SUB_DASHED_WHITE

    # 斑马线块 + 箭头块：必须原样不动
    rgb[46:52, 6:30] = (240, 240, 240)
    line[46:52, 6:30] = 1
    sub[46:52, 6:30] = SUB_CROSSWALK_STOP
    rgb[30:40, 70:84] = (238, 238, 238)
    line[30:40, 70:84] = 1
    sub[30:40, 70:84] = SUB_ARROW_SYMBOL

    # 旋转黑边：line 与 sub 都是 IGNORE
    rgb[0:8, 88:96] = (0, 0, 0)
    line[0:8, 88:96] = IGNORE_INDEX
    sub[0:8, 88:96] = IGNORE_INDEX
    return rgb, line, sub


def _aug(p: float) -> CrossDomainAugmentor:
    return CrossDomainAugmentor(yellow_p_paint=p)


def test_disabled_leaves_everything_bit_identical():
    rgb, line, sub = _scene()
    out_rgb, out_sub = _aug(0.0)._yellow_paint(rgb, line, sub, seed=7)
    assert np.array_equal(out_rgb, rgb)
    assert np.array_equal(out_sub, sub)


def test_core_becomes_warm_yellow():
    rgb, line, sub = _scene()
    out_rgb, _ = _aug(1.0)._yellow_paint(rgb, line, sub, seed=7)
    core = (line == 1) & (sub == SUB_SOLID_WHITE)
    r, g, b = (out_rgb[..., i][core].astype(int) for i in range(3))
    assert r.mean() > g.mean() > b.mean(), (
        f"不是黄漆：R{r.mean():.0f} G{g.mean():.0f} B{b.mean():.0f}")
    # 暖黄而非荧光黄：B 必须明显低于 R
    assert (r - b).mean() > 80


def test_ignore_index_is_never_painted():
    """核心防回归：255 是旋转黑边，染黄等于伪造标线标注。"""
    rgb, line, sub = _scene()
    out_rgb, out_sub = _aug(1.0)._yellow_paint(rgb, line, sub, seed=7)
    ignored = line == IGNORE_INDEX
    assert ignored.any(), "测试场景没有 IGNORE 区域，断言会空转"
    # 原图黑边像素一个字节都不能变
    assert np.array_equal(out_rgb[ignored], rgb[ignored])
    assert np.all(out_sub[ignored] == IGNORE_INDEX), (
        "IGNORE 区域的 sub 被改写了")


def test_subclass_white_turns_yellow_and_symbols_untouched():
    rgb, line, sub = _scene()
    _, out_sub = _aug(1.0)._yellow_paint(rgb, line, sub, seed=7)

    solid = line == 1
    assert np.all(out_sub[solid & (sub == SUB_SOLID_WHITE)] == SUB_SOLID_YELLOW)
    assert np.all(out_sub[solid & (sub == SUB_DASHED_WHITE)] == SUB_DASHED_YELLOW)
    # 斑马线 / 箭头 / none 一个都不能变
    for cls in (SUB_CROSSWALK_STOP, SUB_ARROW_SYMBOL, SUB_NONE):
        assert np.all(out_sub[sub == cls] == cls), f"子类 {cls} 被改写了"


def test_bare_asphalt_is_not_painted():
    rgb, line, sub = _scene()
    out_rgb, _ = _aug(1.0)._yellow_paint(rgb, line, sub, seed=7)
    bare = (line == 0) & (sub == SUB_NONE)
    assert bare.any()
    assert np.array_equal(out_rgb[bare], rgb[bare]), "沥青被染色了"


def test_anti_alias_band_is_covered_but_fades_outward():
    """过渡带必须被染到，且比核心淡——否则会留一圈白边。

    合成场景的线是硬边的，所以这里**显式**造一圈"漆与沥青各半"的像素
    （亮度正好在中间、色度中性），模拟真实图象里双线性缩放/光学造成的
    抗锯齿过渡。这才是 ``_whiten_paint`` 里 7x7 膨胀要覆盖的东西。
    """
    rgb, line, sub = _scene()
    # 纵向白线在列 40:44；在它两侧各加 1 px 的 50% 混合像素（亮度 ~154）
    rgb[8:56, 39] = (154, 155, 158)
    rgb[8:56, 44] = (154, 155, 158)

    out_rgb, _ = _aug(1.0)._yellow_paint(rgb, line, sub, seed=7)
    warm = out_rgb[..., 0].astype(int) - out_rgb[..., 2].astype(int)

    core = np.zeros(line.shape, dtype=bool)
    core[8:56, 40:44] = True
    ring = np.zeros(line.shape, dtype=bool)
    ring[8:56, 39] = True
    ring[8:56, 44] = True
    bare = np.zeros(line.shape, dtype=bool)
    bare[58:62, 60:90] = True              # 远离标线的纯沥青

    assert warm[core].mean() > 80, "核心不够黄"
    assert warm[ring].mean() > 20, (
        f"过渡带没有被染色（暖度 {warm[ring].mean():.1f}），会留下白边")
    assert warm[ring].mean() < warm[core].mean(), "过渡带应比核心淡"
    assert warm[bare].mean() == pytest.approx(0.0, abs=1e-6), "沥青被染色了"


def test_does_not_advance_the_main_rng():
    """核心防回归：两臂必须取到完全相同的随机流。

    比较的是「关了黄漆」与「开了黄漆」两次调用之后，主 rng 的下一个
    随机数——若 ``_yellow_paint`` 从主 rng 抽了数，两者就会不同。
    """
    rgb, line, sub = _scene()
    road = np.ones(line.shape, dtype=np.uint8)

    def next_draws(p: float) -> list[float]:
        rng = np.random.default_rng(1234)
        aug = CrossDomainAugmentor(out_h=32, out_w=32, yellow_p_paint=p,
                                   enable_perspective=False)
        aug(rgb, road, line, sub, rng, symbol=None)
        return [float(rng.random()) for _ in range(3)]

    assert next_draws(0.0) == next_draws(1.0), (
        "yellow_paint 推进了主 rng，配对实验失效")


def test_zero_probability_still_consumes_nothing():
    """概率为 0 时连 ``_seed_from_state`` 都不该被调用。

    与 ``_whiten_paint`` 同一条纪律：默认关闭时必须与历史实现逐位一致。
    """
    rgb, line, sub = _scene()
    road = np.ones(line.shape, dtype=np.uint8)
    rng_a = np.random.default_rng(99)
    aug_off = CrossDomainAugmentor(out_h=32, out_w=32, yellow_p_paint=0.0,
                                   enable_perspective=False)
    aug_off(rgb, road, line, sub, rng_a, symbol=None)

    rng_b = np.random.default_rng(99)
    # 用一个从未调用 _seed_from_state 的参照实现：直接走 _geometric
    ref = CrossDomainAugmentor(out_h=32, out_w=32, enable_perspective=False)
    ref(rgb, road, line, sub, rng_b, symbol=None)

    assert [float(rng_a.random()) for _ in range(5)] == \
           [float(rng_b.random()) for _ in range(5)]


def test_cli_flag_is_wired():
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_road_perception as T  # noqa: E402

    src = Path(T.__file__).read_text(encoding="utf-8")
    assert '"--yellow-paint-p"' in src, "CLI 参数没有接线"
    assert "yellow_paint_p=args.yellow_paint_p" in src, (
        "CLI 解析后没有传给 build_datasets_for_mode")
    assert "yellow_p_paint=yellow_paint_p" in src, (
        "没有传到 CrossDomainAugmentor")


def test_default_probability_is_off():
    """V4 拟用 0.25，但默认必须是 0，历史臂不受影响。"""
    assert CrossDomainAugmentor().yellow_p_paint == pytest.approx(0.0)

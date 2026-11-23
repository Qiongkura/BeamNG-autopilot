"""CN-Road-V1 中国场景增强与高速预解码缓存的契约测试。

覆盖 ``docs/T16_CN_ROAD_V1_PREREG_20261121.md`` 中 Worker A 的五组断言：

1. 彩色铺装绝不触碰 ``line == 1`` / ``symbol == 1`` 的像素，且 ``IGNORE_INDEX``
   不会被当成标线（判断必须是 ``== 1``，不能是 ``> 0``）；
2. ``colored_pavement_p`` 两臂的几何/光度输出与主 rng 末态逐位一致（配对实验
   要求）；竖屏裁窗对竖图是恒等变换、不多抽随机数（对横图会抽，因为裁窗参数
   属于几何本身）；
3. 9:16 竖屏裁窗输出尺寸合法、标签值域不越界；
4. ``symbol`` 是纯可选第五通道：``None`` 时仍是 4 元组，传入时空间变换与
   ``line`` 严格逐像素对齐；
5. ``scripts/prepare_fast_cache.py`` 产出的 ``.npz`` 含 5 个 ``uint8`` 键。

全部为 CPU 单测，不依赖 GPU；本地数据缺失时按契约 ``pytest.skip`` 而不是造数据。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from road_perception.augmentations import CrossDomainAugmentor  # noqa: E402
from road_perception.contracts import IGNORE_INDEX, SUB_CROSSWALK_STOP  # noqa: E402

RLMD_ROOT = ROOT / "data" / "real_datasets" / "rlmd"
N_SUBCLASSES = 7


def _synthetic_frame(
    h: int = 96, w: int = 128
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """沥青 + 纵向白线 + 横向斑马线 + 一块旋转黑边 ``IGNORE_INDEX``。

    ``line`` 里既有 ``0``（背景）、``1``（标线）也有 ``255``（忽略），三种语义
    同时存在，才能验证 ``== 1`` 判定没有把 255 吞成正例。
    """
    rgb = np.full((h, w, 3), 90, dtype=np.uint8)
    road = np.ones((h, w), dtype=np.uint8)
    line = np.zeros((h, w), dtype=np.uint8)
    sub = np.zeros((h, w), dtype=np.uint8)
    symbol = np.zeros((h, w), dtype=np.uint8)

    # 纵向白线（贯穿画面上下的窄条）
    rgb[8:h - 8, 20:25] = (238, 238, 238)
    line[8:h - 8, 20:25] = 1
    sub[8:h - 8, 20:25] = 1
    # 横向斑马线条纹（符号通道）
    for y0 in range(62, 88, 8):
        rgb[y0:y0 + 4, 40:110] = (245, 245, 245)
        line[y0:y0 + 4, 40:110] = 1
        sub[y0:y0 + 4, 40:110] = SUB_CROSSWALK_STOP
        symbol[y0:y0 + 4, 40:110] = 1
    # 旋转/透视黑边：line/sub/road 全 255
    line[:4, :] = IGNORE_INDEX
    sub[:4, :] = IGNORE_INDEX
    road[:4, :] = IGNORE_INDEX
    return rgb, road, line, sub, symbol


def _noise_frame(h: int, w: int, seed: int = 0) -> tuple[np.ndarray, ...]:
    """大尺寸随机帧：路面全覆盖，纵向线 + 横向符号各一条。"""
    rng = np.random.default_rng(seed)
    rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    road = np.ones((h, w), dtype=np.uint8)
    line = np.zeros((h, w), dtype=np.uint8)
    sub = np.zeros((h, w), dtype=np.uint8)
    symbol = np.zeros((h, w), dtype=np.uint8)
    line[h // 2:h // 2 + 12, :] = 1
    sub[h // 2:h // 2 + 12, :] = 2
    symbol[h // 3:h // 3 + 24, w // 4:w // 2] = 1
    return rgb, road, line, sub, symbol


# ---------------------------------------------------------------------------
# 1. 彩色铺装：标线逐像素不变、铺装确实色偏、255 不被误判
# ---------------------------------------------------------------------------


def test_colored_pavement_preserves_marking_pixels() -> None:
    rgb, road, line, sub, symbol = _synthetic_frame()
    base = CrossDomainAugmentor(
        out_h=96, out_w=128, colored_pavement_p=0.0,
        enable_perspective=False, enable_photometric=False,
    )
    arm = CrossDomainAugmentor(
        out_h=96, out_w=128, colored_pavement_p=1.0,
        enable_perspective=False, enable_photometric=False,
    )
    for seed in (0, 7, 12345):
        b = base(rgb.copy(), road.copy(), line.copy(), sub.copy(),
                 np.random.default_rng(seed), symbol=symbol.copy())
        a = arm(rgb.copy(), road.copy(), line.copy(), sub.copy(),
                np.random.default_rng(seed), symbol=symbol.copy())

        marking = (a[2] == 1) | (a[4] == 1)
        assert int(np.count_nonzero(marking)) > 0
        assert np.array_equal(a[0][marking], b[0][marking]), (
            f"标线像素被染色改动了 (seed={seed})")

        paved = (a[1] == 1) & ~marking
        delta = np.abs(a[0][paved].astype(np.int32) - b[0][paved].astype(np.int32))
        assert float(delta.mean()) > 5.0, (
            f"铺装区域没有发生明显色偏 (seed={seed}, mean|Δ|={delta.mean():.2f})")
        # 色偏必须带方向性（不是整幅加常数），否则三个色调会退化成同一种灰。
        diff_mean = a[0][paved].astype(np.float32).mean(axis=0) - \
            b[0][paved].astype(np.float32).mean(axis=0)
        assert float(diff_mean.max() - diff_mean.min()) > 3.0, (
            f"铺装色偏无通道差异，退化成亮度扰动: {diff_mean}")


def test_colored_pavement_does_not_treat_ignore_index_as_marking() -> None:
    """``line == 255`` 是黑边不是标线：必须被正常染色，不能被当作标线保护。

    若实现写成 ``line > 0``，255 区域会被误判为标线而整块跳过染色，本断言
    就会失败。
    """
    h, w = 64, 96
    rgb = np.full((h, w, 3), 90, dtype=np.uint8)
    road = np.ones((h, w), dtype=np.uint8)
    line = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)
    sub = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)
    # 隔离在画面内部的一块 255，远离任何真实标线（不放 line==1）
    patch = (slice(24, 40), slice(36, 60))

    aug = CrossDomainAugmentor(
        out_h=h, out_w=w, colored_pavement_p=1.0,
        enable_perspective=False, enable_photometric=False,
    )
    out = aug._apply_colored_pavement(rgb, road, line, None, seed=5)
    assert out.shape == rgb.shape
    delta = np.abs(out[patch].astype(np.int32) - rgb[patch].astype(np.int32))
    assert float(delta.mean()) > 5.0, (
        "IGNORE_INDEX(255) 区域被当成标线保护了：铺装未染色")
    # 对照：真正的 line==1 必须逐像素保持不变
    line_core = np.zeros((h, w), dtype=np.uint8)
    line_core[4:12, 4:20] = 1
    rgb2 = rgb.copy()
    rgb2[4:12, 4:20] = (240, 240, 240)
    out2 = aug._apply_colored_pavement(rgb2, road, line_core, None, seed=5)
    assert np.array_equal(out2[4:12, 4:20], rgb2[4:12, 4:20]), \
        "line == 1 的标线核心被染色修改"


# ---------------------------------------------------------------------------
# 2. 主 rng 不被污染
# ---------------------------------------------------------------------------


def test_colored_pavement_does_not_perturb_main_rng() -> None:
    """``colored_pavement_p`` 0 vs 1 两臂：几何/光度输出与 rng 末态必须逐位一致。

    这是配对实验的前提（与 ``whiten_p`` 同一要求）：染色用只读派生的独立
    seed，一次 draw 都不能从主 rng 里拿，否则干预臂的几何会整体位移，
    后续 epoch 的数据分布就不可比。
    """
    rgb, road, line, sub, symbol = _synthetic_frame(96, 128)
    base = CrossDomainAugmentor(
        out_h=96, out_w=128, colored_pavement_p=0.0,
        enable_perspective=True, enable_photometric=True,
    )
    arm = CrossDomainAugmentor(
        out_h=96, out_w=128, colored_pavement_p=1.0,
        enable_perspective=True, enable_photometric=True,
    )
    for seed in (0, 1, 2, 99):
        r_base = np.random.default_rng(seed)
        r_arm = np.random.default_rng(seed)
        b = base(rgb.copy(), road.copy(), line.copy(), sub.copy(), r_base,
                 symbol=symbol.copy())
        a = arm(rgb.copy(), road.copy(), line.copy(), sub.copy(), r_arm,
                symbol=symbol.copy())

        # 几何/光度输出必须逐位一致（主 rng 取到同一串随机数）
        for idx, name in ((1, "road"), (2, "line"), (3, "sub"), (4, "symbol")):
            assert np.array_equal(a[idx], b[idx]), (
                f"{name} 在两个臂之间分叉 (seed={seed})，主 rng 被污染")
        marking = (b[2] == 1) | (b[4] == 1)
        assert np.array_equal(a[0][marking], b[0][marking]), \
            f"标线像素在两臂之间不一致 (seed={seed})"

        # 调用结束后 rng 内部状态也必须完全相同：染色一次 draw 都没消费
        s_base = r_base.bit_generator.state["state"]["state"]
        s_arm = r_arm.bit_generator.state["state"]["state"]
        assert s_base == s_arm, (
            f"彩色铺装推进了主 rng: {s_base} != {s_arm} (seed={seed})")


def test_portrait_crop_leaves_portrait_input_untouched() -> None:
    """竖图输入不进裁窗：``portrait_9x16_p`` 对纯竖图数据是恒等变换。

    两重验证：
      (a) ``_portrait_crop`` 直接调用时原样返回；
      (b) 整条管线在 p=1.0 与 p=0.0 下逐位一致，且 rng 末态相同——竖图
          短路发生在概率判定之前，因此一次 draw 都不多抽。
    """
    rgb, road, line, sub, symbol = _synthetic_frame(160, 90)
    aug = CrossDomainAugmentor(
        out_h=96, out_w=128, portrait_9x16_p=1.0,
        enable_perspective=True, enable_photometric=True,
    )
    c_rgb, c_road, c_line, c_sub, c_symbol = aug._portrait_crop(
        rgb, road, line, sub, symbol, np.random.default_rng(0))
    assert np.array_equal(c_rgb, rgb)
    assert np.array_equal(c_road, road)
    assert np.array_equal(c_line, line)
    assert np.array_equal(c_sub, sub)
    assert c_symbol is not None and np.array_equal(c_symbol, symbol)

    base = CrossDomainAugmentor(
        out_h=96, out_w=128, portrait_9x16_p=0.0,
        enable_perspective=True, enable_photometric=True,
    )
    for seed in (0, 4, 31):
        r_base = np.random.default_rng(seed)
        r_arm = np.random.default_rng(seed)
        b = base(rgb.copy(), road.copy(), line.copy(), sub.copy(), r_base,
                 symbol=symbol.copy())
        a = aug(rgb.copy(), road.copy(), line.copy(), sub.copy(), r_arm,
                symbol=symbol.copy())
        for idx, name in ((0, "rgb"), (1, "road"), (2, "line"),
                          (3, "sub"), (4, "symbol")):
            assert np.array_equal(a[idx], b[idx]), (
                f"竖图输入下 {name} 被裁窗改动了 (seed={seed})")
        assert r_base.bit_generator.state["state"]["state"] == \
            r_arm.bit_generator.state["state"]["state"], (
                f"竖图输入下多抽了随机数 (seed={seed})")


# ---------------------------------------------------------------------------
# 3. 9:16 竖屏裁窗
# ---------------------------------------------------------------------------


def test_portrait_crop_output_is_legal() -> None:
    rgb, road, line, sub, symbol = _noise_frame(720, 1280)
    aug = CrossDomainAugmentor(
        out_h=448, out_w=448, portrait_9x16_p=1.0,
        enable_perspective=True, enable_photometric=True,
    )
    for seed in (0, 1, 2, 3):
        out = aug(rgb.copy(), road.copy(), line.copy(), sub.copy(),
                  np.random.default_rng(seed), symbol=symbol.copy())
        assert len(out) == 5
        out_rgb, out_road, out_line, out_sub, out_symbol = out
        assert out_rgb.shape == (448, 448, 3), out_rgb.shape
        assert out_rgb.dtype == np.uint8
        for mask, name, allowed in (
            (out_road, "road", {0, 1, 2, IGNORE_INDEX}),
            (out_line, "line", {0, 1, IGNORE_INDEX}),
            (out_symbol, "symbol", {0, 1, IGNORE_INDEX}),
            (out_sub, "sub", set(range(N_SUBCLASSES)) | {IGNORE_INDEX}),
        ):
            assert mask.shape == (448, 448), f"{name} 尺寸不合法"
            assert mask.dtype == np.uint8, f"{name} dtype 不是 uint8"
            assert set(np.unique(mask).tolist()) <= allowed, (
                f"{name} 出现越界标签: {sorted(set(np.unique(mask).tolist()) - allowed)}")

    # 直接验证裁窗本身：高宽比落在 1.6–1.9，且窗口在横图范围内
    crop_in = _noise_frame(720, 1280)
    c_rgb, c_road, c_line, c_sub, c_symbol = aug._portrait_crop(
        *crop_in, np.random.default_rng(11))
    ch, cw = c_rgb.shape[:2]
    assert 1.6 <= ch / float(cw) <= 1.9, f"竖屏窗口高宽比越界: {ch}/{cw}"
    assert cw < 1280 and ch <= 720
    assert c_road.shape == c_rgb.shape[:2]
    assert c_line.shape == c_rgb.shape[:2]
    assert c_sub.shape == c_rgb.shape[:2]
    assert c_symbol is not None and c_symbol.shape == c_rgb.shape[:2]


def test_portrait_crop_prefers_lower_road_region() -> None:
    """裁窗必须优先保留画面中下部路面，而不是顶部天空。"""
    h, w = 720, 1280
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    road = np.zeros((h, w), dtype=np.uint8)
    road[400:, :] = 1                      # 只有画面下部是铺装路面
    line = np.zeros((h, w), dtype=np.uint8)
    sub = np.zeros((h, w), dtype=np.uint8)
    aug = CrossDomainAugmentor(out_h=448, out_w=448, portrait_9x16_p=1.0)

    fractions = []
    for seed in range(40):
        c_rgb, c_road, _line, _sub, _sym = aug._portrait_crop(
            rgb, road, line, sub, None, np.random.default_rng(seed))
        ch, cw = c_rgb.shape[:2]
        assert 1.6 <= ch / float(cw) <= 1.9
        fractions.append(float((c_road == 1).mean()))

    mean_frac = float(np.mean(fractions))
    # 顶部锚定的窗口只会含 0.35–0.42 的路面；命中下方候选应 >= 0.45。
    assert mean_frac >= 0.45, (
        f"裁窗没有优先保留下部路面：平均路面占比仅 {mean_frac:.3f}")


# ---------------------------------------------------------------------------
# 4. symbol 为可选第五通道，且与 line 严格对齐
# ---------------------------------------------------------------------------


def test_symbol_channel_is_optional_and_aligned_with_line() -> None:
    rgb, road, line, sub, symbol = _noise_frame(240, 320)
    # 棋盘状标线覆盖 50% 像素：任何裁剪/缩放窗口里都必定还有标线像素，
    # 对齐断言不会因为窗口恰好切掉唯一一条线而空转。
    line = np.zeros((240, 320), dtype=np.uint8)
    line[::4, :] = 1
    line[:, ::4] = 1
    sub = np.zeros((240, 320), dtype=np.uint8)
    sub[line == 1] = 2
    aug = CrossDomainAugmentor(
        out_h=96, out_w=128, colored_pavement_p=1.0, portrait_9x16_p=1.0,
        enable_perspective=True, enable_photometric=True,
    )
    # symbol=None -> 历史 4 元组
    out4 = aug(rgb.copy(), road.copy(), line.copy(), sub.copy(),
               np.random.default_rng(3))
    assert isinstance(out4, tuple) and len(out4) == 4

    # 把 symbol 设成 line 的副本：任何几何处理若不同步，逐像素相等会失败
    out5 = aug(rgb.copy(), road.copy(), line.copy(), sub.copy(),
               np.random.default_rng(3), symbol=line.copy())
    assert isinstance(out5, tuple) and len(out5) == 5
    out_rgb4, out_road4, out_line4, out_sub4 = out4
    out_rgb5, out_road5, out_line5, out_sub5, out_symbol5 = out5

    assert np.array_equal(out_rgb4, out_rgb5), "symbol 的存在改变了 rgb 采样"
    for m4, m5, name in (
        (out_road4, out_road5, "road"),
        (out_line4, out_line5, "line"),
        (out_sub4, out_sub5, "sub"),
    ):
        assert np.array_equal(m4, m5), f"symbol 的存在改变了 {name}"
    assert np.array_equal(out_line5, out_symbol5), (
        "symbol 与 line 的空间变换未对齐：同一输入掩码得到不同输出")
    assert int(np.count_nonzero(out_line5 == 1)) > 0, \
        "输出里没有标线像素，对齐断言是空转"

    # 再验证一次：symbol 与 line 同位置像素在两个随机种子下都对齐
    for seed in (0, 17):
        res = aug(rgb.copy(), road.copy(), line.copy(), sub.copy(),
                  np.random.default_rng(seed), symbol=line.copy())
        assert np.array_equal(res[2], res[4]), f"seed={seed} 下对齐失败"
        idx = np.argwhere(res[2] == 1)
        assert idx.size > 0, f"seed={seed} 输出里没有标线像素，对齐断言是空转"
        assert np.array_equal(idx, np.argwhere(res[4] == 1))


# ---------------------------------------------------------------------------
# 5. 快速缓存脚本产出契约
# ---------------------------------------------------------------------------


def test_prepare_fast_cache_npz_contract(tmp_path: Path) -> None:
    if not RLMD_ROOT.is_dir() or not (RLMD_ROOT / "images" / "train").is_dir():
        pytest.skip(f"本地 RLMD 数据不可用，跳过缓存脚本集成测试: {RLMD_ROOT}")

    out_dir = tmp_path / "fast_cache_768"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "prepare_fast_cache.py"),
         "--datasets", "rlmd", "--limit", "2", "--out-dir", str(out_dir)],
        cwd=str(ROOT), capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, (
        f"缓存脚本失败 (exit={proc.returncode})\nSTDOUT:\n{proc.stdout}\n"
        f"STDERR:\n{proc.stderr}")

    npz_files = sorted(out_dir.rglob("*.npz"))
    assert npz_files, "没有生成任何 npz"
    # 布局契约：{dataset}/{split}/{stem}.npz，子目录用真实数据集名
    for path in npz_files:
        rel = path.relative_to(out_dir).parts
        assert len(rel) == 3, f"缓存路径层级不符契约: {path}"
        assert rel[0] == "rlmd", f"数据集子目录名不符: {rel[0]}"
        assert rel[1] in ("train", "val"), f"split 子目录名不符: {rel[1]}"
        assert rel[2] == f"{path.stem}.npz"

    expected_keys = {"rgb", "road", "lane", "symbol", "sub"}
    for path in npz_files:
        with np.load(path) as data:
            assert set(data.files) == expected_keys, (
                f"{path.name} 键名不符: {sorted(data.files)}")
            shapes = {k: data[k].shape for k in expected_keys}
            hw = shapes["road"]
            assert len(hw) == 2
            assert shapes["rgb"] == (hw[0], hw[1], 3), f"{path.name} rgb 形状 {shapes['rgb']}"
            for key in ("lane", "symbol", "sub"):
                assert shapes[key] == hw, f"{path.name} {key} 尺寸不同步"
            for key in expected_keys:
                assert data[key].dtype == np.uint8, f"{path.name} {key} dtype={data[key].dtype}"
            assert max(hw) <= 768, f"{path.name} 长边 {max(hw)} 超过 768"
            assert set(np.unique(data["lane"]).tolist()) <= {0, 1, IGNORE_INDEX}
            assert set(np.unique(data["symbol"]).tolist()) <= {0, 1, IGNORE_INDEX}
            assert set(np.unique(data["road"]).tolist()) <= {0, 1, 2, IGNORE_INDEX}
            assert set(np.unique(data["sub"]).tolist()) <= \
                set(range(N_SUBCLASSES)) | {IGNORE_INDEX}

    # 幂等：第二次运行默认跳过已存在文件，仍然成功
    proc2 = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "prepare_fast_cache.py"),
         "--datasets", "rlmd", "--limit", "2", "--out-dir", str(out_dir)],
        cwd=str(ROOT), capture_output=True, text=True, timeout=300,
    )
    assert proc2.returncode == 0, proc2.stdout + proc2.stderr
    assert "skipped_existing" in proc2.stdout, proc2.stdout

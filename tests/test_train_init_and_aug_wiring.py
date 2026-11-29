"""训练脚本的初始化与增强接线（预注册 D1-b / CN-Road-V1 增强参数）。

这里只验证**接线**，不验证权重本身：真实权重在
``I:/projects/tmp_stage3p/stage6_imagenet_source_3bb39e`` 下，且已在
2026-11-21 用一次实跑确认过 SHA ``4500b566…`` 与 Stage 8 记录一致、
``missing``/``unexpected`` 为空。仓库里不能依赖那个路径存在，所以测试里
用临时文件把这些行为固定下来。
"""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load_train_module():
    spec = importlib.util.spec_from_file_location(
        "train_road_perception_init", ROOT / "scripts" / "train_road_perception.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_args(mod, argv):
    """跑真实的 argparse，确保 flag 名与 type 没写错。"""
    import sys

    old = sys.argv
    sys.argv = ["train_road_perception.py", *argv]
    try:
        # main() 会在解析后立刻做重活，因此只截取到解析为止：
        # 这里直接调用 ArgumentParser，与 main() 用同一套 add_argument。
        ap = None
        src = Path(mod.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "main":
                # 抽出 ap = argparse.ArgumentParser(...) 起的 add_argument 序列
                import argparse

                ap = argparse.ArgumentParser()
                for sub in node.body:
                    if (isinstance(sub, ast.Assign) and len(sub.targets) == 1
                            and isinstance(sub.targets[0], ast.Name)
                            and sub.targets[0].id == "ap"):
                        continue
                    if (isinstance(sub, ast.Expr)
                            and isinstance(sub.value, ast.Call)
                            and getattr(sub.value.func, "attr", "") == "add_argument"):
                        code = ast.unparse(sub.value)
                        exec(code, {**vars(argparse), **vars(mod), "ap": ap})
        assert ap is not None, "main() not found"
        return ap.parse_args(argv)
    finally:
        sys.argv = old


_MIN_ARGV = [
    "--mode", "real_only", "--out", "x",
]


def test_init_imagenet_weight_flag_defaults_to_none() -> None:
    mod = _load_train_module()
    args = _parse_args(mod, _MIN_ARGV)
    assert args.init_imagenet_weight is None
    assert getattr(args, "colored_pavement_p", None) == 0.0
    assert getattr(args, "portrait_p", None) == 0.0


def test_imagenet_init_and_stage6_source_are_mutually_exclusive(tmp_path: Path) -> None:
    """D1-b 的互斥约束：两者同时给必须被 argparse 拒绝。

    否则调用者会以为两条初始化叠加生效，实际只生效一条。
    """
    mod = _load_train_module()
    w = tmp_path / "w.bin"
    w.write_bytes(b"x")
    with pytest.raises(SystemExit) as exc:
        # 直接跑 main()：它会在解析后立刻检查互斥并 ap.error -> SystemExit(2)
        import sys
        old = sys.argv
        sys.argv = [
            "train_road_perception.py", "--mode", "real_only", "--out",
            str(tmp_path / "out"), "--epochs", "1", "--steps-per-epoch", "1",
            "--batch", "1", "--train-h", "64", "--train-w", "64",
            "--backbone", "resnet18", "--fpn-channels", "8",
            "--stage6-source", "imagenet", "--stage6-weight", str(w),
            "--init-imagenet-weight", str(w),
        ]
        try:
            mod.main()
        finally:
            sys.argv = old
    assert exc.value.code == 2


def test_augmentation_probabilities_reach_the_augmentor(monkeypatch) -> None:
    """``--colored-pavement-p`` / ``--portrait-p`` 必须真的传到
    ``CrossDomainAugmentor``，而不是只被 argparse 收下就丢掉。"""
    mod = _load_train_module()
    seen = {}

    class _SpyAug:
        def __init__(self, **kw):
            seen.update(kw)

        def __call__(self, *a, **k):  # pragma: no cover - 不触发
            raise AssertionError("augmentor 不应在构建阶段被调用")

    monkeypatch.setattr(mod, "CrossDomainAugmentor", _SpyAug)

    # 空数据根目录：函数会返回空池（不抛），但 augmentor 已经按参数构造好。
    mod.build_datasets_for_mode(
        "real_only", Path("no_such_root"), Path("no_such_folds.json"), "C",
        448, 448, 42,
        colored_pavement_p=0.22, portrait_p=0.30,
    )
    assert seen.get("colored_pavement_p") == pytest.approx(0.22)
    assert seen.get("portrait_9x16_p") == pytest.approx(0.30)


def test_default_augmentation_probabilities_are_zero(monkeypatch) -> None:
    """默认必须关掉，保证历史臂逐位不变。"""
    mod = _load_train_module()
    seen = {}

    class _SpyAug:
        def __init__(self, **kw):
            seen.update(kw)

    monkeypatch.setattr(mod, "CrossDomainAugmentor", _SpyAug)
    mod.build_datasets_for_mode(
        "real_only", Path("no_such_root"), Path("no_such_folds.json"), "C",
        448, 448, 42,
    )
    assert seen.get("colored_pavement_p") == 0.0
    assert seen.get("portrait_9x16_p") == 0.0

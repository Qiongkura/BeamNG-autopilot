# -*- coding: utf-8 -*-
"""T16 v2 评测驱动：留出组、P 折三格子集、命令构造。"""
import importlib.util
import json
from pathlib import Path


def _mod():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "mpp_t16v2_eval", str(root / "scripts" / "m5_seg_t16v2_eval.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hold_runs_uses_fold_hold_groups():
    m = _mod()
    groups = {g: [f"logs/{g}/front_main"]
              for g in ("utah_early", "utah_late", "east", "west", "italy")}
    # A 折留出 = utah_early；C 折留出 = east+west+italy
    assert [p.parent.name for p in m.hold_runs("A", groups)] == ["utah_early"]
    assert len(m.hold_runs("C", groups)) == 3


def test_eval_cmd_is_plain_m5_eval_seg(tmp_path):
    m = _mod()
    cmd = m._eval_cmd(tmp_path / "best.pt", [tmp_path / "r"], tmp_path / "o.json")
    joined = " ".join(cmd)
    assert "m5_eval_seg.py" in joined
    assert "--model" in joined and "--json" in joined
    # 评测驱动不得带训练/调参参数
    for flag in ("--epochs", "--lr", "--init", "--tta"):
        assert flag not in joined


def test_p_cells_default_excludes_noon_rain():
    """预注册 §5.3 的 P 折是 noon_clear + dusk_clear + night_clear。"""
    import inspect
    m = _mod()
    src = inspect.getsource(m.main)
    assert '"noon_clear", "dusk_clear", "night_clear"' in src

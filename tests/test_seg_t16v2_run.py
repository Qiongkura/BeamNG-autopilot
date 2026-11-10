# -*- coding: utf-8 -*-
"""T16 v2 混练驱动：折组合、域权重 1:1、起跑前置门。"""
import importlib.util
import json
from pathlib import Path

import numpy as np


def _mod():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "mpp_t16v2", str(root / "scripts" / "m5_seg_t16v2_run.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_registry_multiline(tmp_path):
    m = _mod()
    reg = tmp_path / "reg.sh"
    reg.write_text(
        'set -e\ncd /x\nutah_early="logs\\a\\front_main\nlogs\\b\\front_main"\n'
        'east="logs\\c\\front_main"\n', encoding="utf-8")
    groups = m.parse_registry(reg)
    assert groups["utah_early"] == ["logs/a/front_main", "logs/b/front_main"]
    assert groups["east"] == ["logs/c/front_main"]


def test_fold_composition_matches_registry(tmp_path):
    m = _mod()
    groups = {g: [f"logs/{g}/front_main"]
              for g in ("utah_early", "utah_late", "east", "west", "italy")}
    a = [p.name for p in m.fold_runs("A", groups)]
    assert a == ["front_main"] * 4  # late+east+west+italy
    w = m.fold_runs("W", groups)
    assert len(w) == 4 and w[0].name == "front_main"


def test_domain_weights_are_one_to_one():
    """N 个原池 run 各 1.0，proving 权重 N ⇒ 两域配额各一半。"""
    m = _mod()
    assert m.domain_weights(3) == "0=1.0,1=1.0,2=1.0,3=3.0"
    assert m.domain_weights(35).endswith("35=35.0")


def test_preflight_rejects_holdout_proving(tmp_path):
    m = _mod()
    orig = tmp_path / "orig"
    orig.mkdir()
    np.savez_compressed(orig / "frame_00000.npz",
                        colour=np.zeros((4, 4, 3), np.uint8),
                        label=np.zeros((4, 4), np.uint8))
    proving = tmp_path / "proving"
    proving.mkdir()
    (proving / "n.npz").write_bytes(b"")
    (proving / "frame_00000.npz").write_bytes(b"")
    init = tmp_path / "init.pt"
    init.write_bytes(b"x")
    (proving / "manifest.json").write_text(json.dumps({
        "schema": "proving_trainset_v1", "split": "holdout", "frames": 1}),
        encoding="utf-8")
    problems = m.preflight([orig], proving, init)
    assert any("要求 train" in p for p in problems)


def test_build_cmd_keeps_recipe_frozen(tmp_path):
    m = _mod()
    cmd = m.build_cmd([tmp_path / "o"], tmp_path / "p", tmp_path / "i.pt",
                      tmp_path / "out", 43)
    joined = " ".join(cmd)
    assert "--init" in joined and "--split per-run" in joined
    assert "--seed 43" in joined
    assert "--epochs 40" in joined and "--lr 0.001" in joined
    # 不暴露任何调参开关：命令里只有冻结配方那一组超参
    for flag in ("--aug-scale", "--line-morph", "--thin-line-labels",
                 "--arch", "--width"):
        assert flag not in joined


def test_control_arm_uses_step_budget_and_no_weights(tmp_path):
    """对照臂（无 proving）必须锁步数、且不带域权重。"""
    m = _mod()
    cmd = m.build_cmd([tmp_path / "o"], None, tmp_path / "i.pt",
                      tmp_path / "out", 42, steps=3520)
    joined = " ".join(cmd)
    assert "--total-steps 3520" in joined
    assert "--run-weights" not in joined
    assert "--epochs 40" in joined
    # 处理臂反过来：有域权重、无步数预算
    cmd2 = m.build_cmd([tmp_path / "o"], tmp_path / "p", tmp_path / "i.pt",
                       tmp_path / "out", 42, steps=3520)
    joined2 = " ".join(cmd2)
    assert "--run-weights 0=1.0,1=1.0" in joined2
    assert "--total-steps" not in joined2

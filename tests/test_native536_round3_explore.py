"""Pure helpers of the Round-3 lowlight single-seed exploration."""
from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _tool():
    _load("m5_native536_3seed_train", "scripts/m5_native536_3seed_train.py")
    _load("m5_native536_3seed_eval", "scripts/m5_native536_3seed_eval.py")
    _load("m5_native536_round1_diagnostics",
          "scripts/m5_native536_round1_diagnostics.py")
    _load("m5_native536_round2_diagnostics",
          "scripts/m5_native536_round2_diagnostics.py")
    return _load("_native536_round3",
                 "scripts/m5_native536_round3_explore.py")


def _ck(**overrides):
    row = {
        "dataset_id": "x",
        "steps_done": 12000,
        "stopped_by": "epochs",
        "train_args": {
            "seed": 2026, "aug_lowlight": True, "white_line_aug": 0.0,
            "aug_dappled_shadow": True, "line_weight": 2.0,
            "paint_source": "engine_verified",
        },
    }
    row.update(overrides)
    return row


def test_round3_models_are_fixed():
    tool = _tool()
    paths = tool.lowlight_models(Path("x") / "checkpoint_last.pt")
    assert list(paths) == ["deployed", "s2026_last", "explore"]
    assert paths["deployed"] == ROOT / "logs/m5_seg/seg_model/best.pt"
    assert paths["s2026_last"] == (
        ROOT / "logs/experiments/native536_round2_3seed"
        / "seed2026" / "checkpoint_last.pt")
    assert paths["explore"] == Path("x/checkpoint_last.pt")


def test_round3_trainer_hash_is_pinned():
    tool = _tool()
    assert tool.EXPECTED_TRAINER_SHA == tool.ev.sha256_file(
        tool.train_tool.TRAINER)


def test_argv_is_control_plus_lowlight(tmp_path):
    tool = _tool()
    argv = tool._argv([tmp_path / "train"], [tmp_path / "val"],
                      tmp_path / "out")
    assert "--aug-lowlight" in argv
    assert "--aug-dappled-shadow" in argv
    assert argv[argv.index("--white-line-aug") + 1] == "0.0"
    assert argv[argv.index("--seed") + 1] == "2026"
    assert argv[argv.index("--line-weight") + 1] == "2.0"
    assert "--ignore-line-class" not in argv
    assert "--bn-anchor-orig" not in argv


def test_lowlight_checkpoint_requires_recorded_true():
    tool = _tool()
    assert tool.verify_lowlight_checkpoint(_ck()) == []
    missing = _ck()
    del missing["train_args"]["aug_lowlight"]
    assert any("aug_lowlight" in e for e in
               tool.verify_lowlight_checkpoint(missing))
    off = _ck()
    off["train_args"]["aug_lowlight"] = False
    assert any("aug_lowlight" in e for e in
               tool.verify_lowlight_checkpoint(off))
    wrong_seed = _ck()
    wrong_seed["train_args"]["seed"] = 42
    assert any("seed" in e for e in tool.verify_lowlight_checkpoint(wrong_seed))
    wrong_aug = _ck()
    wrong_aug["train_args"]["white_line_aug"] = 0.35
    assert any("white_line_aug" in e for e in
               tool.verify_lowlight_checkpoint(wrong_aug))


def test_best_checkpoint_need_not_carry_final_totals():
    tool = _tool()
    best = _ck(steps_done=10200, stopped_by="epochs")
    best["train_args"]["stopped_by"] = None
    assert tool.verify_lowlight_checkpoint(best, final=False) == []
    assert any("steps_done" in e for e in
               tool.verify_lowlight_checkpoint(best, final=True))


def test_split_extraction_keeps_bg_to_asphalt_pixels():
    tool = _tool()
    table = [[80, 10, 10], [5, 70, 5], [5, 5, 20]]
    metric = tool.r2d.metrics_from_table(table, 7)
    sets = {"P_noon_clear": copy.deepcopy(metric),
            "P_night_clear": copy.deepcopy(metric)}
    out = tool.p_split_from_sets(sets)
    assert list(out) == ["noon_clear", "night_clear"]
    assert out["night_clear"]["bg_to_asphalt_px"] == 10
    assert out["night_clear"]["bg_px"] == 100
    assert out["night_clear"]["background_called_asphalt"] == \
        pytest.approx(0.10)
    with pytest.raises(tool.ev.EvalIncomplete):
        tool.p_split_from_sets({"P_noon_clear": metric})


def _line(iou):
    return {"line_iou": iou, "line_precision": iou, "line_recall": iou,
            "pred_line_px": 10, "true_line_px": 10}


def _diag_fixture():
    def split(bg):
        return {
            "noon_clear": {
                "frames": 10, "background_called_asphalt": 0.2,
                "bg_to_asphalt_px": 10,
                "iou_background_asphalt_line": [0.7, 0.6, 0.7]},
            "night_clear": {
                "frames": 3, "background_called_asphalt": bg,
                "bg_to_asphalt_px": 20,
                "iou_background_asphalt_line": [0.6, 0.02, 0.9]},
        }

    criteria = {"noon_clear": {"pass": True}, "night_clear": {"pass": True}}
    base = {
        "c1": {"pass": True, "bad": {}, "min": 1.0},
        "c2": {"pass": True, "bad": {}},
        "c2_c12_bad": [],
        "trip_mean_46_68": 1.0,
        "trip_min_46_68": 1.0,
        "line": {"P_noon_clear": _line(0.50),
                 "P_night_clear": _line(0.90),
                 "holdout_west_clean": _line(0.36)},
        "split_criteria": criteria,
        "f56": {"own_median": 1.0, "right_half_median": 1.0,
                "grass_max": 0.18,
                "f56": {"own": 1.0, "right_half": 1.0, "grass": 0.14}},
        "c3": {"pass": True, "n_items": 12, "n_pass": 12, "items": {}},
    }
    out = {}
    for name, bg, noon, holdout in (
            ("deployed", 0.05, 0.50, 0.36),
            ("s2026_last", 0.1841, 0.72, 0.51),
            ("explore", 0.08, 0.65, 0.45)):
        rec = copy.deepcopy(base)
        rec["split"] = split(bg)
        rec["line"]["P_noon_clear"] = _line(noon)
        rec["line"]["holdout_west_clean"] = _line(holdout)
        out[name] = rec
    return out


def _training(errors=None, verified=True):
    return {"errors": errors or [], "lowlight_provenance_verified": verified}


def test_verdict_passes_at_frozen_boundaries():
    tool = _tool()
    out = tool.evaluate_verdict(_training(), _diag_fixture())
    assert out["pass"] is True
    assert out["failures"] == []
    assert out["criteria"]["night_clear_bg_to_asphalt_le_0_08"]["pass"] is True


@pytest.mark.parametrize("mutate,needle", [
    (lambda d: d["explore"]["split"]["night_clear"].update(
        background_called_asphalt=0.0801), "night_clear_bg_to_asphalt"),
    (lambda d: d["explore"]["c3"].update(n_pass=11),
     "c3_12_of_12"),
    (lambda d: d["explore"]["line"]["P_noon_clear"].update(line_iou=0.49),
     "p_noon_line_iou"),
    (lambda d: d["explore"]["line"]["holdout_west_clean"].update(
        line_iou=0.35), "holdout_west_clean"),
    (lambda d: d["explore"]["f56"]["f56"].update(grass=0.15),
     "f56_no_regression"),
    (lambda d: d["explore"]["f56"].update(grass_max=0.19),
     "f56_no_regression"),
    (lambda d: d["explore"]["c1"].update(pass_=False), "c1_pass"),
])
def test_verdict_fails_closed_on_each_criterion(mutate, needle):
    tool = _tool()
    diag = _diag_fixture()
    if needle == "c1_pass":
        diag["explore"]["c1"]["pass"] = False
    else:
        mutate(diag)
    out = tool.evaluate_verdict(_training(), diag)
    assert out["pass"] is False
    assert any(needle in failure for failure in out["failures"])


def test_verdict_requires_valid_training_provenance():
    tool = _tool()
    out = tool.evaluate_verdict(_training(["boom"]), _diag_fixture())
    assert not out["pass"]
    assert "training_valid" in out["failures"]
    out = tool.evaluate_verdict(_training(verified=False), _diag_fixture())
    assert "training_valid" in out["failures"]


def test_render_is_explicitly_diagnostic():
    tool = _tool()
    diag = _diag_fixture()
    verdict = tool.evaluate_verdict(_training(), diag)
    record = {"protocol": {"protocol": "docs/x.md"}, "errors": []}
    text = tool.render(record, diag, verdict)
    assert "diagnostic only" in text
    assert "promotion: **never**" in text
    assert "diagnostic_target_pass: **True**" in text
    assert "P_fold split" in text
    assert "f56 / shoulder-grass" in text
    assert "no dynamic closed-loop" in text
    assert "No criterion, threshold" in text
    assert "night_clear_bg_to_asphalt_le_0_08" in text

"""The native-536 runner/evaluator must fail closed on a changed measurement.

These tests pin the defects found in the first (unversioned) scripts: a cache
could reuse a stale matrix, a NaN passed C2 because both comparisons were
False, a 3/60 regression was lost to floating-point, and C4 rounded before
subtracting.  None of the tests loads a model or touches the game.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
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


@pytest.fixture(scope="module")
def train():
    return _load("_native536_train", "scripts/m5_native536_3seed_train.py")


@pytest.fixture(scope="module")
def ev():
    _load("m5_native536_3seed_train", "scripts/m5_native536_3seed_train.py")
    return _load("_native536_eval", "scripts/m5_native536_3seed_eval.py")


def _rows(share=1.0, n=69):
    return [{"frame": i, "asphalt_share": share} for i in range(n)]


def _matrix_row(n, value=0.5):
    return {"n_frames": n, "line_iou": value, "line_precision": value,
            "line_recall": value, "road_iou": value,
            "road_precision": value, "inference_ms_p50": 1.0,
            "inference_ms_p95": 2.0}


def _class_set(frames, *, bg_iou=0.8, asphalt_iou=0.7, line_iou=0.4,
               miou=0.6333, precision=0.8, bg_asphalt=0.05):
    return {
        "frames": frames,
        "table_true_rows_predicted_columns": [[1, 0, 0], [0, 1, 0],
                                              [0, 0, 1]],
        "iou_background_asphalt_line": [bg_iou, asphalt_iou, line_iou],
        "miou": miou,
        "pixel_accuracy": 0.9,
        "asphalt_precision": precision,
        "asphalt_recall": 0.8,
        "background_called_asphalt": bg_asphalt,
    }


def _class_counts(bg_iou=0.8, *, bg_asphalt=0.05):
    return {"sets": {
        "holdout_west_clean": _class_set(
            30, bg_iou=bg_iou, bg_asphalt=bg_asphalt),
        "P_fold": _class_set(
            13, bg_iou=bg_iou, bg_asphalt=bg_asphalt),
    }}


class TestInputIdentity:
    def test_member_hash_is_path_and_byte_sensitive(self, train, tmp_path):
        root = tmp_path
        a = root / "a"
        a.mkdir()
        (a / "frame_00000.npz").write_bytes(b"one")
        entries = train._manifest_entries([a], "train", root=tmp_path)
        first = train._member_hash(entries)
        assert first == hashlib.sha256(
            ("a/frame_00000.npz\t"
             + hashlib.sha256(b"one").hexdigest() + "\n").encode()).hexdigest()
        (a / "frame_00000.npz").write_bytes(b"two")
        assert train._member_hash(
            train._manifest_entries([a], "train", root=tmp_path)) != first

    def test_missing_directory_is_not_an_empty_success(self, train, tmp_path):
        with pytest.raises(SystemExit):
            train._manifest_entries([tmp_path / "missing"], "train")

    def test_printed_counts_include_any_skipped_frames(self, train):
        log = ("[train] 共 2558 帧: 训练 2397 / 验证 161\n"
               "[train] 整帧跳过 2 帧\n[train] 整帧跳过 3 帧\n")
        assert train.parse_counts(log)["skipped"] == 5
        with pytest.raises(ValueError):
            train.parse_counts("no counts here")

    def test_prereg_identity_binds_repo_relative_name_and_hash(self, train,
                                                                tmp_path):
        identity = train.prereg_identity(train.DEFAULT_PREREG_DOC)
        assert identity == {
            "protocol": "docs/T16_NATIVE536_3SEED_TRAINING_PREREG_20261212.md",
            "sha256": hashlib.sha256(
                train.DEFAULT_PREREG_DOC.read_bytes()).hexdigest()}
        outside = tmp_path / "protocol.md"
        outside.write_text("outside", encoding="utf-8")
        with pytest.raises(SystemExit):
            train.prereg_identity(outside)


class TestTrainHistory:
    def _hist(self, slots=102320, step=12000, stop="epochs", masked=0,
              line=None, ignored=None, source_unchanged=True):
        return {
            "steps_done": step,
            "stopped_by": stop,
            "val_miou": [0.5] * 40,
            "channel_qualification": {
                "frames": slots,
                "masked_frames": masked,
                "statuses": {
                    "ROAD": {"measured": slots},
                    "LINE": line if line is not None
                            else {"measured": slots},
                },
            },
            "line_ignored_frames": ignored,
            "source_before": {"sha256": "source-abc", "commit": "deadbeef"},
            "source_after": {"sha256": "source-abc", "commit": "deadbeef"},
            "source_unchanged": source_unchanged,
        }

    def test_complete_history_passes(self, train):
        assert train.verify_hist(self._hist()) == []

    @pytest.mark.parametrize("change,needle", [
        ({"step": 11999}, "steps_done"),
        ({"stop": "step_budget"}, "stopped_by"),
        ({"slots": 95880}, "qualification frames"),
        ({"masked": 1}, "masked_frames"),
        ({"line": {"measured": 102319, "unknown": 1}}, "LINE"),
        ({"ignored": 1}, "line_ignored"),
        ({"source_unchanged": False}, "source_unchanged"),
    ])
    def test_each_missing_condition_is_an_error(self, train, change, needle):
        errs = train.verify_hist(self._hist(**change))
        assert any(needle in e for e in errs), errs

    def test_wrong_split_total_is_not_accepted(self, train):
        # 2397*40 is the train half only; the total also includes val.
        errs = train.verify_hist(self._hist(slots=2397 * 40))
        assert any("102320" in e for e in errs)


class TestCheckpointIdentity:
    def _ck(self, train, seed=42):
        return {
            "dataset_id": train.DATASET_ID,
            "steps_done": 12000,
            "stopped_by": "epochs",
            "train_args": {
                "seed": seed, "n_train": 2397, "n_val": 161, "epochs": 40,
                "batch": 8, "lr": 0.001, "line_weight": 2.0,
                "paint_source": "engine_verified",
                "aug_dappled_shadow": True,
                "white_line_aug": 0.0,
                "bn_anchor_orig_requested": False,
                "arch_args": {"arch": "strip", "width": 1.0,
                              "adapters": False},
                "init_from": str(train.INIT),
                "init_sha16": "cec09dacbc238edf",
                "source_sha256": "source-abc",
                "channel_qualification": {"frames": 102320},
            },
        }

    def test_valid_checkpoint_passes(self, train):
        assert train.verify_checkpoint(self._ck(train), 42) == []

    def test_best_is_diagnostic_and_need_not_carry_final_totals(self, train):
        # best.pt is written at the best epoch (here 10200 steps) and its
        # qualification totals cover fewer frames than the full 40 epochs.
        ck = self._ck(train)
        ck["steps_done"] = 10200
        ck["stopped_by"] = None
        ck["train_args"]["channel_qualification"] = {"frames": 86972}
        assert train.verify_checkpoint(ck, 42, final=False) == []
        errs = train.verify_checkpoint(ck, 42, final=True)
        assert any("steps_done" in e for e in errs)
        assert any("qualification frames" in e for e in errs)

    def test_checkpoint_source_is_checked_against_the_run_history(self, train):
        assert train.verify_checkpoint(
            self._ck(train), 42, source_sha256="source-abc") == []
        errs = train.verify_checkpoint(
            self._ck(train), 42, source_sha256="source-changed")
        assert any("source_sha256" in e for e in errs)

    def test_wrong_seed_or_paint_source_is_an_error(self, train):
        ck = self._ck(train)
        ck["train_args"]["seed"] = 43
        ck["train_args"]["paint_source"] = "engine_annotation"
        errs = train.verify_checkpoint(ck, 42)
        assert any("seed" in e for e in errs)
        assert any("paint_source" in e for e in errs)

    def test_white_line_augmentation_expectation_is_parameterized(self, train):
        ck = self._ck(train)
        ck["train_args"]["white_line_aug"] = 0.35
        assert train.verify_checkpoint(ck, 42) == []
        assert train.verify_checkpoint(
            ck, 42, expected_white_line_aug=0.35) == []
        errs = train.verify_checkpoint(ck, 42, expected_white_line_aug=0.0)
        assert any("white_line_aug" in e for e in errs)

    def test_bn_anchor_orig_must_be_recorded_false(self, train):
        ck = self._ck(train)
        ck["train_args"]["bn_anchor_orig_requested"] = True
        errs = train.verify_checkpoint(ck, 42)
        assert any("bn_anchor_orig_requested" in e for e in errs)
        del ck["train_args"]["bn_anchor_orig_requested"]
        errs = train.verify_checkpoint(ck, 42)
        assert any("bn_anchor_orig_requested" in e for e in errs)


class TestLaneCriteria:
    def test_share_is_integer_cells(self, ev):
        assert ev.cell_count(0.6) == 36
        assert ev.cell_count(0.65) == 39
        with pytest.raises(ev.EvalIncomplete):
            ev.cell_count(0.6167)

    def test_missing_or_nan_share_is_incomplete(self, ev):
        rows = _rows()
        rows.pop(3)
        with pytest.raises(ev.EvalIncomplete):
            ev.criteria_c1(rows)
        rows = _rows()
        rows[46]["asphalt_share"] = float("nan")
        with pytest.raises(ev.EvalIncomplete):
            ev.criteria_c1(rows)

    def test_c1_requires_all_46_68_and_38_40(self, ev):
        rows = _rows(1.0)
        rows[47]["asphalt_share"] = 0.6 - 1 / 60
        result = ev.criteria_c1(rows)
        assert not result["pass"] and 47 in result["bad"]

    def test_c2_fails_at_exactly_three_cells_but_not_two(self, ev):
        ref = _rows(0.65)
        two = _rows(1.0)
        two[0]["asphalt_share"] = 37 / 60      # ref 39 -> drop 2
        assert ev.criteria_c2(two, ref)["pass"] is True
        three = _rows(1.0)
        three[0]["asphalt_share"] = 36 / 60    # ref 39 -> drop 3 = 0.05
        result = ev.criteria_c2(three, ref)
        assert not result["pass"] and 0 in result["bad"]

    def test_c2_nan_does_not_silently_pass(self, ev):
        rows = _rows(1.0)
        rows[0]["asphalt_share"] = float("nan")
        with pytest.raises(ev.EvalIncomplete):
            ev.criteria_c2(rows, _rows(0.65))


class TestC3:
    def test_identical_counts_pass(self, ev):
        counts = _class_counts()
        assert ev.criteria_c3(counts, counts)["pass"] is True

    def test_minus_003_passes_and_minus_0031_fails(self, ev):
        ref = _class_counts(bg_iou=0.8)
        same = _class_counts(bg_iou=0.77)
        assert ev.criteria_c3(same, ref)["pass"] is True
        low = _class_counts(bg_iou=0.769)
        assert ev.criteria_c3(low, ref)["pass"] is False

    def test_background_to_asphalt_boundary_is_inclusive(self, ev):
        ref = _class_counts(bg_asphalt=0.05)
        at = _class_counts(bg_asphalt=0.07)
        assert ev.criteria_c3(at, ref)["pass"] is True
        over = _class_counts(bg_asphalt=0.071)
        assert ev.criteria_c3(over, ref)["pass"] is False

    def test_missing_frame_count_is_incomplete(self, ev):
        counts = _class_counts()
        counts["sets"]["P_fold"]["frames"] = 12
        with pytest.raises(ev.EvalIncomplete):
            ev.criteria_c3(counts, counts)


class TestC4:
    def _lane(self, value):
        rows = _rows(1.0)
        for i in self.ev.C4_FRAMES:
            rows[i]["asphalt_share"] = value
        return rows

    @pytest.fixture(autouse=True)
    def _module(self, ev):
        self.ev = ev

    def test_unrounded_boundary_is_inclusive(self):
        lanes = {}
        for seed, value in zip(self.ev.SEEDS, (0.5, 0.6, 0.7)):
            lanes[f"s{seed}_last"] = self._lane(value)
        result = self.ev.criteria_c4(lanes)
        assert result["pass"] is False
        # s42 vs s43 is exactly 0.1: only that pair passes
        assert result["pairs"]["s42_vs_s1337"]["pass"] is True
        assert result["pairs"]["s42_vs_s2026"]["abs_diff"] == \
            pytest.approx(0.2)

    def test_small_excess_over_01_fails(self):
        lanes = {}
        for seed, value in zip(self.ev.SEEDS, (0.5, 0.6001, 0.5)):
            lanes[f"s{seed}_last"] = self._lane(value)
        result = self.ev.criteria_c4(lanes)
        assert result["pairs"]["s42_vs_s1337"]["pass"] is False


class TestMatrixAndPromotion:
    def test_matrix_error_or_nan_is_incomplete(self, ev):
        names = ["a", "b"]
        good = {"a": _matrix_row(30), "b": _matrix_row(30)}
        dev = {"a": _matrix_row(13), "b": _matrix_row(13)}
        ev.validate_matrix({"frozen": good, "dev": dev}, names)
        bad = json.loads(json.dumps({"frozen": good, "dev": dev}))
        bad["frozen"]["a"]["line_iou"] = float("nan")
        with pytest.raises(ev.EvalIncomplete):
            ev.validate_matrix(bad, names)

    def test_only_last_candidates_decide_promotion(self, ev):
        criteria = {}
        for seed in ev.SEEDS:
            criteria[f"s{seed}_last"] = {
                "1": {"pass": True}, "2": {"pass": True},
                "3": {"pass": True}}
            criteria[f"s{seed}_best"] = {
                "1": {"pass": False}, "2": {"pass": False},
                "3": {"pass": False}}
        criteria["_c4"] = {"pass": True, "pairs": {}}
        assert ev.promotion_verdict(criteria) == (True, [])
        criteria["s1337_last"]["2"]["pass"] = False
        ok, failures = ev.promotion_verdict(criteria)
        assert not ok and any("s1337_last C2" in f for f in failures)


def test_band_frames_match_the_frozen_1_based_reference(ev):
    """The frozen band JSON labels frame 56 with data/frame_d00056.npz.

    ``lane_ahead`` is 0-based (frame 0 -> d00001); the band series is not.
    Mixing them silently shifts every f56 diagnosis by one frame.
    """
    assert ev.band_frame_path(44).name == "frame_d00044.npz"
    assert ev.band_frame_path(56).name == "frame_d00056.npz"


def test_run_identity_covers_both_preregs_and_both_entry_points(ev):
    """The identity block must hash the doc prereg and both tools (§5.3)."""
    ids = ev.source_identity()
    assert set(ids) == {"prereg_sha256", "doc_prereg_sha256",
                        "runner_sha256", "evaluator_sha256"}
    assert ids["prereg_sha256"] == ev.PREREG_REF_SHA
    assert ids["doc_prereg_sha256"] == hashlib.sha256(
        ev.PREREG_DOC.read_bytes()).hexdigest()
    assert ids["runner_sha256"] == hashlib.sha256(
        ev.RUNNER.read_bytes()).hexdigest()
    assert ids["evaluator_sha256"] == hashlib.sha256(
        Path(ev.__file__).read_bytes()).hexdigest()


def test_trip_evidence_uses_zero_based_c2_row(ev):
    assert ev.trip_frame_path(0).name == "frame_d00001.npz"
    assert ev.trip_frame_path(15).name == "frame_d00016.npz"
    assert ev.trip_frame_path(15) != ev.band_frame_path(15)


def test_models_and_source_identity_honor_custom_round(ev, tmp_path):
    paths = ev.models(tmp_path)
    assert paths["s42_last"] == tmp_path / "seed42" / "checkpoint_last.pt"
    assert set(ev.primary_models(tmp_path)) == {
        "s42_last", "s1337_last", "s2026_last"}
    doc = tmp_path / "round2.md"
    doc.write_text("frozen protocol", encoding="utf-8")
    identity = ev.source_identity(doc)
    assert identity["doc_prereg_sha256"] == hashlib.sha256(
        doc.read_bytes()).hexdigest()


def test_missing_band_cells_report_forward_and_lateral(ev):
    deployed = SimpleNamespace(n_rows=60, n_cols=60, res=0.5, extent=15.0,
                               drivable=np.zeros((60, 60), dtype=np.uint8))
    candidate = SimpleNamespace(n_rows=60, n_cols=60, res=0.5, extent=15.0,
                                drivable=np.zeros((60, 60), dtype=np.uint8))
    deployed.drivable[10, 32] = 1       # fwd=9.75, lat=-1.25
    deployed.drivable[0, 0] = 1         # outside the C2 band
    candidate.drivable[11, 32] = 1      # candidate-only: not a missing cell
    assert ev.missing_band_cells(deployed, candidate) == [
        {"row": 10, "col": 32, "fwd": 9.75, "lat": -1.25}]


def test_c2_overlay_writes_four_panels(ev, tmp_path):
    import cv2
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    frame[:, :, 1] = 80
    deployed = np.ones((32, 32), dtype=bool)
    candidate = np.zeros((32, 32), dtype=bool)
    candidate[:, 16:] = True
    out = tmp_path / "c2_fail_overlays" / "s42_last_f15.png"
    ev.write_c2_overlay(out, frame, deployed, candidate)
    image = cv2.imread(str(out))
    assert image is not None and image.shape == (128, 128, 3)
    assert out.stat().st_size > 100
    # Bottom-right panel, below its label: deployed=1 / candidate=0 is red.
    assert (image[100, 70] == [35, 35, 235]).all()


def test_c2_evidence_skips_model_loading_when_nothing_failed(ev, tmp_path):
    criteria = {f"s{seed}_last": {"2": {"bad": {}}} for seed in ev.SEEDS}
    assert ev.c2_failure_evidence(criteria, tmp_path, tmp_path) == {}
    assert not (tmp_path / "c2_fail_overlays").exists()


def test_training_summary_binds_custom_base_and_protocol(ev, tmp_path):
    base = tmp_path / "round2"
    doc = ROOT / "docs" / "LONG_TERM_DEVELOPMENT_PLAN_20261213.md"
    paths, records = {}, {}
    for seed in ev.SEEDS:
        checkpoint = base / f"seed{seed}" / "checkpoint_last.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(f"seed-{seed}".encode("ascii"))
        paths[f"s{seed}_last"] = checkpoint
        records[f"seed{seed}"] = {
            "errors": [], "last_sha256": ev.sha256_file(checkpoint),
            "steps_done": 12000, "stopped_by": "epochs"}
    summary = {"protocol": ev.repo_relative(doc),
               "prereg_doc_sha256": ev.sha256_file(doc),
               "input_manifest": {"combined_sha256": ev.train_tool.COMBINED_SHA},
               "seeds": records}
    (base / "run_summary.json").write_text(
        json.dumps(summary), encoding="utf-8")
    assert ev.check_training_summary(paths, base, doc)["seeds"] == records
    with pytest.raises(ev.EvalIncomplete, match="protocol differs"):
        ev.check_training_summary(paths, base, ev.PREREG_DOC)

    # The original Round-1 summary predates prereg_doc_sha256; its protocol
    # path still binds it, so the default invocation remains reproducible.
    summary["protocol"] = ev.repo_relative(ev.PREREG_DOC)
    del summary["prereg_doc_sha256"]
    (base / "run_summary.json").write_text(
        json.dumps(summary), encoding="utf-8")
    assert ev.check_training_summary(paths, base, ev.PREREG_DOC)

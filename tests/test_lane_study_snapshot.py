"""No downloads or training in these snapshot checks."""
import builtins
import hashlib
import json
import symtable
from pathlib import Path

import pytest

from scripts.t16_lane_study.export import FILES, PACKAGE, export


def test_snapshot_has_complete_syntax_and_byte_identity(tmp_path):
    out = tmp_path / "study"
    hashes = export(out)
    assert hashes == json.loads((out / "source_sha256.json").read_text(encoding="utf-8"))
    assert len(hashes) == len(FILES) == len(set(FILES))
    assert {
        "cross_train.py", "extra_train.py", "TRAIN.md", "SAMPLE.md", "SCORING.md",
        "DIRECTION.md", "curb_audit.py", "public_sample.py", "analyse_axes.py",
        "predict_transfer.py", "score_transfer.py", "verify_planes.py", "freeze_eval.py",
        "study_models.py", "audit_inputs.py", "check_stages.py", "reproduce.py",
        "analysis_core.py", "analyse_real.py", "analyse_sim.py", "verify_tables.py",
    } <= hashes.keys()
    for name, expected in hashes.items():
        path = out / name
        assert path.parent == out and path.suffix in {".py", ".md"}
        assert expected == hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest()
        assert expected == hashlib.sha256(path.read_bytes()).hexdigest()
        if path.suffix == ".py":
            compile(path.read_bytes(), name, "exec")
    with pytest.raises(FileExistsError):
        export(out)


def test_scoring_entry_points_have_all_global_dependencies():
    # A missing CSV writer used to fail after every simulation batch had been processed.
    def required(scope):
        for symbol in scope.get_symbols():
            if symbol.is_global() and symbol.is_referenced():
                yield symbol.get_name()
        for child in scope.get_children():
            yield from required(child)

    for name in ("score_transfer.py", "predict_transfer.py", "curb_audit.py", "verify_tables.py"):
        tree = symtable.symtable((PACKAGE / name).read_text(encoding="utf-8"), name, "exec")
        bound = {s.get_name() for s in tree.get_symbols() if s.is_imported() or s.is_assigned()}
        assert not set(required(tree)) - bound - set(dir(builtins)) - {"__file__"}, name


def test_snapshot_keeps_research_outputs_out_of_source_tree():
    with pytest.raises(ValueError):
        export(Path(__file__).resolve().parents[1] / "accidental-output")

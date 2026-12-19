"""No downloads or training in these snapshot checks."""
import hashlib
import json
from pathlib import Path

import pytest

from scripts.t16_lane_study.export import FILES, PACKAGE, export


def test_snapshot_has_complete_syntax_and_byte_identity(tmp_path):
    out = tmp_path / "study"
    hashes = export(out)
    assert hashes == json.loads((out / "source_sha256.json").read_text(encoding="utf-8"))
    assert len(hashes) == len(FILES) == len(set(FILES))
    assert {"cross_train.py", "extra_train.py", "TRAIN.md", "SAMPLE.md"} <= hashes.keys()
    for name, expected in hashes.items():
        path = out / name
        assert path.parent == out and path.suffix in {".py", ".md"}
        assert expected == hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest()
        assert expected == hashlib.sha256(path.read_bytes()).hexdigest()
        if path.suffix == ".py":
            compile(path.read_bytes(), name, "exec")
    with pytest.raises(FileExistsError):
        export(out)


def test_snapshot_keeps_research_outputs_out_of_source_tree():
    with pytest.raises(ValueError):
        export(Path(__file__).resolve().parents[1] / "accidental-output")

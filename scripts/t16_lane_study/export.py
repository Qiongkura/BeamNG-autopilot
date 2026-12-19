"""Materialize the read-only experiment snapshot into a new research directory."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
FILES = (
    "archive_inventory.py", "cross_train.py", "lock_train.py", "extra_train.py",
    "fetch_audi.py", "fetch_encoder.py", "fetch_full.py", "inventory_audi.py",
    "study_data.py", "sim_archive.py", "TRAIN.md", "SAMPLE.md", "SENSITIVITY.md",
    "SCORING.md", "DIRECTION.md", "audit_inputs.py", "check_stages.py",
    "study_models.py", "predict_transfer.py", "score_transfer.py", "freeze_eval.py",
    "runtime_check.py", "verify_planes.py", "analysis_core.py", "analyse_real.py",
    "analyse_sim.py", "curb_audit.py", "analyse_axes.py", "verify_tables.py",
    "public_sample.py", "reproduce.py",
)


def export(target: Path) -> dict[str, str]:
    """Export source only. Never copy private captures, checkpoints or logs."""
    folder = target.resolve()
    root = PACKAGE.parents[1]
    if folder == root or root in folder.parents:
        raise ValueError("select a new output directory outside the repository")
    folder.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name in FILES:
        data = (PACKAGE / name).read_bytes()
        with (folder / name).open("xb") as stream:
            stream.write(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    with (folder / "source_sha256.json").open("x", encoding="utf-8") as stream:
        json.dump(hashes, stream, indent=2)
    return hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    print("exported", len(export(parser.parse_args().target)), "research files")

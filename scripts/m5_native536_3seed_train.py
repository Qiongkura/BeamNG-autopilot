"""Run the three frozen native-536 seeds, one process at a time.

Protocol: ``docs/T16_NATIVE536_3SEED_TRAINING_PREREG_20261212.md`` (AMEND 1).

Before any seed starts this tool verifies, from the files themselves:

* the 9 train + 7 val directories still hold exactly 2397 / 161 frames;
* the per-file SHA256 manifest still has the frozen train, val and combined
  digests;
* ``DatasetManifest.build`` recomputes the frozen ``dataset_id``;
* the game is closed and the deployed weights still have the frozen SHA256.

After a seed exits it inspects ``train_hist.json``, ``best.pt`` and
``checkpoint_last.pt``.  A run is accepted only with 12000 optimizer steps,
``stopped_by == "epochs"``, the exact 102320 LINE qualification frame-slots
(95880 train + 6440 val) all measured, zero masked frames, zero ignored-line
frames, and the frozen architecture/initialisation/source lineage.

    .venv\\Scripts\\python.exe scripts\\m5_native536_3seed_train.py --verify-only
    .venv\\Scripts\\python.exe scripts\\m5_native536_3seed_train.py

The deployed weights are read-only and never written here.  No network and no
game connection are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beamng_autopilot.experiments.manifest import DatasetManifest  # noqa: E402

TRAINER = ROOT / "scripts" / "m5_train_seg.py"
INIT = ROOT / "logs" / "m5_seg" / "ssl_strip_W_43.pt"
CURATED = ROOT / "logs" / "m5_seg" / "curated_native536_20261211"
DEFAULT_OUT_BASE = ROOT / "logs" / "experiments" / "native536_3seed"
DEFAULT_PREREG_DOC = ROOT / "docs" / "T16_NATIVE536_3SEED_TRAINING_PREREG_20261212.md"
DEPLOYED = ROOT / "logs" / "m5_seg" / "seg_model" / "best.pt"

DEPLOYED_SHA = "fb643d5af3d5967e61a623df9265344567ea933fa0b89c1635307dc463d47e22"
DATASET_ID = "e70167e92deda9ca82175cabf4047fc5fc11303af553210ad89cf6b5bcc52f68"
TRAIN_SHA = "c95a144ec5adec9d710d65c63e789a2fc736a7876ded61820d5c7eb2efce1ca5"
VAL_SHA = "7ffaaed19cb3234160edefba99a3c45fa471014533ae47f92ebeed6e1dc170e8"
COMBINED_SHA = "d7507cc9765b8016c349809dd2e1581adb03814c12d6cea5d2a6482f1b3aff46"

TRAIN_NAMES = (
    "run_native536_pool_east_a",
    "run_native536_pool_east_b",
    "run_native536_pool_east_c",
    "run_native536_pool_east_shadow_a",
    "run_native536_pool_east_shadow_b",
    "run_native536_pool_east_shadow_c",
    "run_native536_pool_west_a",
    "run_native536_pool_west_b",
    "run_native536_pool_west_shadow_c",
)
VAL_NAMES = (
    "run_native536_pool_utah_a",
    "run_native536_pool_utah_line_a",
    "run_native536_pool_val_shadow_west_a",
    "run_native536_pool_val_shadow_west_b",
    "run_native536_pool_val_shadow_west_c",
    "run_native536_pool_val_shadow_west_d",
    "run_native536_pool_val_shadow_west_e",
)
DEV_GROUPS = (
    "utah/collect_20261211_214151",
    "utah/collect_20261211_230442",
    "west_coast_usa/collect_20261211_224909",
    "west_coast_usa/collect_20261211_231050",
    "west_coast_usa/collect_20261211_232232",
    "west_coast_usa/collect_20261211_233710",
    "west_coast_usa/collect_20261211_234822",
)

SEEDS = (42, 1337, 2026)
EXPECTED = {"total": 2558, "train": 2397, "val": 161, "skipped": 0}
EXPECTED_STEPS = 12000
EXPECTED_TRAIN_FRAME_SLOTS = 2397 * 40
EXPECTED_VAL_FRAME_SLOTS = 161 * 40
EXPECTED_FRAME_SLOTS = EXPECTED_TRAIN_FRAME_SLOTS + EXPECTED_VAL_FRAME_SLOTS
GAME_EXES = ("BeamNG.tech.exe", "BeamNG.tech.x64.exe",
             "BeamNG.drive.exe", "BeamNG.drive.x64.exe")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prereg_identity(path: Path) -> dict:
    """Bind a run to one versioned, repository-local protocol document."""
    doc = Path(path)
    if not doc.is_absolute():
        doc = ROOT / doc
    doc = doc.resolve()
    if not doc.is_file():
        raise SystemExit(f"missing prereg document: {doc}")
    try:
        name = doc.relative_to(ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise SystemExit(f"prereg document must be inside the repo: {doc}") from exc
    return {"protocol": name, "sha256": sha256_file(doc)}


def curate_dirs() -> tuple[list[Path], list[Path]]:
    train = [CURATED / "train" / name for name in TRAIN_NAMES]
    val = [CURATED / "val" / name for name in VAL_NAMES]
    return train, val


def _manifest_entries(dirs: list[Path], split: str, *,
                      root: Path = ROOT) -> list[dict]:
    entries = []
    for directory in dirs:
        if not directory.is_dir():
            raise SystemExit(f"missing input directory: {directory}")
        files = sorted(directory.glob("frame_*.npz"))
        if not files:
            raise SystemExit(f"input directory has no frames: {directory}")
        for path in files:
            rel = path.resolve().relative_to(Path(root).resolve()).as_posix()
            entries.append({"split": split, "path": rel,
                            "sha256": sha256_file(path)})
    entries.sort(key=lambda row: row["path"])
    return entries


def _member_hash(entries: list[dict]) -> str:
    text = "".join(f"{row['path']}\t{row['sha256']}\n" for row in entries)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_input_manifest(train: list[Path], val: list[Path]) -> dict:
    """Return the exact membership and content identity of both splits."""
    train_entries = _manifest_entries(train, "train")
    val_entries = _manifest_entries(val, "val")
    train_sha = _member_hash(train_entries)
    val_sha = _member_hash(val_entries)
    combined = hashlib.sha256(
        f"{train_sha}\n{val_sha}\n".encode("ascii")).hexdigest()
    return {
        "algorithm": ("sorted repo-relative POSIX path + TAB + file SHA256, "
                      "newline-terminated; combined = sha256(train_sha + LF + "
                      "val_sha + LF)"),
        "train": {"frames": len(train_entries), "sha256": train_sha},
        "val": {"frames": len(val_entries), "sha256": val_sha},
        "combined_sha256": combined,
        "files": train_entries + val_entries,
    }


def _same_path(a: object, b: Path) -> bool:
    raw = str(a or "").replace("\\", "/")
    path = Path(raw)
    if path.is_absolute():
        try:
            raw = path.resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            return False
    return raw == b.relative_to(ROOT).as_posix()


def verify_input_manifest(manifest: dict) -> list[str]:
    errors = []
    if manifest["train"]["frames"] != EXPECTED["train"]:
        errors.append(f"train frames {manifest['train']['frames']} != "
                      f"{EXPECTED['train']}")
    if manifest["val"]["frames"] != EXPECTED["val"]:
        errors.append(f"val frames {manifest['val']['frames']} != "
                      f"{EXPECTED['val']}")
    for split, key, expected in (
            ("train", "sha256", TRAIN_SHA), ("val", "sha256", VAL_SHA),
            ("combined", "combined_sha256", COMBINED_SHA)):
        got = manifest[key] if split == "combined" else manifest[split][key]
        if got != expected:
            errors.append(f"{split} member hash {got} != {expected}")
    return errors


def verify_dataset_identity(train: list[Path], val: list[Path]) -> dict:
    """Rebuild the manifest with the frozen split groups and compare."""
    mf = DatasetManifest.build(train + val, root=ROOT,
                               dev_groups=list(DEV_GROUPS))
    counts = {"train": 0, "dev": 0}
    for record in mf.records:
        if record.reject_reason:
            continue
        counts[record.split] = counts.get(record.split, 0) + 1
    errors = []
    if mf.dataset_id != DATASET_ID:
        errors.append(f"dataset_id {mf.dataset_id} != {DATASET_ID}")
    if counts.get("train") != EXPECTED["train"]:
        errors.append(f"manifest train {counts.get('train')} != "
                      f"{EXPECTED['train']}")
    if counts.get("dev") != EXPECTED["val"]:
        errors.append(f"manifest dev {counts.get('dev')} != {EXPECTED['val']}")
    return {"dataset_id": mf.dataset_id, "split_counts": counts,
            "records": len(mf.records),
            "rejected": len(mf.rejected()), "errors": errors}


def running_game_processes() -> list[str]:
    found = []
    for exe in GAME_EXES:
        res = subprocess.run(
            ["tasklist", "/FI", f"IMAGENAME eq {exe}", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=30)
        if exe.casefold() in (res.stdout or "").casefold():
            found.append(exe)
    return found


def parse_counts(log: str) -> dict:
    match = re.search(r"\[train\] 共 (\d+) 帧: 训练 (\d+) / 验证 (\d+)", log)
    if not match:
        raise ValueError("the trainer did not print its frame counts")
    skipped = [int(x) for x in re.findall(r"整帧跳过 (\d+) 帧", log)]
    return {"total": int(match.group(1)), "train": int(match.group(2)),
            "val": int(match.group(3)), "skipped": sum(skipped)}


def verify_hist(hist: dict) -> list[str]:
    errors = []
    if hist.get("steps_done") != EXPECTED_STEPS:
        errors.append(f"steps_done={hist.get('steps_done')}, expected "
                      f"{EXPECTED_STEPS}")
    if hist.get("stopped_by") != "epochs":
        errors.append(f"stopped_by={hist.get('stopped_by')!r}, expected "
                      f"'epochs' (the step budget must not cut the run)")
    vals = hist.get("val_miou") or []
    if len(vals) != 40:
        errors.append(f"val_miou has {len(vals)} epochs, expected 40")
    if any(v is None for v in vals):
        errors.append("val_miou contains None")
    qual = hist.get("channel_qualification") or {}
    if int(qual.get("frames") or 0) != EXPECTED_FRAME_SLOTS:
        errors.append(f"qualification frames={qual.get('frames')}, expected "
                      f"{EXPECTED_FRAME_SLOTS}")
    if int(qual.get("masked_frames") or 0) != 0:
        errors.append(f"masked_frames={qual.get('masked_frames')}, expected 0")
    statuses = qual.get("statuses") or {}
    line = statuses.get("LINE") or {}
    if line != {"measured": EXPECTED_FRAME_SLOTS}:
        errors.append(f"LINE statuses={line}, expected all "
                      f"{EXPECTED_FRAME_SLOTS} measured")
    road = statuses.get("ROAD") or {}
    if road != {"measured": EXPECTED_FRAME_SLOTS}:
        errors.append(f"ROAD statuses={road}, expected all "
                      f"{EXPECTED_FRAME_SLOTS} measured")
    if hist.get("line_ignored_frames") not in (None, 0):
        errors.append(f"line_ignored_frames={hist.get('line_ignored_frames')}")
    before = (hist.get("source_before") or {}).get("sha256")
    after = (hist.get("source_after") or {}).get("sha256")
    if hist.get("source_unchanged") is not True or not before or before != after:
        errors.append("source_unchanged is not True; the training source "
                      "changed during the run")
    return errors


def verify_checkpoint(ckpt: dict, seed: int, *, final: bool = True,
                      source_sha256: str | None = None,
                      init_sha16: str | None = None,
                      expected_white_line_aug: float | None = None) -> list[str]:
    """Check one checkpoint; ``final=False`` is the diagnostic best.pt.

    The prereg freezes checkpoint_last as the only candidate.  best.pt is
    written at the best epoch and therefore cannot carry the final step
    count or the full-run qualification totals.
    """
    errors = []
    args = ckpt.get("train_args") or {}
    checks = [
        ("seed", args.get("seed"), seed),
        ("n_train", args.get("n_train"), EXPECTED["train"]),
        ("n_val", args.get("n_val"), EXPECTED["val"]),
        ("epochs", args.get("epochs"), 40),
        ("batch", args.get("batch"), 8),
        ("lr", args.get("lr"), 0.001),
        ("line_weight", args.get("line_weight"), 2.0),
        ("paint_source", args.get("paint_source"), "engine_verified"),
        ("aug_dappled_shadow", bool(args.get("aug_dappled_shadow")), True),
        ("dataset_id", ckpt.get("dataset_id"), DATASET_ID),
    ]
    if final:
        checks += [
            ("steps_done", ckpt.get("steps_done", args.get("steps_done")),
             EXPECTED_STEPS),
            ("stopped_by", ckpt.get("stopped_by", args.get("stopped_by")),
             "epochs"),
        ]
    for name, got, expected in checks:
        if got != expected:
            errors.append(f"{name}={got!r}, expected {expected!r}")
    if args.get("bn_anchor_orig_requested") is not False:
        errors.append("bn_anchor_orig_requested="
                      f"{args.get('bn_anchor_orig_requested')!r}, expected False")
    if expected_white_line_aug is not None and \
            args.get("white_line_aug") != expected_white_line_aug:
        errors.append(f"white_line_aug={args.get('white_line_aug')!r}, "
                      f"expected {expected_white_line_aug!r}")
    arch = args.get("arch_args") or {}
    if arch.get("arch") != "strip":
        errors.append(f"arch_args.arch={arch.get('arch')!r}, expected 'strip'")
    if float(arch.get("width") or 0.0) != 1.0:
        errors.append(f"arch_args.width={arch.get('width')}, expected 1.0")
    if bool(arch.get("adapters")):
        errors.append("arch_args.adapters is enabled")
    if not _same_path(args.get("init_from"), INIT):
        errors.append(f"init_from={args.get('init_from')!r}, expected {INIT}")
    if source_sha256 is not None and args.get("source_sha256") != source_sha256:
        errors.append(f"checkpoint source_sha256={args.get('source_sha256')}, "
                      f"expected {source_sha256}")
    if init_sha16 is not None and args.get("init_sha16") != init_sha16:
        errors.append(f"checkpoint init_sha16={args.get('init_sha16')}, "
                      f"current init sha16={init_sha16}")
    if final:
        qual = args.get("channel_qualification") or {}
        if int(qual.get("frames") or 0) != EXPECTED_FRAME_SLOTS:
            errors.append(f"checkpoint qualification frames="
                          f"{qual.get('frames')}, expected {EXPECTED_FRAME_SLOTS}")
    return errors


def inspect_seed_output(out_dir: Path, seed: int, *,
                        trainer_sha: str, init_sha16: str,
                        expected_white_line_aug: float | None = None) -> dict:
    hist_path = out_dir / "train_hist.json"
    best = out_dir / "best.pt"
    last = out_dir / "checkpoint_last.pt"
    errors = [f"missing training artifact: {path}"
              for path in (hist_path, best, last) if not path.is_file()]
    hist = (json.loads(hist_path.read_text(encoding="utf-8"))
            if hist_path.is_file() else {})
    out = {"train_hist": hist,
           "best_sha256": (sha256_file(best) if best.is_file() else None),
           "last_sha256": (sha256_file(last) if last.is_file() else None),
           "errors": errors}
    if not hist:
        return out
    errors.extend(f"train_hist: {e}" for e in verify_hist(hist))
    hist_source = (hist.get("source_before") or {}).get("sha256")
    if trainer_sha is not None and sha256_file(TRAINER) != trainer_sha:
        errors.append("trainer file changed after the run was recorded")
    if best.is_file() or last.is_file():
        import torch
    if best.is_file():
        best_ck = torch.load(best, map_location="cpu", weights_only=False)
        errors.extend(f"best.pt: {e}" for e in verify_checkpoint(
            best_ck, seed, final=False, source_sha256=hist_source,
            init_sha16=init_sha16,
            expected_white_line_aug=expected_white_line_aug))
    if last.is_file():
        last_ck = torch.load(last, map_location="cpu", weights_only=False)
        errors.extend(f"checkpoint_last.pt: {e}" for e in verify_checkpoint(
            last_ck, seed, final=True, source_sha256=hist_source,
            init_sha16=init_sha16,
            expected_white_line_aug=expected_white_line_aug))
    return out


def _summary_record(hist: dict) -> dict:
    qual = hist.get("channel_qualification") or {}
    statuses = qual.get("statuses") or {}
    vals = [float(v) for v in hist.get("val_miou") or [] if v is not None]
    jumps = ([abs(vals[i + 1] - vals[i]) for i in range(len(vals) - 1)]
             if len(vals) > 1 else [])
    return {
        "steps_done": hist.get("steps_done"),
        "stopped_by": hist.get("stopped_by"),
        "val_miou": {"first": vals[0] if vals else None,
                     "last": vals[-1] if vals else None,
                     "min": min(vals) if vals else None,
                     "max": max(vals) if vals else None,
                     "max_abs_jump": max(jumps) if jumps else None},
        "channel_qualification": qual,
        "LINE": statuses.get("LINE"),
        "line_ignored_frames": hist.get("line_ignored_frames"),
    }


def write_json_atomic(path: Path, blob: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(blob, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    os.replace(tmp, path)


def _common_argv(train: list[Path], val: list[Path]) -> list[str]:
    return (["--runs"] + [str(p) for p in train] + [str(p) for p in val]
            + ["--split", "tail",
               "--val-frac", repr(EXPECTED["val"] / EXPECTED["total"]),
               "--arch", "strip", "--width", "1.0",
               "--init", str(INIT.relative_to(ROOT)).replace("\\", "/"),
               "--epochs", "40", "--batch", "8", "--lr", "0.001",
               "--line-weight", "2.0",
               "--aug-dappled-shadow", "--aug-scale", "0.15",
               "--paint-source", "engine_verified",
               "--dataset-id", DATASET_ID])


def _preflight() -> tuple[list[Path], list[Path], dict]:
    train, val = curate_dirs()
    manifest = build_input_manifest(train, val)
    errors = verify_input_manifest(manifest)
    identity = verify_dataset_identity(train, val)
    errors += identity["errors"]
    games = running_game_processes()
    if games:
        errors.append(f"game is running: {games}")
    if sha256_file(DEPLOYED) != DEPLOYED_SHA:
        errors.append("deployed weights SHA256 changed")
    if not TRAINER.is_file():
        errors.append(f"missing trainer: {TRAINER}")
    if not INIT.is_file():
        errors.append(f"missing init checkpoint: {INIT}")
    if errors:
        raise SystemExit("preflight failed:\n- " + "\n- ".join(errors))
    return train, val, manifest


def run_seeds(out_base: Path, seeds: tuple[int, ...],
              prereg_doc: Path = DEFAULT_PREREG_DOC) -> dict:
    prereg = prereg_identity(prereg_doc)
    train, val, manifest = _preflight()
    out_base.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out_base / "input_manifest.json", manifest)
    summary = {
        "protocol": prereg["protocol"],
        "prereg_doc_sha256": prereg["sha256"],
        "dataset_id": DATASET_ID,
        "input_manifest": {
            "train_frames": manifest["train"]["frames"],
            "train_sha256": manifest["train"]["sha256"],
            "val_frames": manifest["val"]["frames"],
            "val_sha256": manifest["val"]["sha256"],
            "combined_sha256": manifest["combined_sha256"],
        },
        "deployed_sha256_before": sha256_file(DEPLOYED),
        "trainer_sha256": sha256_file(TRAINER),
        "init_sha256": sha256_file(INIT),
        "seeds": {},
    }
    write_json_atomic(out_base / "run_summary.json", summary)
    common = _common_argv(train, val)
    for seed in seeds:
        name = f"seed{seed}"
        out_dir = out_base / name
        log_path = out_base / f"{name}.log"
        if out_dir.exists() and any(out_dir.iterdir()):
            raise SystemExit(f"{out_dir} already holds files; refusing to reuse")
        if log_path.exists():
            raise SystemExit(f"{log_path} exists; refusing to overwrite")
        games = running_game_processes()
        if games:
            raise SystemExit(f"game is running before {name}: {games}")
        if sha256_file(DEPLOYED) != DEPLOYED_SHA:
            raise SystemExit("deployed weights SHA256 changed before training")
        argv = common + ["--white-line-aug", "0.0",
                         "--seed", str(seed), "--out", str(out_dir)]
        print(f"=== {name}: 9+7 dirs, {EXPECTED['train']}+{EXPECTED['val']} "
              f"frames; started {time.strftime('%H:%M:%S')}", flush=True)
        t0 = time.time()
        res = subprocess.run([sys.executable, str(TRAINER)] + argv, cwd=ROOT,
                             capture_output=True, text=True, encoding="utf-8",
                             errors="replace",
                             env={**os.environ, "PYTHONUTF8": "1",
                                  "PYTHONIOENCODING": "utf-8"})
        log_path.write_text(res.stdout + "\n--- stderr ---\n" + res.stderr,
                            encoding="utf-8")
        record = {"argv": argv, "seconds": round(time.time() - t0, 1),
                  "returncode": res.returncode, "log": str(log_path),
                  "out_dir": str(out_dir), "errors": []}
        if res.returncode != 0:
            record["errors"].append(f"trainer exited with {res.returncode}")
        else:
            try:
                counts = parse_counts(res.stdout)
                record["printed_counts"] = counts
                if counts != EXPECTED:
                    record["errors"].append(
                        f"printed counts {counts} != {EXPECTED}")
            except ValueError as exc:
                record["errors"].append(str(exc))
            try:
                inspected = inspect_seed_output(
                    out_dir, seed, trainer_sha=summary["trainer_sha256"],
                    init_sha16=summary["init_sha256"][:16],
                    expected_white_line_aug=0.0)
                record.update(_summary_record(inspected["train_hist"]))
                record["best_sha256"] = inspected["best_sha256"]
                record["last_sha256"] = inspected["last_sha256"]
                record["errors"].extend(inspected["errors"])
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                record["errors"].append(
                    f"artifact inspection failed: {type(exc).__name__}: {exc}")
        if sha256_file(DEPLOYED) != DEPLOYED_SHA:
            record["errors"].append("deployed weights SHA256 changed")
        summary["seeds"][name] = record
        write_json_atomic(out_base / "run_summary.json", summary)
        print(f"    rc={res.returncode}; errors={len(record['errors'])}; "
              f"{record['seconds']} s", flush=True)
        if record["errors"]:
            raise SystemExit(f"{name} rejected:\n- "
                             + "\n- ".join(record["errors"]))
    summary["deployed_sha256_after"] = sha256_file(DEPLOYED)
    write_json_atomic(out_base / "run_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-base", type=Path, default=DEFAULT_OUT_BASE)
    ap.add_argument("--prereg-doc", type=Path, default=DEFAULT_PREREG_DOC,
                    help="versioned protocol recorded in run_summary.json")
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS),
                    help="comma-separated seeds (default: 42,1337,2026)")
    ap.add_argument("--verify-only", action="store_true",
                    help="verify inputs and environment, train nothing")
    args = ap.parse_args(argv)
    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    unknown = sorted(set(seeds) - set(SEEDS))
    if unknown:
        raise SystemExit(f"seeds outside the frozen protocol: {unknown}")
    if not seeds:
        raise SystemExit("no seeds selected")
    if args.verify_only:
        prereg = prereg_identity(args.prereg_doc)
        train, val, manifest = _preflight()
        print(json.dumps({"verified": True,
                          "protocol": prereg["protocol"],
                          "prereg_doc_sha256": prereg["sha256"],
                          "input": {k: manifest[k] for k in
                                    ("train", "val", "combined_sha256")},
                          "dataset_id": DATASET_ID,
                          "deployed_sha256": sha256_file(DEPLOYED),
                          "trainer_sha256": sha256_file(TRAINER),
                          "init_sha256": sha256_file(INIT)},
                         ensure_ascii=False, indent=1))
        return 0
    run_seeds(args.out_base, seeds, args.prereg_doc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

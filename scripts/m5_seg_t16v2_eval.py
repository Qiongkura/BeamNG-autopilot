# -*- coding: utf-8 -*-
"""T16 v2 评测驱动：原折留出 + P 折（未见站点），一次跑完并留证。

预注册 §5.2/§5.3：
- 原折：逐字使用 ``logs/final71.sh:80-83`` 的 hold 组；
- P 折：proving holdout 转换集（``m5_proving_trainset.py --purpose eval``）。

**只评估，不选模**：本脚本不写 checkpoint、不改任何门；结果 JSON 与命令
一起落盘，方便复核。基线对照用同一命令换 ``--model`` 即可。

用法::

    python scripts/m5_seg_t16v2_eval.py \
        --model logs/m5_seg/seg_model_t16v2_foldA_s42/best.pt \
        --fold A --p-holdout logs/m5_seg/trainset_t16v2/holdout_p \
        --out logs/m5_seg/seg_model_t16v2_foldA_s42/eval_t16v2.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import m5_seg_t16v2_run as R  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def hold_runs(fold: str, groups: dict) -> list[Path]:
    _train, hold_groups = R.FOLD_GROUPS[fold]
    out: list[Path] = []
    for g in hold_groups:
        if g not in groups:
            raise SystemExit(f"注册表缺组 {g!r}")
        out.extend(R.ROOT / p for p in groups[g])
    return out


def _eval_cmd(model: Path, runs: list[Path], out_json: Path) -> list[str]:
    py = str(ROOT / ".venv" / "Scripts" / "python.exe")
    return [py, "scripts/m5_eval_seg.py", "--model", str(model),
            "--runs", *[str(p) for p in runs], "--json", str(out_json)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--fold", choices=sorted(R.FOLD_GROUPS), default=None,
                    help="评估该折的原池留出组")
    ap.add_argument("--p-holdout", default=None,
                    help="P 折转换集目录（--purpose eval 产出）")
    ap.add_argument("--p-cells", nargs="+",
                    default=["noon_clear", "dusk_clear", "night_clear"],
                    help="P 折参评格（预注册 §5.3 默认三格，不含 noon_rain）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--registry", default=str(R.REGISTRY))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not args.fold and not args.p_holdout:
        raise SystemExit("至少要给 --fold 或 --p-holdout")

    model = Path(args.model)
    if not model.is_absolute():
        model = ROOT / model
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    targets: list[tuple[str, list[Path]]] = []
    if args.fold:
        targets.append((f"fold{args.fold}",
                        hold_runs(args.fold, R.parse_registry(Path(args.registry)))))
    if args.p_holdout:
        p = Path(args.p_holdout)
        if not p.is_absolute():
            p = ROOT / p
        manifest = p / "manifest.json"
        if not manifest.is_file():
            raise SystemExit(f"P 折缺 manifest: {manifest}")
        doc = json.loads(manifest.read_text(encoding="utf-8"))
        if doc.get("purpose") != "eval" or doc.get("split") != "holdout":
            raise SystemExit(
                f"P 折 manifest 标记不对（purpose={doc.get('purpose')!r}, "
                f"split={doc.get('split')!r}）；要用 --purpose eval 产出")
        wanted = tuple(args.p_cells)
        cell_dirs = [p / "P" / c for c in wanted if (p / "P" / c).is_dir()]
        if not cell_dirs:
            raise SystemExit(f"P 折没有可评估的格目录（找过 {wanted}）")
        print(f"[eval] P 折格: {[d.name for d in cell_dirs]}")
        targets.append(("P", cell_dirs))

    if not model.is_file():
        raise SystemExit(f"模型不存在: {model}")
    record = {"schema": "t16v2_eval_v1", "model": str(model),
              "model_sha256": _sha256(model),
              "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                              time.gmtime()),
              "targets": {}}
    for name, runs in targets:
        missing = [str(r) for r in runs if not r.is_dir()]
        if missing:
            raise SystemExit(f"{name} 缺少目录: {missing[:3]}")
        target_json = out.with_name(f"{out.stem}_{name}{out.suffix}")
        cmd = _eval_cmd(model, runs, target_json)
        record["targets"][name] = {"runs": [str(r) for r in runs],
                                   "command": cmd, "json": str(target_json)}
        if args.dry_run:
            print(name, "CMD:", " ".join(cmd))
            continue
        rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
        record["targets"][name]["returncode"] = rc
        if rc != 0:
            print(f"[FAIL] {name} eval rc={rc}")
    if args.dry_run:
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False)[:500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

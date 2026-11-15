# -*- coding: utf-8 -*-
"""T16 v2 混练实验驱动：原 71 族 + proving v2 池，域等量 1:1。

预注册依据（`T16_PROVING_CAPTURE_PREREG_20261105.md` §2 + v2 §1.4）：

- 基线 ``logs/m5_seg/seg_model_v28_sslA/best.pt``，用 ``--init`` 微调；
- 混练池 = 原 71 族的**该折训练部分** + proving v2 train 全池；
- **按域等量 1:1**：`--run-weights` 里每个原池 run 权重 1.0、proving 池
  权重 = 原池 run 数 N（配额 ∝ 权重 ⇒ 两域各占一半）；
- 其余超参完全沿用既有 SSL 微调配方（40 epoch / batch 8 / lr 1e-3 /
  line-weight 2.0），本驱动**不暴露任何调参开关**；
- ``--split per-run``：单域时 ``tail`` 等价于"整池时间尾部"；加第二个
  域后 ``tail`` 会变成"验证集 100% 是 proving"，语义漂移。per-run 让
  两个域各出自己的时间尾部，保持原配方意图。

折的组合与 `logs/final71.sh:80-83` 完全一致（A/B/C/W），从该文件读取
组定义，不在代码里复制 80 条路径。

用法::

    python scripts/m5_seg_t16v2_run.py --fold A --seed 42 \
        --proving logs/m5_seg/trainset_t16v2/proving_v2 --dry-run
    python scripts/m5_seg_t16v2_run.py --fold A --seed 42 \
        --proving logs/m5_seg/trainset_t16v2/proving_v2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REGISTRY = ROOT / "logs" / "final71.sh"

#: 折组合，逐字照抄 `logs/final71.sh:80-83`。
FOLD_GROUPS = {
    "A": (("utah_late", "east", "west", "italy"), ("utah_early",)),
    "B": (("utah_early", "east", "west", "italy"), ("utah_late",)),
    "C": (("utah_early", "utah_late"), ("east", "west", "italy")),
    "W": (("utah_early", "utah_late", "east", "italy"), ("west",)),
}

#: 冻结的 SSL 微调配方（§2），不暴露为可调参数。
RECIPE = {"epochs": 40, "batch": 8, "lr": 1e-3, "line_weight": 2.0}


def parse_registry(path: Path = REGISTRY) -> dict:
    """解析 ``name="<多行路径>"`` 形式的组定义。"""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    groups = {}
    for name, body in re.findall(r'^([a-z_]+)="(.*?)"', text,
                                 flags=re.S | re.M):
        parts = [ln.strip().replace("\\", "/") for ln in body.splitlines()
                 if ln.strip()]
        groups[name] = parts
    return groups


def fold_runs(fold: str, groups: dict) -> list[Path]:
    """该折的训练目录（原池部分），顺序稳定。"""
    if fold not in FOLD_GROUPS:
        raise SystemExit(f"未知折 {fold!r}（可选 {sorted(FOLD_GROUPS)}）")
    train_groups, _hold = FOLD_GROUPS[fold]
    runs: list[Path] = []
    for g in train_groups:
        if g not in groups:
            raise SystemExit(f"注册表缺组 {g!r}")
        runs.extend(ROOT / p for p in groups[g])
    return runs


def domain_weights(n_orig: int, ratio: float = 1.0) -> str:
    """两域混练的 --run-weights 字符串（配额 ∝ 权重）。

    ``ratio`` = proving:原域 的配额比（1.0 = 等量 1:1，v1/v2 冻结口径；
    Stage 4e 允许 <1.0 的回调修原域回归，见
    T16_P4_TRAINING_STAGE4E_PREREG_20261114.md）。每个原池 run 权重
    1.0（合计 N），proving 池权重 N * ratio。
    """
    if n_orig <= 0:
        raise ValueError("原池 run 数为 0")
    pairs = [f"{i}=1.0" for i in range(n_orig)]
    pairs.append(f"{n_orig}={float(n_orig) * float(ratio)}")
    return ",".join(pairs)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def preflight(runs: list[Path], proving: Path | None, init: Path) -> list[str]:
    """返回问题列表；非空即拒绝起跑。"""
    problems = []
    for rd in runs:
        if not rd.is_dir():
            problems.append(f"原池目录不存在: {rd}")
        elif not any(rd.glob("frame_*.npz")):
            problems.append(f"原池目录没有 frame_*.npz: {rd}")
    if proving is None:
        if not init.is_file():
            problems.append(f"init checkpoint 不存在: {init}")
        return problems
    manifest = proving / "manifest.json"
    if not manifest.is_file():
        problems.append(f"proving 池缺 manifest: {manifest}")
    else:
        try:
            doc = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            problems.append(f"proving manifest 不可读: {exc}")
            doc = {}
        if doc.get("schema") != "proving_trainset_v1":
            problems.append(f"proving schema={doc.get('schema')!r}，"
                            "要求 proving_trainset_v1")
        if doc.get("split") != "train":
            problems.append(f"proving split={doc.get('split')!r}，"
                            "要求 train（不消费最终集）")
        if not doc.get("frames"):
            problems.append("proving 池帧数为 0")
    if not init.is_file():
        problems.append(f"init checkpoint 不存在: {init}")
    if not proving.is_dir():
        problems.append(f"proving 池目录不存在: {proving}")
    elif not any(proving.glob("frame_*.npz")):
        problems.append(f"proving 池没有 frame_*.npz: {proving}")
    return problems


def build_cmd(runs: list[Path], proving: Path | None, init: Path, out: Path,
              seed: int, *, split: str = "per-run",
              steps: int = 0, extra: list[str] | None = None,
              ratio: float = 1.0) -> list[str]:
    """构造训练命令。

    ``proving=None`` 为**对照臂**（只用原池）；此时用 ``--total-steps``
    对齐步数——原池只有 ~168 帧，40 epoch 只有 ~840 步，而处理臂每 epoch
    就有 ~90 步（40 epoch 3520 步）。不锁步数就会把"训练更久"混进结论。

    ``extra`` 是实验臂开关的透传（如 ``--aug-lowlight``）。RECIPE 本身
    不通过它暴露——超参仍冻结，只有预注册声明的实验开关走这条路。
    """
    py = str(ROOT / ".venv" / "Scripts" / "python.exe")
    cmd = [py, "scripts/m5_train_seg.py",
           "--runs", *[str(p) for p in runs]]
    if proving is not None:
        cmd.append(str(proving))
    cmd += ["--init", str(init),
            "--out", str(out),
            "--epochs", str(RECIPE["epochs"]),
            "--batch", str(RECIPE["batch"]),
            "--lr", str(RECIPE["lr"]),
            "--line-weight", str(RECIPE["line_weight"])]
    if extra:
        cmd += list(extra)
    if proving is not None:
        # 原池 run 数：--bn-anchor-orig 只锚定前 N 个目录（proving 追加在
        # 末尾），否则锚定会把 proving 帧算进去（Stage 4f 首臂实测缺陷）
        cmd += ["--orig-runs-count", str(len(runs))]
        cmd += ["--run-weights",
                domain_weights(len(runs), ratio=ratio)]
    else:
        cmd += ["--total-steps", str(int(steps))]
    cmd += ["--split", split, "--seed", str(seed), "--run-id", out.name]
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", required=True, choices=sorted(FOLD_GROUPS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--proving", default=None,
                    help="转换后的 proving 训练集目录；缺省=对照臂（只用原池）")
    ap.add_argument("--steps", type=int, default=0,
                    help="对照臂步数（--total-steps）；处理臂按 epochs 走")
    ap.add_argument("--tag", default="", help="输出目录附加标签（对照臂用）")
    ap.add_argument("--init", default="logs/m5_seg/seg_model_v28_sslA/best.pt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--registry", default=str(REGISTRY))
    ap.add_argument("--proving-ratio", type=float, default=1.0,
                    help="proving:原域 配额比（1.0=冻结 1:1；Stage 4e "
                         "回调修原域回归，<1.0）")
    ap.add_argument("--extra", default="",
                    help="实验臂开关透传（空格分隔），如 '--aug-lowlight'。"
                         "超参不通过它暴露——只有预注册声明的开关走这条路")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    runs = fold_runs(args.fold, parse_registry(Path(args.registry)))
    proving = None
    if args.proving:
        proving = Path(args.proving)
        if not proving.is_absolute():
            proving = ROOT / proving
    elif args.steps <= 0:
        raise SystemExit("对照臂（无 --proving）必须给 --steps 对齐步数")
    init = ROOT / args.init
    out = (ROOT / "logs" / "m5_seg" /
           f"seg_model_t16v2_fold{args.fold}_s{args.seed}{args.tag}")
    if args.out:
        out = Path(args.out)

    problems = preflight(runs, proving, init)
    if problems:
        print("[FAIL] 起跑前置检查未通过：")
        for p in problems[:20]:
            print("  " + p)
        return 1
    if out.exists() and any(out.iterdir()):
        print(f"[FAIL] 输出目录非空: {out}（换 --out 或清理后再跑）")
        return 1

    extra = args.extra.split() if args.extra.strip() else []
    cmd = build_cmd(runs, proving, init, out, args.seed, steps=args.steps,
                    extra=extra, ratio=args.proving_ratio)
    record = {
        "schema": "t16v2_run_v1",
        "arm": "treatment" if proving is not None else "control",
        "fold": args.fold, "seed": int(args.seed),
        "orig_runs": [str(p.relative_to(ROOT)) for p in runs],
        "proving": str(proving) if proving else None,
        "proving_manifest_sha256": (_sha256(proving / "manifest.json")
                                    if proving else None),
        "init": str(init), "init_sha256": _sha256(init),
        "recipe": dict(RECIPE),
        "extra_args": extra,
        "run_weights": domain_weights(len(runs),
                                      ratio=args.proving_ratio),
        "split": "per-run",
        "command": cmd,
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    print(json.dumps({k: record[k] for k in
                      ("fold", "seed", "orig_runs", "proving", "recipe")},
                     ensure_ascii=False)[:400], flush=True)
    if args.dry_run:
        print("CMD:", " ".join(cmd))
        return 0
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_record.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
    record["finished_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                              time.gmtime())
    record["returncode"] = rc
    (out / "run_record.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

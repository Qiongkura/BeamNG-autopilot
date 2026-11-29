"""§12.12.6 启动前预检：逐项比对 r3 命令行与 V4 冻结配方。

为什么需要：r2 之所以无效，是**命令行漏了 5 个参数**，不是代码缺陷。
任何单测都抓不到这种东西——代码是对的，调用方传错了。事后读 argv 也不
够：那时训练已经在跑，等同于 r2 的处境。所以这道检查必须落在命令行本身，
在启动之前拒绝。

用法::

    .venv\\Scripts\\python.exe scripts/check_launch_recipe.py -- <完整命令行参数>

例::

    .venv\\Scripts\\python.exe scripts/check_launch_recipe.py -- \\
        --mode real_only --lr 2.5e-5 --freeze-bn ...

退出码 0 = 全部满足，可以直接启动；1 = 有缺失或值不对，硬停。
"""
from __future__ import annotations

import argparse
import sys

#: §12.12.6：flag -> 必需值（None 表示只要求出现，不校验取值）
REQUIRED: dict[str, str | None] = {
    "--comma-symbol-negatives": None,
    "--colored-pavement-p": "0.22",
    "--portrait-p": "0.30",
    "--yellow-paint-p": "0.25",
    "--collapse-guard": None,
    "--group-split": None,
    "--domain-quotas": "real_rlmd=0.17,real_comma=0.40,real_bdd=0.25,real_ceymo=0.18",
    "--freeze-bn": None,
    "--grad-accum": "2",
    "--train-h": "640",
    "--train-w": "640",
    "--lr": "2.5e-5",
    "--epochs": "15",
}


def _parse(argv: list[str]) -> dict[str, str | None]:
    """把命令行拆成 ``{flag: value}``；裸 flag 的值是 None。"""
    out: dict[str, str | None] = {}
    i = 0
    while i < len(argv):
        tok = argv[i]
        if not tok.startswith("--"):
            i += 1
            continue
        if "=" in tok:
            name, _, val = tok.partition("=")
            out[name] = val
            i += 1
            continue
        nxt = argv[i + 1] if i + 1 < len(argv) else None
        if nxt is None or nxt.startswith("--"):
            out[tok] = None
            i += 1
        else:
            out[tok] = nxt
            i += 2
    return out


def _num_eq(a: str, b: str) -> bool:
    """数值比较：``2.5e-5`` == ``0.000025``，``640`` == ``640.0``。"""
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return a == b


def check(argv: list[str]) -> list[str]:
    """返回违规说明列表（空 = 通过）。"""
    got = _parse(argv)
    problems: list[str] = []
    for flag, want in REQUIRED.items():
        if flag not in got:
            problems.append(f"缺失 {flag}")
            continue
        if want is None:
            continue
        have = got[flag]
        if have is not None and _num_eq(have, want):
            continue
        if have == want:
            continue
        problems.append(f"{flag}={have!r}，应为 {want!r}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(
        description="§12.12.6 启动前配方核对（三引号 docstring 里有用法）")
    ap.add_argument("argv", nargs=argparse.REMAINDER,
                    help="-- 之后的完整训练命令行")
    args = ap.parse_args()
    argv = args.argv
    if argv and argv[0] == "--":
        argv = argv[1:]

    problems = check(argv)
    checked = len(REQUIRED)
    if problems:
        print(f"RESULT: FAIL — {len(problems)}/{checked} 项未满足，**不要启动**")
        for p in problems:
            print("  - " + p)
        return 1
    print(f"RESULT: OK — {checked}/{checked} 项满足（V4 冻结配方 + §12.12.1 增量）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

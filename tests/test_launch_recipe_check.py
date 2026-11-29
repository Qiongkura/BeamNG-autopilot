"""§12.12.6 启动前配方核对的契约测试。

背景：r2 之所以是无效运行，是因为**命令行漏传了 5 个 V4 冻结标志**，
代码本身没有缺陷。这类错误任何单测都抓不到——代码是对的，调用方传错了。
所以这道闸门必须测三件事：

1. 完整的 r3 命令**必须通过**（否则闸门会拦住正确的运行）；
2. r2 真实记录下来的 `argv` **必须失败**（否则闸门形同虚设）；
3. 每一个必需项单独缺失时**都必须失败**（否则漏掉哪一个都发现不了）。
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

_SPEC = importlib.util.spec_from_file_location(
    "check_launch_recipe",
    pathlib.Path(__file__).resolve().parents[1] / "scripts" / "check_launch_recipe.py")
clr = importlib.util.module_from_spec(_SPEC)
sys.modules["check_launch_recipe"] = clr
_SPEC.loader.exec_module(clr)


#: §12.12.5 冻结命令（去掉解释器与脚本名，只留参数）
R3_ARGV = [
    "--mode", "real_only", "--backbone", "segformer_b2",
    "--init-full-ckpt", "data/road_perception_models/cn_road_v4_s43/best.pt",
    "--lr", "2.5e-5", "--freeze-bn",
    "--epochs", "15", "--steps-per-epoch", "200", "--batch", "4", "--grad-accum", "2",
    "--train-h", "640", "--train-w", "640",
    "--seed", "43",
    "--fast-cache", "G:/fast_cache_768_v4",
    "--group-split",
    "--domain-quotas", "real_rlmd=0.17,real_comma=0.40,real_bdd=0.25,real_ceymo=0.18",
    "--comma-symbol-negatives",
    "--colored-pavement-p", "0.22", "--portrait-p", "0.30", "--yellow-paint-p", "0.25",
    "--collapse-guard",
    "--lowconf-appearance-p", "0.35", "--lowconf-appearance-seed", "43",
    "--per-domain-val-guard", "--per-domain-val-tolerance", "0.005",
    "--num-workers", "6", "--no-ram-cache",
    "--out", "data/road_perception_models/cn_road_v5_hd_r3_s43",
]

#: r2 真实跑过的 argv（从 train_history.json 抄录，**不是**手写的近似值）
R2_ARGV = [
    "--mode", "real_only", "--backbone", "segformer_b2",
    "--init-full-ckpt", "data/road_perception_models/cn_road_v4_s43/best.pt",
    "--lr", "8e-5", "--freeze-bn",
    "--epochs", "18", "--steps-per-epoch", "200", "--batch", "4", "--grad-accum", "2",
    "--train-h", "640", "--train-w", "640",
    "--seed", "43",
    "--fast-cache", "G:/fast_cache_768_v4",
    "--group-split",
    "--domain-quotas", "real_rlmd=0.17,real_comma=0.40,real_bdd=0.25,real_ceymo=0.18",
    "--lowconf-appearance-p", "0.35", "--lowconf-appearance-seed", "43",
    "--per-domain-val-guard", "--per-domain-val-tolerance", "0.005",
    "--num-workers", "6", "--no-ram-cache",
    "--out", "data/road_perception_models/cn_road_v5_hd_r2_s43",
]


class TestPreflight:
    def test_r3_command_passes(self):
        assert clr.check(R3_ARGV) == [], clr.check(R3_ARGV)

    def test_r2_command_fails(self):
        """r2 的实际命令必须被拒——这是闸门存在意义的唯一证明。"""
        problems = clr.check(R2_ARGV)
        assert problems, "r2 的命令竟然通过了闸门，闸门无效"
        joined = " ".join(problems)
        for flag in ("--comma-symbol-negatives", "--colored-pavement-p",
                     "--portrait-p", "--yellow-paint-p", "--collapse-guard"):
            assert flag in joined, f"r2 漏掉的 {flag} 没有被报出来"

    def test_every_required_flag_is_actually_enforced(self):
        """逐个删掉一个必需项，闸门都必须失败。

        没有这一条，13 项里哪怕只有 3 项真的在检查也会"看起来通过"。
        """
        for flag in clr.REQUIRED:
            mutated: list[str] = []
            i = 0
            while i < len(R3_ARGV):
                tok = R3_ARGV[i]
                if tok == flag:
                    i += 2 if (i + 1 < len(R3_ARGV)
                               and not R3_ARGV[i + 1].startswith("--")) else 1
                    continue
                mutated.append(tok)
                i += 1
            problems = clr.check(mutated)
            assert problems, f"删掉 {flag} 后闸门仍然通过"

    def test_wrong_value_is_rejected(self):
        for flag, bad in (("--colored-pavement-p", "0.0"),
                          ("--portrait-p", "0.0"),
                          ("--yellow-paint-p", "0.0"),
                          ("--lr", "3.5e-4"),
                          ("--train-h", "448")):
            mutated = list(R3_ARGV)
            idx = mutated.index(flag)
            mutated[idx + 1] = bad
            problems = clr.check(mutated)
            assert problems and any(flag in p for p in problems), (
                f"{flag}={bad} 没有被拒")

    def test_numeric_equivalence(self):
        """``2.5e-5`` 与 ``0.000025`` 是同一个值，不该被判成不同。"""
        assert clr._num_eq("2.5e-5", "0.000025")
        assert clr._num_eq("640", "640.0")
        assert not clr._num_eq("8e-5", "2.5e-5")

    def test_inline_equals_form_is_parsed(self):
        """``--lr=2.5e-5`` 这种写法也要能被识别。"""
        argv = [a for a in R3_ARGV]
        idx = argv.index("--lr")
        argv[idx:idx + 2] = ["--lr=2.5e-5"]
        assert clr.check(argv) == []

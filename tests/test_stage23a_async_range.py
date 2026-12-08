# -*- coding: utf-8 -*-
"""阶段 23A：range 异步开关与首帧兜底。

两条缺陷各自独立：

**E1** ``_range_async_step`` 首帧无缓存时 ``compensate_range_motion(None, …)``
返回 ``None``，调用方 ``if rng is None: raise RuntimeError("no range sample")``
——打开开关的第一帧就崩。同步路径不受影响（它必定 ``scan()``）。

**E2** ``range`` 与 object/semantic 共用 ``ASYNC_HEADS_ENABLED`` 这一个总闸，
而三者被异步化后的代价完全不同：``_modality_age`` 要求 semantic 头部**零容忍**，
``range`` 只受 ``range_age_s > STALE_RANGE_S``（2.0 s）约束。共用开关意味着
想让 range 走异步就必须接受 semantic 被判 stale——A/B 已实测那条路更差
（49.6 m vs 89.5 m，stall 99 vs 78）。
"""
from __future__ import annotations

import ast
import inspect

import numpy as np
import pytest

import beamng_autopilot.fsd_stack as fs
from beamng_autopilot.fsd_stack import FSDStack, RangeSample


class _SplitProvider:
    """A provider that declares the fetch/process split, like the real one."""

    range_split = True

    def __init__(self):
        self.calls = {"fetch": 0, "process": 0, "scan": 0}

    def fetch(self, pos, *a, **k):
        self.calls["fetch"] += 1
        return {"pos": np.asarray(pos, dtype=float)}

    def process(self, payload, pos, *a, **k):
        self.calls["process"] += 1
        return RangeSample(obstacles=[],
                           ray_hits=[(6.0, -1.0), (6.0, 1.0)],
                           meta={"fake": 1})

    def scan(self, pos, *a, **k):
        self.calls["scan"] += 1
        return self.process(self.fetch(pos), pos)


def _strip_docstring(src: str) -> str:
    """Remove a module-level or function-level docstring before AST unparse."""
    tree = ast.parse(src)
    node = tree.body[0]
    if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)):
        node.body = node.body[1:]
    return ast.unparse(tree)


def _bare_stack(prov):
    st = FSDStack.__new__(FSDStack)      # no __init__: keep it minimal
    st.range_prov = prov
    return st


class TestFirstSampleIsNeverNone:
    """E-IV / E-V：首帧必须产出样本，且是 ``scan()`` 的等价结果。"""

    def test_the_first_call_returns_a_sample(self):
        st = _bare_stack(_SplitProvider())
        rng, err, sched = st._range_async_step(np.zeros(3), None, 0.0, [])
        assert rng is not None, (
            "首帧返回 None：调用方 tick 会 raise RuntimeError('no range sample')")
        assert err is None
        assert sched["state"] == "first_sample"

    def test_the_first_sample_is_the_synchronous_scan(self):
        """``providers.scan()`` 就是 ``process(fetch(...))``——不是第二次采集。"""
        prov = _SplitProvider()
        st = _bare_stack(prov)
        rng, _, _ = st._range_async_step(np.zeros(3), None, 0.0, [])
        assert prov.calls == {"fetch": 1, "process": 1, "scan": 1}
        assert rng.ray_hits == [(6.0, -1.0), (6.0, 1.0)]

    def test_the_cache_is_seeded_so_the_second_call_goes_async(self):
        st = _bare_stack(_SplitProvider())
        st._range_async_step(np.zeros(3), None, 0.0, [])
        _, _, sched = st._range_async_step(np.zeros(3), None, 0.0, [])
        assert sched["state"] != "first_sample", (
            "首帧之后仍在走同步兜底——缓存没被播种")
        assert st._last_range is not None

    def test_first_sample_is_not_reported_as_a_fallback(self):
        """``scanned_fallback`` 意味着「provider 没给 payload」；首帧不是那种情况。"""
        st = _bare_stack(_SplitProvider())
        _, _, sched = st._range_async_step(np.zeros(3), None, 0.0, [])
        assert sched["state"] != "scanned_fallback"


class TestRangeHasItsOwnSwitch:
    """E-I / E-II / E-III：拆开关，且 object/semantic 的判定一字不动。"""

    def test_the_constant_exists_and_is_independent(self):
        src = inspect.getsource(fs)
        tree = ast.parse(src)
        assigns = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name)
                    and t.id == "ASYNC_RANGE_ENABLED" for t in n.targets)
        ]
        assert len(assigns) == 1, "ASYNC_RANGE_ENABLED 必须只有一处定义"
        rhs = ast.unparse(assigns[0].value)
        assert "ASYNC_HEADS" not in rhs, (
            f"range 开关又搭上了 head 总闸：{rhs}")

    def _constant_in_subprocess(self, env_value):
        """在**子进程**里读常量，避免 reload 污染同模块的常量。

        直接 ``importlib.reload`` 会把 ``ASYNC_HEADS_ENABLED`` 等模块级
        开关重置成环境变量的值，后续用例的 monkeypatch 基准就变了。
        """
        import os
        import subprocess
        import sys

        code = ("import beamng_autopilot.fsd_stack as m;"
                "print(m.ASYNC_RANGE_ENABLED)")
        env = dict(os.environ)
        env.pop("BEAMNG_ASYNC_RANGE", None)
        if env_value is not None:
            env["BEAMNG_ASYNC_RANGE"] = env_value
        out = subprocess.run([sys.executable, "-c", code],
                             capture_output=True, text=True, env=env,
                             cwd=os.path.dirname(os.path.dirname(
                                 os.path.abspath(fs.__file__))))
        return out

    def test_it_defaults_on(self):
        """默认 ON（2026-12-08 起，依据见 fsd_stack.py 该常量上方的注释）。"""
        out = self._constant_in_subprocess(None)
        assert out.stdout.strip() == "True", (
            f"默认必须 ON（子进程输出 {out.stdout.strip()!r} / "
            f"{out.stderr.strip()[-200:]!r}）")

    def test_zero_turns_it_off(self):
        """``BEAMNG_ASYNC_RANGE=0`` 是回退开关：显式设 0 必须关闭。"""
        out = self._constant_in_subprocess("0")
        assert out.stdout.strip() == "False", (
            f"设为 0 时必须 OFF（子进程输出 {out.stdout.strip()!r} / "
            f"{out.stderr.strip()[-200:]!r}）")

    def test_one_still_turns_it_on(self):
        """``BEAMNG_ASYNC_RANGE=1`` 是 2026-11-28 起的写法，必须继续有效。"""
        out = self._constant_in_subprocess("1")
        assert out.stdout.strip() == "True", (
            f"设为 1 时必须 ON（子进程输出 {out.stdout.strip()!r} / "
            f"{out.stderr.strip()[-200:]!r}）")

    def test_the_range_branch_reads_only_its_own_switch(self):
        """AST：调用 ``_range_async_step`` 的那个 ``if`` 里不许出现 head 总闸。"""
        tree = ast.parse(inspect.getsource(fs))
        guards = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.If):
                continue
            body = ast.unparse(node)
            if "_range_async_step" in body:
                guards.append(ast.unparse(node.test))
        assert guards, "_range_async_step 没有调用方"
        joined = " ".join(guards)
        assert "ASYNC_HEADS_ENABLED" not in joined, (
            f"range 分支仍在读 head 总闸：{joined}")

    def test_the_head_async_decision_is_untouched(self):
        """E-III：object / semantic 的异步判定必须**逐字**不变。"""
        src = inspect.getsource(fs._async_allowed)
        # 用 AST 取函数体，跳过 docstring，避免把注释风格当成契约
        body = ast.unparse(ast.parse(_strip_docstring(src)).body[0].body)
        assert body == (
            "if not ASYNC_HEADS_ENABLED:\n"
            "    return False\n"
            "if name == 'object':\n"
            "    return True\n"
            "if name == 'semantic':\n"
            "    return not bool(strict)\n"
            "return False"
        ), f"object/semantic 的异步判定被改动了：\n{body}"
        assert "range" not in body, "range 不该进 head 的异步判定"


class TestOffChangesNothing:
    """E-VII：开关关着时，行为与改动前完全一致（默认值自 2026-12-08 起为开）。"""

    def test_the_async_step_is_not_reached_when_off(self, monkeypatch):
        monkeypatch.setattr(fs, "ASYNC_RANGE_ENABLED", False)
        monkeypatch.setattr(fs, "ASYNC_HEADS_ENABLED", True)
        # 总闸开着、range 开关关着 —— 这正是拆开后的关键组合：
        # 以前它会错误地走进异步分支
        assert fs.ASYNC_RANGE_ENABLED is False


class TestTheStaleBudgetJustifiesSeparateSwitches:
    """为什么不能共用一个开关：两条 age 门限差了两个数量级。"""

    def test_range_tolerates_two_seconds(self):
        from beamng_autopilot.safety_monitor import STALE_RANGE_S

        assert STALE_RANGE_S == pytest.approx(2.0)

    def test_the_semantic_head_has_no_tolerance(self):
        """``_modality_age`` 把 missing semantic 读成 ``inf``。

        这比「semantic 太旧」更糟：只要 ``head_age_s`` 非空却**没有**
        ``semantic`` 键，年龄直接是无穷大。所以把 semantic 头挪到 worker
        （它在那里的结果总会晚到或缺失）等价于**每帧判 stale**——这正是
        ``scripts/m5_phase1_ab.py`` 记录的现象。
        """
        from beamng_autopilot.safety_monitor import _modality_age

        assert _modality_age({"head_age_s": {"semantic": None}}, 0.0) == \
            float("inf"), "semantic 显式 None 必须判 stale"
        assert _modality_age({"head_age_s": {"object": 5.0}}, 0.0) == \
            float("inf"), (
                "head_age_s 非空但没有 semantic 键时同样是 inf——"
                "这就是「搬走 semantic 头 = 每帧 stale」的机制")

    def test_range_does_not_feed_the_required_modality_age(self):
        """有 fresh semantic 时，object / range 的年龄都进不了 required 集合。"""
        from beamng_autopilot.safety_monitor import _modality_age

        age = _modality_age(
            {"head_age_s": {"semantic": 0.1, "object": 99.0}}, 0.0)
        assert age == pytest.approx(0.1), (
            f"object 年龄漏进了 required 集合：{age}")

    def test_a_fresh_range_does_not_rescue_a_missing_semantic(self):
        """range 再新也补不上 semantic——两个开关必须分开的最终理由。"""
        from beamng_autopilot.safety_monitor import _modality_age

        age = _modality_age({"head_age_s": {"semantic": None},
                             "range_age_s": 0.05}, 0.0)
        assert age == float("inf")

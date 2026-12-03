# -*- coding: utf-8 -*-
"""阶段 22 缺陷 C：``_publish_lateral_risk`` 必须读本帧证据。

``_publish_lateral_risk`` 读两个 ``out.meta`` 键：

* ``line_evidence_age_s``（``semantic_to_meta`` 写）；
* ``lane_ref_support.history_only_frac``（T03 支持度块写）。

``out`` 每 tick 新建（``FSDTick()``），所以调用点若早于写入，读到的恒为
``None``：``evidence_interval`` 见 ``age_s is None`` 就报 "UNKNOWN"，
``None or 0.0`` 又把历史上限成 0，于是"新鲜"永远等于"可信"——它存在的
意义（证据陈旧就降级）永远执行不到。

Antigravity 只提到 ``lane_ref_support``；实测发现 ``line_evidence_age_s``
写得**更晚**（``semantic_to_meta``），两个都要满足，所以落点是 2095 行
之后，而不是它建议的 2065 行左右。
"""
from __future__ import annotations

import ast
import inspect
import textwrap

import numpy as np
import pytest


def _tick_source() -> str:
    import beamng_autopilot.fsd_stack as fs

    return textwrap.dedent(inspect.getsource(fs.FSDStack.tick))


def _support_writer_source() -> str:
    """The module-level helper that writes ``lane_ref_support``.

    The support digest was extracted out of ``tick`` (it must read THIS
    tick's boundaries, which ``tick`` only assigns further down), so the
    "was it written before lateral_risk ran" question can no longer be
    answered by a literal search inside ``tick``.  The ordering claim is
    now: ``tick`` CALLS the writer before it calls ``_publish_lateral_risk``.
    """
    import beamng_autopilot.fsd_stack as fs

    return textwrap.dedent(inspect.getsource(fs._publish_ref_support))


class TestLateralRiskReadsThisTicksEvidence:
    """发布时机：必须在两个证据键都写完之后。"""

    def test_the_call_follows_both_evidence_writers(self):
        """``call_line > assign_line``，两个键都要检查。

        阶段 21 的调用点同时早于两者，所以只查一个漏掉另一个也修不干净
        （``age_s`` 来自 ``semantic_to_meta``，比 ``lane_ref_support`` 还晚）。
        """
        src = _tick_source()
        call_at = src.index("_publish_lateral_risk(out")
        sup_at = src.index("_publish_ref_support(out")
        assert call_at > sup_at, (
            f"lateral_risk 在 lane_ref_support 之前发布"
            f"（{call_at} < {sup_at}）：history_only_frac 恒为 None")
        # And the helper really is the thing that writes the key.
        assert 'out.meta["lane_ref_support"] = _sup(' in \
            _support_writer_source()

    def test_the_call_follows_the_age_writer(self):
        """``line_evidence_age_s`` 由 ``semantic_to_meta`` 写入。"""
        src = _tick_source()
        call_at = src.index("_publish_lateral_risk(out")
        age_at = src.index("semantic_to_meta(out.head_outputs)")
        assert call_at > age_at, (
            f"lateral_risk 在 line_evidence_age_s 写入之前发布"
            f"（{call_at} < {age_at}）：evidence 恒报 UNKNOWN")

    def test_the_call_is_not_inside_a_dead_branch(self):
        """AST：调用不能被 ``if False:`` 这类常量假分支吞掉。

        纯 ``in`` 断言看不见死分支——阶段 21 的教训。
        """
        tree = ast.parse(_tick_source())
        dead: list[int] = []

        class V(ast.NodeVisitor):
            def __init__(self):
                self.depth = 0

            def visit_If(self, node):                 # noqa: N802
                const_false = (isinstance(node.test, ast.Constant)
                               and not bool(node.test.value))
                if const_false:
                    self.depth += 1
                    for n in node.body:
                        self.visit(n)
                    self.depth -= 1
                    for n in node.orelse:
                        self.visit(n)
                else:
                    self.generic_visit(node)

            def visit_Call(self, node):               # noqa: N802
                f = node.func
                if (isinstance(f, ast.Name)
                        and f.id == "_publish_lateral_risk" and self.depth):
                    dead.append(node.lineno)
                self.generic_visit(node)

        V().visit(tree)
        assert not dead, f"发布被常量假分支吞掉了（行 {dead}）"


class TestEvidenceStateIsFedTheRealNumbers:
    """把两个键喂进去之后，``evidence_interval`` 必须会降级。

    直接测 ``_publish_lateral_risk`` 的数据流：这条缺陷的本质是"读了一个
    还没赋值的键"，与 ``tick`` 里其余 300 行感知无关。用真的 ``FSDTick``
    和真的 ``lane_ref_out`` 形状，但不跑感知——否则用例会因为一个配对的
    报警而红，与被测行为无关。
    """

    @staticmethod
    def _publish(*, age_s, history_only_frac, has_support=True):
        from types import SimpleNamespace

        from beamng_autopilot.fsd_stack import FSDTick, _publish_lateral_risk

        out = FSDTick()
        out.meta["line_evidence_age_s"] = age_s
        if has_support:
            out.meta["lane_ref_support"] = {
                "role": "lane_centre", "n_points": 10,
                "history_only_frac": history_only_frac}
        ref = SimpleNamespace(
            left=np.array([[5.0, 1.8], [15.0, 1.8]]),
            right=np.array([[5.0, -1.8], [15.0, -1.8]]))
        st = SimpleNamespace(speed=8.0)
        _publish_lateral_risk(out, ref, np.zeros(3), 0.0, st, SimpleNamespace())
        return out.meta["lateral_risk"]["evidence"]

    def test_history_heavy_fresh_evidence_degrades(self):
        """C-I：age 新鲜（0.1 s）+ history_only_frac=0.8 必须是 degrading。

        改前这里报 "current"——调用点早于写入，``None`` 被 ``or 0.0``
        当成 0.0，于是"新鲜"就等于"可信"。
        """
        ev = self._publish(age_s=0.1, history_only_frac=0.8)
        assert ev["history_only_frac"] == pytest.approx(0.8)
        assert ev["age_s"] == pytest.approx(0.1)
        assert ev["state"] == "degrading", (
            f"新鲜但 80% 历史几何必须降级，实际 {ev}")

    def test_fresh_current_evidence_stays_current(self):
        """C-II：同样新鲜但只有 10% 历史，不得一律降级。"""
        ev = self._publish(age_s=0.1, history_only_frac=0.1)
        assert ev["state"] == "current", f"证据新鲜时必须报 current，实际 {ev}"

    def test_a_missing_support_key_is_not_silently_zero(self):
        """没有支持度时仍是 UNKNOWN/current 二选一，但**不能伪造 0.8**。

        这条防止有人为了让 C-I 变绿而给 ``history_only_frac`` 写个常量。
        """
        ev = self._publish(age_s=0.1, history_only_frac=None,
                           has_support=False)
        assert ev["history_only_frac"] is None, (
            "没有支持度时不许编一个历史占比")
        assert ev["state"] == "current"   # 与 None 被当作 0 的既有契约一致

    def test_the_written_values_reach_the_report_end_to_end(self):
        """真 ``tick()`` 集成：``lane_ref_support`` 与报告里的数必须一致。

        改前这两个数一个 0.8、一个 None——缺陷的可见形态。
        """
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).parent))
        import test_fsd_stack as T

        st = T._stack()

        class Ev:
            def support_digest(self, pts, now=None, role="?"):
                return {"role": role, "n_points": 10, "supported_frac": 0.9,
                        "current_frac": 0.2, "history_only_frac": 0.8}

            def local_bands(self, pos, heading, now=None):
                return [{"lo_m": 0.0, "hi_m": 5.0}]

        st.hydra._heads["semantic"]._evidence = Ev()
        out = st.tick()
        sup = out.meta.get("lane_ref_support") or {}
        ev = out.meta["lateral_risk"]["evidence"]
        assert sup.get("history_only_frac") == pytest.approx(0.8)
        assert ev["history_only_frac"] == pytest.approx(0.8), (
            "发布的支持度与风险报告里的历史占比不一致：中间有个读者读了"
            "还没赋值的键")

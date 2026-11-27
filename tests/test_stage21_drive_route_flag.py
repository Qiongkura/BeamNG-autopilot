# -*- coding: utf-8 -*-
"""阶段 21 缺陷 B（驱动侧）：参考线必须逐帧重锚，``route_is_real`` 逐帧透传。

纯函数部分见 ``test_stage21_local_route_cover.py``；这里锁 ``fsd_drive``
的两处调用约定：

* 场景参考线在**主循环里每帧重算**（否则 car 开过窗口末端后侧向门拿
  1.6 m 残段判左右）；
* ``stack.route_is_real`` 由本帧的 ``local_route_with_flag`` 结果决定，
  不再是会话级常量。
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest

import beamng_autopilot.fsd_drive as fd
from beamng_autopilot.planning.local_route import local_route_with_flag


class TestReferenceIsReanchoredPerFrame:
    """``_route_window`` 必须按当帧 pos 重建场景参考线。

    **为什么用 AST 而不是 ``inspect.getsource`` + ``in``**：字符串断言
    只证明"这行存在"，证明不了"这行会跑"。实测把整块改成 ``if False:``
    之后纯字符串用例全绿——变异逃掉了。AST 能同时看到调用、实参，以及
    包住它的条件。
    """

    @staticmethod
    def _tree():
        import ast
        import textwrap
        return ast.parse(textwrap.dedent(
            inspect.getsource(fd.FSDriveSession._route_window)))

    def _reference_calls(self):
        import ast

        return [node for node in ast.walk(self._tree())
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "_scenario_road_reference"]

    def test_the_window_helper_calls_the_builder(self):
        assert self._reference_calls(), (
            "必须按当前位姿重建场景参考线；只在 _build_route 里建一次"
            "会让参考线冻结在启动位置")

    def test_the_builder_is_not_inside_a_dead_branch(self):
        """调用不能被 ``if False:`` / ``if 0:`` 这类常量假分支吞掉。"""
        import ast

        dead: list[int] = []

        def _const_false(node) -> bool:
            if isinstance(node, ast.Constant):
                return not bool(node.value)
            return False

        class V(ast.NodeVisitor):
            def __init__(self):
                self.depth = 0

            def visit_If(self, node):            # noqa: N802
                if _const_false(node.test):
                    self.depth += 1
                    for n in node.body:
                        self.visit(n)
                    self.depth -= 1
                    for n in node.orelse:
                        self.visit(n)
                else:
                    self.generic_visit(node)

            def visit_Call(self, node):          # noqa: N802
                if (isinstance(node.func, ast.Name)
                        and node.func.id == "_scenario_road_reference"
                        and self.depth):
                    dead.append(node.lineno)
                self.generic_visit(node)

        V().visit(self._tree())
        assert not dead, f"参考线重建被常量假分支吞掉了（行 {dead}）"

    def test_the_rebuild_passes_the_current_pose(self):
        """第二个实参必须是被传入的 ``pos``，不是任何缓存的起始位姿。"""
        import ast

        calls = self._reference_calls()
        assert calls
        args = calls[0].args
        assert len(args) >= 2, "应有两个实参（场景路径 + 位姿）"
        second = args[1]
        ok = ((isinstance(second, ast.Name) and second.id == "pos")
              or (isinstance(second, ast.Subscript)
                  and isinstance(second.value, ast.Name)
                  and second.value.id == "pos"))
        assert ok, (
            f"参考线必须用当帧 pos 重锚，实际实参是 {ast.dump(second)}")

    def test_the_helper_receives_the_loop_pose(self):
        """主循环调 ``_route_window`` 时必须传当帧 ``pos`` / ``heading``。"""
        import ast
        import textwrap

        tree = ast.parse(textwrap.dedent(
            inspect.getsource(fd.FSDriveSession.run)))
        calls = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute)
                 and n.func.attr == "_route_window"]
        assert calls, "主循环必须调用 _route_window"
        names = [a.id for a in calls[0].args if isinstance(a, ast.Name)]
        assert names[:2] == ["pos", "heading"], (
            f"必须传入当帧 pos/heading，实际 {names}")

    def test_missing_reference_does_not_clobber_the_previous_one(self):
        """场景真耗尽时 builder 返回 None——此时不许把 route_ref 清空。"""
        src = inspect.getsource(fd.FSDriveSession._route_window)
        assert "if _now is not None and len(_now) >= 4" in src, (
            "None 必须保留上一帧参考线，由 route_is_real=False 让门弃权")


class TestRouteFlagIsPerFrame:
    """``stack.route_is_real`` 必须逐帧写，且取自窗口的 provenance 判定。"""

    def test_the_loop_writes_the_flag_every_frame(self):
        src = inspect.getsource(fd.FSDriveSession.run)
        assert "stack.route_is_real = bool(_route_is_real)" in src

    def test_the_flag_comes_from_the_window_verdict(self):
        src = inspect.getsource(fd.FSDriveSession.run)
        assert "_route_is_real" in src
        helper = inspect.getsource(fd.FSDriveSession._route_window)
        assert "local_route_with_flag(" in helper

    def test_the_flag_is_provenance_not_coverage(self):
        """阶段 22：弧长判据**不许**回到这条链路上。

        ``route_is_real`` 同时控制 ``_build_map_lane``；把"够不够长"折进
        来会让 ``map``/``auto`` 在参考线末端 15 m 丢掉地图车道兜底
        （预注册 §3.1 的实跑表：``src=""``、``center=None``）。覆盖弃权
        归 ``lane.reference`` 的门自己管。
        """
        helper = inspect.getsource(fd.FSDriveSession._route_window)
        body = helper.split('"""')[-1]        # 只看代码，不看解释性 docstring
        assert "span" not in body, (
            "窗口 helper 里又出现了弧长计算——覆盖判据回到 provenance 链上了")
        assert "15.0" not in body

    def test_the_flag_write_follows_the_window_call(self):
        """顺序：先算窗口，再写标志——写反了标志就永远是上一帧的值。"""
        import ast

        import textwrap

        tree = ast.parse(textwrap.dedent(
            inspect.getsource(fd.FSDriveSession.run)))
        helper_at = flag_at = -1
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) \
                    and isinstance(node.func, ast.Attribute) \
                    and node.func.attr == "_route_window":
                helper_at = node.lineno
            if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Attribute) and t.attr == "route_is_real"
                    for t in node.targets):
                flag_at = node.lineno
        assert helper_at > 0 and flag_at > 0
        assert flag_at > helper_at, (
            f"route_is_real 写在 _route_window 之前（{flag_at} < {helper_at}）")

    def test_the_session_level_assignment_is_still_there_for_startup(self):
        """启动时那次赋值保留（放置阶段还没有逐帧循环），但语义已被
        主循环覆盖。这条防止有人"清理"掉它导致放置阶段少一个默认值。"""
        src = inspect.getsource(fd.FSDriveSession.run)
        assert "stack.route_is_real = bool(nav_route is not None" in src


class TestGateStillRejectsARealViolation:
    """回归保护：真偏进对向车道仍然被拒。"""

    def test_a_lane_centre_left_of_the_reference_still_fails(self):
        from beamng_autopilot.planning.arbiter import lane_side_ok

        # 参考线沿 +x；车道中心在它左侧 +1.5 m（对向车道）
        xs = np.linspace(0.0, 40.0, 41)
        route = np.column_stack([xs, np.zeros_like(xs)])
        lane = np.column_stack([np.linspace(5.0, 35.0, 31),
                                np.full(31, 1.5)])
        pos = np.array([2.0, -1.8])       # 自车在右侧自己车道
        assert lane_side_ok(lane, route, pos, left_max_m=-0.2) is False, (
            "车道中心在对向侧必须仍被拒——本阶段只许让无依据的拒绝消失")

    def test_a_correctly_centred_lane_still_passes(self):
        from beamng_autopilot.planning.arbiter import lane_side_ok

        xs = np.linspace(0.0, 40.0, 41)
        route = np.column_stack([xs, np.zeros_like(xs)])
        lane = np.column_stack([np.linspace(5.0, 35.0, 31),
                                np.full(31, -1.8)])
        pos = np.array([2.0, -1.8])
        assert lane_side_ok(lane, route, pos, left_max_m=-0.2) is True


class TestNoThresholdWasTouched:
    """红线：本阶段不许改任何门的阈值。"""

    @pytest.mark.parametrize("path,needle", [
        ("beamng_autopilot/lane/reference.py", "side_limit = (-0.2 if strict_lane"),
        ("beamng_autopilot/planning/arbiter.py", "def lane_side_ok"),
    ])
    def test_gate_thresholds_are_unchanged(self, path, needle):
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        text = (root / path).read_text(encoding="utf-8")
        assert needle in text, f"{path} 里的门限定义不见了：{needle}"

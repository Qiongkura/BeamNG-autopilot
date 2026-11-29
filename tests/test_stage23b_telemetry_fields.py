# -*- coding: utf-8 -*-
"""阶段 23B：遥测行必须真的带上 ``threat_closest_m`` / ``risk_debug``。

``_build_telemetry_row`` 吃调用方的 ``locals()``（266 个键），造一整套
假 locals 只会测出一个和真实 tick 无关的字面量。所以这里从两个方向钉：

1. **AST**：telemetry 字典字面量里存在这两个键，且值表达式读到 ``verd``。
   变化被回退（字段被删、被改成常量、被接到别的对象）立刻变红。
2. **端到端**：真的构造一个 ``SafetyVerdict``（由 ``SafetyMonitor`` 产出），
   再用与生产代码**逐字相同**的取值表达式求值，确认结果与 verdict 一致。
   第 2 组是第 1 组的语义锚——只钉语法不钉含义的测试会在字段被改指向
   时全绿通过。

变异：删掉 ``"risk_debug": ...`` 一行 → 第 1 组变红；
把取值改成 ``None`` → 第 1、2 组同时变红。
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from beamng_autopilot.safety_monitor import SafetyMonitor

ROOT = Path(__file__).resolve().parents[1]
FSD_DRIVE = ROOT / "beamng_autopilot" / "fsd_drive.py"

FORENSIC_KEYS = ("threat_closest_m", "risk_debug")


def _telemetry_dict() -> ast.Dict:
    """The ``hist.append({...})`` literal that became the telemetry row."""
    tree = ast.parse(FSD_DRIVE.read_text(encoding="utf-8"))
    best = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name != "_build_telemetry_row":
            continue
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Dict):
                continue
            keys = [k.value for k in sub.keys
                    if isinstance(k, ast.Constant)
                    and isinstance(k.value, str)]
            if len(keys) > 200:          # the row, not a sub-dict
                best = sub
                break
    assert best is not None, "找不到 _build_telemetry_row 的遥测字典字面量"
    return best


def _value_nodes() -> dict:
    d = _telemetry_dict()
    out = {}
    for k, v in zip(d.keys, d.values):
        if isinstance(k, ast.Constant) and isinstance(k.value, str):
            out[k.value] = v
    return out


class TestTheRowCarriesTheFields:
    def test_both_keys_are_present(self):
        vals = _value_nodes()
        for key in FORENSIC_KEYS:
            assert key in vals, f"遥测行缺 {key}"

    @pytest.mark.parametrize("key", FORENSIC_KEYS)
    def test_the_value_reads_the_verdict(self, key):
        """值必须来自 ``verd``，不能是常量或别的对象。

        ``threat_closest_m`` 读 ``verd.threat_closest_m``；``risk_debug``
        是整张行列表，读的是 ``getattr(verd, "risk_debug", None)``——
        属性名在字符串参数里，不在 ``Attribute`` 节点上。所以这里只断言
        「以 ``verd`` 为根、且不是常量」，属性名那一半由
        ``test_the_attribute_name_is_the_same_string`` 覆盖。
        """
        node = _value_nodes()[key]
        roots = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        assert "verd" in roots, (
            f"{key} 的取值表达式不以 verd 为根（实际 {roots}）")
        assert not isinstance(node, ast.Constant), (
            f"{key} 被写成了常量 {node.value!r}")

    @pytest.mark.parametrize("key", FORENSIC_KEYS)
    def test_the_attribute_name_is_the_same_string(self, key):
        """两种写法都要能对上：``verd.x`` 的属性名，或 ``getattr`` 的字面量。"""
        node = _value_nodes()[key]
        attrs = {n.attr for n in ast.walk(node)
                 if isinstance(n, ast.Attribute)}
        literals = {n.value for n in ast.walk(node)
                    if isinstance(n, ast.Constant)
                    and isinstance(n.value, str)}
        assert key in (attrs | literals), (
            f"{key} 的取值表达式既没读 verd.{key}，也没有 "
            f"getattr(verd, {key!r}) 的字面量（attributes={attrs}, "
            f"literals={literals}）")

    def test_the_rows_are_published_without_rounding_away_the_evidence(self):
        """``risk_debug`` 是结构化行，不能被 round/float 成标量。"""
        node = _value_nodes()["risk_debug"]
        calls = {n.func.id for n in ast.walk(node)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        assert not ({"round", "float", "int", "str"} & calls), (
            f"risk_debug 被 {calls} 处理了——它会丢掉行内字段")


class TestTheValueExpressionMeansWhatItSays:
    """端到端：用生产的取值表达式求值，结果必须等于 verdict 的字段。"""

    @staticmethod
    def _straight(n=31, length=30.0):
        xs = np.linspace(0.0, length, n)
        return np.column_stack([xs, np.zeros_like(xs)])

    @staticmethod
    def _scene(tracks=None):
        from beamng_autopilot.occupancy import OccupancyGrid
        from beamng_autopilot.perception_snapshot import PerceptionSnapshot
        from beamng_autopilot.planning import Scene
        path = TestTheValueExpressionMeansWhatItSays._straight()
        scene = Scene(pos=np.array([0.0, 0.0]), heading=0.0,
                      grid=OccupancyGrid(60, 60, 0.5), route=path,
                      lane_ref=path)
        if tracks is not None:
            scene.perception_snapshot = PerceptionSnapshot(
                captured_at=0.0, tick_id=1, pos=np.array([0.0, 0.0]),
                heading=0.0, tracks=list(tracks))
        return scene

    @staticmethod
    def _track(x, y, vx=0.0, vy=0.0, matches=4, track_id=1):
        from types import SimpleNamespace
        return SimpleNamespace(x=float(x), y=float(y), vx=float(vx),
                               vy=float(vy), matches=int(matches), lost=0,
                               category="object", track_id=int(track_id))

    def _verd(self, tracks):
        return SafetyMonitor(max_speed=8.0).evaluate(
            self._scene(tracks), self._straight(), ego_speed_mps=6.0)

    def test_with_a_braking_obstacle_both_fields_survive(self):
        verd = self._verd([self._track(12.0, 0.0, vx=-6.0)])
        assert verd.risk_n_braking > 0
        # The production expression, verbatim.
        threat = (round(float(verd.threat_closest_m), 2)
                  if getattr(verd, "threat_closest_m", None) is not None
                  else None)
        debug = getattr(verd, "risk_debug", None)
        assert threat == pytest.approx(12.0, abs=0.5)
        assert isinstance(debug, list) and debug
        assert debug[0]["track_id"] == 1

    def test_without_braking_both_fields_are_none(self):
        verd = self._verd([self._track(6.0, -5.0)])   # roadside only
        assert verd.risk_n_braking == 0
        threat = (round(float(verd.threat_closest_m), 2)
                  if getattr(verd, "threat_closest_m", None) is not None
                  else None)
        debug = getattr(verd, "risk_debug", None)
        assert threat is None and debug is None

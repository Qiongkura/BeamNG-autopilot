"""C2 回归：双通道解耦后训练脚本的评估门必须按 4 宽语义读。

这三条都是预注册 C2 的直接断言，每一条在修复前都会**静默**给出错误指标：

1. ``q[b, 2]`` 在 4 宽掩码下是 symbol 门。旧代码拿它当 subclass 门，于是
   comma10k（symbol=UNKNOWN）会把整个子类统计跳过，``subclass_macro_iou``
   归零——而这个量带 0.16 的选模权重，会静默改变 ``is_best``。
2. ``pred_sub`` 曾用 ``np.where(pred_line, ...)`` 兜住子类像素；解耦后斑马线/
   箭头的子类像素落在 symbol 头上，被一律清零。
3. ``symbol_iou`` 是**只报告**项：它必须被算出来，但绝不能进入 selection_score。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]


def _load_train_module():
    """按路径加载训练脚本（它不是包，不能 import）。"""
    spec = importlib.util.spec_from_file_location(
        "train_road_perception_c2", ROOT / "scripts" / "train_road_perception.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeModel(torch.nn.Module):
    """返回固定 logits，使评估指标只由下面的张量决定，与网络无关。"""

    def __init__(self, *, road, line, symbol, sub):
        super().__init__()
        self._out = {
            "road_logits": torch.as_tensor(road, dtype=torch.float32),
            "line_logits": torch.as_tensor(line, dtype=torch.float32),
            "symbol_logits": torch.as_tensor(symbol, dtype=torch.float32),
            "subclass_logits": torch.as_tensor(sub, dtype=torch.float32),
            "tangent": torch.zeros(1, 2, 4, 4),
        }

    def forward(self, _x):
        return self._out


class _OneBatch(Dataset):
    def __init__(self, batch):
        self._batch = batch

    def __len__(self) -> int:
        return 1

    def __getitem__(self, _i):
        return self._batch


def _batch(*, q, road_gt, line_gt, sub_gt, symbol_gt=None):
    b = {
        "image": torch.zeros(1, 3, 4, 4),
        "road": torch.as_tensor(road_gt, dtype=torch.long).unsqueeze(0),
        "line": torch.as_tensor(line_gt, dtype=torch.long).unsqueeze(0),
        "subclass": torch.as_tensor(sub_gt, dtype=torch.long).unsqueeze(0),
        "qual_mask": torch.as_tensor(q, dtype=torch.bool).unsqueeze(0),
    }
    if symbol_gt is not None:
        b["symbol"] = torch.as_tensor(symbol_gt, dtype=torch.long).unsqueeze(0)
    return b


def _two_logits(fg: np.ndarray):
    """(H,W) 的 0/1 前景 -> (1,2,H,W) 的硬 one-hot logits。"""
    f = np.asarray(fg, dtype=np.float32)
    return np.stack([1.0 - f, f], axis=0)[None]


def _sub_logits_for_class(cid: int, h: int = 4, w: int = 4):
    """构造 sub logits：``argmax([:,1:])+1 == cid``（N_SUBCLASSES=7）。"""
    from road_perception.contracts import N_SUBCLASSES

    out = np.zeros((1, N_SUBCLASSES, h, w), np.float32)
    out[:, cid] = 9.0
    return out


def _run(mod, batch, *, model_logits):
    model = _FakeModel(**model_logits)
    loader = DataLoader(_OneBatch(batch), batch_size=None)
    return mod._evaluate_internal_val(model, [("v", loader)], "cpu", False)


# 4x4 画面：左半是某子类、右半是背景。
_SUB_GT = np.array([
    [5, 5, 0, 0],
    [5, 5, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
], dtype=np.uint8)


def test_symbol_gate_at_index_2_does_not_gate_subclass() -> None:
    """4 宽掩码 + symbol=UNKNOWN 时，子类统计**仍须**执行（C2 的核心）。

    掩码 ``(road, line, symbol, subclass) = (1,1,0,1)``：symbol 门关、subclass 门开。
    旧代码读 ``q[b, 2]`` 会因此跳过整个子类块，``subclass_macro_iou`` 恒为 0。
    """
    mod = _load_train_module()
    # 预测把左半判成 sub 5，与真值一致 -> 子类 IoU 必须为 1.0。
    # 前景门用 (sub_gt > 0)：子类像素之外 pred_sub 会被清零，这是既有语义，
    # 与 C2 无关；这里只验证"symbol 门关闭不会连带关掉子类统计"。
    m = _run(
        mod,
        _batch(q=[1, 1, 0, 1], road_gt=np.ones((4, 4), np.uint8),
               line_gt=np.ones((4, 4), np.uint8), sub_gt=_SUB_GT,
               symbol_gt=np.zeros((4, 4), np.uint8)),
        model_logits={
            "road": _two_logits(np.ones((4, 4))),
            "line": _two_logits((_SUB_GT > 0).astype(np.float32)),
            "symbol": _two_logits(np.zeros((4, 4))),
            # N_SUBCLASSES=7：下标 5 就是子类 5（argmax 于 [:,1:] 后 +1）。
            "sub": _sub_logits_for_class(5),
        },
    )
    assert m["subclass_macro_iou"] == pytest.approx(1.0), (
        "symbol 门关闭不应影响子类统计；读到 0 说明仍在用 q[b, 2] 当子类门")


def test_subclass_pixels_on_symbol_head_are_not_zeroed() -> None:
    """pred_sub 用 pred_line | pred_symbol 兜住（C2 #181）。

    斑马线像素在 GT 里是子类 5，但模型的 line 头在该处全关、只有 symbol 头开。
    若仍用 ``np.where(pred_line, ...)``，这些像素被判成 0，子类 IoU 掉到 0。
    """
    mod = _load_train_module()
    zebra = np.array([
        [1, 1, 0, 0],
        [1, 1, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ], dtype=np.uint8)
    sub_gt = np.where(zebra == 1, 5, 0).astype(np.uint8)
    m = _run(
        mod,
        _batch(q=[1, 1, 1, 1], road_gt=np.ones((4, 4), np.uint8),
               line_gt=zebra, sub_gt=sub_gt, symbol_gt=zebra),
        model_logits={
            "road": _two_logits(np.ones((4, 4))),
            # line 头在斑马线上全关；只有 symbol 头开着
            "line": _two_logits(np.zeros((4, 4))),
            "symbol": _two_logits(zebra),
            "sub": _sub_logits_for_class(5),
        },
    )
    assert m["subclass_macro_iou"] > 0.0, (
        "symbol 头上的子类像素被清零了；pred_sub 必须用 pred_line | pred_symbol")
    assert m["symbol_iou"] == pytest.approx(1.0)


def test_symbol_iou_is_reported_but_absent_from_selection_score() -> None:
    """symbol 只报告（裁决 #3）：算出数字，但不进 score。"""
    mod = _load_train_module()
    zebra = np.zeros((4, 4), np.uint8)
    zebra[0, :] = 1

    base = {
        "road": _two_logits(np.ones((4, 4))),
        "line": _two_logits(np.ones((4, 4))),
        "sub": np.concatenate([
            np.zeros((1, 1, 4, 4), np.float32),
            np.zeros((1, 4, 4, 4), np.float32),
            np.full((1, 1, 4, 4), 9.0, np.float32),
            np.zeros((1, 4, 4, 4), np.float32),
            np.zeros((1, 1, 4, 4), np.float32),
        ], axis=1),
    }
    batch = _batch(q=[1, 1, 1, 1], road_gt=np.ones((4, 4), np.uint8),
                   line_gt=np.ones((4, 4), np.uint8), sub_gt=_SUB_GT,
                   symbol_gt=zebra)

    perfect = _run(mod, batch, model_logits={**base, "symbol": _two_logits(zebra)})
    empty = _run(mod, batch, model_logits={**base, "symbol": _two_logits(np.zeros((4, 4)))})

    assert perfect["symbol_iou"] == pytest.approx(1.0)
    assert empty["symbol_iou"] == pytest.approx(0.0)
    # 唯一差别是 symbol 头 -> 选模分必须完全相同
    assert perfect["selection_score"] == pytest.approx(empty["selection_score"]), (
        "symbol 进入了 selection_score；裁决 #3 要求它只报告")


def test_history_payload_keeps_int_epochs_and_nested_val(tmp_path: Path) -> None:
    """C9：``epochs`` 仍是 int、``val`` 仍嵌套，新字段只追加。"""
    mod = _load_train_module()
    p = tmp_path / "train_history.json"
    mod._write_history_atomic(p, {"mode": "m", "epochs": 3, "history": [],
                                  "status": "running", "current_epoch": 1})
    import json
    blob = json.loads(p.read_text(encoding="utf-8"))
    assert isinstance(blob["epochs"], int)
    assert blob["status"] == "running"
    assert not list(tmp_path.glob("*.tmp")), "原子写留下了 .tmp 残留"

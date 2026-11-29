# -*- coding: utf-8 -*-
"""工作台的 V4-Fast 档位（Phase 3-B 蒸馏学生臂）。

V4-fast 由冻结的 `cn_road_v4_s43` 蒸馏而来：同一套全标线能力（含符号头）
压进 resnet18/96 实时架构。它**不是**合规旗舰——训练池里有 real_rlmd=0.17，
RLMD 没有权利人授权文书，所以只作内部研究/本地演示，不部署、不商用、不分发。

守四件事：

1. `v4fast` 真的加载 `cn_road_v4_fast_s43/best.pt`，不是别臂的权重；
2. 标签里必须写明"内部研究不可商用"，否则实时档位会被当成可发布模型；
3. Stage-8 仍是默认合规旗舰，`v4fast` 不得插到它前面；
4. 权重缺失时显式回落到旗舰并如实报告实际服务的臂名。
"""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import torch

from road_perception import CQRoadNet, RoadPerceptionConfig
from scripts.road_perception_studio import (
    DEFAULT_STAGE8_CKPT,
    DEFAULT_V3C_CKPT,
    DEFAULT_V4_CKPT,
    DEFAULT_V4_FAST_CKPT,
    create_studio_app,
)


def _dummy_ckpt(path: Path, *, fpn_channels: int = 96,
                with_symbol_head: bool = True) -> Path:
    """构造与 V4-fast 同构（双头 resnet18/96）的 dummy 权重。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = RoadPerceptionConfig(backbone="resnet18", fpn_channels=fpn_channels,
                              infer_long_side=128, use_half=False)
    net = CQRoadNet(backbone="resnet18", fpn_channels=fpn_channels, pretrained=False)
    state = net.state_dict()
    if not with_symbol_head:
        state = {k: v for k, v in state.items() if not k.startswith("symbol_head")}
    torch.save({"backbone": "resnet18", "fpn_channels": fpn_channels,
                "config": cfg.to_dict(), "state_dict": state}, path)
    return path


def _post_recognize(client, variant: str):
    img = np.full((128, 192, 3), 100, dtype=np.uint8)
    ok, png = cv2.imencode(".png", img)
    assert ok
    return client.post(
        "/api/recognize",
        data={"model_variant": variant, "line_thresh": "0.45",
              "long_side": "128", "tta": "0"},
        files={"file": ("photo.png", io.BytesIO(png.tobytes()), "image/png")},
    )


def test_default_v4_fast_path_points_at_the_distilled_arm():
    assert DEFAULT_V4_FAST_CKPT.parent.name == "cn_road_v4_fast_s43"
    assert DEFAULT_V4_FAST_CKPT.name == "best.pt"
    assert DEFAULT_V4_FAST_CKPT != DEFAULT_V4_CKPT
    assert DEFAULT_V4_FAST_CKPT != DEFAULT_V3C_CKPT
    assert DEFAULT_V4_FAST_CKPT != DEFAULT_STAGE8_CKPT


def test_v4_fast_variant_serves_the_distilled_weights(tmp_path: Path):
    from fastapi.testclient import TestClient

    flagship = _dummy_ckpt(tmp_path / "stage8_realfull_s43" / "best.pt", fpn_channels=32)
    v4 = _dummy_ckpt(tmp_path / "cn_road_v4_s43" / "best.pt")
    v4fast = _dummy_ckpt(tmp_path / "cn_road_v4_fast_s43" / "best.pt")
    app = create_studio_app(cq_ckpt=flagship, v4_ckpt=v4, v4fast_ckpt=v4fast,
                            legacy_ckpt=tmp_path / "none_legacy.pt",
                            models_dir=tmp_path, viz_dir=tmp_path / "viz")
    resp = _post_recognize(TestClient(app), "v4fast")
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["model_arm"] == "cn_road_v4_fast_s43", payload
    assert payload["model_variant"] == "v4fast"
    assert "cn_road_v4_fast_s43" in payload["model_info"]


def test_v4_fast_label_declares_internal_research_only(tmp_path: Path):
    """内部研究口径必须在**用户能看到的标签上**，不能只写在注释里。"""
    from fastapi.testclient import TestClient

    flagship = _dummy_ckpt(tmp_path / "stage8_realfull_s43" / "best.pt", fpn_channels=32)
    v4fast = _dummy_ckpt(tmp_path / "cn_road_v4_fast_s43" / "best.pt")
    app = create_studio_app(cq_ckpt=flagship, v4fast_ckpt=v4fast,
                            legacy_ckpt=tmp_path / "none_legacy.pt",
                            models_dir=tmp_path, viz_dir=tmp_path / "viz")
    html = TestClient(app).get("/").text
    # 两个下拉框各有一处 v4fast 选项
    assert html.count('value="v4fast"') == 2, html.count('value="v4fast"')
    idx = 0
    while True:
        idx = html.find('value="v4fast"', idx)
        if idx < 0:
            break
        label = html[idx: html.index("</option>", idx)]
        assert "内部研究" in label, label
        assert "不可商用" in label, label
        idx += 1


def test_stage8_remains_the_compliance_flagship_ahead_of_v4_fast(tmp_path: Path):
    from fastapi.testclient import TestClient

    flagship = _dummy_ckpt(tmp_path / "stage8_realfull_s43" / "best.pt", fpn_channels=32)
    v3c = _dummy_ckpt(tmp_path / "cn_road_v3c_s43" / "best.pt")
    v4 = _dummy_ckpt(tmp_path / "cn_road_v4_s43" / "best.pt")
    v4fast = _dummy_ckpt(tmp_path / "cn_road_v4_fast_s43" / "best.pt")
    app = create_studio_app(cq_ckpt=flagship, v3c_ckpt=v3c, v4_ckpt=v4,
                            v4fast_ckpt=v4fast,
                            legacy_ckpt=tmp_path / "none_legacy.pt",
                            models_dir=tmp_path, viz_dir=tmp_path / "viz")
    html = TestClient(app).get("/").text
    single = html[html.index('id="modelVariant"'):html.index('id="videoModelVariant"')]
    order = [single.index(v) for v in
             ('value="stage8"', 'value="v3c"', 'value="v4"', 'value="v4fast"')]
    assert order == sorted(order), "档位顺序必须是 stage8 < v3c < v4 < v4fast"


def test_missing_v4_fast_weights_fall_back_and_report_the_real_arm(tmp_path: Path):
    from fastapi.testclient import TestClient

    flagship = _dummy_ckpt(tmp_path / "stage8_realfull_s43" / "best.pt", fpn_channels=32)
    app = create_studio_app(cq_ckpt=flagship,
                            v4fast_ckpt=tmp_path / "cn_road_v4_fast_s43" / "absent.pt",
                            legacy_ckpt=tmp_path / "none_legacy.pt",
                            models_dir=tmp_path, viz_dir=tmp_path / "viz")
    resp = _post_recognize(TestClient(app), "v4fast")
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["model_variant"] == "flagship"
    assert payload["model_arm"] == "stage8_realfull_s43"
    assert "cn_road_v4_fast_s43" not in payload["model_info"]

# -*- coding: utf-8 -*-
"""虚实跨域道路感知核心包 ``beamng_autopilot.road_perception`` 全链路单元测试。"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pytest
import torch

from road_perception import (
    CQRoadNet,
    CQRoadSemanticHead,
    CalibratedCamera,
    ChannelQualifiedRoadLoss,
    DistillationRoadLoss,
    IGNORE_INDEX,
    RoadPerceptionConfig,
    RoadPerceptionOutput,
    RoadRecognizer,
    SUBCLASS_NAMES,
    SampleQualification,
    compute_gt_tangent_2theta,
    estimate_vanishing_point,
    extract_marking_instances,
    pitch_yaw_delta_from_vp,
    project_uv_to_ego,
    render_diagnostic_quad,
    to_beamng_lane_markings,
)
from road_perception.datasets import (
    BDD100KSegDataset,
    BeamNGSegDataset,
    DomainQuotaBatchSampler,
    MultiDomainDataset,
    RLMDDataset,
    decode_bdd100k_offroad_negatives,
    decode_bdd100k_train_id,
    decode_comma10k_mask_rgb,
    decode_rlmd_mask_rgb,
    derive_beamng_subclass,
    is_beamng_no_road_dir,
    stratified_beamng_split,
)
from road_perception.recognizer import _constrain_markings_to_road
from beamng_autopilot.vision.projection import default_camera


def test_output_contract_is_named_and_never_bare_tuple():
    """锁定契约：RoadRecognizer 返回具名结构而非裸元组，杜绝索引混淆。"""
    cfg = RoadPerceptionConfig(backbone="resnet18", fpn_channels=32, infer_long_side=128, use_half=False)
    rec = RoadRecognizer(config=cfg, device="cpu", pretrained_backbone=False)
    # 构造竖屏手机比例照片 (192x108)
    img = np.full((192, 108, 3), 90, dtype=np.uint8)
    out = rec.recognize(img)
    assert isinstance(out, RoadPerceptionOutput)
    assert not isinstance(out, tuple)
    assert out.road_mask.shape == (192, 108)
    assert out.line_mask.shape == (192, 108)
    assert out.subclass_map.shape == (192, 108)
    assert out.uncertainty_map.shape == (192, 108)
    digest = out.digest()
    assert digest["height"] == 192 and digest["width"] == 108


def test_tta_flip_preserves_shapes_and_handles_tangent_symmetry():
    """水平翻转 TTA 正常前向且输出范围与尺寸严格对齐。"""
    cfg = RoadPerceptionConfig(
        backbone="resnet18", fpn_channels=32, infer_long_side=128,
        use_half=False, use_tta_flip=True,
    )
    rec = RoadRecognizer(config=cfg, device="cpu", pretrained_backbone=False)
    img = np.random.default_rng(7).integers(20, 220, size=(96, 160, 3), dtype=np.uint8)
    out = rec.recognize(img)
    assert out.road_prob.shape == (96, 160)
    assert np.all((out.uncertainty_map >= 0.0) & (out.uncertainty_map <= 1.0))


def test_channel_qualified_loss_strict_zero_gradient_on_unmeasured_heads():
    """核心科学契约测试：未测量通道对相应任务头的反向梯度必须严格为 0，且全屏蔽不 NaN。"""
    torch.manual_seed(0)
    net = CQRoadNet(backbone="resnet18", fpn_channels=32, pretrained=False)
    loss_fn = ChannelQualifiedRoadLoss()

    x = torch.rand(2, 3, 64, 64)
    out = net(x)

    # 情形 A：RLMD 样本（仅标 line 与 subclass，未标 road） -> road_head 权重梯度必须恒 0
    targets_rlmd = {
        "road": torch.zeros((2, 64, 64), dtype=torch.long),
        "line": torch.randint(0, 2, (2, 64, 64), dtype=torch.long),
        "subclass": torch.randint(0, 7, (2, 64, 64), dtype=torch.long),
        "qual_mask": torch.tensor([[False, True, True], [False, True, True]]),
    }
    net.zero_grad()
    loss_a, m_a = loss_fn(out, targets_rlmd)
    assert m_a["road"] == 0.0
    loss_a.backward()
    for p in net.road_head.parameters():
        assert p.grad is None or float(p.grad.abs().max()) == 0.0

    # 情形 B：BDD100K 样本（仅标 road，未标 line/subclass） -> line_head / subclass_head 梯度恒 0
    out_b = net(x)
    targets_bdd = {
        "road": torch.randint(0, 3, (2, 64, 64), dtype=torch.long),
        "line": torch.ones((2, 64, 64), dtype=torch.long),
        "subclass": torch.ones((2, 64, 64), dtype=torch.long),
        "qual_mask": torch.tensor([[True, False, False], [True, False, False]]),
    }
    net.zero_grad()
    loss_b, m_b = loss_fn(out_b, targets_bdd)
    assert m_b["line_ce"] == 0.0 and m_b["subclass"] == 0.0
    loss_b.backward()
    for p in net.line_head.parameters():
        assert p.grad is None or float(p.grad.abs().max()) == 0.0
    for p in net.subclass_head.parameters():
        assert p.grad is None or float(p.grad.abs().max()) == 0.0

    # 情形 C：全屏蔽 / 全 ignore 极端批绝不产生 NaN
    out_c = net(x)
    targets_empty = {
        "road": torch.full((2, 64, 64), IGNORE_INDEX, dtype=torch.long),
        "line": torch.full((2, 64, 64), IGNORE_INDEX, dtype=torch.long),
        "subclass": torch.full((2, 64, 64), IGNORE_INDEX, dtype=torch.long),
        "qual_mask": torch.zeros((2, 3), dtype=torch.bool),
    }
    loss_c, _ = loss_fn(out_c, targets_empty)
    assert float(loss_c.detach()) == 0.0 and not torch.isnan(loss_c) and loss_c.requires_grad


def test_tangent_2theta_is_180_degree_invariant():
    """验证水平标线 (θ=0) 与竖直标线 (θ=π/2) 的倍角切线符号相反且单位化。"""
    horiz = torch.zeros((1, 32, 32), dtype=torch.long)
    horiz[0, 15:17, 4:28] = 1
    t_h, m_h = compute_gt_tangent_2theta(horiz)
    assert m_h.any()
    assert float(t_h[0, 0][m_h[0]].mean()) > 0.7  # cos(0) = +1

    vert = torch.zeros((1, 32, 32), dtype=torch.long)
    vert[0, 4:28, 15:17] = 1
    t_v, m_v = compute_gt_tangent_2theta(vert)
    assert m_v.any()
    assert float(t_v[0, 0][m_v[0]].mean()) < -0.7  # cos(π) = -1


def test_arbitrary_angle_vectorizer_separates_crosswalk_from_lanes():
    """关键能力：水平停止线/斑马线、斜向车道线均能提取光滑折线，且横向标志不混入车道边界。"""
    h, w = 200, 240
    line_mask = np.zeros((h, w), dtype=bool)
    sub_map = np.zeros((h, w), dtype=np.uint8)
    prob = np.zeros((h, w), dtype=np.float32)

    # 1) 斜向白实线 (solid_white = 1)
    for t in range(30, 180):
        u = int(round(40 + 0.45 * (180 - t)))
        line_mask[t, u - 1:u + 2] = True
        sub_map[t, u - 1:u + 2] = 1
        prob[t, u - 1:u + 2] = 0.92

    # 2) 纯水平停止线 (crosswalk_or_stop = 5)，紧挨车道线末端
    line_mask[181:185, 35:190] = True
    sub_map[181:185, 35:190] = 5
    prob[181:185, 35:190] = 0.88

    instances = extract_marking_instances(line_mask, sub_map, prob, min_pixels=20, min_span_px=15.0)
    assert len(instances) == 2
    lanes = [i for i in instances if i.is_lane_boundary]
    stops = [i for i in instances if not i.is_lane_boundary]
    assert len(lanes) == 1 and lanes[0].subclass == "solid_white"
    assert len(stops) == 1 and stops[0].subclass == "crosswalk_or_stop"
    # 水平停止线折线跨度超过 140px（旧 _row_core_points 会压成 4px 短柱而失败！）
    span_stop = float(np.linalg.norm(stops[0].pixels_uv[-1] - stops[0].pixels_uv[0]))
    assert span_stop > 130.0


def test_calibrated_camera_distortion_ego_sigma_and_vanishing_point():
    """验证含畸变相机自车投影、远场雅可比不确定度单调增长以及在线消失点角度反解。"""
    bng_cam = default_camera(width=1076, height=806)
    cam = CalibratedCamera.from_beamng_camera(bng_cam, ego_ground_gap_m=0.17)
    assert math.isclose(cam.cam_height_m, 1.386 + 0.17, abs_tol=1e-4)

    # 近场像素 vs 远场近地平线像素
    uv = np.array([[538.0, 720.0], [538.0, 460.0], [538.0, 418.0]], dtype=np.float32)
    ego_xy, valid, sigma = project_uv_to_ego(uv, cam, max_sigma_m=0.5)
    assert ego_xy[0, 0] < ego_xy[1, 0] < ego_xy[2, 0]
    assert sigma[0] < sigma[1] < sigma[2]
    # 近点可靠，极远近地平线点因雅可比米制不确定度超标被自动拦截
    assert bool(valid[0]) is True
    assert bool(valid[2]) is False

    # 两条对称平行车道线交于偏高 20px 的消失点 -> 能正确估计俯仰偏移
    left_poly = np.column_stack([np.linspace(220, 500, 12), np.linspace(760, 405, 12)])
    right_poly = np.column_stack([np.linspace(856, 576, 12), np.linspace(760, 405, 12)])
    vp = estimate_vanishing_point([left_poly, right_poly], (806, 1076))
    assert vp is not None
    assert abs(vp[0] - 538.0) < 5.0
    dp, dy = pitch_yaw_delta_from_vp(vp, cam)
    assert abs(dy) < 0.01
    assert abs(dp) > 0.005


def test_dataset_decoders_and_frozen_14_no_road_filter(tmp_path: Path):
    """验证 RLMD 25类解码、BDD100K 映射、BeamNG 14 坏目录识别及分层验证切分。"""
    # 1) RLMD 解码
    rgb_mask = np.zeros((16, 16, 3), dtype=np.uint8)
    rgb_mask[2:4, :] = (237, 28, 36)    # solid_white -> 1
    rgb_mask[6:8, :] = (153, 217, 234)  # dashed_yellow -> 4
    rgb_mask[10:12, :] = (34, 117, 76)  # crosswalk -> 5
    line, sub = decode_rlmd_mask_rgb(rgb_mask)
    assert int(sub[2, 5]) == 1 and int(sub[6, 5]) == 4 and int(sub[10, 5]) == 5
    assert int(line[2, 5]) == 1 and int(line[0, 0]) == 0

    # 2) BDD100K 映射
    tid = np.array([[0, 1, 13, 255]], dtype=np.uint8)
    rm = decode_bdd100k_train_id(tid)
    assert rm.tolist() == [[1, 2, 0, 255]]

    # 3) 冻结的 14 个无铺装目录检测
    bad_p = "logs/experiments/t16_west_expand_export_20261102_off45/m5auto_a3_known_line_a3s0/front_main"
    good_p = "logs/experiments/t16_west_expand_export_20261102_off40/m5auto_a3_known_line_a3s0/front_main"
    assert is_beamng_no_road_dir(bad_p) is True
    assert is_beamng_no_road_dir(good_p) is False

    # 4) 分层切分保证白线目录同时出现在训练与验证集
    dirs = []
    for i in range(6):
        d = tmp_path / f"run_w_{i}" / "front_main"
        d.mkdir(parents=True)
        rgb = np.full((32, 32, 3), 210, dtype=np.uint8)
        lab = np.ones((32, 32), dtype=np.uint8)
        lab[10:20, 14:18] = 2
        if i >= 3:
            # 黄线 R-B >= 15
            rgb[10:20, 14:18] = (210, 190, 120)
        np.savez_compressed(d / "frame_00001.npz", colour=rgb, label=lab)
        dirs.append(d)
    tr_d, va_d = stratified_beamng_split(dirs, val_frac=0.34, seed=42)
    assert len(tr_d) == 4 and len(va_d) == 2
    assert any("run_w_0" in str(p) or "run_w_1" in str(p) or "run_w_2" in str(p) for p in va_d)


def test_torchscript_export_and_beamng_bridge_roundtrip(tmp_path: Path):
    """验证动态宽高 TorchScript 部署导出数值一致性，以及 BeamNG 标线桥接。"""
    cfg = RoadPerceptionConfig(backbone="resnet18", fpn_channels=32, infer_long_side=128, use_half=False)
    rec = RoadRecognizer(config=cfg, device="cpu", pretrained_backbone=False)
    ts_file = rec.export_torchscript(tmp_path / "cq_roadnet.ts", sample_hw=(96, 128))
    assert ts_file.is_file() and ts_file.stat().st_size > 1000

    jit_mod = torch.jit.load(str(ts_file), map_location="cpu")
    # 使用不同于导出 sample_hw 的新尺寸验证跨分辨率一致性
    test_x = torch.from_numpy(
        np.random.default_rng(3).uniform(0, 1, size=(1, 3, 128, 160)).astype(np.float32)
    )
    with torch.no_grad():
        jit_outs = jit_mod(test_x)
        pt_outs = rec.model(test_x)
    assert torch.allclose(jit_outs[0], pt_outs["road_logits"], atol=1e-5)
    assert torch.allclose(jit_outs[1], pt_outs["line_logits"], atol=1e-5)

    rgb = np.full((128, 160, 3), 80, dtype=np.uint8)
    out = rec.recognize(rgb)
    quad = render_diagnostic_quad(rgb, out)
    assert quad.shape[0] == 128 * 2 and quad.shape[1] == 160 * 2
    marks = to_beamng_lane_markings(out, default_camera(160, 128), [0.0, 0.0, 0.17], 0.0)
    assert isinstance(marks, list)


def test_l_shaped_marking_never_cuts_chord_across_empty_asphalt():
    """回归防错锁：L 形黄框或拐弯标线必须拆交点并贴合漆面内部，严禁拉出横跨空沥青的对角弦！"""
    h, w = 220, 220
    line_mask = np.zeros((h, w), dtype=bool)
    sub_map = np.zeros((h, w), dtype=np.uint8)
    prob = np.zeros((h, w), dtype=np.float32)

    # 构造 L 形黄线框：竖边 x=40..44, y=50..170；横边 x=40..170, y=166..170
    line_mask[50:170, 40:45] = True
    line_mask[166:171, 40:170] = True
    sub_map[line_mask] = 3  # solid_yellow
    prob[line_mask] = 0.95

    dilated_paint = np.zeros((h, w), dtype=bool)
    dilated_paint[47:174, 37:48] = True
    dilated_paint[163:174, 37:173] = True

    insts = extract_marking_instances(line_mask, sub_map, prob, min_pixels=20, min_span_px=15.0)
    assert len(insts) >= 1
    for inst in insts:
        pts = inst.pixels_uv
        for k in range(len(pts) - 1):
            for alpha in (0.25, 0.5, 0.75):
                mx = int(round(float(pts[k, 0] * (1 - alpha) + pts[k + 1, 0] * alpha)))
                my = int(round(float(pts[k, 1] * (1 - alpha) + pts[k + 1, 1] * alpha)))
                assert bool(dilated_paint[my, mx]), f"折线段 ({mx},{my}) 飞出漆面横穿空路面！"


def test_offroad_containment_and_hard_negative_decoders():
    """回归防错锁：树木/建筑/车把区域伪标线被路面门控 100% 剔除；BDD100K 与 Comma10K 硬负例正确解码。"""
    h, w = 240, 135  # 9:16 手机竖屏
    road_mask = np.zeros((h, w), dtype=bool)
    road_mask[120:230, 10:110] = True  # 下半部道路（右下角留出电瓶车后视镜非路面缺口）

    line_mask = np.zeros((h, w), dtype=bool)
    line_prob = np.full((h, w), 0.85, dtype=np.float32)
    line_mask[20:80, 30:33] = True     # 上半部路灯杆/建筑窗户伪标线 -> 必须剔除
    line_mask[190:235, 122:130] = True # 右下角电瓶车后视镜伪标线 -> 必须剔除
    line_mask[135:215, 55:58] = True   # 真实路面内车道线 -> 必须保留

    filtered = _constrain_markings_to_road(line_mask, road_mask, line_prob)
    assert not bool(filtered[:100, :].any())
    assert not bool(filtered[190:, 120:].any())
    assert int(filtered[135:215, 55:58].sum()) > 150

    # BDD100K 建筑(2)/树木(8) -> line=0 硬负例；路面(0) -> IGNORE_INDEX
    tid = np.array([[0, 2, 8, 255]], dtype=np.uint8)
    b_line, b_sub = decode_bdd100k_offroad_negatives(tid)
    assert b_line.tolist() == [[IGNORE_INDEX, 0, 0, IGNORE_INDEX]]
    assert b_sub.tolist() == [[IGNORE_INDEX, 0, 0, IGNORE_INDEX]]

    # Comma10K 掩码解码（含车头遮挡 #cc00ff 与路外背景 #808060）
    rgb = np.full((2, 4, 3), 220, dtype=np.uint8)
    mrgb = np.array(
        [[[64, 32, 32], [255, 0, 0], [128, 128, 96], [204, 0, 255]]] * 2,
        dtype=np.uint8,
    )
    c_road, c_line, c_sub = decode_comma10k_mask_rgb(rgb, mrgb)
    assert c_road[0].tolist() == [1, 1, 0, 0]
    assert c_line[0].tolist() == [0, 1, 0, 0]
    assert int(c_sub[0, 1]) == 1  # 白线


def test_segformer_b2_portrait_forward_offline():
    """验证 SegFormer-B2 位置编码无关金字塔在 9:16 竖屏分辨率上正常离线前向。"""
    net = CQRoadNet(backbone="segformer_b2", fpn_channels=64, pretrained=False).eval()
    x = torch.rand(1, 3, 192, 128)
    with torch.no_grad():
        out = net(x)
    assert out["road_logits"].shape == (1, 3, 192, 128)
    assert out["line_logits"].shape == (1, 2, 192, 128)
    assert out["subclass_logits"].shape == (1, 7, 192, 128)


def test_collinear_dashed_segments_merge_into_single_lane_curve():
    """验证共线虚线段拓扑串联：同一车道边界的 3 段白虚线自动合并为 1 条连续折线，相邻平行虚线保持独立。"""
    h, w = 260, 220
    line_mask = np.zeros((h, w), dtype=bool)
    sub_map = np.zeros((h, w), dtype=np.uint8)
    prob = np.zeros((h, w), dtype=np.float32)

    # 车道线 1 (x=65)：3 段断开的白虚线 (dashed_white = 2)
    for y0, y1 in ((210, 245), (150, 185), (90, 125)):
        line_mask[y0:y1, 64:67] = True
        sub_map[y0:y1, 64:67] = 2
        prob[y0:y1, 64:67] = 0.90

    # 平行相邻车道线 2 (x=155)：2 段白虚线 -> 不可与 x=65 错误串接！
    for y0, y1 in ((200, 240), (135, 175)):
        line_mask[y0:y1, 154:157] = True
        sub_map[y0:y1, 154:157] = 2
        prob[y0:y1, 154:157] = 0.88

    unmerged = extract_marking_instances(line_mask, sub_map, prob, min_pixels=12, min_span_px=12.0, group_dashed=False)
    merged = extract_marking_instances(line_mask, sub_map, prob, min_pixels=12, min_span_px=12.0, group_dashed=True)
    assert len(unmerged) == 5
    assert len(merged) == 2
    assert all(inst.style == "dashed" and inst.is_lane_boundary for inst in merged)
    assert merged[0].arc_length_px > 140.0


def test_distillation_loss_and_hydranet_semantic_head(tmp_path: Path):
    """验证师生跨模态蒸馏损失梯度正常，且 CQRoadSemanticHead 无缝嵌入 BeamNG HydraNet。"""
    from beamng_autopilot.vision.hydra import FrameContext, HydraNet

    student = CQRoadNet(backbone="resnet18", fpn_channels=32, pretrained=False)
    teacher = CQRoadNet(backbone="resnet18", fpn_channels=32, pretrained=False).eval()
    kd_fn = DistillationRoadLoss(alpha_kd=0.45, temperature=2.0)

    x = torch.rand(2, 3, 64, 64)
    s_out = student(x)
    with torch.no_grad():
        t_out = teacher(x)
    targets = {
        "road": torch.full((2, 64, 64), IGNORE_INDEX, dtype=torch.long),
        "line": torch.randint(0, 2, (2, 64, 64), dtype=torch.long),
        "subclass": torch.randint(0, 7, (2, 64, 64), dtype=torch.long),
        "qual_mask": torch.tensor([[False, True, True], [False, True, True]]),
    }
    loss, m = kd_fn(s_out, t_out, targets)
    assert m["kd"] >= 0.0 and not torch.isnan(loss)
    loss.backward()
    # 即使 targets 的 road 未标，教师软蒸馏依然为 student.road_head 提供有效非零学习梯度！
    assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in student.road_head.parameters())

    ckpt_p = tmp_path / "hydra_cq.pt"
    cfg = RoadPerceptionConfig(backbone="resnet18", fpn_channels=32, infer_long_side=128, use_half=False)
    torch.save({"backbone": "resnet18", "fpn_channels": 32, "config": cfg.to_dict(), "state_dict": student.state_dict()}, ckpt_p)

    hydra = HydraNet()
    hydra.add(CQRoadSemanticHead(ckpt_p, device="cpu"))
    ctx = FrameContext(
        frame_rgb=np.full((120, 160, 3), 100, dtype=np.uint8),
        cam=default_camera(160, 120),
        pos=np.array([0.0, 0.0, 0.17]),
        heading=0.0,
    )
    res = hydra.run(ctx)
    assert "semantic" in res and "semantic" not in hydra.errors
    assert res["semantic"].masks["road"].shape == (120, 160)
    assert "markings" in res["semantic"].meta

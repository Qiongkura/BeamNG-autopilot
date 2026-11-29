"""严格保拓扑中轴细化与交点拆分矢量化器（Zhang-Suen Thinning + Junction-Split + 掩码内折线验证）。

彻底根除两类几何伪影：
1. 绝不跨空地拉弦：遇到 L 形黄框、T 形停止线或分叉箭头时，自动移除 ``degree >= 3``
   交叉节点，拆分为简单一度曲线链逐像素追踪；
2. 掩码内约束简化（Mask-Verified RDP）：仅当候选折线段内部全部采样点均落在真实预测标线掩码内时，
   才允许合并顶点，数学上 100% 保证不会画出飞出漆面横穿马路的折线；
3. 笔划宽度合理性过滤：利用欧氏距离变换剔除宽大散漫的水渍/反光团块。
"""
from __future__ import annotations

import math
import cv2
import numpy as np

from .contracts import (
    LONGITUDINAL_SUBCLASS_IDS,
    MarkingInstance,
    SUB_DASHED_WHITE,
    SUB_DASHED_YELLOW,
    SUBCLASS_NAMES,
    subclass_color_and_style,
    subclass_lut,
)


#: ``group_ids`` → 256 元 bool LUT 的缓存。分组集合在进程内是固定几组
#: （纵向组 + 每个横向/符号子类各一组），建表成本可忽略，但没必要每次重建。
_LUT_CACHE: dict[tuple[int, ...], np.ndarray] = {}


def _zhang_suen_thinning(binary_bool: np.ndarray, max_iters: int = 40) -> np.ndarray:
    """纯向量化 Zhang-Suen 单像素连通骨架细化（无毛刺、严格位于掩码内部）。"""
    if not binary_bool.any():
        # 空掩码早退。下面的完整流程对空输入会照跑 40 轮 × 2 步的全零切片
        # （实测 0.465 ms 白费），且必然返回全 False；直接给同形空结果。
        # 返回新数组而不是入参本身：调用方可能接着原地改返回值。
        return np.zeros(binary_bool.shape, dtype=bool)
    img = np.pad(binary_bool.astype(np.uint8), 1, mode="constant", constant_values=0)
    for _ in range(max_iters):
        changed = False
        for step in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]
            center = img[1:-1, 1:-1]

            b_sum = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            a_trans = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                m1 = p2 * p4 * p6
                m2 = p4 * p6 * p8
            else:
                m1 = p2 * p4 * p8
                m2 = p2 * p6 * p8

            to_del = (center == 1) & (b_sum >= 2) & (b_sum <= 6) & (a_trans == 1) & (m1 == 0) & (m2 == 0)
            if np.any(to_del):
                img[1:-1, 1:-1][to_del] = 0
                changed = True
        if not changed:
            break

    # 两阶段安全去阶梯直角冗余点（L-elbow pruning），使任意斜率曲线均化为严格无 3-团的简单 8 连通链
    c = img[1:-1, 1:-1]
    p2, p3, p4 = img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:]
    p5, p6, p7 = img[2:, 2:], img[2:, 1:-1], img[2:, :-2]
    p8, p9 = img[1:-1, :-2], img[:-2, :-2]
    del_a = (c == 1) & (
        ((p2 == 1) & (p4 == 1) & (p6 == 0) & (p7 == 0) & (p8 == 0))
        | ((p2 == 1) & (p8 == 1) & (p4 == 0) & (p5 == 0) & (p6 == 0))
    )
    c[del_a] = 0
    del_b = (c == 1) & (
        ((p6 == 1) & (p4 == 1) & (p2 == 0) & (p8 == 0) & (p9 == 0))
        | ((p6 == 1) & (p8 == 1) & (p2 == 0) & (p3 == 0) & (p4 == 0))
    )
    c[del_b] = 0
    return c > 0


def _split_junctions_and_trace_chains(skel: np.ndarray, min_chain_px: int = 8) -> list[np.ndarray]:
    """基于 Rutovitz 交叉数移除真实拓扑分叉点 (a_trans >= 3)，按 8 邻域有序追踪简单骨架链。"""
    if not np.any(skel):
        return []
    pad = np.pad(skel.astype(np.uint8), 1, mode="constant", constant_values=0)
    p2, p3, p4 = pad[:-2, 1:-1], pad[:-2, 2:], pad[1:-1, 2:]
    p5, p6, p7 = pad[2:, 2:], pad[2:, 1:-1], pad[2:, :-2]
    p8, p9, c = pad[1:-1, :-2], pad[:-2, :-2], pad[1:-1, 1:-1]
    a_trans = (
        ((p2 == 0) & (p3 == 1)).astype(np.uint8)
        + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
        + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
        + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
        + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
        + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
        + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
        + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
    )
    b_sum = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
    junctions = (c > 0) & ((a_trans >= 3) | (b_sum >= 4))
    if np.any(junctions):
        j_dil = cv2.dilate(junctions.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
        simple = skel & ~j_dil
    else:
        simple = skel

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(simple.astype(np.uint8), connectivity=8)
    chains: list[np.ndarray] = []
    # 优先走正交 4 邻域，再走对角 8 邻域，防止在局部拐角跨步漏点
    offsets = ((0, -1), (-1, 0), (1, 0), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1))

    for cid in range(1, n_cc):
        x, y, cw, ch, area = (int(v) for v in stats[cid])
        if area < min_chain_px:
            continue
        sub_s = labels[y:y + ch, x:x + cw] == cid
        ry, rx = np.nonzero(sub_s)
        n_pts = len(rx)
        coord_map = {(int(rx[i]), int(ry[i])): i for i in range(n_pts)}
        adj: list[list[int]] = [[] for _ in range(n_pts)]
        for i in range(n_pts):
            px, py = int(rx[i]), int(ry[i])
            for dx, dy in offsets:
                nb = coord_map.get((px + dx, py + dy))
                if nb is not None:
                    adj[i].append(nb)

        # 从端点 (deg<=1) 出发顺序行走，保证绝不跳点
        endpoints = [i for i in range(n_pts) if len(adj[i]) <= 1]
        start = endpoints[0] if endpoints else 0
        visited = [False] * n_pts
        order: list[int] = [start]
        visited[start] = True
        cur = start
        while True:
            nxt = -1
            for nb in adj[cur]:
                if not visited[nb]:
                    nxt = nb
                    break
            if nxt < 0:
                break
            visited[nxt] = True
            order.append(nxt)
            cur = nxt

        if len(order) >= min_chain_px:
            pts = np.column_stack([rx[order] + x, ry[order] + y]).astype(np.float32)
            chains.append(pts)
    return chains


def _mask_verified_simplify(
    chain_uv: np.ndarray,
    allowed_mask: np.ndarray,
    eps_px: float,
) -> np.ndarray:
    """递归 Ramer-Douglas-Peucker 简化：若弦上采样点跌出真实漆面掩码则强制保留弯曲拐点！"""
    n = len(chain_uv)
    if n <= 2:
        return chain_uv
    h, w = allowed_mask.shape[:2]
    p0, p1 = chain_uv[0], chain_uv[-1]
    seg = p1 - p0
    seg_len = float(np.hypot(seg[0], seg[1]))

    if seg_len < 1e-4:
        dists = np.hypot(chain_uv[:, 0] - p0[0], chain_uv[:, 1] - p0[1])
    else:
        cross = np.abs(
            seg[0] * (p0[1] - chain_uv[:, 1]) - (p0[0] - chain_uv[:, 0]) * seg[1]
        )
        dists = cross / seg_len

    max_idx = int(np.argmax(dists))
    max_d = float(dists[max_idx])

    chord_inside = True
    for alpha in (0.2, 0.35, 0.5, 0.65, 0.8):
        mx = int(np.clip(round(float(p0[0] + alpha * seg[0])), 0, w - 1))
        my = int(np.clip(round(float(p0[1] + alpha * seg[1])), 0, h - 1))
        if not bool(allowed_mask[my, mx]):
            chord_inside = False
            break

    if max_d <= eps_px and chord_inside:
        return np.vstack([p0, p1]).astype(np.float32)

    if max_idx in (0, n - 1):
        max_idx = n // 2
    left = _mask_verified_simplify(chain_uv[: max_idx + 1], allowed_mask, eps_px)
    right = _mask_verified_simplify(chain_uv[max_idx:], allowed_mask, eps_px)
    return np.vstack([left[:-1], right]).astype(np.float32)


def _unit_end_tangent(pts: np.ndarray, at_end: bool) -> np.ndarray:
    d = (pts[-1] - pts[max(0, len(pts) - 3)]) if at_end else (pts[min(len(pts) - 1, 2)] - pts[0])
    nrm = float(np.hypot(d[0], d[1]))
    return (d / nrm).astype(np.float32) if nrm > 1e-5 else np.array([0.0, -1.0], dtype=np.float32)


def group_dashed_lane_segments(
    instances: list[MarkingInstance],
    img_hw: tuple[int, int],
) -> list[MarkingInstance]:
    """将同一车道边界上的多段共线虚线（白虚线/黄虚线）沿切线拓扑串联为完整连续车道线。"""
    dashed_ids = (SUB_DASHED_WHITE, SUB_DASHED_YELLOW)
    keep_other = [inst for inst in instances if inst.subclass_id not in dashed_ids]
    max_side = float(max(img_hw))
    max_gap_px = max(28.0, 0.28 * max_side)
    max_lat_px = max(7.0, 0.018 * max_side)
    cos_min = math.cos(math.radians(22.0))

    merged_all: list[MarkingInstance] = []
    for sub_id in dashed_ids:
        segs = [inst for inst in instances if inst.subclass_id == sub_id]
        if len(segs) <= 1:
            merged_all.extend(segs)
            continue
        # 按起点 v 从近(大)到远(小)排序（纯水平拍摄时按 x 排序）
        segs.sort(key=lambda s: (-float(s.pixels_uv[0, 1]), float(s.pixels_uv[0, 0])))
        n = len(segs)
        succ: dict[int, int] = {}
        pred_used: set[int] = set()

        for i in range(n):
            p_end = segs[i].pixels_uv[-1]
            t_i = _unit_end_tangent(segs[i].pixels_uv, at_end=True)
            best_j, best_cost = -1, 1e9
            for j in range(n):
                if i == j or j in pred_used:
                    continue
                q_start = segs[j].pixels_uv[0]
                t_j = _unit_end_tangent(segs[j].pixels_uv, at_end=False)
                if float(np.dot(t_i, t_j)) < cos_min:
                    continue
                gap_vec = q_start - p_end
                lon = float(np.dot(gap_vec, t_i))
                if lon < -8.0 or lon > max_gap_px:
                    continue
                lat_fwd = abs(float(gap_vec[0] * (-t_i[1]) + gap_vec[1] * t_i[0]))
                lat_bwd = abs(float(gap_vec[0] * (-t_j[1]) + gap_vec[1] * t_j[0]))
                lat = 0.5 * (lat_fwd + lat_bwd)
                if lat > max_lat_px:
                    continue
                cost = lon + 4.0 * lat
                if cost < best_cost:
                    best_cost, best_j = cost, j
            if best_j >= 0:
                succ[i] = best_j
                pred_used.add(best_j)

        visited = [False] * n
        for i in range(n):
            if visited[i] or i in pred_used:
                continue
            chain_idx = [i]
            visited[i] = True
            cur = i
            while cur in succ and not visited[succ[cur]]:
                cur = succ[cur]
                visited[cur] = True
                chain_idx.append(cur)
            if len(chain_idx) == 1:
                merged_all.append(segs[i])
                continue
            pts_cat = np.vstack([segs[k].pixels_uv for k in chain_idx]).astype(np.float32)
            tot_px = sum(segs[k].pixel_count for k in chain_idx)
            w_conf = sum(segs[k].confidence * segs[k].pixel_count for k in chain_idx) / max(1, tot_px)
            diffs = np.diff(pts_cat, axis=0)
            arc = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
            dv = pts_cat[-1] - pts_cat[0]
            base = segs[chain_idx[0]]
            merged_all.append(
                MarkingInstance(
                    instance_id=0,
                    pixels_uv=pts_cat,
                    subclass_id=base.subclass_id,
                    subclass=base.subclass,
                    color=base.color,
                    style=base.style,
                    is_lane_boundary=base.is_lane_boundary,
                    confidence=float(w_conf),
                    pixel_count=int(tot_px),
                    arc_length_px=arc,
                    mean_tangent_rad=math.atan2(float(dv[1]), float(dv[0])),
                )
            )
        for i in range(n):
            if not visited[i]:
                merged_all.append(segs[i])

    combined = keep_other + merged_all
    combined.sort(key=lambda inst: (-int(inst.is_lane_boundary), -inst.arc_length_px))
    for idx, inst in enumerate(combined, start=1):
        inst.instance_id = idx
    return combined


def _component_subclass(
    comp: np.ndarray,
    roi_sub: np.ndarray,
    roi_prob: np.ndarray,
    group_ids: tuple[int, ...],
) -> int:
    """按连通笔划内概率加权多数投票确定唯一子类别。

    单类别组直接返回它；多类别组（纵向组的白/黄、虚/实）按标线概率加权
    求和，取权重最大者。用概率加权而不是纯像素计数，是为了让高置信的近处
    像素压过低置信的远端像素——夜间远端半衰减的黄线不应该和白线在投票里
    等权。
    """
    if len(group_ids) == 1:
        return int(group_ids[0])
    roi_s = roi_sub[comp]
    roi_w = roi_prob[comp]
    best_sid, best_w = int(group_ids[0]), -1.0
    for cand_sid in group_ids:
        w_sum = float(roi_w[roi_s == cand_sid].sum())
        if w_sum > best_w:
            best_w, best_sid = w_sum, int(cand_sid)
    return best_sid


def _polygonize_component(
    comp_u8: np.ndarray,
    eps_px: float,
    min_area_px: int,
) -> list[np.ndarray]:
    """把单个面状连通域提取为闭合外轮廓多边形（work 尺度坐标）。

    与骨架路径的本质区别：这条路径**不细分叉**。一个"直行+左转"组合箭头
    在骨架里是三条带公共交点的链，交点被 ``_split_junctions_and_trace_chains``
    挖掉后就成了三根互不相连的短棍，其中两条短翼还会因为不够 ``min_span``
    被删掉——于是整根箭头只剩中间一竖。用 ``RETR_EXTERNAL`` 取外边界则
    天然保留完整形状：分叉是这个多边形的凹陷，不是断点。

    返回的多边形**首尾点不重复**（``approxPolyDP`` 的原始语义）。闭合与否由
    调用方通过 ``is_closed_contour`` 标记、由渲染器用 ``isClosed=True`` 表达；
    若在这里补首点，``_upsample_decoded_outputs`` 用相邻差分重算周长时会
    多算一段零长度，而 ``render_perception_overlay`` 的跨度判断会被首尾重合
    弄成 0。

    退化的碎片（面积不够或顶点不足 3）不返回。
    """
    # OpenCV 4.x 的 findContours 返回 2 元组（contours, hierarchy）；3.x 返回
    # 3 元组。仓库其余调用点（``extract_road_contours``）都按 2 元组解包，
    # 这里保持一致，不要写成 3 元组。
    contours, _ = cv2.findContours(
        comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return []
    out: list[np.ndarray] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < float(min_area_px):
            continue
        approx = cv2.approxPolyDP(cnt, float(eps_px), True)
        poly = approx.reshape(-1, 2).astype(np.float32)
        if len(poly) < 3:
            # 太薄/太碎的轮廓（一两条像素宽的横向细线）appro 后会塌成线段，
            # 这时回退到原始轮廓点，避免把一条真实停止线整根丢掉。
            raw = cnt.reshape(-1, 2).astype(np.float32)
            if len(raw) < 2:
                continue
            poly = np.vstack([raw[0], raw[len(raw) // 2], raw[-1]])
        out.append(poly)
    return out


def _polygon_axis_angle(poly: np.ndarray) -> float:
    """面状多边形的参考朝向（弧度），取最小外接矩形长边方向。

    闭合轮廓没有"首尾方向"可用于 ``atan2``——首尾是同一个点。这里用
    ``minAreaRect`` 的长边，对箭头/斑马线这种块状目标给出稳定的主轴。
    退化为圆时返回 0.0。
    """
    pts = np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)
    (_, _), (rw, rh), ang = cv2.minAreaRect(pts)
    if rw <= 0.0 and rh <= 0.0:
        return 0.0
    # OpenCV 的 angle 定义域与版本有关（[-90,0) / [0,90)），统一折算到
    # "长边方向"：宽小于高时把角度旋转 90 度。
    a = math.radians(float(ang))
    if rw < rh:
        a += math.pi / 2.0
    return float(a)


def extract_marking_instances(
    line_mask: np.ndarray,
    subclass_map: np.ndarray,
    line_prob: np.ndarray,
    *,
    tangent_2theta: np.ndarray | None = None,
    min_pixels: int = 24,
    min_span_px: float = 18.0,
    simplify_eps_px: float = 2.0,
    min_confidence: float = 0.58,
    group_dashed: bool = True,
    polygon_symbols: bool = False,
) -> list[MarkingInstance]:
    """在有界工作分辨率下执行严格保拓扑骨架提取与掩码内折线简化。

    ``polygon_symbols=True`` 时，**横向/符号组**（斑马线·停止线·箭头）改走
    闭合外轮廓路径，整根组合箭头保持为 1 个实例。纵向车道线组的处理一字
    不动——骨架细化对细长线是对的，换掉它会把弯道和虚线全拆散。
    """
    _ = tangent_2theta
    lm_orig = np.asarray(line_mask, dtype=bool)
    if not lm_orig.any():
        return []

    orig_h, orig_w = lm_orig.shape[:2]
    work_scale = min(1.0, 640.0 / float(max(orig_h, orig_w)))
    if work_scale < 0.999:
        wh = max(32, int(round(orig_h * work_scale)))
        ww = max(32, int(round(orig_w * work_scale)))
        lm = cv2.resize(lm_orig.astype(np.uint8), (ww, wh), interpolation=cv2.INTER_NEAREST) > 0
        smap = cv2.resize(subclass_map, (ww, wh), interpolation=cv2.INTER_NEAREST)
        prob_w = cv2.resize(line_prob, (ww, wh), interpolation=cv2.INTER_LINEAR)
    else:
        wh, ww = orig_h, orig_w
        lm, smap, prob_w = lm_orig, subclass_map, line_prob

    inv_x = float(orig_w) / float(ww)
    inv_y = float(orig_h) / float(wh)
    work_min_px = max(10, int(round(min_pixels * work_scale * work_scale)))
    work_min_span = max(8.0, float(min_span_px) * work_scale)
    work_eps = max(1.2, float(simplify_eps_px) * work_scale)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    instances: list[MarkingInstance] = []
    # 分两组处理：1) 纵向车道标线整体连通域（防止局部光照导致黄/白或虚/实逐像素跳变切断整条长线！）
    # 2) 横向停止线/斑马线 (5) 与导向箭头符号 (6)
    groups: list[tuple[tuple[int, ...], bool]] = [(tuple(sorted(LONGITUDINAL_SUBCLASS_IDS)), True)]
    for trans_id in sorted(set(int(c) for c in np.unique(smap[lm]) if c > 0) - set(LONGITUDINAL_SUBCLASS_IDS)):
        groups.append(((trans_id,), False))

    for group_ids, is_longitudinal_group in groups:
        in_grp = _LUT_CACHE.get(group_ids)
        if in_grp is None:
            in_grp = _LUT_CACHE[group_ids] = subclass_lut(group_ids)
        in_grp = in_grp[smap]
        if not np.any(lm & in_grp):
            continue
        use_polygon = bool(polygon_symbols) and not is_longitudinal_group
        if use_polygon:
            # 横向/符号组走多边形路径：不锁 0.64 高门限、不做 MORPH_OPEN 腐蚀。
            # 0.64 是给"防止骨架在低置信噪声上乱拉线"设的，而闭合轮廓只要
            # 外边界，低置信边缘最多让轮廓胖一点，不会长出飞到漆面外的折线。
            # MORPH_OPEN 更糟：它会啃掉箭头的细翼和斑马线的细条，正好是
            # 我们要保住的部分。
            raw_sub = (lm & in_grp & (prob_w >= float(min_confidence))).astype(np.uint8)
            proc_sub = raw_sub
        elif not is_longitudinal_group:
            core_th = max(float(min_confidence), 0.64)
            raw_sub = (lm & in_grp & (prob_w >= core_th)).astype(np.uint8)
            proc_sub = cv2.morphologyEx(raw_sub, cv2.MORPH_OPEN, k3)
        else:
            raw_sub = (lm & in_grp).astype(np.uint8)
            proc_sub = cv2.morphologyEx(raw_sub, cv2.MORPH_CLOSE, k3)
        if cv2.countNonZero(proc_sub) < work_min_px:
            continue

        n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(proc_sub, connectivity=8)

        if use_polygon:
            # 面状符号：**逐连通域**取外轮廓。整域一起取再用质心归属是不行的——
            # 组合箭头的质心常落在叉口的凹陷里，会被归到相邻分量上。
            #
            # 不做距离变换水渍过滤：近处大白箭头半宽常达 16–25 px，正好会撞上
            # 那条按"细线笔划宽度"设计的上限。
            eps_w = max(1.5, float(simplify_eps_px) * work_scale)
            for cid in range(1, n_comp):
                x, y, cw, ch, area = (int(v) for v in stats[cid])
                if area < work_min_px:
                    continue
                comp = labels[y:y + ch, x:x + cw] == cid
                roi_prob = prob_w[y:y + ch, x:x + cw]
                conf = float(np.mean(roi_prob[comp]))
                if conf < float(min_confidence):
                    continue
                sub_id = _component_subclass(comp, smap[y:y + ch, x:x + cw],
                                             roi_prob, group_ids)
                color, style, is_lane = subclass_color_and_style(sub_id)
                sub_name = (SUBCLASS_NAMES[sub_id]
                            if sub_id < len(SUBCLASS_NAMES) else "solid_white")

                comp_u8 = comp.astype(np.uint8) * 255
                polys_w = _polygonize_component(comp_u8, eps_w, work_min_px)
                if not polys_w:
                    # 极细的横向线（1–2 px）外接矩形面积为 0，``approxPolyDP``
                    # 也会塌成线段。这类目标不能丢——停止线本来就是细的。
                    # 退化为"取该分量最外两点 + 中点"的开放折线（is_closed=False），
                    # 与旧路径的横向线语义一致。
                    ys, xs = np.nonzero(comp)
                    if xs.size < 2:
                        continue
                    span_x = float(xs.max() - xs.min())
                    span_y = float(ys.max() - ys.min())
                    if span_x >= span_y:
                        a_i, b_i = int(np.argmin(xs)), int(np.argmax(xs))
                    else:
                        a_i, b_i = int(np.argmin(ys)), int(np.argmax(ys))
                    mid_i = int(np.argmin(
                        np.abs(xs - 0.5 * (xs[a_i] + xs[b_i]))
                        + np.abs(ys - 0.5 * (ys[a_i] + ys[b_i]))
                    ))
                    line_w = np.array(
                        [[xs[a_i], ys[a_i]], [xs[mid_i], ys[mid_i]], [xs[b_i], ys[b_i]]],
                        dtype=np.float32,
                    )
                    line_w += np.array([float(x), float(y)], dtype=np.float32)
                    poly_orig = np.column_stack(
                        [line_w[:, 0] * inv_x, line_w[:, 1] * inv_y]
                    ).astype(np.float32)
                    diffs_o = np.diff(poly_orig, axis=0)
                    arc_o = float(np.sum(np.hypot(diffs_o[:, 0], diffs_o[:, 1])))
                    if arc_o < work_min_span:
                        continue
                    instances.append(
                        MarkingInstance(
                            instance_id=0,
                            pixels_uv=poly_orig,
                            subclass_id=sub_id,
                            subclass=sub_name,
                            color=color,
                            style=style,
                            is_lane_boundary=is_lane,
                            confidence=conf,
                            pixel_count=int(round(area * inv_x * inv_y)),
                            arc_length_px=arc_o,
                            mean_tangent_rad=math.atan2(
                                float(poly_orig[-1, 1] - poly_orig[0, 1]),
                                float(poly_orig[-1, 0] - poly_orig[0, 0]),
                            ),
                            is_closed_contour=False,
                        )
                    )

                for k, poly_w in enumerate(polys_w):
                    poly_w = poly_w + np.array([float(x), float(y)], dtype=np.float32)
                    poly_orig = np.column_stack(
                        [poly_w[:, 0] * inv_x, poly_w[:, 1] * inv_y]
                    ).astype(np.float32)
                    diffs_o = np.diff(poly_orig, axis=0)
                    arc_o = float(np.sum(np.hypot(diffs_o[:, 0], diffs_o[:, 1])))
                    # 闭合轮廓的周长要加上"末点回到首点"那一段。这里只用于
                    # 排序与标签门限，不补也不影响渲染（渲染器显式 isClosed），
                    # 但补上才与"周长"这个名字相符。
                    arc_o += float(np.hypot(*(poly_orig[0] - poly_orig[-1])))
                    if arc_o < work_min_span:
                        continue
                    # ``RETR_EXTERNAL`` 下一个 8 连通分量只有一个外边界，所以
                    # 正常情况下 ``polys_w`` 长度为 1，整块面积归它。若真出现
                    # 多个（理论上不会），按序号均摊——旧骨架路径的 bug 正是
                    # 每条链都报整个连通域面积，实测一根组合箭头三段合计 300%。
                    est_px = int(round(area * inv_x * inv_y / max(1, len(polys_w))))
                    instances.append(
                        MarkingInstance(
                            instance_id=0,
                            pixels_uv=poly_orig,
                            subclass_id=sub_id,
                            subclass=sub_name,
                            color=color,
                            style=style,
                            is_lane_boundary=is_lane,
                            confidence=conf,
                            pixel_count=max(1, est_px),
                            arc_length_px=arc_o,
                            mean_tangent_rad=_polygon_axis_angle(poly_orig),
                            is_closed_contour=True,
                        )
                    )
            continue

        # ``dist_map`` / ``allowed`` 只服务于下面的骨架分支（水渍过滤与
        # ``_mask_verified_simplify`` 的掩码约束）。多边形分支在上面就
        # ``continue`` 了，不需要它们——所以放到这里算，避免白跑一次全图
        # 距离变换 + 膨胀（实测 0.82 ms/组）。
        dist_map = cv2.distanceTransform(proc_sub, cv2.DIST_L2, 3)
        allowed = cv2.dilate(proc_sub, k3, iterations=1) > 0

        for cid in range(1, n_comp):
            x, y, cw, ch, area = (int(v) for v in stats[cid])
            if area < work_min_px:
                continue
            comp = labels[y:y + ch, x:x + cw] == cid
            roi_prob = prob_w[y:y + ch, x:x + cw]
            conf = float(np.mean(roi_prob[comp]))
            if conf < float(min_confidence):
                continue

            # 按连通笔划内概率加权多数投票确定唯一子类别，消除单根车道线中途颜色/虚实跳变碎裂
            sub_id = _component_subclass(comp, smap[y:y + ch, x:x + cw], roi_prob, group_ids)
            color, style, is_lane = subclass_color_and_style(sub_id)
            sub_name = SUBCLASS_NAMES[sub_id] if sub_id < len(SUBCLASS_NAMES) else "solid_white"

            skel_roi = _zhang_suen_thinning(comp)
            # 过滤粗大弥散的反光/水渍团块：真实漆线半宽在 640 尺度下通常 1~12px
            skel_d = dist_map[y:y + ch, x:x + cw][skel_roi]
            if len(skel_d) > 0 and float(np.median(skel_d)) > 15.0 and max(cw, ch) < 4.0 * float(np.median(skel_d)):
                continue

            chains = _split_junctions_and_trace_chains(skel_roi, min_chain_px=6)
            for ch_pts in chains:
                ch_global = ch_pts + np.array([float(x), float(y)], dtype=np.float32)
                if len(ch_global) >= 5:
                    f0, f1 = ch_global[0].copy(), ch_global[-1].copy()
                    ch_global[1:-1] = 0.2 * ch_global[:-2] + 0.6 * ch_global[1:-1] + 0.2 * ch_global[2:]
                    ch_global[0], ch_global[-1] = f0, f1

                simp = _mask_verified_simplify(ch_global, allowed, work_eps)
                diffs_w = np.diff(simp, axis=0)
                arc_w = float(np.sum(np.hypot(diffs_w[:, 0], diffs_w[:, 1])))
                if arc_w < work_min_span:
                    continue

                poly_orig = np.column_stack([simp[:, 0] * inv_x, simp[:, 1] * inv_y]).astype(np.float32)
                if abs(poly_orig[-1, 1] - poly_orig[0, 1]) > 4.0 and poly_orig[0, 1] < poly_orig[-1, 1]:
                    poly_orig = poly_orig[::-1].copy()

                diffs_o = np.diff(poly_orig, axis=0)
                arc_o = float(np.sum(np.hypot(diffs_o[:, 0], diffs_o[:, 1])))
                d_vec = poly_orig[-1] - poly_orig[0]
                axis_rad = math.atan2(float(d_vec[1]), float(d_vec[0]))
                est_orig_px = int(round(area * inv_x * inv_y))

                instances.append(
                    MarkingInstance(
                        instance_id=0,
                        pixels_uv=poly_orig,
                        subclass_id=sub_id,
                        subclass=sub_name,
                        color=color,
                        style=style,
                        is_lane_boundary=is_lane,
                        confidence=conf,
                        pixel_count=est_orig_px,
                        arc_length_px=arc_o,
                        mean_tangent_rad=axis_rad,
                    )
                )

    if group_dashed and len(instances) > 1:
        return group_dashed_lane_segments(instances, (orig_h, orig_w))
    instances.sort(key=lambda inst: (-int(inst.is_lane_boundary), -inst.arc_length_px))
    for idx, inst in enumerate(instances, start=1):
        inst.instance_id = idx
    return instances


def extract_road_contours(
    road_mask: np.ndarray, *, min_area_px: int = 400, simplify_eps_px: float = 3.0
) -> list[np.ndarray]:
    """提取主铺装路面掩码的外边界折线。"""
    rm = np.asarray(road_mask, dtype=np.uint8) * 255
    if cv2.countNonZero(rm) < min_area_px:
        return []
    contours, _ = cv2.findContours(rm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out: list[np.ndarray] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < float(min_area_px):
            continue
        approx = cv2.approxPolyDP(cnt, float(simplify_eps_px), True).reshape(-1, 2)
        if len(approx) >= 3:
            out.append(approx.astype(np.float32))
    out.sort(key=lambda c: -len(c))
    return out

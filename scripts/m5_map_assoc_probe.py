"""T08 shadow probe: real map prior vs real perception candidates, one frame.

Reads what actually exists - the map link under the ego from
``connector.read_current_road_rule`` and the perception candidates from the
semantic line pipeline - and prints the map-assisted association beside the
perception-only score.  Nothing is written back into the stack: this is the
falsifiable shadow comparison, not a wiring.

Usage::

    .venv\\Scripts\\python.exe scripts\\m5_map_assoc_probe.py --attach \\
        --json logs/goal_20260921/map_assoc_probe.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from beamng_autopilot import config  # noqa: E402
from beamng_autopilot import geometry as G  # noqa: E402
from beamng_autopilot.connector import BeamNGConnector  # noqa: E402
from beamng_autopilot.labeling.tech_annotation import (  # noqa: E402
    prepare_annotation_sample,
)
from beamng_autopilot_tech.annotations import (  # noqa: E402
    annotation_palette,
)
from m5_marking_identity_probe import (  # noqa: E402
    candidate_label_breakdown,
)
from beamng_autopilot.lane.map_association import (  # noqa: E402
    MapLinkPrior,
    PerceptionCandidate,
    compare_arms,
)
from beamng_autopilot.runtime import build_camera_ring_provider  # noqa: E402
from beamng_autopilot.vision.hydra import FrameContext, HydraNet  # noqa: E402
from beamng_autopilot.vision.heads.semantic import SemanticHead  # noqa: E402


def _aggregate(frames_out) -> dict:
    """Counts the T08 acceptance wants: verdicts, paint confirmation, A/B.

    ``false_acceptance`` is the plan's required quantity: a candidate the
    prior kept (no hard conflict) that the ENGINE's own annotation does NOT
    confirm as paint.  ``false_rejection`` is the mirror image.  Both are
    only reported when the annotated frame was grabbed - otherwise the
    verdict counts stand alone and the paint block stays empty, because an
    unmeasured quantity must not read as zero.
    """
    agg = {"frames": len(frames_out), "n_candidates": 0, "accepted": 0,
           "hard": 0, "soft": 0, "abstain": 0, "rank_changed_frames": 0,
           "direction_sources": {}, "paint": {}}
    on_paint = on_road = off_road = measured = 0
    false_acc = false_rej = 0
    for fr in frames_out:
        agg["direction_sources"][fr["direction_source"]] = agg[
            "direction_sources"].get(fr["direction_source"], 0) + 1
        if fr["rank_changed"]:
            agg["rank_changed_frames"] += 1
        by_id = {c["cand_id"]: c for c in fr["candidates"]}
        for row in fr["rows"]:
            agg["n_candidates"] += 1
            conf = row.get("conflicts") or []
            hard = any("direction_mismatch" in str(x) for x in conf)
            soft = any("direction_loose" in str(x) for x in conf)
            if row.get("abstain"):
                agg["abstain"] += 1
            elif hard:
                agg["hard"] += 1
            elif soft:
                agg["soft"] += 1
            else:
                agg["accepted"] += 1
            cand = by_id.get(row["candidate_id"], {})
            frac = cand.get("on_line_frac")
            if frac is None:
                continue
            measured += 1
            if float(frac) >= 0.5:
                on_paint += 1
            elif float(cand.get("on_road_frac") or 0.0) >= 0.5:
                on_road += 1
            else:
                off_road += 1
            if hard and float(frac) >= 0.5:
                false_rej += 1
            if (not hard) and not row.get("abstain") and float(frac) < 0.5:
                false_acc += 1
    if measured:
        agg["paint"] = {"measured": measured, "on_paint": on_paint,
                        "on_road_only": on_road, "off_road": off_road,
                        "false_acceptance": false_acc,
                        "false_acceptance_rate": round(false_acc / measured, 4),
                        "false_rejection": false_rej}
    return agg


def _candidates_from_markings(markings, pos, heading) -> list[PerceptionCandidate]:
    """Perception candidates WITH identity (kind, side, bearing, span).

    The bearing is normalised to point AWAY from the car (forward).  The
    extractor does not guarantee a near->far point order, so an unnormalised
    ``world[-1] - world[0]`` is a coin flip in sign - measured live on two
    painted stretches: both candidates on a straight link came back as
    "179 deg" / "154 deg" direction conflicts, i.e. a convention artefact
    rather than two wrong markings.  Only the EGO heading is used here: no
    map, no lateral geometry.
    """
    out: list[PerceptionCandidate] = []
    p = np.asarray(pos, dtype=float)[:2]
    fwd = np.array([np.cos(float(heading)), np.sin(float(heading))])
    left = np.array([-np.sin(float(heading)), np.cos(float(heading))])
    for i, m in enumerate(markings or []):
        world = np.asarray(getattr(m, "world", None), dtype=float) \
            if getattr(m, "world", None) is not None else None
        if world is None or world.ndim != 2 or len(world) < 2:
            continue
        rel = world[:, :2] - p
        lateral = float(np.median(rel @ left))
        span = float(np.linalg.norm(world[-1, :2] - world[0, :2]))
        seg = world[-1, :2] - world[0, :2]
        if float(np.linalg.norm(seg)) > 1e-6 and float(seg @ fwd) < 0.0:
            seg = -seg                       # orient away from the car
        bearing = (float(np.arctan2(seg[1], seg[0]))
                   if float(np.linalg.norm(seg)) > 1e-6 else None)
        out.append(PerceptionCandidate(
            cand_id=f"mk{i}",
            side=("left" if lateral > 0.2 else
                  "right" if lateral < -0.2 else "centre"),
            kind=str(getattr(m, "kind", "") or "unknown"),
            bearing_rad=bearing, confidence=float(getattr(m, "conf", 0.5)
                                                  or 0.5),
            span_m=span, fresh=True))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="T08 shadow map-association probe")
    ap.add_argument("--runtime", choices=("auto", "steam", "tech"),
                    default="tech")
    ap.add_argument("--attach", action="store_true")
    ap.add_argument("--map", type=str, default="italy")
    ap.add_argument("--vehicle", type=str, default="etk800")
    ap.add_argument("--json", type=str, default=None)
    ap.add_argument("--frames", type=int, default=1,
                    help="place the car forward and repeat: one frame gives a ''point'', "
                         "many frames give the false-acceptance distribution T08 asks for")
    ap.add_argument("--step-m", type=float, default=1.0)
    ap.add_argument("--annotations", action="store_true",
                    help="also grab the engine's annotated frame, so every candidate "
                         "can be checked against the engine's own paint")
    ap.add_argument("--direction", choices=("tangent", "chord"), default="tangent",
                    help="grade against the LOCAL arc tangent (default) or the raw "
                         "link chord; the source used is recorded per candidate")
    ap.add_argument("--model", default=None,
                    help="segmentation checkpoint for the candidates; the "
                         "default is segmentation.default_model_path()")
    args = ap.parse_args()

    conn = BeamNGConnector(
        args.map, args.vehicle,
        port=config.runtime_port(args.runtime),
        home=config.runtime_home(args.runtime))
    try:
        conn.open(launch=not args.attach)
        try:
            conn.attach_vehicle(already_open=True)
        except Exception:
            conn.load_scenario()
        ring, mode = build_camera_ring_provider(
            conn, args.runtime, 320, 240,
            annotations=bool(args.annotations))
        pal = None
        if args.annotations:
            get_ann = getattr(conn.bng, "get_annotations", None)
            pal = annotation_palette(get_ann() if callable(get_ann) else None)
        net = None
        if ring is not None:
            net = HydraNet()
            if args.model:
                from beamng_autopilot.vision.segmentation import Segmenter
                net.add(SemanticHead(segmenter=Segmenter(
                    model_path=args.model)))
            else:
                net.add(SemanticHead())
        frames_out: list = []
        n_frames = max(1, int(args.frames))
        for k in range(n_frames):
            if k > 0 and float(args.step_m) > 0.0:
                st_prev = conn.get_state()
                hdg = float(st_prev.heading)
                p_prev = np.asarray(st_prev.pos, dtype=float)
                nx = float(p_prev[0]) + float(args.step_m) * float(np.cos(hdg))
                ny = float(p_prev[1]) + float(args.step_m) * float(np.sin(hdg))
                if not conn.safe_teleport(nx, ny,
                                          heading_deg=float(np.degrees(hdg))):
                    print(f"[map-assoc] frame {k}: placement failed; stopping")
                    break
                conn.step(8)
            st = conn.get_state()
            pos = np.asarray(st.pos, dtype=float)
            heading = float(st.heading)
            direction = np.asarray(getattr(st, "dir", (np.cos(heading),
                                                       np.sin(heading), 0.0)),
                                   dtype=float)
            prior = MapLinkPrior.from_road_rule(
                conn.read_current_road_rule(pos, direction), pos=pos)
            _use_tangent = (args.direction == "tangent")
            cands: list[PerceptionCandidate] = []
            label = None
            if net is not None:
                snap = ring.grab_ring()
                role = ("front_main" if "front_main" in snap
                        else next(iter(snap)))
                frame, cam = snap[role]
                ctx = FrameContext(frame_rgb=frame, cam=cam, pos=pos,
                                   heading=heading,
                                   ground_z=G.ego_ground_z(pos), role=role)
                out = net.run(ctx).get("semantic")
                if out is not None:
                    cands = _candidates_from_markings(
                        out.meta.get("markings", []), pos, heading)
                    if args.annotations:
                        labels = ring.grab_ring_labels()
                        if labels:
                            r2 = (role if role in labels
                                  else next(iter(labels)))
                            colour, ann = labels[r2]
                            _s, _a = prepare_annotation_sample(
                                colour, ann, width=320, height=240, palette=pal)
                            label = np.asarray(_s["label"])
                            for c, m in zip(cands, out.meta.get("markings", [])):
                                pk = np.asarray(getattr(m, "pixels", None),
                                                dtype=float)
                                if pk.ndim == 2 and len(pk) and label is not None:
                                    c.__dict__.update(
                                        candidate_label_breakdown(pk, label))
            rep = compare_arms(cands, prior,
                               use_tangent=_use_tangent)
            frames_out.append({"frame": k, "link_id": prior.link_id,
                               "direction_deg": (None if prior.direction_rad
                                                 is None else round(
                                                     np.degrees(
                                                         prior.direction_rad),
                                                     2)),
                               "tangent_deg": (None if prior.tangent_rad is None
                                               else round(np.degrees(
                                                   prior.tangent_rad), 2)),
                               "tangent_alt_deg": (
                                   None if getattr(prior, "tangent_alt_rad",
                                                   None) is None
                                   else round(np.degrees(
                                       prior.tangent_alt_rad), 2)),
                               "direction_source": (
                                   "tangent_arc" if
                                   _use_tangent else "chord"),
                               "arc_offset_m": prior.arc_offset_m,
                               "radius_m": prior.radius_m,
                               "n_candidates": len(cands),
                               "rows": rep["arm_b"],
                               "rank_changed": rep["rank_changed"],
                               "candidates": [dict(c.__dict__) for c in cands]})
        rep = (frames_out[0] if frames_out else {})
        prior = MapLinkPrior.from_road_rule(None)
        payload = {"runtime": mode,
                   "map_link": {
                       "link_id": prior.link_id,
                       "direction_deg": (None if prior.direction_rad is None
                                         else round(np.degrees(
                                             prior.direction_rad), 2)),
                       "lanes_hint": prior.lanes_hint,
                       "one_way": prior.one_way,
                       "right_hand_drive": prior.right_hand_drive,
                       "curvature_1pm": (None if prior.curvature_1pm is None
                                         else round(prior.curvature_1pm, 5))},
                   "n_candidates": len(cands),
                   "candidates": [c.__dict__ for c in cands],
                   "comparison": rep}
        payload = {"runtime": mode, "frames": frames_out}
        agg = _aggregate(frames_out)
        payload["aggregate"] = agg
        for fr in frames_out[:1] if len(frames_out) == 1 else []:
            print(f"[map-assoc] link={fr['link_id']} "
                  f"dir={fr['direction_deg']} tangent={fr['tangent_deg']} "
                  f"alt={fr['tangent_alt_deg']} src={fr['direction_source']} "
                  f"arc_s={fr['arc_offset_m']} R={fr['radius_m']}")
        print(f"[map-assoc] {agg['frames']} frame(s) | candidates "
              f"{agg['n_candidates']} | direction_source "
              f"{agg['direction_sources']}")
        print(f"[map-assoc] candidate verdicts: accepted "
              f"{agg['accepted']} / hard-conflict {agg['hard']} / "
              f"soft {agg['soft']} / abstain {agg['abstain']}")
        if agg.get("paint", {}).get("measured"):
            p = agg["paint"]
            print(f"[map-assoc] engine-paint check ({p['measured']} candidates "
                  f"measured): on_paint {p['on_paint']} / on_road_only "
                  f"{p['on_road_only']} / off_road {p['off_road']}")
            print(f"[map-assoc] FALSE ACCEPTANCE: prior accepted and NOT "
                  f"paint-confirmed = {p['false_acceptance']}"
                  f" ({p['false_acceptance_rate']}) | FALSE REJECTION: "
                  f"hard-conflicted but paint-confirmed = "
                  f"{p['false_rejection']}")
        print(f"[map-assoc] rank changed frames: {agg['rank_changed_frames']}"
              f"/{agg['frames']}")
        for row in (frames_out[0]["rows"] if frames_out else []):
            print(f"    {row['candidate_id']:6s} score={row['score']:.3f} "
                  f"hyp={row['hypothesis_id']} abstain={row['abstain']} "
                  f"conflicts={row['conflicts']}")
        print("[map-assoc] shadow only: no geometry is created, moved or "
              "authorised by this comparison")
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(
                json.dumps(payload, indent=2, ensure_ascii=False,
                           default=str), encoding="utf-8")
            print(f"[map-assoc] -> {args.json}")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Confirm line candidates against the ENGINE's own annotation (T08 prerequisite).

T08's acceptance needs candidates whose identity has been confirmed by an
independent source - "在人工/真值确认的候选身份上，减少错误关联".  The engine
renders an annotated frame from its own materials, so its line class is
independent of the perception model; this tool measures the perception's
line output against it in the IMAGE PLANE, per frame:

* precision = |perception_line AND engine_line| / |perception_line|
  (of what the model calls a line, how much the engine also calls a line);
* recall    = |AND| / |engine_line|
  (of the engine's line pixels, how much the model found);
* per-side coverage: engine line pixels left/right of the image centre,
  and how much of each side the model covers - a candidate set that only
  ever sees one side cannot support a two-sided reference.

Two limits are part of the result, not footnotes:

* the engine renders KNOWN line materials - worn or faded paint may be
  unlabelled, so low precision can mean "unlabelled", not "false";
* this is the image plane.  Per-CANDIDATE identity (which marking is the
  left boundary, which the divider) needs the camera model and a ground
  projection; the ring collector now saves the model per view, but a run
  recorded before that cannot answer the per-candidate question.

Usage::

    .venv\\Scripts\\python.exe scripts\\m5_marking_identity_probe.py \\
        --run logs/m5_seg/ident_probe_20260923/front_main \\
        --meta logs/m5_seg/ident_probe_20260923/meta.json \\
        --view front_main --json logs/goal_20260921/marking_identity.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beamng_autopilot.vision.hydra import FrameContext, HydraNet  # noqa: E402
from beamng_autopilot.vision.heads.semantic import SemanticHead  # noqa: E402
from beamng_autopilot.vision.projection import CameraModel  # noqa: E402

CLS_LINE = 2


def camera_from_meta(meta: dict, view: str):
    """CameraModel for ``view`` from a collector's ``cameras`` block."""
    cam = (meta or {}).get("cameras", {}).get(view)
    if not cam:
        return None
    try:
        return CameraModel(
            offset=np.asarray(cam["offset"], dtype=float),
            fwd_local=np.asarray(cam["fwd"], dtype=float),
            up_local=np.asarray(cam["up"], dtype=float),
            fov_deg=float(cam["fov_deg"]),
            width=int(cam["width"]),
            height=int(cam["height"]))
    except (KeyError, TypeError, ValueError):
        return None


def compare_masks(perception_line, engine_line, *, centre_col=None) -> dict:
    """Image-plane precision / recall / side coverage of a line mask.

    Returns UNKNOWN-style fields (``None``) where the comparison is not
    defined: a frame with no engine line pixels has no recall to report,
    and reporting 1.0 there would be the classic "no data reads as pass".
    """
    perc = np.asarray(perception_line, dtype=bool)
    eng = np.asarray(engine_line, dtype=bool)
    if perc.shape != eng.shape:
        return {"reason": f"shape mismatch {perc.shape} vs {eng.shape}"}
    n_perc = int(perc.sum())
    n_eng = int(eng.sum())
    inter = int((perc & eng).sum())
    out = {"n_perception_px": n_perc, "n_engine_px": n_eng, "n_intersection": inter,
           "precision": (None if n_perc == 0 else round(inter / n_perc, 4)),
           "recall": (None if n_eng == 0 else round(inter / n_eng, 4)),
           "iou": (None if (n_perc + n_eng - inter) == 0 else
                   round(inter / (n_perc + n_eng - inter), 4))}
    if centre_col is None:
        centre_col = perc.shape[1] // 2
    c = int(centre_col)
    for side, sl in (("left", slice(0, c)), ("right", slice(c, None))):
        e = int(eng[:, sl].sum())
        p = int(perc[:, sl].sum())
        i = int((perc[:, sl] & eng[:, sl]).sum())
        out[f"engine_px_{side}"] = e
        out[f"perception_px_{side}"] = p
        out[f"recall_{side}"] = (None if e == 0 else round(i / e, 4))
    out["engine_sides"] = int(out["engine_px_left"] > 0) + int(
        out["engine_px_right"] > 0)
    out["perception_sides"] = int(out["perception_px_left"] > 0) + int(
        out["perception_px_right"] > 0)
    return out


def probe(run_dir: Path, meta: dict | None = None, *, view: str = "front_main",
          limit: int | None = None, model_path: str | None = None) -> dict:
    fs = sorted(run_dir.glob("frame_*.npz"))
    if not fs:
        return {"reason": f"no frame_*.npz in {run_dir}"}
    if limit:
        fs = fs[:int(limit)]
    cam = camera_from_meta(meta or {}, view)
    net = HydraNet()
    if model_path:
        # the checkpoint is chosen on the SEGMENTER, not on the head: the
        # head is the pipeline, the segmenter owns the weights
        from beamng_autopilot.vision.segmentation import Segmenter
        net.add(SemanticHead(segmenter=Segmenter(model_path=model_path)))
    else:
        net.add(SemanticHead())
    rows = []
    for i, f in enumerate(fs):
        z = np.load(f)
        colour = np.asarray(z["colour"])
        if "label" not in z.files:
            return {"reason": f"{f.name}: no label array (not a labelled run)"}
        label = np.asarray(z["label"])
        ctx = FrameContext(frame_rgb=colour, cam=cam, pos=np.zeros(3),
                           heading=0.0, ground_z=0.0, role=view)
        out = net.run(ctx).get("semantic")
        line_mask = None
        if out is not None and "line" in out.masks:
            line_mask = np.asarray(out.masks["line"], dtype=bool)
        if line_mask is None:
            rows.append({"frame": i, "reason": "no line mask from the head"})
            continue
        stats = compare_masks(line_mask, label == CLS_LINE)
        stats["frame"] = i
        rows.append(stats)
    def p50(key):
        vals = [r[key] for r in rows
                if isinstance(r.get(key), (int, float)) and r[key] is not None]
        return None if not vals else round(float(np.median(vals)), 4)
    n_engine_seen = sum(1 for r in rows if (r.get("n_engine_px") or 0) > 0)
    summary = {
        "frames": len(rows),
        "frames_with_engine_line": n_engine_seen,
        "precision_p50": p50("precision"),
        "recall_p50": p50("recall"),
        "iou_p50": p50("iou"),
        "recall_left_p50": p50("recall_left"),
        "recall_right_p50": p50("recall_right"),
        "frames_both_engine_sides": sum(1 for r in rows
                                        if r.get("engine_sides") == 2),
        "frames_both_perception_sides": sum(1 for r in rows
                                            if r.get("perception_sides") == 2),
        "camera_model_used": cam is not None,
        "limits": [
            "Engine labels render KNOWN line materials: worn/faded paint may "
            "be unlabelled, so low precision can mean 'unlabelled'.",
            "Image plane only; per-candidate identity needs the camera model "
            "plus a ground projection (available only for runs that saved it).",
        ],
    }
    summary["model"] = str(model_path) if model_path else "default_model_path"
    return {"run": str(run_dir), "view": view, "summary": summary,
            "rows": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run dir with frame_*.npz")
    ap.add_argument("--meta", default=None, help="collector meta.json")
    ap.add_argument("--view", default="front_main")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=None,
                    help="segmentation checkpoint (default: "
                         "segmentation.default_model_path())")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    meta = None
    if args.meta:
        mp = Path(args.meta)
        if not mp.is_file():
            print(f"[ident] no meta at {mp}; the camera model is unavailable, "
                  f"so only image-plane numbers will be produced")
        else:
            meta = json.loads(mp.read_text(encoding="utf-8"))
    res = probe(Path(args.run), meta, view=args.view, limit=args.limit,
                model_path=args.model)
    if "reason" in res:
        print(f"[ident] {res['reason']}")
        return 2
    s = res["summary"]
    print(f"[ident] {res['run']} view={res['view']} frames={s['frames']} "
          f"(engine line in {s['frames_with_engine_line']}) camera_model="
          f"{s['camera_model_used']}")
    print(f"[ident] precision p50={s['precision_p50']} recall p50="
          f"{s['recall_p50']} iou p50={s['iou_p50']} | side recall L/R="
          f"{s['recall_left_p50']}/{s['recall_right_p50']} | both sides: "
          f"engine {s['frames_both_engine_sides']} / perception "
          f"{s['frames_both_perception_sides']}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
        print(f"[ident] wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

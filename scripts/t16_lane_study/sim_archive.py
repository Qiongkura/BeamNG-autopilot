"""Read only the captured P0 and P3/P4 development cases, never start a simulator."""
import json

import cv2
import numpy as np

from study_data import OLD, P, R, digest, js, rows, sha


def events(folder):
    stream = (folder / "events.jsonl").read_text(encoding="utf-8-sig")
    return [json.loads(line) for line in stream.splitlines()]


def group_id(event):
    return "s%02d_v%d_%s" % (event["site"], event["pose"], event["light"])


def frame(folder, event):
    p = folder / (event["fn"] + ".npz")
    if sha(p) != event["sha256"]:
        raise ValueError(p)
    with np.load(p, allow_pickle=False) as data:
        rgb, annotation, z = data["colour"], data["annotation"], data["depth"]
    if digest(rgb) != event["rgb_sha"] or not np.isfinite(z).all():
        raise ValueError(p)
    return rgb, cv2.inRange(annotation, (255, 196, 128), (255, 196, 128)) > 0, z


def paths():
    traces = js(P / "ordinary/paths.json")
    index = rows(OLD / "negative_review.csv")
    if len(index) != 30 or set(traces) != {r["id"] for r in index}:
        raise ValueError("ordinary case list changed")
    for r in index:
        p = R / r["path"]
        if sha(p) != r["file_sha"]:
            raise ValueError(p)
        with np.load(p, allow_pickle=False) as data:
            rgb = data["colour"]
        if digest(rgb) != r["rgb"]:
            raise ValueError(p)
        mask = np.zeros(rgb.shape[:2], np.uint8)
        for line in traces[r["id"]]:
            pts = np.asarray(line, dtype=np.int32)
            if len(pts) < 2 or np.any(pts < 0) or np.any(pts >= [536, 403]):
                raise ValueError(p)
            cv2.polylines(mask, [pts], False, 1, 1, cv2.LINE_8)
        yield r, rgb, mask > 0

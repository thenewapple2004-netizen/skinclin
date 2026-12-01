#!/usr/bin/env python3
"""Evaluate the acne detector (YOLOv8s ONNX) without retraining: confidence-threshold sweep,
full-image vs overlapping-tile inference, and merged NMS. Standalone; not used by the app.

Reuses preprocessing and NMS from tools/trial_acne_onnx.py. Raw model outputs are cached per image
and configuration, so the threshold sweep needs no extra inference.

Configurations
  full    whole image letterboxed to 640 (the baseline; small lesions shrink with the image)
  t640    overlapping 640 px tiles at native resolution (25 % overlap) + full image, merged
  t384    overlapping 384 px tiles upscaled to 640 (1.67x zoom) + full image, merged

Usage
  python tools/acne_tiling_eval.py --out DIR IMG [IMG ...]
"""
import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

from trial_acne_onnx import SIZE, letterbox, nms, rss_mb

THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30]
IOU = 0.45
CONTAIN = 0.7  # a box ≥ 70 % inside a higher-scoring box is the same lesion (tile-border duplicates)
EDGE = 4  # px: tile detections touching a cut tile edge are partial lesions; dropped if not at the image edge


def raw_boxes(sess, im: Image.Image, ox=0, oy=0):
    """All candidate boxes (score ≥ min threshold) in image coordinates for one crop."""
    w, h = im.size
    x, r, left, top = letterbox(im)
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0].T
    out = out[out[:, 4] >= min(THRESHOLDS)]
    if not len(out):
        return np.zeros((0, 5), np.float32)
    x1 = (out[:, 0] - out[:, 2] / 2 - left) / r
    y1 = (out[:, 1] - out[:, 3] / 2 - top) / r
    x2 = (out[:, 0] + out[:, 2] / 2 - left) / r
    y2 = (out[:, 1] + out[:, 3] / 2 - top) / r
    b = np.stack([np.clip(x1, 0, w), np.clip(y1, 0, h), np.clip(x2, 0, w), np.clip(y2, 0, h), out[:, 4]], 1)
    b[:, [0, 2]] += ox
    b[:, [1, 3]] += oy
    return b


def tiles(w, h, size, overlap=0.25):
    step = max(1, int(size * (1 - overlap)))
    xs = list(range(0, max(1, w - size) + 1, step)) or [0]
    ys = list(range(0, max(1, h - size) + 1, step)) or [0]
    if xs[-1] + size < w:
        xs.append(max(0, w - size))
    if ys[-1] + size < h:
        ys.append(max(0, h - size))
    return [(x, y, min(size, w - x), min(size, h - y)) for y in ys for x in xs]


def tiled_boxes(sess, im, size):
    w, h = im.size
    out = [raw_boxes(sess, im)]
    for (x, y, tw, th) in tiles(w, h, size):
        b = raw_boxes(sess, im.crop((x, y, x + tw, y + th)), x, y)
        # drop partial lesions cut by an internal tile edge (the neighbouring tile sees them whole)
        keep = np.ones(len(b), bool)
        if x > 0:
            keep &= b[:, 0] > x + EDGE
        if y > 0:
            keep &= b[:, 1] > y + EDGE
        if x + tw < w:
            keep &= b[:, 2] < x + tw - EDGE
        if y + th < h:
            keep &= b[:, 3] < y + th - EDGE
        out.append(b[keep])
    return np.concatenate(out), len(tiles(w, h, size)) + 1


def merge(b, conf):
    """Class-agnostic NMS, then containment suppression for duplicates across tiles/scales."""
    b = b[b[:, 4] >= conf]
    if not len(b):
        return b
    b = b[nms(b[:, :4], b[:, 4], IOU)]
    b = b[np.argsort(-b[:, 4])]
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    keep = []
    for i in range(len(b)):
        dup = False
        for j in keep:
            ix = max(0, min(b[i, 2], b[j, 2]) - max(b[i, 0], b[j, 0]))
            iy = max(0, min(b[i, 3], b[j, 3]) - max(b[i, 1], b[j, 1]))
            if ix * iy >= CONTAIN * min(area[i], area[j]):
                dup = True
                break
        if not dup:
            keep.append(i)
    return b[keep]


def draw(im, boxes, path):
    im = im.copy()
    d = ImageDraw.Draw(im)
    for x1, y1, x2, y2, s in boxes:
        col = (255, 40, 40) if s >= 0.25 else (255, 160, 0) if s >= 0.15 else (0, 200, 255)
        d.rectangle([x1, y1, x2, y2], outline=col, width=max(2, im.size[0] // 400))
        d.text((x1 + 2, max(0, y1 - 11)), f"{s:.2f}", fill=(255, 255, 0))
    im.save(path, quality=88)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default="model_files/acne_detector.onnx")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    sess = ort.InferenceSession(args.model, so, providers=["CPUExecutionProvider"])
    sess.run(None, {sess.get_inputs()[0].name: np.zeros((1, 3, SIZE, SIZE), np.float32)})
    rss_loaded = rss_mb()

    report = []
    for path in args.images:
        im = Image.open(path).convert("RGB")
        name = Path(path).stem
        entry = {"image": Path(path).name, "size": list(im.size), "configs": {}}
        for cfg in ["full", "t640", "t384"]:
            t = time.perf_counter()
            if cfg == "full":
                raw, runs = raw_boxes(sess, im), 1
            else:
                raw, runs = tiled_boxes(sess, im, 640 if cfg == "t640" else 384)
            ms = (time.perf_counter() - t) * 1000
            counts = {f"{c:.2f}": int(len(merge(raw, c))) for c in THRESHOLDS}
            entry["configs"][cfg] = {"inferences": runs, "latency_ms": round(ms, 1), "counts": counts,
                                     "max_score": round(float(raw[:, 4].max()), 3) if len(raw) else 0.0}
            for c in (0.25, 0.15):
                draw(im, merge(raw, c), out / "overlays" / f"{name}.{cfg}.c{int(c * 100):02d}.jpg")
        report.append(entry)
        f = entry["configs"]
        print(f"{name[:34]:34s} full {f['full']['counts']}  t640 {f['t640']['counts']}  t384 {f['t384']['counts']}")
        print(f"{'':34s} latency ms: full {f['full']['latency_ms']}, t640 {f['t640']['latency_ms']} ({f['t640']['inferences']} runs), t384 {f['t384']['latency_ms']} ({f['t384']['inferences']} runs)")

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    summary = {"thresholds": THRESHOLDS, "iou": IOU, "containment": CONTAIN, "rss_after_load_mb": round(rss_loaded), "peak_rss_mb": round(peak), "results": report}
    (out / "comparison.json").write_text(json.dumps(summary, indent=1))
    print(f"memory: RSS after load {rss_loaded:.0f} MB, peak {peak:.0f} MB")


if __name__ == "__main__":
    main()

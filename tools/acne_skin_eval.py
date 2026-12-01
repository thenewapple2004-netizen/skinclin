#!/usr/bin/env python3
"""Skin-region-aware acne detection evaluation (experimental; not used by the app).

Facial path (≥1 MediaPipe face): T640 overlapping tiles on the face crop only, detections kept
only when their centre lies on visible facial skin = face oval minus eyes, eyebrows and lips
(grown by EXCLUSION_MARGIN x face width). Polygons are the app's own (src/services/hybrid/
faceRegions.ts, exported to face_polygons.json). Several faces: union of their skin masks.
Body path (no face found): unrestricted T640 on the whole image (body acne needs no face).

Compared with the previous runs on the same photos: whole image ("full") and unrestricted T640.
Confidence 0.25 and NMS IoU 0.45 are fixed (unchanged from 4.7.4).

Usage
  python tools/acne_skin_eval.py --landmarks L.json --polygons P.json --out DIR IMG [IMG ...]
"""
import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

from acne_tiling_eval import merge, raw_boxes, tiled_boxes
from trial_acne_onnx import SIZE, rss_mb

CONF = 0.25
CROP_MARGIN = 0.10  # face crop margin, share of the face box


def grow(poly, d):
    c = poly.mean(0)
    v = poly - c
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n == 0] = 1
    return poly + v / n * d


def skin_mask(faces, w, h, polys):
    """Visible facial skin (uint8 HxW) and the union face box, or (None, None) without faces."""
    if not faces:
        return None, None
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    boxes = []
    for f in faces:
        pts = np.array(f, dtype=np.float64) * [w, h]
        oval = pts[polys["FACE_OVAL"]]
        d.polygon([tuple(p) for p in oval], fill=1)
        face_w = oval[:, 0].max() - oval[:, 0].min()
        for idx in polys["EXCLUDED_POLYGONS"].values():
            d.polygon([tuple(p) for p in grow(pts[idx], face_w * polys["EXCLUSION_MARGIN"])], fill=0)
        boxes.append([oval[:, 0].min(), oval[:, 1].min(), oval[:, 0].max(), oval[:, 1].max()])
    b = np.array(boxes)
    return np.asarray(m, dtype=np.uint8), [b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()]


def on_skin(boxes, mask):
    if mask is None or not len(boxes):
        return np.ones(len(boxes), bool)
    h, w = mask.shape
    cx = np.clip(((boxes[:, 0] + boxes[:, 2]) / 2).astype(int), 0, w - 1)
    cy = np.clip(((boxes[:, 1] + boxes[:, 3]) / 2).astype(int), 0, h - 1)
    return mask[cy, cx] == 1


def overlay(im, mask, kept, removed, path):
    im = im.convert("RGB")
    if mask is not None:
        tint = np.asarray(im, dtype=np.float32)
        tint[mask == 1] = tint[mask == 1] * 0.75 + np.array([0, 255, 80]) * 0.25
        im = Image.fromarray(tint.astype(np.uint8))
    d = ImageDraw.Draw(im)
    lw = max(2, im.size[0] // 400)
    for x1, y1, x2, y2, s in removed:
        d.rectangle([x1, y1, x2, y2], outline=(150, 150, 150), width=lw)
    for x1, y1, x2, y2, s in kept:
        d.rectangle([x1, y1, x2, y2], outline=(255, 40, 40), width=lw)
        d.text((x1 + 2, max(0, y1 - 11)), f"{s:.2f}", fill=(255, 255, 0))
    im.save(path, quality=88)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default="model_files/acne_detector.onnx")
    ap.add_argument("--landmarks", required=True)
    ap.add_argument("--polygons", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    lms = json.loads(Path(args.landmarks).read_text())
    polys = json.loads(Path(args.polygons).read_text())
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    sess = ort.InferenceSession(args.model, so, providers=["CPUExecutionProvider"])
    sess.run(None, {sess.get_inputs()[0].name: np.zeros((1, 3, SIZE, SIZE), np.float32)})
    rss_loaded = rss_mb()

    rows = []
    for p in args.images:
        name = Path(p).name
        im = Image.open(p).convert("RGB")
        w, h = im.size
        lm = lms[name]
        if (lm["width"], lm["height"]) != (w, h):
            raise SystemExit(f"{name}: landmark image size {lm['width']}x{lm['height']} != {w}x{h}")

        t = time.perf_counter()
        full = merge(raw_boxes(sess, im), CONF)
        t_full = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        raw_t640, runs_t640 = tiled_boxes(sess, im, 640)
        t640 = merge(raw_t640, CONF)
        t_t640 = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        mask, fbox = skin_mask(lm["faces"], w, h, polys)
        if mask is None:
            path, kept, runs = "body (no face: unrestricted T640)", t640, runs_t640
            t_skin = t_t640
        else:
            bw, bh = fbox[2] - fbox[0], fbox[3] - fbox[1]
            x0, y0 = int(max(0, fbox[0] - bw * CROP_MARGIN)), int(max(0, fbox[1] - bh * CROP_MARGIN))
            x1, y1 = int(min(w, fbox[2] + bw * CROP_MARGIN)), int(min(h, fbox[3] + bh * CROP_MARGIN))
            raw, runs = tiled_boxes(sess, im.crop((x0, y0, x1, y1)), 640)
            raw[:, [0, 2]] += x0
            raw[:, [1, 3]] += y0
            cand = merge(raw, CONF)
            kept = cand[on_skin(cand, mask)]
            path = f"face ({len(lm['faces'])}): T640 on face crop, skin-masked"
            t_skin = (time.perf_counter() - t) * 1000
        removed = t640[~on_skin(t640, mask)] if mask is not None else t640[:0]
        overlay(im, mask, kept, removed, out / "overlays" / f"{Path(p).stem}.skin.jpg")
        row = {"image": name, "path": path, "faces": len(lm["faces"]), "landmark_ms": lm["ms"],
               "counts": {"full": len(full), "t640": len(t640), "skin_aware": len(kept), "t640_off_skin": len(removed)},
               "latency_ms": {"full": round(t_full), "t640": round(t_t640), "skin_aware": round(t_skin) + (lm["ms"] if mask is not None else 0)},
               "inferences": {"t640": runs_t640, "skin_aware": runs},
               "skin_share": round(float(mask.mean()), 3) if mask is not None else None}
        rows.append(row)
        c, L = row["counts"], row["latency_ms"]
        print(f"{name[:30]:30s} {path[:44]:44s} full {c['full']:2d} | t640 {c['t640']:2d} | skin {c['skin_aware']:2d} (t640 off-skin {c['t640_off_skin']}) | ms full {L['full']}, t640 {L['t640']}, skin {L['skin_aware']}")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"memory: RSS after load {rss_loaded:.0f} MB, peak {peak:.0f} MB")
    (out / "comparison.json").write_text(json.dumps({"conf": CONF, "iou": 0.45, "peak_rss_mb": round(peak), "rss_after_load_mb": round(rss_loaded), "results": rows}, indent=1))


if __name__ == "__main__":
    main()

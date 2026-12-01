#!/usr/bin/env python3
"""Adaptive acne detection (experimental; not used by the app). Configuration is frozen in
tools/acne_eval_config.json and checked at start-up (values and model checksum).

Routing per image:
  frontal face(s)       T640 on the face crop, keep detections on the skin mask (face oval minus eyes,
                        brows, lips). Frontal = conservative symmetry check on MediaPipe landmarks.
  turned face(s)        T640 on the face crop, no mask (profile meshes misplace the mask)
  manual skin crops     T640 on each given crop [x0, y0, x1, y1] (pixels); no face required
  otherwise             T640 on the whole image

Reuses tools/trial_acne_onnx.py, acne_tiling_eval.py and acne_skin_eval.py.

  python tools/acne_adaptive.py --landmarks L.json --polygons P.json [--crops C.json] --out DIR IMG...
Writes DIR/predictions.json (format read by tools/acne_validate.py) and overlays.
"""
import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

import acne_tiling_eval as tiling
from acne_skin_eval import CROP_MARGIN, overlay, skin_mask, on_skin
from trial_acne_onnx import SIZE, rss_mb

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "acne_eval_config.json").read_text())


def check_frozen(model_path: str):
    d, r = CONFIG["detection"], CONFIG["routing"]
    actual = {"confidence": 0.25, "nms_iou": tiling.IOU, "containment_merge": tiling.CONTAIN, "tile_size": 640, "tile_edge_px": tiling.EDGE, "face_crop_margin": CROP_MARGIN}
    frozen = {**{k: d[k] for k in ["confidence", "nms_iou", "containment_merge", "tile_size", "tile_edge_px"]}, "face_crop_margin": r["face_crop_margin"]}
    if actual != frozen:
        raise SystemExit(f"Code constants differ from the frozen config: {actual} vs {frozen}")
    sha = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
    if sha != CONFIG["model"]["sha256"]:
        raise SystemExit(f"Model checksum {sha[:16]}… differs from the frozen config.")


def is_frontal(face) -> bool:
    lo, hi = CONFIG["routing"]["frontal_ratio_range"]
    x = lambda i: face[i][0]
    r_nose = (x(1) - x(234)) / max(1e-6, x(454) - x(1))
    r_eye = abs(x(33) - x(168)) / max(1e-6, abs(x(263) - x(168)))
    return lo <= r_nose <= hi and lo <= r_eye <= hi


def tile_region(sess, im, box):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    raw, runs = tiling.tiled_boxes(sess, im.crop((x0, y0, x1, y1)), CONFIG["detection"]["tile_size"])
    raw[:, [0, 2]] += x0
    raw[:, [1, 3]] += y0
    return raw, runs


def face_box(faces, w, h, polys):
    pts = np.concatenate([np.array(f)[polys["FACE_OVAL"]] * [w, h] for f in faces])
    x0, y0, x1, y1 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
    m = CROP_MARGIN
    return [max(0, x0 - (x1 - x0) * m), max(0, y0 - (y1 - y0) * m), min(w, x1 + (x1 - x0) * m), min(h, y1 + (y1 - y0) * m)]


def detect(sess, im, faces, crops, polys):
    """Returns (boxes Nx5, path, inference count, skin mask or None)."""
    w, h = im.size
    conf = CONFIG["detection"]["confidence"]
    if faces:
        frontal = [f for f in faces if is_frontal(f)]
        raw, runs = tile_region(sess, im, face_box(faces, w, h, polys))
        boxes = tiling.merge(raw, conf)
        if len(frontal) == len(faces):
            mask, _ = skin_mask(faces, w, h, polys)
            return boxes[on_skin(boxes, mask)], f"frontal face ({len(faces)}): masked face crop", runs, mask
        return boxes, f"turned face ({len(faces) - len(frontal)}/{len(faces)}): unmasked face crop", runs, None
    if crops:
        parts, runs = [], 0
        for c in crops:
            r, n = tile_region(sess, im, c)
            parts.append(r)
            runs += n
        return tiling.merge(np.concatenate(parts), conf), f"manual skin crops ({len(crops)})", runs, None
    raw, runs = tiling.tiled_boxes(sess, im, CONFIG["detection"]["tile_size"])
    return tiling.merge(raw, conf), "whole image", runs, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default=str(HERE.parent / CONFIG["model"]["file"]))
    ap.add_argument("--landmarks", required=True, help="JSON {file: {width, height, faces: [[[x,y]...478]...]}}")
    ap.add_argument("--polygons", required=True, help="face_polygons.json exported from faceRegions.ts")
    ap.add_argument("--crops", help="JSON {file: [[x0,y0,x1,y1], ...]} manual skin crops (pixels)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    check_frozen(args.model)
    out = Path(args.out)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    lms = json.loads(Path(args.landmarks).read_text())
    polys = json.loads(Path(args.polygons).read_text())
    crops = json.loads(Path(args.crops).read_text()) if args.crops else {}
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    sess = ort.InferenceSession(args.model, so, providers=["CPUExecutionProvider"])
    sess.run(None, {sess.get_inputs()[0].name: np.zeros((1, 3, SIZE, SIZE), np.float32)})
    rss_loaded = rss_mb()

    preds = []
    for p in args.images:
        name = Path(p).name
        im = Image.open(p).convert("RGB")
        lm = lms.get(name, {"faces": [], "ms": 0})
        t = time.perf_counter()
        boxes, path, runs, mask = detect(sess, im, lm["faces"], crops.get(name), polys)
        ms = (time.perf_counter() - t) * 1000 + (lm.get("ms", 0) if lm["faces"] else 0)
        overlay(im, mask, boxes, boxes[:0], out / "overlays" / f"{Path(p).stem}.adaptive.jpg")
        preds.append({"file": name, "width": im.size[0], "height": im.size[1], "path": path, "inferences": runs, "latency_ms": round(ms),
                      "detections": [{"box": [round(float(v), 1) for v in b[:4]], "score": round(float(b[4]), 3)} for b in boxes]})
        print(f"{name[:30]:30s} {path:42s} {len(boxes):3d} boxes  {ms:6.0f} ms ({runs} runs)")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"memory: RSS after load {rss_loaded:.0f} MB, peak {peak:.0f} MB")
    (out / "predictions.json").write_text(json.dumps({"config_version": CONFIG["version"], "images": preds}, indent=1))


if __name__ == "__main__":
    main()

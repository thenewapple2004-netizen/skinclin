#!/usr/bin/env python3
"""Isolated CPU trial of the Glowlytics acne detector (YOLOv8s ONNX). Not used by the app.

Model contract (read from the ONNX file itself):
  input   images   float32 [1, 3, 640, 640]  RGB, 0..1, letterboxed (Ultralytics: pad value 114)
  output  output0  float32 [1, 5, 8400]      per anchor: cx, cy, w, h (input pixels), score
  classes {0: 'acne'}  (single class), exported with nms=False, so NMS is done here.

Usage
  python tools/trial_acne_onnx.py --model model_files/acne_detector.onnx --out DIR IMG [IMG ...]
Writes DIR/<name>.overlay.jpg per image and prints detections, latency and memory.
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

SIZE = 640
PAD = 114


def rss_mb():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    return float("nan")


def letterbox(im: Image.Image):
    """Resize keeping aspect ratio, pad to SIZE x SIZE (as Ultralytics LetterBox, centred)."""
    w, h = im.size
    r = min(SIZE / w, SIZE / h)
    nw, nh = round(w * r), round(h * r)
    left, top = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas = Image.new("RGB", (SIZE, SIZE), (PAD, PAD, PAD))
    canvas.paste(im.resize((nw, nh), Image.BILINEAR), (left, top))
    x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return np.ascontiguousarray(x), r, left, top


def nms(boxes, scores, iou):
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        ovr = inter / (area(boxes[[i]]) + area(boxes[order[1:]]) - inter + 1e-9)
        order = order[1:][ovr <= iou]
    return keep


def decode(out, r, left, top, w, h, conf, iou):
    p = out[0].T  # [8400, 5]
    p = p[p[:, 4] >= conf]
    if not len(p):
        return []
    xyxy = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)
    keep = nms(xyxy, p[:, 4], iou)
    dets = []
    for i in keep:
        x1, y1, x2, y2 = xyxy[i]
        # undo letterbox → original image pixels
        x1, x2 = [float(np.clip((v - left) / r, 0, w)) for v in (x1, x2)]
        y1, y2 = [float(np.clip((v - top) / r, 0, h)) for v in (y1, y2)]
        dets.append({"box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)], "score": round(float(p[i, 4]), 3), "class": "acne"})
    return dets


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default="model_files/acne_detector.onnx")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.25, help="score threshold (Ultralytics default 0.25)")
    ap.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rss0 = rss_mb()
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    t = time.perf_counter()
    sess = ort.InferenceSession(args.model, so, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t) * 1000
    inp, outn = sess.get_inputs()[0], sess.get_outputs()[0]
    if inp.shape != [1, 3, SIZE, SIZE] or outn.shape != [1, 5, 8400]:
        sys.exit(f"Unexpected model I/O {inp.shape} -> {outn.shape}")
    names = sess.get_modelmeta().custom_metadata_map.get("names")
    rss_loaded = rss_mb()
    sess.run(None, {inp.name: np.zeros((1, 3, SIZE, SIZE), np.float32)})  # warm-up
    print(f"model {args.model}: load {load_ms:.0f} ms, classes {names}, threads {args.threads}")

    report = []
    for path in args.images:
        im = Image.open(path).convert("RGB")
        w, h = im.size
        x, r, left, top = letterbox(im)
        times = []
        for _ in range(5):
            t = time.perf_counter()
            out = sess.run([outn.name], {inp.name: x})[0]
            times.append((time.perf_counter() - t) * 1000)
        dets = decode(out, r, left, top, w, h, args.conf, args.iou)
        raw_max = float(out[0, 4].max())

        draw = ImageDraw.Draw(im)
        for d in dets:
            draw.rectangle(d["box"], outline=(255, 40, 40), width=max(2, w // 300))
            draw.text((d["box"][0] + 2, max(0, d["box"][1] - 12)), f"{d['score']:.2f}", fill=(255, 255, 0))
        dest = out_dir / f"{Path(path).stem}.overlay.jpg"
        im.save(dest, quality=90)
        entry = {"image": path, "size": [w, h], "detections": len(dets), "max_raw_score": round(raw_max, 3),
                 "latency_ms": {"median": round(float(np.median(times)), 1), "min": round(min(times), 1)},
                 "boxes": dets, "overlay": str(dest)}
        report.append(entry)
        print(f"{Path(path).name}: {len(dets)} detections (max raw score {raw_max:.3f}), median {entry['latency_ms']['median']} ms")

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"memory: RSS {rss0:.0f} MB before load, {rss_loaded:.0f} MB after load, peak {peak:.0f} MB")
    (out_dir / "report.json").write_text(json.dumps({"model": args.model, "conf": args.conf, "iou": args.iou, "results": report}, indent=1))


if __name__ == "__main__":
    main()

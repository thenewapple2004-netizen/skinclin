#!/usr/bin/env python3
"""Measure acne detection against lesion annotations: precision, recall, F1, lesion-count error.

For a SEPARATE labelled dataset only (never the development photos used to choose the settings).

Annotation format (JSON), one file per dataset:
  {
    "dataset": "name", "licence": "...", "annotator": "e.g. board-certified dermatologist",
    "images": [
      { "file": "img001.jpg", "width": 1280, "height": 960,
        "skin_tone": "optional, e.g. Fitzpatrick IV", "body_site": "face|back|chest|...",
        "lesions": [ { "box": [x1, y1, x2, y2], "type": "comedone|papule|pustule|nodule|cyst|other" } ],
        "skin_crops": [[x0, y0, x1, y1]]          (optional, for close-ups / body photos) }
    ]
  }
Pixel coordinates in the image as stored (EXIF orientation applied). Every visible acne lesion must be
boxed; an image with no lesions has "lesions": [].

Predictions: predictions.json written by tools/acne_adaptive.py.

Matching (frozen in acne_eval_config.json): greedy one-to-one, highest score first, IoU ≥ 0.3.
Reports micro precision / recall / F1, per-image count error (mean absolute, mean signed),
and 95 % bootstrap intervals over images.

  python tools/acne_validate.py --annotations A.json --predictions P.json [--dev-manifest M.json] [--out R.json]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

CONFIG = json.loads((Path(__file__).resolve().parent / "acne_eval_config.json").read_text())


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(gt, preds, thr):
    """Greedy one-to-one matching, predictions by descending score. Returns (tp, fp, fn)."""
    used = set()
    tp = 0
    for p in sorted(preds, key=lambda d: -d["score"]):
        best, best_iou = None, thr
        for j, g in enumerate(gt):
            if j in used:
                continue
            v = iou(p["box"], g["box"])
            if v >= best_iou:
                best, best_iou = j, v
        if best is not None:
            used.add(best)
            tp += 1
    return tp, len(preds) - tp, len(gt) - tp


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if p + r and not np.isnan(p + r) else float("nan")
    return p, r, f


def evaluate(annotations, predictions, thr=None, boot=2000, seed=0):
    thr = thr if thr is not None else CONFIG["validation"]["match_iou"]
    pred_by = {p["file"]: p["detections"] for p in predictions["images"]}
    rows = []
    for img in annotations["images"]:
        if img["file"] not in pred_by:
            raise ValueError(f"No prediction for {img['file']}")
        tp, fp, fn = match(img["lesions"], pred_by[img["file"]], thr)
        rows.append({"file": img["file"], "tp": tp, "fp": fp, "fn": fn, "annotated": len(img["lesions"]), "predicted": len(pred_by[img["file"]])})
    arr = np.array([[r["tp"], r["fp"], r["fn"], r["predicted"] - r["annotated"]] for r in rows], dtype=float)

    def summary(a):
        p, r, f = prf(*a[:, :3].sum(0))
        return p, r, f, np.abs(a[:, 3]).mean(), a[:, 3].mean()

    point = summary(arr)
    rng = np.random.default_rng(seed)
    samples = np.array([summary(arr[rng.integers(0, len(arr), len(arr))]) for _ in range(boot)]) if len(arr) > 1 else None
    names = ["precision", "recall", "f1", "count_mae", "count_mean_signed_error"]
    out = {"images": len(rows), "match_iou": thr, "totals": dict(zip(["tp", "fp", "fn"], arr[:, :3].sum(0).astype(int).tolist())), "per_image": rows}
    for i, n in enumerate(names):
        ci = None
        if samples is not None:
            col = samples[:, i][~np.isnan(samples[:, i])]
            ci = [round(float(np.percentile(col, 2.5)), 3), round(float(np.percentile(col, 97.5)), 3)] if len(col) else None
        out[n] = {"value": None if np.isnan(point[i]) else round(float(point[i]), 3), "ci95": ci}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--images-dir", help="annotation image folder, to check it shares no files with the development set")
    ap.add_argument("--dev-manifest", help="development manifest.json; refuse to report if any image is from it")
    ap.add_argument("--out")
    args = ap.parse_args()
    ann = json.loads(Path(args.annotations).read_text())
    pred = json.loads(Path(args.predictions).read_text())
    if pred.get("config_version") != CONFIG["version"]:
        raise SystemExit(f"Predictions made with config {pred.get('config_version')}, frozen config is {CONFIG['version']}.")
    if args.dev_manifest and args.images_dir:
        dev_dir = Path(args.dev_manifest).parent
        dev = {hashlib.sha256((dev_dir / e["file"]).read_bytes()).hexdigest() for e in json.loads(Path(args.dev_manifest).read_text())["images"]}
        overlap = [i["file"] for i in ann["images"] if hashlib.sha256((Path(args.images_dir) / i["file"]).read_bytes()).hexdigest() in dev]
        if overlap:
            raise SystemExit(f"Not independent: {len(overlap)} image(s) are from the development set: {overlap[:3]}")
    res = evaluate(ann, pred)
    print(json.dumps({k: v for k, v in res.items() if k != "per_image"}, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

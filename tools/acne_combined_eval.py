#!/usr/bin/env python3
"""Detector + skin-condition classifier: case-level acne presence (experimental; not used by the app).

Classifier: assets/model/skinclin.onnx (EfficientFormerV2-L backbone, 23 DermNet classes; class 0 =
"Acne and Rosacea") + skinclin.head.json (LayerNorm -> linear), exactly as the app: centre square crop,
resize 224 (bilinear), RGB 0..255 CHW. Detector predictions come from tools/acne_adaptive.py.

Decision rules, fixed before running (a case is "acne present" when):
  D       detector keeps >= 1 detection
  C       classifier top-1 is "Acne and Rosacea"
  D_and_C1  D and C
  D_and_C3  D and "Acne and Rosacea" among the classifier's top 3

  python tools/acne_combined_eval.py --cases CASES.json --predictions P.json --images DIR --out OUT.json
CASES.json: case_level_metrics.json from the SCIN run (per_case with file, truth).
"""
import argparse
import base64
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
ACNE = 0


def f32(b64):
    return np.frombuffer(base64.b64decode(b64), dtype=np.float32)


def load_head():
    h = json.loads((ROOT / "assets/model/skinclin.head.json").read_text())
    k, c = h["classes"], h["channels"]
    head = {"W": f32(h["weight"]).reshape(k, c), "b": f32(h["bias"])}
    if "norm" in h:
        assert h["norm"]["type"] == "layernorm"
        head.update(g=f32(h["norm"]["weight"]), beta=f32(h["norm"]["bias"]), eps=h["norm"]["eps"])
    return head


def classify(sess, head, path, size):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size), Image.BILINEAR)
    x = np.ascontiguousarray(np.asarray(im, dtype=np.float32).transpose(2, 0, 1)[None])
    t = time.perf_counter()
    feat = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]  # [C, h, w]
    p = feat.mean(axis=(1, 2))
    if "g" in head:
        p = (p - p.mean()) / math.sqrt(p.var() + head["eps"]) * head["g"] + head["beta"]
    logits = head["W"] @ p + head["b"]
    ms = (time.perf_counter() - t) * 1000
    e = np.exp(logits - logits.max())
    return e / e.sum(), ms


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(p, 3), round(c - hw, 3), round(c + hw, 3)]


def metrics(truth, pred):
    tp = sum(t and p for t, p in zip(truth, pred))
    fn = sum(t and not p for t, p in zip(truth, pred))
    fp = sum(not t and p for t, p in zip(truth, pred))
    tn = sum(not t and not p for t, p in zip(truth, pred))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"confusion": {"TP": tp, "FN": fn, "FP": fp, "TN": tn}, "accuracy": wilson(tp + tn, len(truth)), "precision": wilson(tp, tp + fp),
            "recall": wilson(tp, tp + fn), "specificity": wilson(tn, tn + fp), "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    meta = json.loads((ROOT / "assets/model/skinclin.meta.json").read_text())
    labels, size = meta["labels"], meta["inputSize"]
    assert labels[ACNE] == "Acne and Rosacea", labels[ACNE]
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    sess = ort.InferenceSession(str(ROOT / "assets/model" / meta["onnx"]["file"]), so, providers=["CPUExecutionProvider"])
    head = load_head()
    sess.run(None, {sess.get_inputs()[0].name: np.zeros((1, 3, size, size), np.float32)})

    cases = json.loads(Path(args.cases).read_text())["per_case"]
    det = {p["file"]: p for p in json.loads(Path(args.predictions).read_text())["images"]}
    rows = []
    for c in cases:
        probs, ms = classify(sess, head, Path(args.images) / c["file"], size)
        order = np.argsort(-probs)
        d = det[c["file"]]
        rows.append({"file": c["file"], "truth": c["truth"], "scin_label": c["top_label"], "fst": c["fst"],
                     "detections": len(d["detections"]), "detector_ms": d["latency_ms"], "classifier_ms": round(ms, 1),
                     "top3": [[labels[i], round(float(probs[i]), 3)] for i in order[:3]], "p_acne": round(float(probs[ACNE]), 3),
                     "acne_rank": int(np.where(order == ACNE)[0][0]) + 1})
    truth = [r["truth"] == "acne" for r in rows]
    D = [r["detections"] > 0 for r in rows]
    C1 = [r["acne_rank"] == 1 for r in rows]
    C3 = [r["acne_rank"] <= 3 for r in rows]
    rules = {"D (detector only)": D, "C (classifier top-1 acne)": C1,
             "D_and_C1": [a and b for a, b in zip(D, C1)], "D_and_C3": [a and b for a, b in zip(D, C3)]}
    out = {"note": "85 SCIN cases = DEVELOPMENT data for the combined rules; confirm on separate held-out data.",
           "rules": {k: metrics(truth, v) for k, v in rules.items()},
           "latency_ms": {"classifier_median": statistics.median(r["classifier_ms"] for r in rows),
                          "detector_median": statistics.median(r["detector_ms"] for r in rows),
                          "combined_median": statistics.median(r["classifier_ms"] + r["detector_ms"] for r in rows)},
           "per_case": rows}
    Path(args.out).write_text(json.dumps(out, indent=1))
    for k, m in out["rules"].items():
        cm = m["confusion"]
        print(f"{k:28s} TP {cm['TP']:2d} FN {cm['FN']:2d} FP {cm['FP']:2d} TN {cm['TN']:2d} | prec {m['precision'][0]} rec {m['recall'][0]} spec {m['specificity'][0]} F1 {m['f1']} acc {m['accuracy'][0]}")
    print("latency (median ms):", out["latency_ms"])


if __name__ == "__main__":
    main()

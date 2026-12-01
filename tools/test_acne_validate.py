#!/usr/bin/env python3
"""Tests for tools/acne_validate.py and the adaptive routing check (synthetic data only)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from acne_validate import evaluate, iou, match, prf  # noqa: E402

passed = 0


def test(name, cond):
    global passed
    if not cond:
        raise SystemExit(f"FAIL {name}")
    print(f"PASS  {name}")
    passed += 1


B = lambda x, y, s=10: [x, y, x + s, y + s]
gt = [{"box": B(0, 0)}, {"box": B(50, 50)}, {"box": B(100, 100)}]

test("iou: identical boxes = 1, disjoint = 0", iou(B(0, 0), B(0, 0)) == 1 and iou(B(0, 0), B(30, 30)) == 0)
test("iou: half overlap = 1/3", abs(iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3) < 1e-9)
test("match: perfect predictions", match(gt, [{"box": g["box"], "score": 0.9} for g in gt], 0.3) == (3, 0, 0))
test("match: one miss, one false positive", match(gt, [{"box": B(0, 0), "score": 0.9}, {"box": B(50, 50), "score": 0.8}, {"box": B(300, 300), "score": 0.7}], 0.3) == (2, 1, 1))
test("match: duplicate predictions count once (second is a false positive)", match(gt[:1], [{"box": B(0, 0), "score": 0.9}, {"box": B(1, 1), "score": 0.8}], 0.3) == (1, 1, 0))
test("match: below IoU threshold is not a match", match(gt[:1], [{"box": [6, 6, 16, 16], "score": 0.9}], 0.3) == (0, 1, 1))
p, r, f = prf(2, 1, 1)
test("prf: P = R = F1 = 2/3", abs(p - 2 / 3) < 1e-9 and abs(r - 2 / 3) < 1e-9 and abs(f - 2 / 3) < 1e-9)
test("prf: no predictions → precision undefined, recall 0", prf(0, 0, 3)[1] == 0)

ann = {"images": [{"file": "a.jpg", "lesions": gt}, {"file": "b.jpg", "lesions": []}]}
pred = {"images": [{"file": "a.jpg", "detections": [{"box": B(0, 0), "score": 0.9}, {"box": B(50, 50), "score": 0.8}]},
                   {"file": "b.jpg", "detections": [{"box": B(5, 5), "score": 0.5}]}]}
res = evaluate(ann, pred, thr=0.3, boot=200)
test("evaluate: totals TP 2, FP 1, FN 1", res["totals"] == {"tp": 2, "fp": 1, "fn": 1})
test("evaluate: count errors -1 and +1 → MAE 1, signed 0", res["count_mae"]["value"] == 1 and res["count_mean_signed_error"]["value"] == 0)
test("evaluate: bootstrap intervals present", res["precision"]["ci95"] is not None)
try:
    evaluate({"images": [{"file": "missing.jpg", "lesions": []}]}, pred)
    test("evaluate: missing prediction raises", False)
except ValueError:
    test("evaluate: missing prediction raises", True)

# adaptive routing: frontal check (synthetic 478-point faces)
import acne_adaptive  # noqa: E402


def face(nose_x, eye_l=0.4, eye_r=0.6):
    f = [[0.5, 0.5] for _ in range(478)]
    f[234], f[454], f[1], f[168], f[33], f[263] = [0.2, 0.5], [0.8, 0.5], [nose_x, 0.55], [0.5, 0.45], [eye_l, 0.45], [eye_r, 0.45]
    return f


test("frontal: symmetric face is frontal", acne_adaptive.is_frontal(face(0.5)))
test("frontal: nose far to one side → turned", not acne_adaptive.is_frontal(face(0.72)))
test("frontal: eyes asymmetric → turned", not acne_adaptive.is_frontal(face(0.5, eye_l=0.46, eye_r=0.62)))
print(f"\n{passed} checks passed")

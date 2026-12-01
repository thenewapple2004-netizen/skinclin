#!/usr/bin/env python3
"""Export the trained skin classifier to an ExecuTorch .pte for on-device inference.

(ONNX Runtime was dropped: its React Native package still calls APIs that do not exist in React
Native 0.88's mandatory New Architecture. react-native-executorch targets it.)

The exported program is the BACKBONE only:

  input   pixels  float32 [1, 3, S, S]  RGB 0..255 (ImageNet normalisation is inside the graph)
  output  feat    float32 [1, C, h, w]  the final feature map (the tensor that is average-pooled)

The linear classifier and the Grad-CAM are computed from `feat` in plain code on the phone, using
the head weights written next to the model (skinclin.head.json). That is exact: the network ends in
global-average-pool -> linear, so Grad-CAM for class k = ReLU(sum_c W[k,c] * A_c). The script checks
it against real autograd Grad-CAM. (Keeping the head out of the graph avoids an XNNPACK crash and
keeps the classifier in full precision when the backbone is int8.)

Usage
  python tools/export_pte.py --checkpoint path/to/checkpoint.pth        # original-repo checkpoints
  python tools/export_pte.py --checkpoint model_files/.../best.pt        # SkinClin training repo (timm backbone + LayerNorm head)
  python tools/export_pte.py --random-init --model custom_eformerv2_s2 --num-classes 23    # pipeline test only
  add  --quantize static --calib-dir DIR   for int8 (smaller; the script reports int8-vs-fp32 agreement)

The live assets are replaced only after every check passes; otherwise they are left untouched.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from skinnet import HERE, apply_head, autograd_gradcam, export_friendly, load_network, preprocess_dir, top_class_cam


def lower(model, example, quantized_module=None, backend="xnnpack"):
    from executorch.exir import to_edge_transform_and_lower

    program = torch.export.export(quantized_module or model, (example,), strict=False)
    partitioner = []
    if backend == "xnnpack":
        from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
        partitioner = [XnnpackPartitioner()]
    edge = to_edge_transform_and_lower(program, partitioner=partitioner)
    return edge.to_executorch()


def quantize(model, example, calib_dir, size):
    """PT2E static int8 quantisation with the XNNPACK quantiser, calibrated on real photos."""
    from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import XNNPACKQuantizer, get_symmetric_quantization_config
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    quantizer = XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True))
    captured = torch.export.export(model, (example,), strict=False).module()
    prepared = prepare_pt2e(captured, quantizer)
    n = 0
    for feed in preprocess_dir(Path(calib_dir), size):
        prepared(torch.from_numpy(feed["pixels"]))
        n += 1
    print(f"calibrated on {n} photos")
    return convert_pt2e(prepared)


def run_pte(path, pixels):
    from executorch.runtime import Runtime

    method = Runtime.get().load_program(path).load_method("forward")
    return method.execute([pixels])[0].numpy()


VERIFY_TOL = {"feat": 1e-3, "logit": 1e-3, "cam": 1e-3}  # fp32 .pte vs PyTorch, and closed-form vs autograd Grad-CAM


def cam_vs_autograd(model, x, head):
    """Max |closed-form Grad-CAM - autograd Grad-CAM| for the top class, and that class."""
    with torch.no_grad():
        logits, cam = apply_head(model(x), head)
    top = int(logits.argmax())
    _, auto = autograd_gradcam(model, x)
    return float((top_class_cam(cam, top) - auto).abs().max()), top


def b64(t):
    import base64
    return base64.b64encode(t.float().contiguous().numpy().tobytes()).decode()


def head_json(head, k):
    out = {"classes": k, "channels": int(head["weight"].shape[1]), "weight": b64(head["weight"]), "bias": b64(head["bias"])}
    if head["norm"] is not None:
        n = head["norm"]
        out["norm"] = {"type": "layernorm", "weight": b64(n["weight"]), "bias": b64(n["bias"]), "eps": n["eps"]}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", help="trained checkpoint (.pth/.pt)")
    p.add_argument("--random-init", action="store_true", help="export untrained weights (pipeline test only)")
    p.add_argument("--model", help="model name, e.g. custom_eformerv2_s2 (default: stored in checkpoint)")
    p.add_argument("--num-classes", type=int, help="number of classes (default: stored in checkpoint)")
    p.add_argument("--labels", default=str(HERE / "labels_dermnet23.json"), help="JSON list of class names, in training order")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--out-dir", default=str(HERE.parent / "assets" / "model"))
    p.add_argument("--quantize", choices=["none", "static"], default="none")
    p.add_argument("--calib-dir", help="folder of representative skin photos (for --quantize static)")
    p.add_argument("--backend", choices=["xnnpack", "portable"], default="xnnpack",
                   help="xnnpack = fast; portable = ExecuTorch reference kernels (slower, for graphs XNNPACK mis-executes)")
    p.add_argument("--verify-dir", default=str(HERE.parent / "assets"), help="images used to verify the export (real photos preferred)")
    p.add_argument("--fixtures", help="also write head fixtures here for: node tools/check_pipeline.mjs '' DIR")
    args = p.parse_args()
    if not args.checkpoint and not args.random_init:
        p.error("pass --checkpoint, or --random-init for a pipeline test")
    if args.quantize == "static" and not args.calib_dir:
        p.error("--quantize static needs --calib-dir")
    if args.quantize == "static" and args.backend != "xnnpack":
        p.error("--quantize static needs --backend xnnpack")

    model, name, k = load_network(args)
    labels = json.loads(Path(args.labels).read_text())
    if len(labels) != k:
        sys.exit(f"{len(labels)} labels but the model has {k} classes. Pass --labels with the right list (training order).")
    head = model.head_params()
    if head["weight"].shape[0] != k:
        sys.exit(f"Classifier has {head['weight'].shape[0]} outputs but {k} classes were declared.")

    # Verification uses real images: on uniform noise some networks (EfficientFormerV2-L) produce
    # activations around 1e5, where float reordering alone gives large differences.
    verify = [torch.from_numpy(f["pixels"]) for f in preprocess_dir(Path(args.verify_dir), args.size, limit=8)]

    # ── 1. real inference on CPU in PyTorch, before any export ──
    example = verify[0]
    with torch.no_grad():
        feat = model(example)
        logits, _ = apply_head(feat, head)
        ref = model.logits(feat)
    if feat.ndim != 4 or not torch.isfinite(feat).all() or not torch.isfinite(logits).all():
        sys.exit(f"CPU forward produced invalid output (shape {tuple(feat.shape)}).")
    head_diff = float((logits - ref).abs().max())
    cam_diff = max(cam_vs_autograd(model, x, head)[0] for x in verify[:3])
    print(f"CPU check: feature map {tuple(feat.shape)}; closed-form head vs module |logit diff| {head_diff:.2e}; "
          f"closed-form vs autograd Grad-CAM {cam_diff:.2e}")
    if head_diff > VERIFY_TOL["logit"] or cam_diff > VERIFY_TOL["cam"]:
        sys.exit("CPU check failed: the closed-form head/Grad-CAM does not match PyTorch. Not exporting.")

    if args.backend == "xnnpack":
        n = export_friendly(model, example)
        if n:
            print(f"rewrote {n} Attention2d talking-head convs as identical linear maps (XNNPACK layout bug)")

    # ── 2. export into a staging folder; the live assets are replaced only if verification passes ──
    out_dir = Path(args.out_dir)
    stage = out_dir / ".staging"
    stage.mkdir(parents=True, exist_ok=True)
    final = stage / "skinclin.pte"
    fp32_tmp = stage / "skinclin.fp32.pte"

    print(f"lowering fp32 to ExecuTorch ({args.backend}) …")
    fp32_tmp.write_bytes(lower(model, example, backend=args.backend).buffer)
    print(f"fp32 program {fp32_tmp.stat().st_size / 1e6:.1f} MB")
    if args.quantize == "static":
        print("quantising to int8 …")
        qmodule = quantize(model, example, args.calib_dir, args.size)
        final.write_bytes(lower(model, example, qmodule).buffer)
    else:
        final.write_bytes(fp32_tmp.read_bytes())
    print(f"final program {final.name}  {final.stat().st_size / 1e6:.1f} MB  (quantize={args.quantize})")

    # ── 3. verification on the host ExecuTorch runtime ──
    worst_feat, worst_logit, worst_cam, agree, trials = 0.0, 0.0, 0.0, 0, len(verify)
    for x in verify:
        with torch.no_grad():
            ref_feat = model(x)
            ref_logits, _ = apply_head(ref_feat, head)
        feat = run_pte(str(final), x)
        logits, cam = apply_head(torch.from_numpy(feat), head)
        top = int(logits.argmax())
        _, auto_cam = autograd_gradcam(model, x)
        if not (np.isfinite(feat).all() and torch.isfinite(logits).all()):
            sys.exit("Verification FAILED: the .pte produced NaN/inf. Live assets left unchanged.")
        # relative feature error; NaN-safe (a NaN never compares as "small")
        worst_feat = max(worst_feat, float(np.linalg.norm(feat - ref_feat.numpy()) / np.linalg.norm(ref_feat.numpy())))
        worst_logit = max(worst_logit, float((logits - ref_logits).abs().max()))
        worst_cam = max(worst_cam, float((top_class_cam(cam, top) - auto_cam).abs().max()))
        agree += int(top == int(ref_logits.argmax()))
    print(f"verify on {trials} images: max relative feature error .pte vs PyTorch = {worst_feat:.2e}; max |logit diff| = {worst_logit:.2e}; "
          f"max |cam diff| vs autograd Grad-CAM = {worst_cam:.2e}; top-1 agreement {agree}/{trials}")
    print(f"        feature map shape: {feat.shape}")
    if feat.shape[1] != head["weight"].shape[1] or feat.shape[2] != feat.shape[3]:
        sys.exit("Exported feature map does not match the classifier. Live assets left unchanged.")
    if args.quantize == "none" and (worst_feat > VERIFY_TOL["feat"] or worst_logit > VERIFY_TOL["logit"]
                                    or worst_cam > VERIFY_TOL["cam"] or agree != trials):
        sys.exit("Verification FAILED: the .pte does not reproduce PyTorch. Live assets left unchanged "
                 f"(staged files in {stage}).")

    if args.quantize == "static":
        same, n = 0, 0
        for feed in preprocess_dir(Path(args.calib_dir), args.size, limit=32):
            px = torch.from_numpy(feed["pixels"])
            a, _ = apply_head(torch.from_numpy(run_pte(str(fp32_tmp), px)), head)
            b, _ = apply_head(torch.from_numpy(run_pte(str(final), px)), head)
            same += int(a.argmax() == b.argmax())
            n += 1
        print(f"int8 vs fp32 on {n} real photos: top-1 agreement {same / n:.0%}")
        if same / n < 0.95:
            sys.exit("int8 changes the prediction too often. Live assets left unchanged. "
                     "Use more/better calibration photos or ship fp32 (--quantize none).")
    fp32_tmp.unlink()

    if args.fixtures:
        fx = Path(args.fixtures)
        fx.mkdir(parents=True, exist_ok=True)
        x = verify[-1]
        with torch.no_grad():
            f = model(x)
            lg, cm = apply_head(f, head)
        t = int(lg.argmax())
        (fx / "head.json").write_text(json.dumps(head_json(head, k)))
        (fx / "feat.f32").write_bytes(f[0].float().contiguous().numpy().tobytes())
        (fx / "expected.json").write_text(json.dumps({"logits": lg[0].tolist(), "top": t, "cam": top_class_cam(cm, t)[0, 0].flatten().tolist()}))
        print(f"wrote head fixtures to {fx}")

    (stage / "skinclin.head.json").write_text(json.dumps(head_json(head, k)))
    meta = {
        "name": "skinclin",
        "runtime": "executorch",
        "architecture": name,
        "inputSize": args.size,
        "numClasses": k,
        "camSize": int(feat.shape[-1]),
        "labels": labels,
        "inputs": {"pixels": "float32 [1,3,S,S] RGB 0..255"},
        "outputs": {"feat": "float32 [1,C,h,w] final feature map; classifier + Grad-CAM in skinclin.head.json / head.ts"},
        "channels": int(head["weight"].shape[1]),
        "quantize": args.quantize,
        "backend": args.backend,
        "sizeBytes": final.stat().st_size,
        "sha256": hashlib.sha256(final.read_bytes()).hexdigest(),
        "trained": bool(args.checkpoint),
        "checkpoint": Path(args.checkpoint).name if args.checkpoint else None,
    }
    (stage / "skinclin.meta.json").write_text(json.dumps(meta, indent=2))

    # all checks passed: replace the live assets
    for f in ("skinclin.pte", "skinclin.head.json", "skinclin.meta.json"):
        (stage / f).replace(out_dir / f)
    stage.rmdir()
    print(f"verified; replaced {out_dir}/skinclin.pte, skinclin.head.json, skinclin.meta.json")
    if not args.checkpoint:
        print("\nWARNING: random weights. The app will treat this as a demo model. Re-run with --checkpoint for the real one.")


if __name__ == "__main__":
    main()

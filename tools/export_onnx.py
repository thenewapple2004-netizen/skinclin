#!/usr/bin/env python3
"""Export the trained skin classifier's BACKBONE to ONNX for ONNX Runtime (CPU; web/desktop).

Same contract as the ExecuTorch export (tools/export_pte.py), so the existing classifier head and
Grad-CAM code is reused unchanged (assets/model/skinclin.head.json + src/services/model/head.ts):

  input   pixels  float32 [1, 3, 224, 224]  RGB 0..255 (ImageNet normalisation is inside the graph)
  output  feat    float32 [1, C, h, w]      the final feature map (C=384, 7x7 for EfficientFormerV2-L)

Before anything in assets/model is touched, the script:
  1. runs the model in PyTorch on CPU (finite output, closed-form head == module head,
     closed-form Grad-CAM == autograd Grad-CAM)
  2. checks the installed head/meta belong to this checkpoint (same head weights, labels, shapes)
  3. exports into assets/model/.staging-onnx, validates the graph (onnx.checker, opset, fixed shapes)
  4. runs it with ONNX Runtime CPU on real images and compares features, logits, Grad-CAM, top-1
Only if every check passes is skinclin.onnx moved into place and an "onnx" entry added to
skinclin.meta.json (the .pte and head.json are never modified).

Needs (in the export venv only): pip install onnx onnxruntime

Usage
  python tools/export_onnx.py --checkpoint model_files/.../best.pt
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from export_pte import VERIFY_TOL, cam_vs_autograd, head_json
from skinnet import HERE, apply_head, autograd_gradcam, load_network, preprocess_dir, top_class_cam

OPSET = 17
SIZE = 224  # fixed: EfficientFormerV2 attention biases are built for 224x224 input
INPUT, OUTPUT = "pixels", "feat"


def need(module):
    try:
        return __import__(module)
    except ImportError:
        sys.exit(f"Missing Python package '{module}'. Install in the export venv: pip install onnx onnxruntime")


def check_installed_assets(out_dir: Path, head, k, labels):
    """The ONNX file must pair with the head/meta already in assets/model (same checkpoint)."""
    head_path, meta_path = out_dir / "skinclin.head.json", out_dir / "skinclin.meta.json"
    if not head_path.exists() or not meta_path.exists():
        sys.exit(f"{head_path.name} / {meta_path.name} missing in {out_dir}. Run tools/export_pte.py first.")
    installed = json.loads(head_path.read_text())
    if installed != head_json(head, k):
        sys.exit("The installed skinclin.head.json was made from a different checkpoint (head weights differ). Not exporting.")
    meta = json.loads(meta_path.read_text())
    expected = {"numClasses": k, "inputSize": SIZE, "channels": int(head["weight"].shape[1]), "labels": labels}
    wrong = {key: (meta.get(key), v) for key, v in expected.items() if meta.get(key) != v}
    if wrong:
        sys.exit(f"skinclin.meta.json does not match this checkpoint: {list(wrong)}. Not exporting.")
    return meta


def export(model, example, path: Path, exporter: str):
    kwargs = dict(input_names=[INPUT], output_names=[OUTPUT], opset_version=OPSET)
    with torch.no_grad():
        if exporter == "dynamo":
            program = torch.onnx.export(model, (example,), dynamo=True, external_data=False, **kwargs)
            program.save(str(path))
        else:
            torch.onnx.export(model, (example,), str(path), dynamo=False, do_constant_folding=True, **kwargs)


def validate_graph(path: Path, channels: int):
    """Structural checks; also folds any external-data weights back into one self-contained file."""
    onnx = need("onnx")
    m = onnx.load(str(path))  # loads external data too, if the exporter wrote any
    onnx.checker.check_model(m, full_check=True)
    opset = next((o.version for o in m.opset_import if o.domain in ("", "ai.onnx")), None)
    if opset != OPSET:
        sys.exit(f"Exported opset is {opset}, expected {OPSET}. Try --exporter torchscript.")

    def dims(v):
        return [d.dim_value if d.HasField("dim_value") else d.dim_param for d in v.type.tensor_type.shape.dim]

    ins, outs = [i for i in m.graph.input if i.name == INPUT], [o for o in m.graph.output if o.name == OUTPUT]
    if len(m.graph.input) != 1 or not ins or dims(ins[0]) != [1, 3, SIZE, SIZE]:
        sys.exit(f"Unexpected inputs {[(i.name, dims(i)) for i in m.graph.input]}; expected {INPUT} [1,3,{SIZE},{SIZE}].")
    if len(m.graph.output) != 1 or not outs:
        sys.exit(f"Unexpected outputs {[o.name for o in m.graph.output]}; expected only {OUTPUT}.")
    od = dims(outs[0])
    if len(od) != 4 or od[:2] != [1, channels] or not all(isinstance(d, int) and d > 0 for d in od):
        sys.exit(f"Output {OUTPUT} has shape {od}; expected fixed [1,{channels},h,w].")
    onnx.save(m, str(path), save_as_external_data=False)
    for extra in path.parent.iterdir():  # drop external-data side files, now embedded
        if extra != path and extra.suffix not in (".json",) and extra.name.startswith(path.stem):
            extra.unlink()
    return od


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="trained checkpoint (.pt/.pth)")
    p.add_argument("--model", help="model name (default: stored in checkpoint)")
    p.add_argument("--num-classes", type=int, help="number of classes (default: stored in checkpoint)")
    p.add_argument("--labels", default=str(HERE / "labels_dermnet23.json"), help="JSON list of class names, in training order")
    p.add_argument("--out-dir", default=str(HERE.parent / "assets" / "model"))
    p.add_argument("--verify-dir", default=str(HERE.parent / "assets"), help="images used to verify the export (real photos preferred)")
    p.add_argument("--exporter", choices=["dynamo", "torchscript"], default="dynamo", help="torch.onnx exporter backend")
    args = p.parse_args()
    need("onnx")
    ort = need("onnxruntime")

    model, name, k = load_network(args)
    labels = json.loads(Path(args.labels).read_text())
    if len(labels) != k:
        sys.exit(f"{len(labels)} labels but the model has {k} classes.")
    head = model.head_params()
    channels = int(head["weight"].shape[1])
    out_dir = Path(args.out_dir)
    meta = check_installed_assets(out_dir, head, k, labels)

    # Real images: on uniform noise EfficientFormerV2-L activations reach ~1e5 and comparisons are meaningless.
    verify = [torch.from_numpy(f["pixels"]) for f in preprocess_dir(Path(args.verify_dir), SIZE, limit=8)]
    example = verify[0]

    # ── 1. PyTorch CPU check before export ──
    with torch.no_grad():
        feat = model(example)
        logits, _ = apply_head(feat, head)
        ref = model.logits(feat)
    if tuple(feat.shape) != (1, channels, meta["camSize"], meta["camSize"]) or not torch.isfinite(feat).all():
        sys.exit(f"CPU forward gave {tuple(feat.shape)} (finite={bool(torch.isfinite(feat).all())}); "
                 f"expected [1,{channels},{meta['camSize']},{meta['camSize']}].")
    head_diff = float((logits - ref).abs().max())
    cam_diff = max(cam_vs_autograd(model, x, head)[0] for x in verify[:3])
    print(f"CPU check: feature map {tuple(feat.shape)}; head |logit diff| {head_diff:.2e}; Grad-CAM vs autograd {cam_diff:.2e}")
    if head_diff > VERIFY_TOL["logit"] or cam_diff > VERIFY_TOL["cam"]:
        sys.exit("CPU check failed. Not exporting.")

    # ── 2. export to staging + structural validation ──
    stage = out_dir / ".staging-onnx"
    stage.mkdir(parents=True, exist_ok=True)
    staged = stage / "skinclin.onnx"
    print(f"exporting ONNX opset {OPSET} ({args.exporter}) …")
    export(model, example, staged, args.exporter)
    out_shape = validate_graph(staged, channels)
    print(f"graph OK: {INPUT} [1,3,{SIZE},{SIZE}] -> {OUTPUT} {out_shape}; {staged.stat().st_size / 1e6:.1f} MB")

    # ── 3. ONNX Runtime CPU vs PyTorch on real images ──
    sess = ort.InferenceSession(str(staged), providers=["CPUExecutionProvider"])
    worst_feat = worst_logit = worst_cam = 0.0
    agree = 0
    for x in verify:
        with torch.no_grad():
            ref_feat = model(x)
            ref_logits, _ = apply_head(ref_feat, head)
        got = sess.run([OUTPUT], {INPUT: np.ascontiguousarray(x.numpy(), dtype=np.float32)})[0]
        if got.shape != tuple(ref_feat.shape) or not np.isfinite(got).all():
            sys.exit(f"ONNX Runtime output {got.shape} (finite={bool(np.isfinite(got).all())}). Assets left unchanged.")
        lg, cam = apply_head(torch.from_numpy(got), head)
        top = int(lg.argmax())
        _, auto_cam = autograd_gradcam(model, x)
        worst_feat = max(worst_feat, float(np.linalg.norm(got - ref_feat.numpy()) / np.linalg.norm(ref_feat.numpy())))
        worst_logit = max(worst_logit, float((lg - ref_logits).abs().max()))
        worst_cam = max(worst_cam, float((top_class_cam(cam, top) - auto_cam).abs().max()))
        agree += int(top == int(ref_logits.argmax()))
    n = len(verify)
    print(f"verify on {n} images (ONNX Runtime {ort.__version__}, CPU): max relative feature error {worst_feat:.2e}; "
          f"max |logit diff| {worst_logit:.2e}; max |cam diff| vs autograd Grad-CAM {worst_cam:.2e}; top-1 agreement {agree}/{n}")
    if worst_feat > VERIFY_TOL["feat"] or worst_logit > VERIFY_TOL["logit"] or worst_cam > VERIFY_TOL["cam"] or agree != n:
        sys.exit(f"Verification FAILED. Assets left unchanged (staged file in {staged}).")

    # ── 4. all checks passed: install ──
    final = out_dir / "skinclin.onnx"
    staged.replace(final)
    for leftover in stage.iterdir():
        leftover.unlink()
    stage.rmdir()
    meta["onnx"] = {
        "file": final.name,
        "opset": OPSET,
        "inputs": {INPUT: f"float32 [1,3,{SIZE},{SIZE}] RGB 0..255"},
        "outputs": {OUTPUT: f"float32 {out_shape}"},
        "sizeBytes": final.stat().st_size,
        "sha256": hashlib.sha256(final.read_bytes()).hexdigest(),
        "onnxruntime": ort.__version__,
        "verified": {"images": n, "maxRelFeatErr": worst_feat, "maxLogitDiff": worst_logit, "maxCamDiff": worst_cam, "top1Agreement": f"{agree}/{n}"},
    }
    (out_dir / "skinclin.meta.json").write_text(json.dumps(meta, indent=2))
    print(f"verified; wrote {final} and added 'onnx' to skinclin.meta.json ({name}, {k} classes)")


if __name__ == "__main__":
    main()

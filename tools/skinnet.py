"""Shared pieces for exporting the skin classifier: the model wrapper that bakes preprocessing and
Grad-CAM into the graph, checkpoint loading, a reference autograd Grad-CAM, and a calibration reader."""
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import efficientformer_v2  # noqa: E402,F401  registers custom_eformerv2_s2, efficientformerv2_l, ...
import timm  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SkinNet(nn.Module):
    """Raw pixels → the final 7x7 feature map (the tensor that is global-average-pooled).

    Only the backbone is exported to the phone. The classifier head (optional LayerNorm on the
    pooled vector, then a linear layer) and the Grad-CAM are computed from this map in plain code
    (`apply_head`, mirrored in src/services/model/head.ts): exact, tiny, and it keeps the head in
    full precision even when the backbone is quantised. (Putting the head in the exported graph
    crashed XNNPACK.)

    `net` is either the original EfficientFormerV2 repo model (tools/efficientformer_v2.py) or a
    timm-native backbone (`forward_features` → [B, C, h, w]). `fc` / `norm` give the head when it
    lives outside `net` (checkpoints trained with a custom head)."""

    def __init__(self, net: nn.Module, fc: nn.Linear | None = None, norm: nn.LayerNorm | None = None):
        super().__init__()
        self.net = net
        self.fc = fc
        self.head_norm = norm
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1) * 255.0)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) * 255.0)

    def forward(self, pixels):
        x = (pixels - self.mean) / self.std
        if hasattr(self.net, "forward_tokens"):  # original-repo layout
            x = self.net.patch_embed(x)
            x = self.net.forward_tokens(x)
            return self.net.norm(x)  # [B, C, h, w]
        return self.net.forward_features(x)  # timm layout, includes the final norm

    # kept for the verification code
    features = forward

    def classifier(self):
        """Weight/bias of the final linear layer(s); averages the heads when distillation is on."""
        if self.fc is not None:
            return self.fc.weight, self.fc.bias
        head = self.net.head
        if getattr(self.net, "dist", False):
            dist = self.net.dist_head
            return (head.weight + dist.weight) / 2, (head.bias + dist.bias) / 2
        return head.weight, head.bias

    def head_params(self):
        """Everything apply_head needs, detached: weight, bias and the optional LayerNorm."""
        weight, bias = (t.detach() for t in self.classifier())
        norm = None
        if self.head_norm is not None:
            n = self.head_norm
            norm = {"weight": n.weight.detach(), "bias": n.bias.detach(), "eps": float(n.eps)}
        return {"weight": weight, "bias": bias, "norm": norm}

    def logits(self, feat):
        """Reference (autograd-able) head: avg-pool → [LayerNorm] → linear."""
        p = feat.mean(dim=(2, 3))
        if self.head_norm is not None:
            p = self.head_norm(p)
        weight, bias = self.classifier()
        return F.linear(p, weight, bias)


def apply_head(feat, head):
    """Logits and per-class Grad-CAM from the feature map, in closed form (no autograd).

    The head is avg-pool → [LayerNorm] → linear, so d(logit_k)/d(A_c[h,w]) = alpha[k,c] / (h*w),
    constant over positions, and Grad-CAM for class k is exactly ReLU(sum_c alpha[k,c] * A_c):
      - plain linear: alpha[k] = W[k]
      - with LayerNorm (gamma, eps) on the pooled vector p, x = (p - mean) / s, s = sqrt(var + eps):
        alpha[k] = (g - mean(g) - x * mean(g * x)) / s,  g = gamma * W[k]
    The positive 1/(h*w) factor is dropped: the map is min-max normalised afterwards."""
    weight, bias, norm = head["weight"], head["bias"], head["norm"]
    pooled = feat.mean(dim=(2, 3))                                    # [B, C]
    if norm is None:
        logits = F.linear(pooled, weight, bias)                       # [B, K]
        alpha = weight.unsqueeze(0).expand(feat.shape[0], -1, -1)     # [B, K, C]
    else:
        mu = pooled.mean(-1, keepdim=True)
        s = torch.sqrt(pooled.var(-1, unbiased=False, keepdim=True) + norm["eps"])
        x = (pooled - mu) / s                                         # [B, C]
        logits = F.linear(x * norm["weight"] + norm["bias"], weight, bias)
        g = norm["weight"] * weight                                   # [K, C]
        xb = x.unsqueeze(1)                                           # [B, 1, C]
        alpha = (g - g.mean(-1, keepdim=True) - xb * (g * xb).mean(-1, keepdim=True)) / s.unsqueeze(1)
    cam = F.relu(torch.einsum("bkc,bchw->bkhw", alpha, feat))        # [B, K, h, w]
    return logits, cam


def top_class_cam(cam, k):
    """Normalise the map of class k to 0..1 exactly as the app does."""
    m = cam[:, k:k + 1]
    lo, hi = m.amin(dim=(2, 3), keepdim=True), m.amax(dim=(2, 3), keepdim=True)
    return (m - lo) / (hi - lo + 1e-8)


def _load_timm_backbone_checkpoint(ckpt, args):
    """Checkpoints from the SkinClin training repo: {'model_state': {'backbone.*': timm-native
    EfficientFormerV2, 'head.0': LayerNorm, 'head.2': Linear}, 'cfg': {...}}. Strict: anything
    unexpected aborts instead of being ignored."""
    from timm.models import efficientformer_v2 as timm_ef2  # timm's own module; tools/efficientformer_v2.py shadows the registry name

    cfg = ckpt.get("cfg", {}).get("model", {})
    name = args.model or cfg.get("name")
    k = args.num_classes or cfg.get("num_classes")
    builder = getattr(timm_ef2, name or "", None)
    if builder is None:
        sys.exit(f"Unsupported architecture in checkpoint: {name!r} (timm has no such EfficientFormerV2).")
    state = ckpt["model_state"]
    head_keys = sorted(key for key in state if key.startswith("head."))
    if head_keys != ["head.0.bias", "head.0.weight", "head.2.bias", "head.2.weight"]:
        sys.exit(f"Unrecognised head layout {head_keys}; expected LayerNorm (head.0) → Dropout → Linear (head.2).")
    net = builder(pretrained=False, num_classes=0)
    net.load_state_dict({key[len("backbone."):]: v for key, v in state.items() if key.startswith("backbone.")}, strict=True)
    c = net.num_features
    norm, fc = nn.LayerNorm(c), nn.Linear(c, k)
    norm.load_state_dict({"weight": state["head.0.weight"], "bias": state["head.0.bias"]}, strict=True)
    fc.load_state_dict({"weight": state["head.2.weight"], "bias": state["head.2.bias"]}, strict=True)
    print(f"loaded {args.checkpoint}  (timm {name}, {k} classes, LayerNorm head; epoch {ckpt.get('epoch')}, val {ckpt.get('val_metrics')})")
    return SkinNet(net, fc=fc, norm=norm).eval(), name, k


def load_network(args):
    """Returns (SkinNet, architecture name, number of classes)."""
    ckpt, name, k = None, args.model, args.num_classes
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "model_state" in ckpt:
            return _load_timm_backbone_checkpoint(ckpt, args)
        a = ckpt.get("args") if isinstance(ckpt, dict) else None
        name = name or getattr(a, "model", None) or "efficientformerv2_l"
        k = k or getattr(a, "nb_classes", None)
    if not (name and k):
        sys.exit("Need --model and --num-classes (not stored in the checkpoint).")
    net = timm.create_model(name, num_classes=k, distillation=False)
    if ckpt is not None:
        state = ckpt["model"] if "model" in ckpt else ckpt.get("state_dict", ckpt)
        missing, unexpected = net.load_state_dict(state, strict=False)
        # dist_head.* weights from distillation training are expected to be unused.
        missing = [m for m in missing]
        unexpected = [u for u in unexpected if not u.startswith("dist_head")]
        if missing or unexpected:
            sys.exit(f"Checkpoint does not match the architecture.\n  missing: {missing[:5]}\n  unexpected: {unexpected[:5]}")
        print(f"loaded {args.checkpoint}  ({name}, {k} classes)")
    else:
        print(f"RANDOM weights ({name}, {k} classes): output is meaningless, use for pipeline tests only")
    return SkinNet(net.eval()).eval(), name, k


def autograd_gradcam(model: SkinNet, pixels: torch.Tensor):
    """Reference Grad-CAM via real backprop, for verification."""
    feat = model.features(pixels).detach().requires_grad_(True)
    logits = model.logits(feat)
    top = int(logits.argmax(1))
    logits[0, top].backward()
    alpha = feat.grad.mean(dim=(2, 3), keepdim=True)  # global-average-pooled gradients
    cam = F.relu((alpha * feat).sum(1, keepdim=True)).detach()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return logits.detach(), cam


def preprocess_dir(directory: Path, size: int, limit: int = 64):
    from PIL import Image

    files = sorted(p for p in directory.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:limit]
    if not files:
        sys.exit(f"No images found in {directory}")
    for f in files:
        im = Image.open(f).convert("RGB")
        w, h = im.size
        s = min(w, h)  # same centre-crop the app uses
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size), Image.BILINEAR)
        # contiguous: the ExecuTorch runtime reads raw memory and ignores numpy strides
        yield {"pixels": np.ascontiguousarray(np.asarray(im, dtype=np.float32).transpose(2, 0, 1)[None])}




def _talking_head(conv: nn.Conv2d, attn: torch.Tensor) -> torch.Tensor:
    """A 1x1 conv across the head axis of [B, heads, N, N], written as the identical linear map."""
    return F.linear(attn.permute(0, 2, 3, 1), conv.weight[:, :, 0, 0], conv.bias).permute(0, 3, 1, 2)


def _attention2d_forward_xnnpack(self, x):
    """timm Attention2d.forward with the two talking-head 1x1 convs written as linear maps.

    Mathematically identical (same weights). Needed because ExecuTorch 1.4's XNNPACK delegate
    converts conv -> softmax(dim=-1) -> conv to channels-last and then applies the softmax along the
    wrong axis (35% error, or a crash in larger graphs). Verified against the original by
    `export_friendly` before it is used."""
    B, C, H, W = x.shape
    if self.stride_conv is not None:
        x = self.stride_conv(x)

    q = self.q(x).reshape(B, self.num_heads, -1, self.N).permute(0, 1, 3, 2)
    k = self.k(x).reshape(B, self.num_heads, -1, self.N).permute(0, 1, 2, 3)
    v = self.v(x)
    v_local = self.v_local(v)
    v = v.reshape(B, self.num_heads, -1, self.N).permute(0, 1, 3, 2)

    attn = (q @ k) * self.scale
    attn = attn + self.get_attention_biases(x.device)
    attn = _talking_head(self.talking_head1, attn)
    attn = attn.softmax(dim=-1)
    attn = _talking_head(self.talking_head2, attn)

    x = (attn @ v).transpose(2, 3)
    x = x.reshape(B, self.dh, self.resolution[0], self.resolution[1]) + v_local
    if self.upsample is not None:
        x = self.upsample(x)

    x = self.act(x)
    x = self.proj(x)
    return x


def export_friendly(model: "SkinNet", check_input: torch.Tensor | None = None, tol: float = 1e-4):
    """Swap timm Attention2d.forward for the XNNPACK-safe form on every instance, after checking each one
    reproduces the original on a real activation. Returns the number of modules patched."""
    import types
    try:
        from timm.models.efficientformer_v2 import Attention2d
    except ImportError:
        return 0
    mods = [m for m in model.modules() if type(m) is Attention2d]
    if not mods:
        return 0
    inputs = {}
    if check_input is not None:
        hooks = [m.register_forward_pre_hook(lambda m, a: inputs.__setitem__(m, a[0].detach())) for m in mods]
        with torch.no_grad():
            model(check_input)
        for h in hooks:
            h.remove()
    for m in mods:
        if m in inputs:
            with torch.no_grad():
                ref = m(inputs[m])
                new = _attention2d_forward_xnnpack(m, inputs[m])
            err = float((new - ref).abs().max() / (ref.abs().max() + 1e-12))
            if err > tol:
                sys.exit(f"Rewritten Attention2d differs from timm's original (rel {err:.2e}). Not patching.")
        m.forward = types.MethodType(_attention2d_forward_xnnpack, m)
    return len(mods)

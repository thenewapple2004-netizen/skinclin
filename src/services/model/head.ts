// The classifier head and Grad-CAM, computed from the backbone's final feature map.
// Pure code (no app or native imports) so it is testable in Node. Mirrors `apply_head` in
// tools/skinnet.py exactly. The network ends in global-average-pool → [LayerNorm] → linear, so the
// gradient of a logit w.r.t. the feature map is constant over positions and Grad-CAM for class k is
// ReLU(Σ_c α[k,c]·A_c), with α = W[k] (plain linear) or the LayerNorm-adjusted form below.
// No gradients are needed.

import { base64ToBytes } from '../rag/kbFormat';

export interface HeadNorm {
  weight: Float32Array; // [channels]
  bias: Float32Array; // [channels]
  eps: number;
}

export interface Head {
  classes: number;
  channels: number;
  weight: Float32Array; // [classes * channels], row-major
  bias: Float32Array; // [classes]
  /** LayerNorm applied to the pooled features before the linear layer (absent for a plain linear head). */
  norm?: HeadNorm;
}

interface RawHead {
  classes: number;
  channels: number;
  weight: string;
  bias: string;
  norm?: { type: string; weight: string; bias: string; eps: number };
}

const f32 = (b64: string): Float32Array => {
  const bytes = base64ToBytes(b64);
  const out = new Float32Array(bytes.length / 4);
  new Uint8Array(out.buffer).set(bytes); // copy: a view over `bytes` may be misaligned
  return out;
};

/** Decode the head weights written by tools/export_pte.py (skinclin.head.json). */
export function decodeHead(raw: RawHead): Head {
  const head: Head = { classes: raw.classes, channels: raw.channels, weight: f32(raw.weight), bias: f32(raw.bias) };
  if (head.weight.length !== head.classes * head.channels || head.bias.length !== head.classes) {
    throw new Error('The model head file does not match its declared size.');
  }
  if (raw.norm) {
    // Refuse anything we do not implement exactly, rather than silently skipping it.
    if (raw.norm.type !== 'layernorm') throw new Error(`Unsupported head normalisation "${raw.norm.type}".`);
    const norm = { weight: f32(raw.norm.weight), bias: f32(raw.norm.bias), eps: raw.norm.eps };
    if (norm.weight.length !== head.channels || norm.bias.length !== head.channels || !(norm.eps > 0)) {
      throw new Error('The model head file does not match its declared size.');
    }
    head.norm = norm;
  }
  return head;
}

export interface HeadOutput {
  logits: Float32Array;
  top: number;
  /** Grad-CAM of the top class, min-max normalised to 0..1, row-major [h*w]. */
  cam: Float32Array;
}

/** `feat` is the feature map [channels, h, w] flattened channel-first; `hw` = h*w. */
export function applyHead(feat: ArrayLike<number>, head: Head, hw: number): HeadOutput {
  const { classes, channels, weight, bias } = head;
  if (feat.length !== channels * hw) throw new Error(`Feature map has ${feat.length} values, expected ${channels * hw}.`);

  const pooled = new Float32Array(channels);
  for (let c = 0; c < channels; c++) {
    let sum = 0;
    for (let p = 0; p < hw; p++) sum += feat[c * hw + p];
    pooled[c] = sum / hw;
  }

  // Optional LayerNorm on the pooled vector: x = (pooled - mean) / s, s = sqrt(var + eps).
  const norm = head.norm;
  let x = pooled;
  let s = 1;
  let input = pooled;
  if (norm) {
    let mean = 0;
    for (let c = 0; c < channels; c++) mean += pooled[c];
    mean /= channels;
    let v = 0;
    for (let c = 0; c < channels; c++) v += (pooled[c] - mean) ** 2;
    s = Math.sqrt(v / channels + norm.eps);
    x = new Float32Array(channels);
    input = new Float32Array(channels);
    for (let c = 0; c < channels; c++) {
      x[c] = (pooled[c] - mean) / s;
      input[c] = x[c] * norm.weight[c] + norm.bias[c];
    }
  }

  const logits = new Float32Array(classes);
  let top = 0;
  for (let k = 0; k < classes; k++) {
    let sum = bias[k];
    for (let c = 0; c < channels; c++) sum += weight[k * channels + c] * input[c];
    logits[k] = sum;
    if (sum > logits[top]) top = k;
  }

  // Grad-CAM weights α[c] = d(logit_top)/d(pooled[c]) (up to the positive 1/hw factor).
  const alpha = new Float32Array(channels);
  if (!norm) {
    for (let c = 0; c < channels; c++) alpha[c] = weight[top * channels + c];
  } else {
    // α = (g - mean(g) - x·mean(g⊙x)) / s with g = γ ⊙ W[top]  (LayerNorm Jacobian, transposed)
    let gMean = 0;
    let gxMean = 0;
    for (let c = 0; c < channels; c++) {
      const g = norm.weight[c] * weight[top * channels + c];
      alpha[c] = g;
      gMean += g;
      gxMean += g * x[c];
    }
    gMean /= channels;
    gxMean /= channels;
    for (let c = 0; c < channels; c++) alpha[c] = (alpha[c] - gMean - x[c] * gxMean) / s;
  }

  const cam = new Float32Array(hw);
  for (let p = 0; p < hw; p++) {
    let sum = 0;
    for (let c = 0; c < channels; c++) sum += alpha[c] * feat[c * hw + p];
    cam[p] = sum > 0 ? sum : 0; // ReLU
  }
  let lo = Infinity;
  let hi = -Infinity;
  for (let p = 0; p < hw; p++) {
    lo = Math.min(lo, cam[p]);
    hi = Math.max(hi, cam[p]);
  }
  for (let p = 0; p < hw; p++) cam[p] = (cam[p] - lo) / (hi - lo + 1e-8);

  return { logits, top, cam };
}

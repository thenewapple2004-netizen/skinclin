// DEVELOPMENT ONLY: run the model on your own computer while testing in Expo Go
// (tools/dev_inference_server.py). Expo Go cannot contain the on-device runtime. Enabled only when
// EXPO_PUBLIC_DEV_INFERENCE_URL and EXPO_PUBLIC_DEV_INFERENCE_TOKEN are set; production builds leave
// them unset. The phone sends only the 224×224 model input (not the photo) and gets the backbone's
// feature map back; the classifier head and Grad-CAM run here exactly as on-device.

import head from '../../../assets/model/skinclin.head.json';
import meta from '../../../assets/model/skinclin.meta.json';
import { base64ToBytes } from '../rag/kbFormat';
import { applyHead, decodeHead } from './head';

export const DEV_URL = process.env.EXPO_PUBLIC_DEV_INFERENCE_URL?.replace(/\/+$/, '');
const DEV_TOKEN = process.env.EXPO_PUBLIC_DEV_INFERENCE_TOKEN;
export const devRemoteConfigured = Boolean(__DEV__ && DEV_URL && DEV_TOKEN);

const B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';

/** Standard base64 (no dependency; Hermes may not provide btoa for binary data). */
export function bytesToBase64(bytes: Uint8Array): string {
  let out = '';
  let i = 0;
  for (; i + 2 < bytes.length; i += 3) {
    const n = (bytes[i] << 16) | (bytes[i + 1] << 8) | bytes[i + 2];
    out += B64[n >> 18] + B64[(n >> 12) & 63] + B64[(n >> 6) & 63] + B64[n & 63];
  }
  if (i < bytes.length) {
    const n = (bytes[i] << 16) | ((bytes[i + 1] ?? 0) << 8);
    out += B64[n >> 18] + B64[(n >> 12) & 63] + (i + 1 < bytes.length ? B64[(n >> 6) & 63] : '=') + '=';
  }
  return out;
}

async function call(path: string, body?: unknown) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 20000);
  try {
    const res = await fetch(`${DEV_URL}${path}`, {
      method: body ? 'POST' : 'GET',
      headers: { 'X-Dev-Token': DEV_TOKEN ?? '', ...(body ? { 'Content-Type': 'application/json' } : {}) },
      body: body ? JSON.stringify(body) : undefined,
      signal: ctrl.signal,
    });
    if (!res.ok) throw new Error(`Dev inference server: HTTP ${res.status}`);
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}

export const devRemoteLabel = () => `${meta.architecture === 'efficientformerv2_l' ? 'EfficientFormerV2-L' : meta.architecture} · dev server (testing only)`;

/** Connects to the dev server; throws with a readable message when it cannot be used. */
export async function loadDevRemote() {
  const onnx = (meta as { onnx?: { sha256: string } }).onnx;
  if (!meta.trained || !onnx) throw new Error('No verified ONNX model is installed.');
  let health: { sha256?: string };
  try {
    health = await call('/v1/health');
  } catch (e) {
    throw new Error(`Dev inference server not reachable at ${DEV_URL} (${e instanceof Error ? e.message : 'error'}). Is it running, on the same Wi-Fi?`);
  }
  if (health.sha256 !== onnx.sha256) throw new Error('Dev inference server runs a different model than this app.');

  const size = meta.inputSize;
  const camSize = meta.camSize;
  const hw = camSize * camSize;
  const headWeights = decodeHead(head);
  return {
    size,
    camSize,
    labels: meta.labels,
    async run(pixels: Float32Array) {
      const started = Date.now();
      const u8 = new Uint8Array(pixels.length);
      for (let i = 0; i < pixels.length; i++) u8[i] = Math.max(0, Math.min(255, Math.round(pixels[i]))); // decoded JPEG values are integers
      const res = await call('/v1/features', { pixels: bytesToBase64(u8) });
      const bytes = base64ToBytes(res.feat);
      const feat = new Float32Array(bytes.length / 4);
      new Uint8Array(feat.buffer).set(bytes);
      const { logits, cam } = applyHead(feat, headWeights, hw);
      return { logits, cam, runMs: Date.now() - started };
    },
  };
}

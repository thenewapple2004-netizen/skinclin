// Web inference: ONNX Runtime Web, WASM backend, CPU only. Same contract as the native ExecuTorch
// runtime (executorch.ts): the program is the backbone (raw pixels → final feature map) and the
// classifier + Grad-CAM run in plain code (head.ts), so results match the phone exactly.
//
// ONNX Runtime is NOT bundled by Metro (its ESM build relies on import.meta.url and runtime dynamic
// imports, which Metro cannot transform). Its self-contained build and WASM binary are copied from
// node_modules to public/ort/ by tools/copy-ort-wasm.mjs (postinstall) and loaded natively by the
// browser from this origin. No CDN is used.

import { Asset } from 'expo-asset';

import head from '../../../assets/model/skinclin.head.json';
import meta from '../../../assets/model/skinclin.meta.json';
import type { LoadedModel, ModelInfo } from './executorch';
import { applyHead, decodeHead } from './head';

export type { LoadedModel, ModelInfo, ModelState, RawOutput } from './executorch';

// Types only (erased at build time): the runtime itself is loaded from /ort/ below.
type Ort = typeof import('onnxruntime-web');

// Only the web bundle requires the .onnx, so native builds never include it.
// eslint-disable-next-line @typescript-eslint/no-require-imports
const modelAsset = require('../../../assets/model/skinclin.onnx');

/** Locally hosted ONNX Runtime Web files (see tools/copy-ort-wasm.mjs). */
const ORT_BASE = '/ort/';
const ORT_ENTRY = `${ORT_BASE}ort.wasm.bundle.min.mjs`;

const ARCH_NAMES: Record<string, string> = {
  custom_eformerv2_s2: 'EfficientFormerV2-S2',
  efficientformerv2_l: 'EfficientFormerV2-L',
};

export const modelLabel = () => `${ARCH_NAMES[meta.architecture] ?? meta.architecture} · ONNX Runtime Web (CPU)`;

let info: ModelInfo = { state: 'loading', detail: 'Not loaded yet' };
let loading: Promise<LoadedModel | null> | null = null;
const listeners = new Set<() => void>();

const setInfo = (next: ModelInfo) => {
  info = next;
  listeners.forEach((l) => l());
};

export const getModelInfo = () => info;
export function subscribeModelInfo(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

// A real browser import, invisible to Metro's dependency collection.
const nativeImport = new Function('url', 'return import(url)') as (url: string) => Promise<Ort>;

interface OnnxMeta {
  file: string;
  opset: number;
  sha256: string;
}

async function load(): Promise<LoadedModel | null> {
  const onnx = (meta as { onnx?: OnnxMeta }).onnx;
  if (!meta.trained || !onnx) {
    setInfo({ state: 'untrained', detail: 'No verified ONNX model is installed.' });
    return null;
  }
  if (typeof WebAssembly === 'undefined') {
    setInfo({ state: 'unavailable', detail: 'This browser does not support WebAssembly.' });
    return null;
  }

  let ort: Ort;
  try {
    ort = await nativeImport(ORT_ENTRY);
  } catch {
    setInfo({ state: 'unavailable', detail: 'ONNX Runtime files are missing. Run: node tools/copy-ort-wasm.mjs' });
    return null;
  }

  try {
    // Object form: point only at the .wasm binary. A directory string makes ORT ignore the JS glue
    // embedded in the bundle build and fetch a separate ort-wasm-simd-threaded.mjs (not hosted).
    ort.env.wasm.wasmPaths = { wasm: `${ORT_BASE}ort-wasm-simd-threaded.wasm` };
    ort.env.wasm.numThreads = 1; // threads need cross-origin isolation (COOP/COEP), which the app does not set
    ort.env.wasm.proxy = false;

    const asset = Asset.fromModule(modelAsset);
    const session = await ort.InferenceSession.create(asset.uri, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });

    const size = meta.inputSize;
    const camSize = meta.camSize;
    const hw = camSize * camSize;
    const headWeights = decodeHead(head);
    const [input] = session.inputNames;
    const [output] = session.outputNames;
    if (!input || !output) throw new Error('The ONNX model has no input or output.');

    setInfo({ state: 'ready', detail: `${modelLabel()} · ${(((meta as { onnx?: { sizeBytes?: number } }).onnx?.sizeBytes ?? 0) / 1e6).toFixed(0)} MB` });
    return {
      size,
      camSize,
      labels: meta.labels,
      async run(pixels) {
        const started = Date.now();
        const result = await session.run({ [input]: new ort.Tensor('float32', pixels, [1, 3, size, size]) });
        const out = result[output];
        if (out.dims.length !== 4 || out.dims[1] !== headWeights.channels || out.dims[2] !== camSize || out.dims[3] !== camSize) {
          throw new Error(`Unexpected model output shape [${out.dims.join(', ')}].`);
        }
        const { logits, cam } = applyHead(out.data as Float32Array, headWeights, hw);
        return { logits, cam, runMs: Date.now() - started };
      },
    };
  } catch (e) {
    setInfo({ state: 'error', detail: e instanceof Error ? e.message : 'Could not load the model' });
    return null;
  }
}

/** Loads the model once; resolves to `null` when real inference is not possible. */
export function getModel(): Promise<LoadedModel | null> {
  loading ??= load();
  return loading;
}

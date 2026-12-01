// On-device inference with ExecuTorch (react-native-executorch, built for React Native's New
// Architecture). The bundled program (tools/export_pte.py) is the backbone: raw pixels in, final
// feature map out. The classifier and Grad-CAM are computed from it in plain code (head.ts).
//
// ExecuTorch has native code that Expo Go does not include, so it is loaded lazily and the app
// falls back to simulated results there. Use a development build for real inference.

import { Asset } from 'expo-asset';
import { TurboModuleRegistry } from 'react-native';

import head from '../../../assets/model/skinclin.head.json';
import meta from '../../../assets/model/skinclin.meta.json';
import { applyHead, decodeHead } from './head';
import { DEV_URL, devRemoteConfigured, devRemoteLabel, loadDevRemote } from './devRemote';

// eslint-disable-next-line @typescript-eslint/no-require-imports
const modelAsset = require('../../../assets/model/skinclin.pte');

export type ModelState = 'loading' | 'ready' | 'untrained' | 'unavailable' | 'error';

export interface ModelInfo {
  state: ModelState;
  detail: string;
}

export interface RawOutput {
  logits: Float32Array;
  /** Grad-CAM of the top class, min-max normalised to 0..1. */
  cam: Float32Array;
  runMs: number;
}

interface Loaded {
  size: number;
  camSize: number;
  labels: string[];
  run(pixels: Float32Array): Promise<RawOutput>;
}

type ExecuTorch = typeof import('react-native-executorch');

const ARCH_NAMES: Record<string, string> = {
  custom_eformerv2_s2: 'EfficientFormerV2-S2',
  efficientformerv2_l: 'EfficientFormerV2-L',
  efficientformerv2_s1: 'EfficientFormerV2-S1',
  efficientformerv2_s0: 'EfficientFormerV2-S0',
};

const nativeModelLabel = () =>
  `${ARCH_NAMES[meta.architecture] ?? meta.architecture}${meta.quantize === 'static' ? ' int8' : ''} · on-device`;

let info: ModelInfo = { state: 'loading', detail: 'Not loaded yet' };
let loading: Promise<Loaded | null> | null = null;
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

/** The label stored with results: says when the dev server (not the phone) ran the model. */
export const modelLabel = () => (usingDevRemote ? devRemoteLabel() : nativeModelLabel());
let usingDevRemote = false;

async function load(): Promise<Loaded | null> {
  // An untrained export would give meaningless predictions; only the developer flag runs it.
  if (!meta.trained && process.env.EXPO_PUBLIC_ALLOW_UNTRAINED_MODEL !== '1') {
    setInfo({ state: 'untrained', detail: 'No trained model is installed.' });
    return null;
  }

  // Check the native modules exist before importing the package: importing react-native-executorch
  // pulls in react-native-blob-util, which throws (and is reported as an error) when its native
  // module is missing, as in Expo Go. Looking them up in the registry never throws.
  if (!TurboModuleRegistry.get('ETInstaller') || !TurboModuleRegistry.get('ReactNativeBlobUtil')) {
    // Expo Go: optionally use the developer's own computer (tools/dev_inference_server.py).
    if (devRemoteConfigured) {
      try {
        const remote = await loadDevRemote();
        usingDevRemote = true;
        setInfo({ state: 'ready', detail: `${devRemoteLabel()} at ${DEV_URL}` });
        return remote;
      } catch (e) {
        setInfo({ state: 'unavailable', detail: e instanceof Error ? e.message : 'Dev inference server unavailable.' });
        return null;
      }
    }
    setInfo({ state: 'unavailable', detail: 'It needs a development build; Expo Go and web cannot run it.' });
    return null;
  }

  let et: ExecuTorch;
  try {
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    et = require('react-native-executorch'); // throws when the native module is not in the app (Expo Go)
    if (!et.loadModel) throw new Error('native module missing');
  } catch {
    setInfo({ state: 'unavailable', detail: 'It needs a development build; Expo Go and web cannot run it.' });
    return null;
  }

  try {
    const asset = Asset.fromModule(modelAsset);
    await asset.downloadAsync();
    const path = (asset.localUri ?? asset.uri).replace(/^file:\/\//, '');
    const model = et.loadModel(path);

    const size = meta.inputSize;
    const camSize = meta.camSize;
    const hw = camSize * camSize;
    const headWeights = decodeHead(head);
    const tIn = et.tensor('float32', [1, 3, size, size]);
    const tOut = et.tensor('float32', [1, headWeights.channels, camSize, camSize]);

    setInfo({ state: 'ready', detail: `${nativeModelLabel()} · ${(meta.sizeBytes / 1e6).toFixed(0)} MB` });
    return {
      size,
      camSize,
      labels: meta.labels,
      async run(pixels) {
        const started = Date.now();
        tIn.setData(pixels);
        model.execute('forward', [tIn], [tOut]);
        const feat = tOut.getData(new Float32Array(tOut.numel));
        const { logits, cam } = applyHead(feat, headWeights, hw);
        return { logits, cam, runMs: Date.now() - started };
      },
    };
  } catch (e) {
    setInfo({ state: 'error', detail: e instanceof Error ? e.message : 'Could not load the model' });
    return null;
  }
}

/** Loads the model once; resolves to `null` when real inference is not possible. */
export function getModel(): Promise<Loaded | null> {
  loading ??= load();
  return loading;
}

export type { Loaded as LoadedModel };

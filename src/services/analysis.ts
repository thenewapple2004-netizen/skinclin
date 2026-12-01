// Skin analysis service. Real on-device inference when a trained model is installed and the
// native runtime is available (development build). The clearly-labelled simulation is used ONLY
// for the bundled sample images; a real user photo is never given simulated predictions.

import { conditionInfo, CONDITIONS, type ConditionInfo } from '@/data/conditions';
import type { AnalysisResult, Feature } from '@/types';
import { isSample, sampleName } from './images';
import { getModel, getModelInfo, modelLabel } from './model/runtime';
import { toModelPixels } from './model/preprocess';
import { describeCam, isOutOfDistribution, softmax } from './model/postprocess';
import { estimateQuality } from './model/quality';

export const DEMO_MODEL_NAME = 'SkinClin Vision (demo)';
export const isDemoResult = (r: Pick<AnalysisResult, 'model'>) => r.model === DEMO_MODEL_NAME;

/** The photo cannot be analysed reliably; the message is safe to show the user. */
export class AnalysisRejected extends Error {}

/** The trained model cannot run here (Expo Go, web, not installed, failed to load); the message is safe to show. */
export class ModelUnavailable extends Error {}

function buildFeatures(info: ConditionInfo, cam: ArrayLike<number>, size: number): Feature[] {
  const typical = info.typical.slice(0, 2).map((t) => ({ feature: `Typical of ${info.label.split(' / ')[0]}: ${t.toLowerCase()}` }));
  return [...describeCam(cam, size), ...typical];
}

// ───────────────────────────── real model ─────────────────────────────

async function runModel(uri: string): Promise<AnalysisResult | null> {
  const model = await getModel();
  if (!model) return null;

  const pixels = await toModelPixels(uri, model.size);
  const quality = estimateQuality(pixels, model.size);
  const { logits, cam, runMs } = await model.run(pixels);

  const probs = softmax(logits);
  const ranked = probs.map((p, i) => ({ label: model.labels[i], confidence: p })).sort((a, b) => b.confidence - a.confidence);
  if (isOutOfDistribution(probs)) {
    throw new AnalysisRejected(
      'The model could not recognise a skin condition in this photo. Retake it close to the skin area in good, even light, or choose another photo.',
    );
  }

  const top3 = ranked.slice(0, 3);
  const info = conditionInfo(top3[0].label);
  return {
    predictions: top3,
    cam: Array.from(cam),
    camSize: model.camSize,
    features: buildFeatures(info, cam, model.camSize),
    risk: info.risk,
    quality,
    model: modelLabel(),
    inferenceMs: runMs,
  };
}

// ────────────────────────────── simulation ─────────────────────────────

const SAMPLE_LABELS: Record<string, string> = {
  eczema: 'Eczema',
  nevus: 'Melanoma / Nevi / Moles',
  acne: 'Acne and Rosacea',
};

function hash(s: string) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
}

function rng(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const SIM_CAM_SIZE = 7;

function simulatedCam(cx: number, cy: number, sigma: number, rand: () => number) {
  const cam: number[] = [];
  for (let y = 0; y < SIM_CAM_SIZE; y++) {
    for (let x = 0; x < SIM_CAM_SIZE; x++) {
      const dx = (x + 0.5) / SIM_CAM_SIZE - cx;
      const dy = (y + 0.5) / SIM_CAM_SIZE - cy;
      cam.push(Math.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma)) * (0.85 + 0.15 * rand()));
    }
  }
  const max = Math.max(...cam);
  return cam.map((v) => v / max);
}

async function simulate(uri: string): Promise<AnalysisResult> {
  const started = Date.now();
  const rand = rng(hash(uri));
  const forced = isSample(uri) ? SAMPLE_LABELS[sampleName(uri)] : undefined;
  const top = forced ? CONDITIONS.find((c) => c.label === forced)! : CONDITIONS[Math.floor(rand() * CONDITIONS.length)];
  const others = CONDITIONS.filter((c) => c !== top).sort(() => rand() - 0.5);

  const p1 = 0.62 + rand() * 0.3;
  const p2 = (1 - p1) * (0.55 + rand() * 0.25);
  const p3 = (1 - p1 - p2) * (0.5 + rand() * 0.3);
  await new Promise((r) => setTimeout(r, 1800));

  const cam = simulatedCam(forced ? 0.52 : 0.4 + rand() * 0.2, forced ? 0.49 : 0.4 + rand() * 0.2, 0.17 + rand() * 0.05, rand);
  return {
    predictions: [
      { label: top.label, confidence: p1 },
      { label: others[0].label, confidence: p2 },
      { label: others[1].label, confidence: p3 },
    ],
    cam,
    camSize: SIM_CAM_SIZE,
    features: buildFeatures(top, cam, SIM_CAM_SIZE),
    risk: top.risk,
    quality: 'Good',
    model: DEMO_MODEL_NAME,
    inferenceMs: Date.now() - started,
  };
}

// ──────────────────────────────── public ───────────────────────────────

export async function analyzeImage(uri: string): Promise<AnalysisResult> {
  const real = await runModel(uri);
  if (real) return real;
  if (isSample(uri)) return simulate(uri); // demo images only, labelled "Simulated result"
  throw new ModelUnavailable(
    `The skin-health AI model is not available on this device. ${getModelInfo().detail} ` +
      'Your photo was not analysed, because SkinClin never shows simulated results for real photos. ' +
      'Use the app build with the on-device model, or choose a cosmetic analysis.',
  );
}

/** Start loading the model early so the first scan is not slowed by session creation. */
export const preloadModel = () => void getModel();

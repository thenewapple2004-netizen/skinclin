// Runs only the pipelines the Analysis Router selects and returns one result for the scan.

import type { AnalysisInfo, AnalysisIntent, AnalysisResult, BodyArea, CosmeticMetric } from '@/types';
import { analyzeImage, isDemoResult } from '../analysis';
import { toModelPixels } from '../model/preprocess';
import { estimateQuality } from '../model/quality';
import './analyzers'; // registers the platform's cosmetic analyzers (web: wrinkles, fine lines, pores, texture)
import { allNotMeasured, runCosmeticAnalysis } from './cosmetic';
import { detectFace } from './face';
import { faceSummary, type FaceCheck } from './faceCheck';
import { routeAnalysis } from './router';

export const COSMETIC_MODEL_NAME = 'SkinClin Cosmetic (Phase 1)';

/** Measured capture quality, or 'Unknown' if the photo could not be decoded here (never guessed). */
async function checkQuality(uri: string): Promise<AnalysisResult['quality']> {
  const size = 224;
  try {
    return estimateQuality(await toModelPixels(uri, size), size);
  } catch {
    return 'Unknown';
  }
}

export async function runHybridAnalysis(
  uri: string,
  opts: { bodyArea: BodyArea; intent: AnalysisIntent },
): Promise<AnalysisResult & { analysis: AnalysisInfo }> {
  const plan = routeAnalysis(opts);

  // Skin health only: exactly the existing pipeline, no extra work.
  if (plan.mode === 'skin_health') {
    const result = await analyzeImage(uri);
    return { ...result, analysis: { mode: plan.mode, intent: opts.intent, reasons: plan.reasons } };
  }

  const started = Date.now();
  const quality = await checkQuality(uri);
  const decision = routeAnalysis({ ...opts, quality });

  // Cosmetic metrics need one suitable face; the detector is loaded only now, on first use.
  const cosmeticPipeline = async (): Promise<{ metrics: CosmeticMetric[]; face?: FaceCheck }> => {
    if (!decision.cosmetic) return { metrics: allNotMeasured(quality === 'Unknown' ? 'Image quality could not be checked.' : 'Image quality too low to measure.') };
    const face = await detectFace(uri);
    if (face.status !== 'ok' || !face.landmarks || !face.box) return { metrics: allNotMeasured(face.reason ?? 'No suitable face was found.'), face };
    return { metrics: await runCosmeticAnalysis({ uri, bodyArea: opts.bodyArea, face: { landmarks: face.landmarks, box: face.box } }), face };
  };

  const [skin, cos] = await Promise.all([decision.skinHealth ? analyzeImage(uri) : Promise.resolve(null), cosmeticPipeline()]);
  const reasons = cos.face?.reason ? [...decision.reasons, cos.face.reason] : decision.reasons;
  const analysis: AnalysisInfo = {
    mode: decision.mode,
    intent: opts.intent,
    reasons,
    cosmetic: cos.metrics,
    ...(cos.face && { face: faceSummary(cos.face) }),
  };

  if (skin) {
    // The demo simulation has no quality measure of its own; show the measured one when we have it.
    const q = isDemoResult(skin) && quality !== 'Unknown' ? quality : skin.quality;
    return { ...skin, quality: q, analysis };
  }

  // Cosmetic only: no condition predictions, heatmap or risk assessment were produced.
  return {
    predictions: [],
    cam: [],
    camSize: 0,
    features: [],
    risk: 'low', // required by the stored schema; never shown for cosmetic-only scans
    quality,
    model: COSMETIC_MODEL_NAME,
    inferenceMs: Date.now() - started,
    analysis,
  };
}

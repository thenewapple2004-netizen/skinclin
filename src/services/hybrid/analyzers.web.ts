// Cosmetic analyzers available on web. Imported for its side effect (registration) by run.ts.
// Experimental visual indicators on the photo's own pixels, per facial region (faceRegions.ts):
//  - wrinkles, fine lines: line features (lines.ts) in the forehead, under-eye and cheek regions
//  - pigmentation: localized darker areas (spots.ts) in the forehead, cheeks, nose and chin
//    (under-eyes are left out: dark circles and eye-socket shadow are not spots). Developer-only:
//    hidden unless EXPO_PUBLIC_SHOW_EXPERIMENTAL_PIGMENTATION=1 (false positives, see flags.ts)
//  - pores, texture: small round dark dots / fine surface detail (texture.ts) in the forehead,
//    cheeks and nose (chin left out: beard area)

import type { RegionFinding } from '@/types';
import { decodeImage } from '../model/preprocess.web';
import { disableCosmeticMetric, registerCosmeticAnalyzer, type CosmeticInput, type CosmeticMeasurement } from './cosmetic';
import { faceRegionMasks, type FaceRegionId } from './faceRegions';
import { analyzeLines, overallLevel, prepare, REFERENCE_FACE_WIDTH, type LineKind, type RegionLines } from './lines';
import { PIGMENTATION_HIDDEN_REASON, SHOW_EXPERIMENTAL_PIGMENTATION } from './flags';
import { analyzeSpots } from './spots';
import { analyzeTexture } from './texture';

const LINE_REGIONS: FaceRegionId[] = ['forehead', 'rightUnderEye', 'leftUnderEye', 'rightCheek', 'leftCheek'];
const SPOT_REGIONS: FaceRegionId[] = ['forehead', 'rightCheek', 'leftCheek', 'nose', 'chin'];
const TEXTURE_REGIONS: FaceRegionId[] = ['forehead', 'rightCheek', 'leftCheek', 'nose'];
const REGION_LABEL: Record<string, string> = {
  forehead: 'Forehead',
  rightUnderEye: 'Under-eye (right)',
  leftUnderEye: 'Under-eye (left)',
  rightCheek: 'Cheek (right)',
  leftCheek: 'Cheek (left)',
  nose: 'Nose',
  chin: 'Chin',
};
type Kind = LineKind | 'pigmentation' | 'pores' | 'texture';
const METHOD: Record<Kind, string> = {
  wrinkles: 'Experimental visual indicator (line features); not a clinical measurement',
  fineLines: 'Experimental visual indicator (line features); not a clinical measurement',
  pigmentation:
    'Experimental visual indicator (areas darker than surrounding skin); not a clinical measurement and not a diagnosis: it cannot tell the cause (e.g. melasma, sun spots, marks, freckles)',
  pores: 'Experimental visual indicator (small round dark dots); not a clinical measurement',
  texture: 'Experimental visual indicator (fine surface detail); not a clinical measurement',
};
const MARGIN = 0.1; // crop margin around the face box, as a share of its size

type Analysis = Record<Kind, RegionLines[]>;

/** Both metrics use the same crop and preparation: compute once per photo + face. */
let cache: { key: string; result: Promise<Analysis> } | null = null;

async function analyze(input: CosmeticInput): Promise<Analysis> {
  const { image, width, height, close } = await decodeImage(input.uri);
  try {
    const { box, landmarks } = input.face;
    const x0 = Math.max(0, Math.floor((box.x - box.width * MARGIN) * width));
    const y0 = Math.max(0, Math.floor((box.y - box.height * MARGIN) * height));
    const x1 = Math.min(width, Math.ceil((box.x + box.width * (1 + MARGIN)) * width));
    const y1 = Math.min(height, Math.ceil((box.y + box.height * (1 + MARGIN)) * height));
    const facePx = box.width * width;
    const scale = Math.min(1, REFERENCE_FACE_WIDTH / facePx); // downscale only: never invent detail
    const w = Math.max(1, Math.round((x1 - x0) * scale));
    const h = Math.max(1, Math.round((y1 - y0) * scale));

    const canvas = typeof OffscreenCanvas === 'function' ? new OffscreenCanvas(w, h) : Object.assign(document.createElement('canvas'), { width: w, height: h });
    const ctx = canvas.getContext('2d', { willReadFrequently: true }) as OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D | null;
    if (!ctx) throw new Error('Canvas 2D is not available.');
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(image, x0, y0, x1 - x0, y1 - y0, 0, 0, w, h);
    const { data } = ctx.getImageData(0, 0, w, h);
    const gray = new Float32Array(w * h);
    for (let i = 0; i < gray.length; i++) gray[i] = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];

    // landmarks: full photo (normalised) → this crop (normalised)
    const local = landmarks.map((p) => ({ x: (p.x * width - x0) / (x1 - x0), y: (p.y * height - y0) / (y1 - y0), z: p.z }));
    const masks = faceRegionMasks(local, w, h);
    const lineMasks = masks.filter((m) => LINE_REGIONS.includes(m.id));
    const faceWidth = facePx * scale;
    const prepared = prepare(gray, w, h, faceWidth);
    return {
      fineLines: analyzeLines(prepared, lineMasks, 'fineLines', faceWidth),
      wrinkles: analyzeLines(prepared, lineMasks, 'wrinkles', faceWidth),
      pigmentation: SHOW_EXPERIMENTAL_PIGMENTATION ? analyzeSpots(prepared, masks.filter((m) => SPOT_REGIONS.includes(m.id)), faceWidth) : [],
      pores: analyzeTexture(prepared, masks.filter((m) => TEXTURE_REGIONS.includes(m.id)), 'pores', faceWidth),
      texture: analyzeTexture(prepared, masks.filter((m) => TEXTURE_REGIONS.includes(m.id)), 'texture', faceWidth),
    };
  } finally {
    close();
  }
}

function measurement(results: RegionLines[], kind: Kind): CosmeticMeasurement | null {
  const level = overallLevel(results);
  if (!level) return null; // no region could be measured → the metric shows "Not measured"
  const regions: RegionFinding[] = results.map((r) =>
    r.status === 'measured' ? { region: REGION_LABEL[r.region], level: r.level } : { region: REGION_LABEL[r.region], reason: r.reason },
  );
  return { kind: 'indicator', level, regions, method: METHOD[kind] };
}

function analyzerFor(kind: Kind) {
  return {
    metric: kind,
    async measure(input: CosmeticInput) {
      const key = `${input.uri}|${input.face.box.x}|${input.face.box.y}|${input.face.box.width}`;
      if (cache?.key !== key) cache = { key, result: analyze(input) };
      return measurement((await cache.result)[kind], kind);
    },
  };
}

registerCosmeticAnalyzer(analyzerFor('wrinkles'));
registerCosmeticAnalyzer(analyzerFor('fineLines'));
registerCosmeticAnalyzer(analyzerFor('pores'));
registerCosmeticAnalyzer(analyzerFor('texture'));
if (SHOW_EXPERIMENTAL_PIGMENTATION) registerCosmeticAnalyzer(analyzerFor('pigmentation'));
else disableCosmeticMetric('pigmentation', PIGMENTATION_HIDDEN_REASON);

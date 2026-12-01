// Visible pores and surface texture in facial skin regions. Pure code, CPU only, testable in Node;
// used on web by analyzers.web.ts. Reuses the flat-field preparation, erosion and quality gate of
// lines.ts.
//
// EXPERIMENTAL visual indicators, NOT clinically calibrated: qualitative levels only.
//
// Per region (flat-fielded, so overall tone and gradual lighting cancel out):
//  - noise: robust (MAD) spread of the finest high-pass; too noisy → not measured
//  - facial hair: share of fine, strongly line-like dark pixels; too many → not measured
//  - pores: small round dark dots = local minima of the image, darker than the surrounding skin
//    (wide mean) by max(PORE_MIN, 4 × noise), with low coherence (not part of a line)
//    → count per 1000 skin pixels. The pixel itself is compared, not a blurred version: blurring
//    a 1–3 px dot dilutes it below any usable threshold.
//  - texture: noise-corrected robust spread of a band-pass (fine detail, not lighting) → roughness

import type { RegionMask } from './faceRegions';
import { boxBlur, erode, qualityProblem, REFERENCE_FACE_WIDTH, type LineLevel, type Prepared, type RegionLines } from './lines';

export type TextureKind = 'pores' | 'texture';

/** Pores are ~1–2 px at the reference face width: anything smaller cannot show them. */
export const MIN_FACE_WIDTH_TEXTURE: Record<TextureKind, number> = { pores: 250, texture: 200 };
const PORE_MIN = 0.04; // pore centre ≥ 4 % darker than the surrounding skin
const HAIR_MIN = 0.06; // hair stroke pixel ≥ 6 % darker than the surrounding skin
const PORE_MAX_COHERENCE = 0.4;
const MAX_NOISE = 0.03; // robust noise sigma (relative); above this, dots and texture are noise
const MAX_HAIR_SHARE = 0.12; // share of fine line-like dark pixels that indicates hair/stubble
const LEVELS: Record<TextureKind, [number, number]> = { pores: [4, 10], texture: [0.008, 0.018] }; // uncalibrated

const median = (v: number[]) => {
  if (!v.length) return 0;
  const s = v.slice().sort((a, b) => a - b);
  return s[s.length >> 1];
};

/** Robust sigma (1.4826 × median absolute deviation) of `values` at masked pixels. */
function robustSigma(values: Float32Array, mask: Uint8Array): number {
  const v: number[] = [];
  for (let i = 0; i < mask.length; i++) if (mask[i]) v.push(values[i]);
  const m = median(v);
  return 1.4826 * median(v.map((x) => Math.abs(x - m)));
}

export function analyzeTexture(p: Prepared, regions: RegionMask[], kind: TextureKind, faceWidth: number): RegionLines[] {
  if (faceWidth < MIN_FACE_WIDTH_TEXTURE[kind]) {
    const reason = `The face is too small in the photo to see ${kind === 'pores' ? 'pores' : 'skin texture'}. Move closer.`;
    return regions.map((r) => ({ region: r.id, status: 'not_measured', reason }));
  }
  const k = Math.max(0.5, faceWidth / REFERENCE_FACE_WIDTH);
  const { w, h, norm, coherence } = p;
  const b1 = boxBlur(norm, w, h, 1);
  const b4 = boxBlur(norm, w, h, Math.max(3, Math.round(4 * k)));
  const highPass = new Float32Array(w * h); // finest scale: mostly sensor noise + compression
  const band = new Float32Array(w * h); // fine surface detail
  for (let i = 0; i < highPass.length; i++) {
    highPass[i] = norm[i] - b1[i];
    band[i] = b1[i] - b4[i];
  }
  const [some, many] = LEVELS[kind];

  return regions.map((r): RegionLines => {
    const mask = erode(r.mask, w, h, Math.max(2, Math.round(3 * k)));
    let n = 0;
    for (let i = 0; i < mask.length; i++) n += mask[i];
    const problem = qualityProblem(p, mask, n);
    if (problem) return { region: r.id, status: 'not_measured', reason: problem };

    // Hair first: dense strokes also inflate the noise estimate, and hair is the more specific
    // explanation. Random noise is rarely strongly line-like, so a fixed threshold is safe here.
    let hair = 0;
    for (let i = 0; i < mask.length; i++) if (mask[i] && b4[i] - norm[i] > HAIR_MIN && coherence[i] > 0.6) hair++;
    if (hair / n > MAX_HAIR_SHARE) return { region: r.id, status: 'not_measured', reason: 'Possible facial hair or stubble covers this area.' };

    const noise = robustSigma(highPass, mask);
    if (noise > MAX_NOISE) return { region: r.id, status: 'not_measured', reason: 'Too much image noise (low light or heavy compression).' };

    let index: number;
    if (kind === 'pores') {
      const depthMin = Math.max(PORE_MIN, 4 * noise);
      let dots = 0;
      for (let y = 1; y < h - 1; y++) {
        for (let x = 1; x < w - 1; x++) {
          const i = y * w + x;
          if (!mask[i] || b4[i] - norm[i] < depthMin || coherence[i] > PORE_MAX_COHERENCE) continue;
          const c = norm[i];
          if (c <= norm[i - 1] && c < norm[i + 1] && c <= norm[i - w] && c < norm[i + w] && c <= norm[i - w - 1] && c < norm[i + w + 1] && c <= norm[i - w + 1] && c < norm[i + w - 1]) dots++;
        }
      }
      index = (1000 * dots) / n;
    } else {
      const sigma = robustSigma(band, mask);
      index = Math.sqrt(Math.max(0, sigma * sigma - (noise * noise) / 3)); // remove the noise share left after b1 smoothing
    }
    const level: LineLevel = index >= many ? 'many' : index >= some ? 'some' : 'few';
    return { region: r.id, status: 'measured', level, index };
  });
}

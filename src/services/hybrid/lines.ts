// Visible line features (wrinkles, fine lines) in facial skin regions. Pure code, CPU only, no
// platform imports: testable in Node, used on web by analyzers.web.ts.
//
// EXPERIMENTAL visual indicator. Thresholds are fixed and NOT clinically calibrated; output is a
// qualitative level per region, never a percentage or a clinical grade.
//
// Method, per region (on a grayscale face crop where the face is ≤ 300 px wide; never upsampled):
//  1. flat-field: divide by a large local mean, so gradual lighting and soft shadows cancel out
//  2. dark-valley response at two scales: local mean (wide) − local mean (narrow), relative units
//     (fine lines: narrow scale; wrinkles: wider scale)
//  3. keep only line-like structure: structure-tensor coherence (elongated, not round pores/spots)
//  4. index = share of (eroded) region pixels that are line pixels → level few / some / many
// Quality gates make a region "not measured" instead of guessing: too small, face resolution too
// low, too dark/bright or clipped, too little detail (blur), or uneven lighting (hard shadow).

import type { FaceRegionId, RegionMask } from './faceRegions';

export type LineLevel = 'few' | 'some' | 'many';
export type LineKind = 'fineLines' | 'wrinkles';

export type RegionLines =
  | { region: FaceRegionId; status: 'measured'; level: LineLevel; index: number }
  | { region: FaceRegionId; status: 'not_measured'; reason: string };

/** Reference face width the scales are defined at; larger faces are downscaled to this. */
export const REFERENCE_FACE_WIDTH = 300;
/** Minimum face width (pixels, after any downscale) to resolve each kind of line. */
export const MIN_FACE_WIDTH: Record<LineKind, number> = { fineLines: 250, wrinkles: 150 };

const SCALES: Record<LineKind, { narrow: number; wide: number }> = { fineLines: { narrow: 1, wide: 3 }, wrinkles: { narrow: 2, wide: 6 } };
// Minimum relative darkness of a line pixel vs its surroundings (after flat-field), per scale. The
// fine scale needs a lower bar: a 1-px line is diluted by the 3-px window to ~0.19× its true depth.
const VALLEY_MIN: Record<LineKind, number> = { fineLines: 0.018, wrinkles: 0.035 };
const COHERENCE_MIN = 0.45;
const LEVELS: Record<LineKind, [number, number]> = { fineLines: [0.04, 0.1], wrinkles: [0.03, 0.08] }; // uncalibrated
const QUALITY = { minPixels: 300, minMean: 50, maxMean: 215, maxClipped: 0.05, minDetail: 0.004, maxLightingCv: 0.22 };

/** Separable box blur of radius r (window 2r+1), edges clamped. */
export function boxBlur(src: Float32Array, w: number, h: number, r: number): Float32Array {
  if (r <= 0) return src.slice();
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  const n = 2 * r + 1;
  for (let y = 0; y < h; y++) {
    let acc = 0;
    for (let k = -r; k <= r; k++) acc += src[y * w + Math.min(w - 1, Math.max(0, k))];
    for (let x = 0; x < w; x++) {
      tmp[y * w + x] = acc / n;
      acc += src[y * w + Math.min(w - 1, x + r + 1)] - src[y * w + Math.max(0, x - r)];
    }
  }
  for (let x = 0; x < w; x++) {
    let acc = 0;
    for (let k = -r; k <= r; k++) acc += tmp[Math.min(h - 1, Math.max(0, k)) * w + x];
    for (let y = 0; y < h; y++) {
      out[y * w + x] = acc / n;
      acc += tmp[Math.min(h - 1, y + r + 1) * w + x] - tmp[Math.max(0, y - r) * w + x];
    }
  }
  return out;
}

/** Remove pixels within `r` of the mask edge (feature borders such as eyelids look like lines). */
export function erode(mask: Uint8Array, w: number, h: number, r: number): Uint8Array {
  const f = new Float32Array(mask.length);
  for (let i = 0; i < mask.length; i++) f[i] = mask[i];
  const b = boxBlur(f, w, h, r);
  const out = new Uint8Array(mask.length);
  for (let i = 0; i < mask.length; i++) out[i] = mask[i] && b[i] > 0.999 ? 1 : 0;
  return out;
}

export interface Prepared {
  w: number;
  h: number;
  gray: Float32Array;
  illum: Float32Array;
  norm: Float32Array;
  coherence: Float32Array;
  detail: Float32Array;
}

/** Shared per-image work: flat-field, gradients, coherence. `gray` is 0..255, row-major. */
export function prepare(gray: Float32Array, w: number, h: number, faceWidth: number): Prepared {
  const k = Math.max(0.5, faceWidth / REFERENCE_FACE_WIDTH);
  const illum = boxBlur(gray, w, h, Math.max(4, Math.round(12 * k)));
  const norm = new Float32Array(w * h);
  for (let i = 0; i < norm.length; i++) norm[i] = gray[i] / Math.max(illum[i], 1);

  // Sobel gradients → structure tensor → coherence (0 isotropic … 1 perfectly line-like)
  const jxx = new Float32Array(w * h), jyy = new Float32Array(w * h), jxy = new Float32Array(w * h), detail = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const gx = norm[i - w + 1] + 2 * norm[i + 1] + norm[i + w + 1] - norm[i - w - 1] - 2 * norm[i - 1] - norm[i + w - 1];
      const gy = norm[i + w - 1] + 2 * norm[i + w] + norm[i + w + 1] - norm[i - w - 1] - 2 * norm[i - w] - norm[i - w + 1];
      jxx[i] = gx * gx;
      jyy[i] = gy * gy;
      jxy[i] = gx * gy;
      detail[i] = Math.abs(4 * norm[i] - norm[i - 1] - norm[i + 1] - norm[i - w] - norm[i + w]);
    }
  }
  const r = Math.max(2, Math.round(3 * k));
  const sxx = boxBlur(jxx, w, h, r), syy = boxBlur(jyy, w, h, r), sxy = boxBlur(jxy, w, h, r);
  const coherence = new Float32Array(w * h);
  for (let i = 0; i < coherence.length; i++) {
    const tr = sxx[i] + syy[i];
    coherence[i] = tr > 1e-6 ? Math.sqrt((sxx[i] - syy[i]) ** 2 + 4 * sxy[i] ** 2) / tr : 0;
  }
  return { w, h, gray, illum, norm, coherence, detail };
}

/** Region quality gate (shared by all visual indicators); returns a reason when the region cannot be measured reliably. */
export function qualityProblem(p: Prepared, mask: Uint8Array, pixels: number): string | null {
  if (pixels < QUALITY.minPixels) return 'Region too small in the photo.';
  let sum = 0, clipped = 0, det = 0, il = 0, il2 = 0;
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    const g = p.gray[i];
    sum += g;
    if (g < 10 || g > 245) clipped++;
    det += p.detail[i];
    il += p.illum[i];
    il2 += p.illum[i] ** 2;
  }
  const mean = sum / pixels;
  if (mean < QUALITY.minMean) return 'Too dark to see skin detail.';
  if (mean > QUALITY.maxMean || clipped / pixels > QUALITY.maxClipped) return 'Overexposed: skin detail is washed out.';
  if (det / pixels < QUALITY.minDetail) return 'Too blurry or smoothed to see fine detail.';
  const ilMean = il / pixels;
  const cv = Math.sqrt(Math.max(0, il2 / pixels - ilMean ** 2)) / Math.max(ilMean, 1);
  if (cv > QUALITY.maxLightingCv) return 'Uneven lighting or a shadow across this area.';
  return null;
}

/** Line level for each region, for one kind of line. `faceWidth` is the face width in this image's pixels. */
export function analyzeLines(p: Prepared, regions: RegionMask[], kind: LineKind, faceWidth: number): RegionLines[] {
  if (faceWidth < MIN_FACE_WIDTH[kind]) {
    const reason = 'The face is too small in the photo to resolve these lines. Move closer.';
    return regions.map((r) => ({ region: r.id, status: 'not_measured', reason }));
  }
  const k = Math.max(0.5, faceWidth / REFERENCE_FACE_WIDTH);
  const { narrow, wide } = SCALES[kind];
  const a = boxBlur(p.norm, p.w, p.h, Math.max(1, Math.round(narrow * k)));
  const b = boxBlur(p.norm, p.w, p.h, Math.max(2, Math.round(wide * k)));
  const [some, many] = LEVELS[kind];

  return regions.map((r): RegionLines => {
    const mask = erode(r.mask, p.w, p.h, Math.max(2, Math.round(wide * k)));
    let n = 0;
    for (let i = 0; i < mask.length; i++) n += mask[i];
    const problem = qualityProblem(p, mask, n);
    if (problem) return { region: r.id, status: 'not_measured', reason: problem };
    let lines = 0;
    for (let i = 0; i < mask.length; i++) if (mask[i] && b[i] - a[i] > VALLEY_MIN[kind] && p.coherence[i] > COHERENCE_MIN) lines++;
    const index = lines / n;
    return { region: r.id, status: 'measured', level: index >= many ? 'many' : index >= some ? 'some' : 'few', index };
  });
}

/** Overall level for a metric: the most pronounced measured region (null when none was measured). */
export function overallLevel(results: RegionLines[]): LineLevel | null {
  const order: LineLevel[] = ['few', 'some', 'many'];
  let best = -1;
  for (const r of results) if (r.status === 'measured') best = Math.max(best, order.indexOf(r.level));
  return best < 0 ? null : order[best];
}

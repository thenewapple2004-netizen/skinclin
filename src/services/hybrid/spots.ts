// Visible dark spots / uneven pigmentation in facial skin regions. Pure code, CPU only, testable
// in Node; used on web by analyzers.web.ts. Reuses the flat-field preparation and quality gate of
// lines.ts.
//
// EXPERIMENTAL visual indicator, NOT clinically calibrated, and NOT a diagnosis: it only reports
// localized areas darker than the surrounding skin. It cannot tell melasma, sun spots, post-
// inflammatory marks, freckles or hormonal pigmentation apart, and does not try to.
//
// Method, per region:
//  1. relative darkness vs local skin: 1 − smoothed(flat-fielded image). The flat-field divides by
//     the local mean, so overall skin tone and gradual lighting cancel out (tone-independent).
//  2. candidate pixels: ≥ SPOT_MIN darker than their surroundings
//  3. connected blobs, kept only if spot-like: larger than a pore, smaller than a patch-sized
//     shadow, and not elongated (wrinkles and hairs are lines, not spots)
//  4. index = share of the (eroded) region covered by kept blobs → level few / some / many

import type { RegionMask } from './faceRegions';
import { boxBlur, erode, qualityProblem, REFERENCE_FACE_WIDTH, type LineLevel, type Prepared, type RegionLines } from './lines';

export const MIN_FACE_WIDTH_SPOTS = 150;
const SPOT_MIN = 0.08; // ≥ 8 % darker than the local skin
const AREA_MIN = 5; // px at the reference face width: smaller is a pore or noise
const AREA_MAX_SHARE = 0.08; // a blob bigger than 8 % of the region is shading, not a spot
const MAX_ELONGATION = 3; // bounding-box aspect ratio above this = a line (wrinkle, hair)
const LEVELS: [number, number] = [0.01, 0.04]; // uncalibrated

/** Spot level for each region. `faceWidth` is the face width in this image's pixels. */
export function analyzeSpots(p: Prepared, regions: RegionMask[], faceWidth: number): RegionLines[] {
  if (faceWidth < MIN_FACE_WIDTH_SPOTS) {
    const reason = 'The face is too small in the photo to see spots. Move closer.';
    return regions.map((r) => ({ region: r.id, status: 'not_measured', reason }));
  }
  const k = Math.max(0.5, faceWidth / REFERENCE_FACE_WIDTH);
  const smooth = boxBlur(p.norm, p.w, p.h, 1);
  const areaMin = Math.max(3, Math.round(AREA_MIN * k * k));

  return regions.map((r): RegionLines => {
    const mask = erode(r.mask, p.w, p.h, Math.max(2, Math.round(3 * k)));
    let n = 0;
    for (let i = 0; i < mask.length; i++) n += mask[i];
    const problem = qualityProblem(p, mask, n);
    if (problem) return { region: r.id, status: 'not_measured', reason: problem };

    const dark = new Uint8Array(mask.length);
    for (let i = 0; i < mask.length; i++) if (mask[i] && 1 - smooth[i] >= SPOT_MIN) dark[i] = 1;

    // 4-connected components (iterative flood fill)
    const seen = new Uint8Array(mask.length);
    const stack: number[] = [];
    let covered = 0;
    for (let start = 0; start < dark.length; start++) {
      if (!dark[start] || seen[start]) continue;
      let area = 0, x0 = p.w, y0 = p.h, x1 = -1, y1 = -1;
      stack.push(start);
      seen[start] = 1;
      while (stack.length) {
        const i = stack.pop()!;
        const x = i % p.w, y = (i - x) / p.w;
        area++;
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
        for (const j of [i - 1, i + 1, i - p.w, i + p.w]) {
          if (j < 0 || j >= dark.length || seen[j] || !dark[j]) continue;
          if ((j === i - 1 && x === 0) || (j === i + 1 && x === p.w - 1)) continue;
          seen[j] = 1;
          stack.push(j);
        }
      }
      const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
      const elongation = Math.max(bw, bh) / Math.min(bw, bh);
      if (area >= areaMin && area <= AREA_MAX_SHARE * n && elongation <= MAX_ELONGATION) covered += area;
    }
    const index = covered / n;
    const level: LineLevel = index >= LEVELS[1] ? 'many' : index >= LEVELS[0] ? 'some' : 'few';
    return { region: r.id, status: 'measured', level, index };
  });
}

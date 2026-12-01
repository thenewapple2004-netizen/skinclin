// Facial skin regions from MediaPipe Face Landmarker landmarks (478-point face mesh topology).
// Pure code (no platform imports): polygons are lists of landmark indices, rasterised into masks.
//
// Region masks are skin only: every region is clipped to the face oval (no background) and has the
// eyes, eyebrows and lips removed, with a small margin, so later cosmetic analyzers never measure them.
// "Left"/"right" are the SUBJECT's left/right (a frontal photo shows the subject's right on the image left).

import type { Landmark } from './faceCheck';

export type FaceRegionId = 'forehead' | 'leftCheek' | 'rightCheek' | 'nose' | 'chin' | 'leftUnderEye' | 'rightUnderEye';

/** Landmark-index polygons, standard MediaPipe face mesh indices. */
export const REGION_POLYGONS: Record<FaceRegionId, number[]> = {
  // from the top of the face oval down to the eyebrows' upper edge and the glabella (brows are excluded)
  forehead: [54, 103, 67, 109, 10, 338, 297, 332, 284, 300, 293, 334, 296, 336, 9, 107, 66, 105, 63, 70],
  // lateral cheeks, below the under-eye band and outside the nose/mouth folds
  rightCheek: [116, 117, 118, 119, 100, 142, 203, 206, 216, 192, 213, 147, 123],
  leftCheek: [345, 346, 347, 348, 329, 371, 423, 426, 436, 416, 433, 376, 352],
  // bridge and dorsum down to the tip, above the nostrils
  nose: [168, 417, 465, 357, 343, 437, 420, 279, 294, 327, 2, 98, 64, 49, 198, 217, 114, 128, 245, 193],
  // below the lower lip to the bottom of the face oval
  chin: [43, 106, 182, 83, 18, 313, 406, 335, 273, 422, 430, 394, 379, 378, 400, 377, 152, 148, 176, 149, 150, 169, 210, 202],
  // from the lower eyelid down to the second landmark ring below the eye, where the cheek begins
  rightUnderEye: [133, 155, 154, 153, 145, 144, 163, 7, 33, 226, 35, 111, 117, 118, 119, 120, 121, 128, 245],
  leftUnderEye: [362, 382, 381, 380, 374, 373, 390, 249, 263, 446, 265, 340, 346, 347, 348, 349, 350, 357, 465],
};

export const FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];

/** Never part of general skin analysis. */
export const EXCLUDED_POLYGONS: Record<'rightEye' | 'leftEye' | 'rightEyebrow' | 'leftEyebrow' | 'lips', number[]> = {
  rightEye: [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
  leftEye: [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
  rightEyebrow: [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
  leftEyebrow: [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
  lips: [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185],
};

/** Excluded features are grown by this share of the face width, to keep lashes, lip lines and brow hair out. */
export const EXCLUSION_MARGIN = 0.02;

export interface Point {
  x: number;
  y: number;
}

export interface RegionMask {
  id: FaceRegionId;
  width: number;
  height: number;
  /** Row-major, 1 = skin pixel of this region. */
  mask: Uint8Array;
  pixels: number;
  /** Bounding box of the mask in pixels (empty mask: all zero). */
  box: { x: number; y: number; width: number; height: number };
}

const toPixels = (lm: Landmark[], idx: number[], w: number, h: number): Point[] =>
  idx.map((i) => {
    const p = lm[i];
    if (!p) throw new Error(`Landmark ${i} missing: expected the 478-point MediaPipe face mesh.`);
    return { x: p.x * w, y: p.y * h };
  });

/** Grow a polygon outward from its centroid by `d` pixels (enough for small convex-ish features). */
function grow(poly: Point[], d: number): Point[] {
  const cx = poly.reduce((s, p) => s + p.x, 0) / poly.length;
  const cy = poly.reduce((s, p) => s + p.y, 0) / poly.length;
  return poly.map((p) => {
    const dx = p.x - cx, dy = p.y - cy;
    const len = Math.hypot(dx, dy) || 1;
    return { x: p.x + (dx / len) * d, y: p.y + (dy / len) * d };
  });
}

/** Even-odd scanline fill at pixel centres; `value` 1 sets, 0 clears. */
export function fillPolygon(mask: Uint8Array, width: number, height: number, poly: Point[], value: 0 | 1) {
  const y0 = Math.max(0, Math.floor(Math.min(...poly.map((p) => p.y))));
  const y1 = Math.min(height - 1, Math.ceil(Math.max(...poly.map((p) => p.y))));
  const xs: number[] = [];
  for (let y = y0; y <= y1; y++) {
    const cy = y + 0.5;
    xs.length = 0;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const a = poly[i], b = poly[j];
      if ((a.y > cy) !== (b.y > cy)) xs.push(a.x + ((cy - a.y) * (b.x - a.x)) / (b.y - a.y));
    }
    xs.sort((p, q) => p - q);
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const from = Math.max(0, Math.ceil(xs[k] - 0.5));
      const to = Math.min(width - 1, Math.floor(xs[k + 1] - 0.5));
      for (let x = from; x <= to; x++) mask[y * width + x] = value;
    }
  }
}

/** Skin mask for one region, at the given image size (pixels). */
export function regionMask(landmarks: Landmark[], id: FaceRegionId, width: number, height: number): RegionMask {
  const region = new Uint8Array(width * height);
  fillPolygon(region, width, height, toPixels(landmarks, REGION_POLYGONS[id], width, height), 1);

  // clip to the face oval: nothing outside the face (background, hair beyond the oval)
  const oval = new Uint8Array(width * height);
  const ovalPts = toPixels(landmarks, FACE_OVAL, width, height);
  fillPolygon(oval, width, height, ovalPts, 1);
  for (let i = 0; i < region.length; i++) region[i] &= oval[i];

  // remove eyes, eyebrows and lips (grown by a margin)
  const faceWidth = Math.max(...ovalPts.map((p) => p.x)) - Math.min(...ovalPts.map((p) => p.x));
  for (const idx of Object.values(EXCLUDED_POLYGONS)) {
    fillPolygon(region, width, height, grow(toPixels(landmarks, idx, width, height), faceWidth * EXCLUSION_MARGIN), 0);
  }

  let pixels = 0, x0 = width, y0 = height, x1 = -1, y1 = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (!region[y * width + x]) continue;
      pixels++;
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
    }
  }
  const box = pixels ? { x: x0, y: y0, width: x1 - x0 + 1, height: y1 - y0 + 1 } : { x: 0, y: 0, width: 0, height: 0 };
  return { id, width, height, mask: region, pixels, box };
}

export const FACE_REGION_IDS = Object.keys(REGION_POLYGONS) as FaceRegionId[];

/** Masks for all regions. */
export const faceRegionMasks = (landmarks: Landmark[], width: number, height: number): RegionMask[] =>
  FACE_REGION_IDS.map((id) => regionMask(landmarks, id, width, height));

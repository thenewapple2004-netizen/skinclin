// Face suitability for cosmetic analysis, from detected landmarks. Pure code (no platform imports)
// so it is testable in Node and shared by every face detector implementation.

import type { FaceSummary } from '@/types';

export interface Landmark {
  /** Normalised 0..1 to the oriented photo (x right, y down); z is relative depth. */
  x: number;
  y: number;
  z: number;
}

/** A face check: the stored summary plus, when suitable, the landmarks for the cosmetic analyzers. */
export interface FaceCheck extends FaceSummary {
  landmarks?: Landmark[];
}

/** The face must span at least this share of the photo's width or height to resolve skin detail. */
export const MIN_FACE_SHARE = 0.25;
/** Landmarks may fall this far outside the frame before the face counts as cut off. */
const MAX_OUTSIDE = 0.05;

export const FACE_REASONS = {
  no_face: 'No face was found in the photo, so cosmetic metrics were not measured.',
  multiple_faces: 'More than one face is in the photo. Use a photo of one face for cosmetic metrics.',
  too_small: 'The face is too small in the photo. Move closer so the face fills more of the frame.',
  partial: 'Part of the face is outside the photo. Centre the whole face in the frame.',
  unavailable: 'Face detection is not available on this device yet, so cosmetic metrics were not measured.',
  error: 'Face detection failed on this photo, so cosmetic metrics were not measured.',
} as const;

export function boundingBox(points: Landmark[]) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const p of points) {
    x0 = Math.min(x0, p.x);
    y0 = Math.min(y0, p.y);
    x1 = Math.max(x1, p.x);
    y1 = Math.max(y1, p.y);
  }
  return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
}

/** Decide whether the detected faces make a photo suitable for cosmetic analysis. */
export function assessFaces(faces: Landmark[][]): FaceCheck {
  const found = faces.filter((f) => f.length > 0);
  if (found.length === 0) return { status: 'no_face', reason: FACE_REASONS.no_face };
  if (found.length > 1) return { status: 'multiple_faces', reason: FACE_REASONS.multiple_faces };

  const landmarks = found[0];
  const box = boundingBox(landmarks);
  const summary = { box, landmarkCount: landmarks.length };
  if (box.x < -MAX_OUTSIDE || box.y < -MAX_OUTSIDE || box.x + box.width > 1 + MAX_OUTSIDE || box.y + box.height > 1 + MAX_OUTSIDE) {
    return { status: 'partial', reason: FACE_REASONS.partial, ...summary };
  }
  if (Math.max(box.width, box.height) < MIN_FACE_SHARE) return { status: 'too_small', reason: FACE_REASONS.too_small, ...summary };
  return { status: 'ok', ...summary, landmarks };
}

/** The part stored with the scan (drops the landmark array). */
export const faceSummary = ({ landmarks: _omit, ...summary }: FaceCheck): FaceSummary => summary;

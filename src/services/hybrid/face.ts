// Face detection, native (iOS/Android): not implemented yet. MediaPipe Tasks Vision is web-only;
// the web version is face.web.ts (Metro picks it automatically). Reporting 'unavailable' makes the
// router skip cosmetic metrics with a clear reason instead of measuring an unchecked photo.

import { FACE_REASONS, type FaceCheck } from './faceCheck';

export async function detectFace(_uri: string): Promise<FaceCheck> {
  return { status: 'unavailable', reason: FACE_REASONS.unavailable };
}

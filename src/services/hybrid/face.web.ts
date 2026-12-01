// Face detection on web: MediaPipe Face Landmarker (478 landmarks), CPU delegate, IMAGE mode.
//
// Loaded only when a cosmetic analysis asks for it (first call to detectFace), never at app start.
// Like ONNX Runtime, MediaPipe is not bundled by Metro: its runtime is copied from node_modules to
// public/mediapipe/ by tools/copy-mediapipe.mjs and imported natively by the browser. The model
// (public/mediapipe/face_landmarker.task) is served from this origin. No CDN, no paid service.

import { decodeImage } from '../model/preprocess.web';
import { assessFaces, FACE_REASONS, type FaceCheck } from './faceCheck';

// Types only (erased at build time).
type Vision = typeof import('@mediapipe/tasks-vision');
type FaceLandmarker = import('@mediapipe/tasks-vision').FaceLandmarker;

const BASE = '/mediapipe/';
const nativeImport = new Function('url', 'return import(url)') as (url: string) => Promise<Vision>;

let loading: Promise<FaceLandmarker | null> | null = null;

async function load(): Promise<FaceLandmarker | null> {
  try {
    const vision = await nativeImport(`${BASE}vision_bundle.mjs`);
    const fileset = await vision.FilesetResolver.forVisionTasks(`${BASE}wasm`);
    return await vision.FaceLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: `${BASE}face_landmarker.task`, delegate: 'CPU' },
      runningMode: 'IMAGE',
      numFaces: 2, // two, so a second face can be detected and the photo rejected
      minFaceDetectionConfidence: 0.5,
      minFacePresenceConfidence: 0.5,
      outputFaceBlendshapes: false,
      outputFacialTransformationMatrixes: false,
    });
  } catch {
    loading = null; // allow a retry on the next scan (e.g. files restored after a failed install)
    return null;
  }
}

/** Detect faces in the photo and decide whether it is suitable for cosmetic analysis. */
export async function detectFace(uri: string): Promise<FaceCheck> {
  loading ??= load();
  const landmarker = await loading;
  if (!landmarker) return { status: 'unavailable', reason: FACE_REASONS.unavailable };

  let image: Awaited<ReturnType<typeof decodeImage>> | null = null;
  try {
    image = await decodeImage(uri);
    const result = landmarker.detect(image.image);
    return assessFaces(result.faceLandmarks.map((face) => face.map(({ x, y, z }) => ({ x, y, z }))));
  } catch {
    return { status: 'error', reason: FACE_REASONS.error };
  } finally {
    image?.close();
  }
}

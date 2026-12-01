# Face test fixtures

- `portrait.jpg`: MediaPipe test asset (`https://storage.googleapis.com/mediapipe-assets/portrait.jpg`,
  distributed with MediaPipe under Apache-2.0). It is an official White House portrait, a work of the
  US federal government and in the public domain. Used for testing only; never bundled in the app.
- `portrait_face.jpg`: 400×400 crop of `portrait.jpg` (box 210,0–610,400) so the face fills the frame.
- `portrait_face.landmarks.json`: the 478 landmarks MediaPipe Face Landmarker (tasks-vision 1.2.3,
  `face_landmarker.task` float16 v1) returned for `portrait_face.jpg` in the web app, as `[x, y, z]`
  normalised to the image. Used by `tools/check_pipeline.mjs` for the facial-region geometry tests.

// Copies the MediaPipe Tasks Vision runtime the web app loads on demand into public/mediapipe/
// (served at /mediapipe/). Runs on postinstall so the hosted files match the installed version.
// The face model (public/mediapipe/face_landmarker.task, Apache-2.0) is committed, not copied.
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';

const root = resolve(import.meta.dirname, '..');
const pkg = join(root, 'node_modules/@mediapipe/tasks-vision');
const dest = join(root, 'public/mediapipe');
const FILES = { 'vision_bundle.mjs': 'vision_bundle.mjs', 'wasm/vision_wasm_internal.js': 'wasm/vision_wasm_internal.js', 'wasm/vision_wasm_internal.wasm': 'wasm/vision_wasm_internal.wasm' };

if (!existsSync(pkg)) {
  console.log('[copy-mediapipe] @mediapipe/tasks-vision not installed; skipping.');
  process.exit(0);
}
mkdirSync(join(dest, 'wasm'), { recursive: true });
for (const [from, to] of Object.entries(FILES)) copyFileSync(join(pkg, from), join(dest, to));
const { version } = JSON.parse(readFileSync(join(pkg, 'package.json'), 'utf8'));
writeFileSync(join(dest, 'VERSION'), `${version}\n`);
console.log(`[copy-mediapipe] @mediapipe/tasks-vision ${version} → public/mediapipe/`);

// Copies the ONNX Runtime Web files the web app loads at runtime into public/ort/ (served at /ort/).
// Runs on postinstall so the hosted files always match the installed onnxruntime-web version.
// Only the single-threaded-capable SIMD WASM build and its self-contained JS entry are needed.
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';

const root = resolve(import.meta.dirname, '..');
const src = join(root, 'node_modules/onnxruntime-web/dist');
const dest = join(root, 'public/ort');
const FILES = ['ort.wasm.bundle.min.mjs', 'ort-wasm-simd-threaded.wasm'];

if (!existsSync(src)) {
  console.log('[copy-ort-wasm] onnxruntime-web not installed; skipping.');
  process.exit(0);
}
mkdirSync(dest, { recursive: true });
for (const f of FILES) copyFileSync(join(src, f), join(dest, f));
const { version } = JSON.parse(readFileSync(join(root, 'node_modules/onnxruntime-web/package.json'), 'utf8'));
writeFileSync(join(dest, 'VERSION'), `${version}\n`);
console.log(`[copy-ort-wasm] onnxruntime-web ${version} → public/ort/`);

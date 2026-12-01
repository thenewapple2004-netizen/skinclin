/** Interleaved RGB bytes (jpeg-js output) → channel-first float32 [3*S*S] holding 0..255. */
export function rgbToChw(rgb: ArrayLike<number>, size: number): Float32Array {
  const plane = size * size;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    out[i] = rgb[i * 3];
    out[plane + i] = rgb[i * 3 + 1];
    out[2 * plane + i] = rgb[i * 3 + 2];
  }
  return out;
}

/** The centred square crop used by the model input (same rounding as the native preprocessing). */
export function centerCropRect(width: number, height: number) {
  const side = Math.min(width, height);
  return { x: Math.floor((width - side) / 2), y: Math.floor((height - side) / 2), side };
}

/** Canvas RGBA bytes → interleaved RGB (alpha dropped; the canvas is pre-filled black, like a JPEG). */
export function rgbaToRgb(rgba: ArrayLike<number>): Uint8Array {
  const n = Math.floor(rgba.length / 4);
  const out = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) {
    out[i * 3] = rgba[i * 4];
    out[i * 3 + 1] = rgba[i * 4 + 1];
    out[i * 3 + 2] = rgba[i * 4 + 2];
  }
  return out;
}

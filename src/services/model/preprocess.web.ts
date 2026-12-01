// Photo → model input, web version (browser Canvas). Mirrors preprocess.ts (native): EXIF
// orientation applied, centre-crop to a square, resize to S×S, RGB, channel-first float32 holding
// raw 0..255 values (the model does the ImageNet normalisation itself).
//
// Differences from native, by design of the platform: the browser's resampler is used instead of
// expo-image-manipulator's, and there is no intermediate JPEG re-encode. Values are therefore close
// to, not bit-identical with, the phone's.

import { Asset } from 'expo-asset';

import { sampleModule } from '@/components/ScanImage';
import { isSample, sampleName } from '@/services/images';
import { centerCropRect, rgbaToRgb, rgbToChw } from './pixels';

type Drawable = ImageBitmap | HTMLImageElement;

async function sourceUrl(uri: string): Promise<string> {
  if (!isSample(uri)) return uri; // blob:, data:, http(s): from the image picker or camera
  const asset = Asset.fromModule(sampleModule(sampleName(uri)));
  await asset.downloadAsync();
  return asset.localUri ?? asset.uri;
}

/** Decoded image with EXIF orientation applied. */
async function decode(url: string): Promise<{ image: Drawable; width: number; height: number; close(): void }> {
  if (typeof createImageBitmap === 'function') {
    try {
      const blob = await (await fetch(url)).blob();
      const bmp = await createImageBitmap(blob, { imageOrientation: 'from-image' });
      return { image: bmp, width: bmp.width, height: bmp.height, close: () => bmp.close() };
    } catch {
      // fall through: older browsers reject the options object or the fetch (e.g. CORS)
    }
  }
  const img = new Image();
  img.crossOrigin = 'anonymous';
  img.src = url;
  await img.decode(); // <img> applies EXIF orientation by default (CSS image-orientation: from-image)
  return { image: img, width: img.naturalWidth, height: img.naturalHeight, close: () => undefined };
}

/** Decoded, EXIF-oriented photo for other browser image tasks (face detection). Call `close()` when done. */
export async function decodeImage(uri: string) {
  return decode(await sourceUrl(uri));
}

function canvas2d(size: number) {
  const canvas: OffscreenCanvas | HTMLCanvasElement =
    typeof OffscreenCanvas === 'function' ? new OffscreenCanvas(size, size) : Object.assign(document.createElement('canvas'), { width: size, height: size });
  const ctx = canvas.getContext('2d', { willReadFrequently: true }) as OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D | null;
  if (!ctx) throw new Error('Canvas 2D is not available in this browser.');
  return ctx;
}

/** Returns Float32Array [3*S*S], CHW, RGB, 0..255. */
export async function toModelPixels(uri: string, size: number): Promise<Float32Array> {
  const { image, width, height, close } = await decode(await sourceUrl(uri));
  try {
    if (!width || !height) throw new Error('Could not read the image.');
    const { x, y, side } = centerCropRect(width, height);
    const ctx = canvas2d(size);
    ctx.fillStyle = '#000'; // transparent pixels become black, as in the native JPEG step
    ctx.fillRect(0, 0, size, size);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(image, x, y, side, side, 0, 0, size, size);
    const { data } = ctx.getImageData(0, 0, size, size);
    return rgbToChw(rgbaToRgb(data), size);
  } finally {
    close();
  }
}

import { Ionicons } from '@expo/vector-icons';
import { useId, useMemo, useState } from 'react';
import { Image, StyleSheet, Text, View, type DimensionValue } from 'react-native';
import Svg, { Defs, LinearGradient, Rect, Stop } from 'react-native-svg';

import { isSample, sampleName } from '@/services/images';

// Bundled demo photos (tools/gen_skin.py, procedurally generated, no real patient imagery).
const SAMPLES: Record<string, number> = {
  eczema: require('../../assets/skin-sample.jpg'),
  nevus: require('../../assets/skin-sample-nevus.jpg'),
  acne: require('../../assets/skin-sample-acne.jpg'),
};

/** Bundled asset module id for a `sample:<name>` URI. */
export const sampleModule = (name: string) => SAMPLES[name];

export const SAMPLE_URIS = Object.keys(SAMPLES).map((k) => `sample:${k}`);

const RES = 48; // upsampled heatmap resolution

/** Jet colormap, the standard palette for Grad-CAM visualisations. */
function jet(v: number) {
  const c = (x: number) => Math.round(255 * Math.min(1, Math.max(0, x)));
  return `rgb(${c(1.5 - Math.abs(4 * v - 3))},${c(1.5 - Math.abs(4 * v - 2))},${c(1.5 - Math.abs(4 * v - 1))})`;
}

/** Bilinear upsample of a size×size grid to RES×RES. */
function upsample(cam: number[], size: number) {
  const out: number[] = [];
  for (let y = 0; y < RES; y++) {
    const gy = Math.min(size - 1, Math.max(0, ((y + 0.5) / RES) * size - 0.5));
    const y0 = Math.floor(gy);
    const y1 = Math.min(size - 1, y0 + 1);
    const fy = gy - y0;
    for (let x = 0; x < RES; x++) {
      const gx = Math.min(size - 1, Math.max(0, ((x + 0.5) / RES) * size - 0.5));
      const x0 = Math.floor(gx);
      const x1 = Math.min(size - 1, x0 + 1);
      const fx = gx - x0;
      const top = cam[y0 * size + x0] * (1 - fx) + cam[y0 * size + x1] * fx;
      const bot = cam[y1 * size + x0] * (1 - fx) + cam[y1 * size + x1] * fx;
      out.push(top * (1 - fy) + bot * fy);
    }
  }
  return out;
}

/** Each row is one rect with a horizontal gradient: smooth across, no seams between cells. */
function Heatmap({ cam, size }: { cam: number[]; size: number }) {
  const uid = useId().replace(/:/g, '');
  const cells = useMemo(() => upsample(cam, size), [cam, size]);
  const rows = Array.from({ length: RES }, (_, y) => cells.slice(y * RES, (y + 1) * RES));
  return (
    <Svg width="100%" height="100%" viewBox={`0 0 ${RES} ${RES}`} preserveAspectRatio="none" style={StyleSheet.absoluteFill}>
      <Defs>
        {rows.map((row, y) => (
          <LinearGradient key={y} id={`${uid}r${y}`} x1="0" y1="0" x2="1" y2="0">
            {row.map((v, x) => (
              <Stop key={x} offset={(x + 0.5) / RES} stopColor={jet(v)} stopOpacity={0.62 * Math.pow(v, 0.8)} />
            ))}
          </LinearGradient>
        ))}
      </Defs>
      {rows.map((_, y) => (
        <Rect key={y} x={0} y={y} width={RES} height={1} fill={`url(#${uid}r${y})`} />
      ))}
    </Svg>
  );
}

interface Props {
  uri: string;
  width: DimensionValue;
  height: DimensionValue;
  cam?: number[];
  camSize?: number;
  showHeatmap?: boolean;
  radius?: number;
}

/** A scan photo with an optional Grad-CAM heatmap overlay. */
export function ScanImage({ uri, width, height, cam, camSize = 7, showHeatmap, radius = 0 }: Props) {
  const [failedUri, setFailedUri] = useState<string | null>(null);
  // Scans synced from another device have no photo here; a deleted file fails to load.
  const missing = !uri || failedUri === uri;
  const source = isSample(uri) ? SAMPLES[sampleName(uri)] : { uri };
  const large = typeof width === 'number' && width >= 200;

  return (
    <View style={{ width, height, borderRadius: radius, overflow: 'hidden', backgroundColor: '#1E293B' }}>
      {missing ? (
        <View style={styles.missing}>
          <Ionicons name="image-outline" size={large ? 34 : 18} color="#64748B" />
          {large && <Text style={styles.missingText}>Photo is stored on the device that captured it</Text>}
        </View>
      ) : (
        <Image source={source} style={{ width: '100%', height: '100%' }} resizeMode="cover" onError={() => setFailedUri(uri)} />
      )}
      {showHeatmap && cam && cam.length > 0 && !missing && <Heatmap cam={cam} size={camSize} />}
    </View>
  );
}

const styles = StyleSheet.create({
  missing: { flex: 1, alignItems: 'center', justifyContent: 'center', gap: 8, paddingHorizontal: 16 },
  missingText: { color: '#94A3B8', fontSize: 13, textAlign: 'center', lineHeight: 18 },
});

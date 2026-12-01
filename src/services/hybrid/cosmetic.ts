// Cosmetic analysis pipeline. Each metric is produced by a registered analyzer; a metric with no
// analyzer is reported as "Not measured". Values are never estimated, defaulted or simulated.
// Registered so far (web only): wrinkles, fine lines, pores, texture (and, developer-only,
// pigmentation), as experimental visual indicators.

import type { BodyArea, CosmeticMetric, CosmeticMetricId, RegionFinding, VisualLevel } from '@/types';
import type { Landmark } from './faceCheck';

export interface CosmeticMetricDef {
  id: CosmeticMetricId;
  label: string;
  /** Only meaningful on a face photo. */
  faceOnly?: boolean;
}

export const COSMETIC_METRICS: CosmeticMetricDef[] = [
  { id: 'wrinkles', label: 'Wrinkles' },
  { id: 'fineLines', label: 'Fine lines' },
  { id: 'pores', label: 'Pores' },
  { id: 'texture', label: 'Texture' },
  { id: 'pigmentation', label: 'Pigmentation' },
  { id: 'dryness', label: 'Dryness' },
  { id: 'firmness', label: 'Firmness' },
  { id: 'elasticity', label: 'Elasticity' },
  { id: 'collagenLoss', label: 'Collagen loss' },
  { id: 'skinAge', label: 'Estimated skin age', faceOnly: true },
];

export interface CosmeticInput {
  /** Photo URI (file://, or sample:<name> for bundled demo images). */
  uri: string;
  bodyArea: BodyArea;
  /** The single suitable face found by the face check (478 MediaPipe landmarks, normalised 0..1). */
  face: { landmarks: Landmark[]; box: { x: number; y: number; width: number; height: number } };
}

export type CosmeticMeasurement =
  | {
      value: number;
      unit: string;
      /** Model/method name and version, shown next to the value. */
      method: string;
    }
  | {
      /** Experimental visual indicator: qualitative level, per-region findings, no number. */
      kind: 'indicator';
      level: VisualLevel;
      regions: RegionFinding[];
      method: string;
    };

/**
 * A validated measurement method for one metric. Return null when it cannot measure this photo;
 * the metric is then reported as not measured. Never return a placeholder value.
 */
export interface CosmeticAnalyzer {
  metric: CosmeticMetricId;
  measure(input: CosmeticInput): Promise<CosmeticMeasurement | null>;
}

const analyzers = new Map<CosmeticMetricId, CosmeticAnalyzer>();
const disabled = new Map<CosmeticMetricId, string>();

/** Switch a metric off (e.g. an unreliable experimental indicator): it is reported as not measured with `reason`. */
export function disableCosmeticMetric(metric: CosmeticMetricId, reason: string) {
  disabled.set(metric, reason);
}

/** Analyzers register here (analyzers.web.ts on web). An analyzer returns null when it cannot measure. */
export function registerCosmeticAnalyzer(a: CosmeticAnalyzer) {
  analyzers.set(a.metric, a);
}

const notMeasured = (def: CosmeticMetricDef, reason: string): CosmeticMetric => ({ id: def.id, label: def.label, status: 'not_measured', reason });

/** Every metric marked not measured with the same reason (e.g. the photo quality is too low). */
export const allNotMeasured = (reason: string): CosmeticMetric[] => COSMETIC_METRICS.map((d) => notMeasured(d, reason));

export async function runCosmeticAnalysis(input: CosmeticInput): Promise<CosmeticMetric[]> {
  return Promise.all(
    COSMETIC_METRICS.map(async (def): Promise<CosmeticMetric> => {
      if (def.faceOnly && input.bodyArea !== 'Face') return notMeasured(def, 'Only measured on face photos.');
      const off = disabled.get(def.id);
      if (off) return notMeasured(def, off);
      const analyzer = analyzers.get(def.id);
      if (!analyzer) return notMeasured(def, 'No validated model for this metric yet.');
      try {
        const m = await analyzer.measure(input);
        if (!m) return notMeasured(def, 'Could not be measured on this photo.');
        if ('kind' in m) return { id: def.id, label: def.label, status: 'indicator', level: m.level, regions: m.regions, method: m.method };
        if (!Number.isFinite(m.value)) return notMeasured(def, 'Could not be measured on this photo.');
        return { id: def.id, label: def.label, status: 'measured', value: m.value, unit: m.unit, method: m.method };
      } catch {
        return notMeasured(def, 'Measurement failed on this photo.');
      }
    }),
  );
}

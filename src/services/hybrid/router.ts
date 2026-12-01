// Analysis Router: decides which pipelines (skin health, cosmetic, or both) apply to a photo,
// from the body region, the user's stated intent and the measured image quality.
// Pure functions only, so the decision is predictable and easy to test.

import type { AnalysisIntent, AnalysisMode, AnalysisResult, BodyArea, Scan } from '@/types';

export interface RouteInput {
  bodyArea: BodyArea;
  intent: AnalysisIntent;
  /** Measured capture quality; omit before it is known. */
  quality?: AnalysisResult['quality'];
}

export interface RouteDecision {
  mode: AnalysisMode;
  /** Run the skin-health (condition screening) pipeline. */
  skinHealth: boolean;
  /** Run the cosmetic pipeline. False when the plan includes it but the photo cannot support it. */
  cosmetic: boolean;
  /** The router cannot tell what the user wants: ask them to choose. */
  uncertain: boolean;
  reasons: string[];
}

export const MODE_LABEL: Record<AnalysisMode, string> = {
  skin_health: 'Skin health',
  cosmetic: 'Cosmetic',
  combined: 'Skin health + cosmetic',
};

/** Regions where both a skin concern and a cosmetic assessment are plausible, so we ask. */
const AMBIGUOUS_AREAS: BodyArea[] = ['Face'];

/** Cosmetic metrics need detail the photo must actually show. */
const COSMETIC_MIN_QUALITY: AnalysisResult['quality'][] = ['Good', 'Fair'];

function baseMode(bodyArea: BodyArea, intent: AnalysisIntent): { mode: AnalysisMode; uncertain: boolean; reason: string } {
  if (intent !== 'auto') return { mode: intent, uncertain: false, reason: `You chose ${MODE_LABEL[intent].toLowerCase()} analysis.` };
  if (AMBIGUOUS_AREAS.includes(bodyArea)) {
    // Safe default if the user dismisses the choice: the existing screening behaviour.
    return { mode: 'skin_health', uncertain: true, reason: `${bodyArea} photos can be checked for skin concerns or cosmetic changes.` };
  }
  return { mode: 'skin_health', uncertain: false, reason: `${bodyArea} photos are checked for skin health concerns.` };
}

export function routeAnalysis({ bodyArea, intent, quality }: RouteInput): RouteDecision {
  const { mode, uncertain, reason } = baseMode(bodyArea, intent);
  const reasons = [reason];
  const wantsCosmetic = mode !== 'skin_health';
  let cosmetic = wantsCosmetic;

  if (wantsCosmetic && quality !== undefined && !COSMETIC_MIN_QUALITY.includes(quality)) {
    cosmetic = false;
    reasons.push(
      quality === 'Unknown'
        ? 'Image quality could not be checked, so cosmetic metrics were not measured.'
        : 'Image quality is too low for cosmetic metrics, so they were not measured.',
    );
  }

  return { mode, skinHealth: mode !== 'cosmetic', cosmetic, uncertain, reasons };
}

/**
 * Scans made before the router have no `analysis`: they are skin-health scans. `analysis` is
 * device-local, so a cosmetic-only scan synced from another device is recognised by having no predictions.
 */
export const scanMode = (scan: Pick<Scan, 'analysis' | 'predictions'>): AnalysisMode =>
  scan.analysis?.mode ?? (scan.predictions.length ? 'skin_health' : 'cosmetic');

/** True when the scan has condition predictions to show (false for cosmetic-only scans). */
export const hasSkinHealth = (scan: Pick<Scan, 'predictions'>) => scan.predictions.length > 0;

/** Short title for lists: the top condition, or the analysis type for cosmetic-only scans. */
export const scanTitle = (scan: Pick<Scan, 'predictions' | 'analysis'>) =>
  hasSkinHealth(scan) ? scan.predictions[0].label : `${MODE_LABEL[scanMode(scan)]} analysis`;

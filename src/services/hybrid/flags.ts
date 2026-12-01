// Developer-only switches for experimental cosmetic indicators.

import type { CosmeticMetric } from '@/types';

/**
 * The pigmentation (dark spots) indicator gave false positives on real photos (shading, stubble),
 * so it is hidden from normal reports. Developers can enable it with
 * EXPO_PUBLIC_SHOW_EXPERIMENTAL_PIGMENTATION=1 in .env (restart the dev server).
 */
export const SHOW_EXPERIMENTAL_PIGMENTATION = process.env.EXPO_PUBLIC_SHOW_EXPERIMENTAL_PIGMENTATION === '1';

export const PIGMENTATION_HIDDEN_REASON = 'Not shown: this experimental indicator is not reliable enough yet.';

/** Cosmetic metrics as users should see them (hides indicators that are switched off, incl. in older scans). */
export const visibleCosmetic = (metrics: CosmeticMetric[]): CosmeticMetric[] =>
  metrics.map((m) =>
    m.id === 'pigmentation' && m.status !== 'not_measured' && !SHOW_EXPERIMENTAL_PIGMENTATION
      ? { id: m.id, label: m.label, status: 'not_measured', reason: PIGMENTATION_HIDDEN_REASON }
      : m,
  );

export type Risk = 'low' | 'moderate' | 'high';
export type Role = 'patient' | 'clinician';
export type BodyArea = 'Face' | 'Arm' | 'Back' | 'Leg' | 'Other';

export interface User {
  /** Supabase user id in cloud mode; the email in on-device demo mode. */
  id: string;
  name: string;
  email: string;
  role: Role;
  licence?: string;
  createdAt: number;
}

export interface Prediction {
  label: string;
  confidence: number; // 0..1
}

export interface Feature {
  feature: string;
  /** 0..1 share, only when it is a measured quantity (e.g. heatmap coverage). */
  weight?: number;
}

export interface AnalysisResult {
  predictions: Prediction[]; // sorted, top-k
  /** Row-major Grad-CAM grid (camSize x camSize), values 0..1. */
  cam: number[];
  camSize: number;
  features: Feature[];
  risk: Risk;
  /** 'Unknown' only when the quality check itself could not run (never guessed). */
  quality: 'Good' | 'Fair' | 'Poor' | 'Unknown';
  model: string;
  inferenceMs: number;
}

/** Which analysis pipelines a scan ran. */
export type AnalysisMode = 'skin_health' | 'cosmetic' | 'combined';
/** What the user asked for; 'auto' lets the Analysis Router decide. */
export type AnalysisIntent = 'auto' | AnalysisMode;

export type CosmeticMetricId =
  | 'wrinkles'
  | 'fineLines'
  | 'pores'
  | 'texture'
  | 'pigmentation'
  | 'dryness'
  | 'firmness'
  | 'elasticity'
  | 'collagenLoss'
  | 'skinAge';

/** Qualitative level of an experimental visual indicator (uncalibrated; never a percentage). */
export type VisualLevel = 'few' | 'some' | 'many';

/** One facial region's finding for an indicator: a level, or the reason it was not measured. */
export interface RegionFinding {
  region: string;
  level?: VisualLevel;
  reason?: string;
}

/**
 * One cosmetic metric. `value` exists only when a validated analyzer actually measured it.
 * 'indicator' = experimental visual indicator: a qualitative level from image analysis, not a
 * clinically validated measurement.
 */
export type CosmeticMetric =
  | { id: CosmeticMetricId; label: string; status: 'measured'; value: number; unit: string; method: string }
  | { id: CosmeticMetricId; label: string; status: 'indicator'; level: VisualLevel; regions: RegionFinding[]; method: string }
  | { id: CosmeticMetricId; label: string; status: 'not_measured'; reason: string };

/** Result of the face check that gates cosmetic analysis. */
export type FaceStatus = 'ok' | 'no_face' | 'multiple_faces' | 'too_small' | 'partial' | 'unavailable' | 'error';

/** What is stored with a scan: the check outcome, not the raw landmarks (those are used in memory only). */
export interface FaceSummary {
  status: FaceStatus;
  /** Plain-language reason, for anything other than 'ok'. */
  reason?: string;
  /** Face bounding box, normalised 0..1 to the oriented photo. */
  box?: { x: number; y: number; width: number; height: number };
  landmarkCount?: number;
}

export interface AnalysisInfo {
  mode: AnalysisMode;
  intent: AnalysisIntent;
  /** Plain-language reasons for the routing decision, shown on the result screen. */
  reasons: string[];
  /** Present when the cosmetic pipeline was part of the plan. */
  cosmetic?: CosmeticMetric[];
  /** Face check that gated the cosmetic pipeline (absent when cosmetic analysis was not requested). */
  face?: FaceSummary;
}

export interface Scan extends AnalysisResult {
  /** Absent on scans made before the Analysis Router (those are skin-health scans). Device-local: not synced. */
  analysis?: AnalysisInfo;
  id: string;
  /** file:// URI of the persisted photo, or `sample:<name>` for bundled demo images. */
  imageUri: string;
  bodyArea: BodyArea;
  createdAt: number;
}

export interface Medication {
  name: string;
  kind: 'otc' | 'rx';
  note: string;
}

export interface Reference {
  source: string;
  detail: string;
  /** Web sources link back to the page. */
  url?: string;
}

/** One chat in the history list. Messages are stored separately, per conversation. */
export interface Conversation {
  id: string;
  title: string;
  /** The scan this conversation is about (optional; the scan may since have been deleted). */
  scanId?: string;
  createdAt: number;
  updatedAt: number;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  createdAt: number;
  text: string;
  bullets?: string[];
  medications?: Medication[];
  references?: Reference[];
  /** True when the answer is grounded in retrieved textbook passages (so references are real). */
  grounded?: boolean;
  /** Possible emergency or serious condition: show a prominent "seek care" notice. */
  urgent?: boolean;
  /** The user's thumbs up/down on an assistant answer. */
  feedback?: 'up' | 'down';
}

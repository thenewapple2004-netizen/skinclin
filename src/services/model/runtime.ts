// Inference runtime, chosen per platform by Metro:
//   runtime.ts      (iOS/Android) → ExecuTorch, the bundled .pte (executorch.ts)
//   runtime.web.ts  (web)         → ONNX Runtime Web on CPU, the .onnx
// Both expose the same API, so the rest of the app does not care which one runs.

export { getModel, getModelInfo, modelLabel, subscribeModelInfo } from './executorch';
export type { LoadedModel, ModelInfo, ModelState, RawOutput } from './executorch';

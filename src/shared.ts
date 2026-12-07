// Types and constants used by both the UI thread and the inference worker.
const HUB = 'https://huggingface.co/Yash03813/SmolLM2-135M-Steer-ONNX/resolve/main';
export const MODELS = {
  int8: { label: 'INT8 · 250 MB · faster', url: `${HUB}/model_int8.onnx` },
  fp32: { label: 'FP32 · 653 MB · most accurate', url: `${HUB}/model_fp32.onnx` },
} as const;
export type ModelKey = keyof typeof MODELS;

export const MAX_TOTAL = 2048;

export interface TokenItem {
  id: number;
  t: string;
  k: 'p' | 'g';
}

export type BiasRange = [start: number, end: number, strength: number]; // end exclusive

export interface TokenResonance {
  index: number;
  text: string;
  score: number;
  bias: number;
}

export interface GenerateOpts {
  maxNew: number;
  temperature: number;
}

/** One generation stream (the UI runs 'steered' and, in compare mode, 'orig'). */
export interface StreamSpec {
  key: string;
  ids: number[];
  bias: BiasRange[];
  onToken: (id: number, text: string, top3: TokenResonance[]) => void;
}

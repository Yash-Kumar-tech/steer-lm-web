import * as ort from 'onnxruntime-web/wasm';
import { MAX_TOTAL, type BiasRange, type GenerateOpts, type StreamSpec, type TokenItem, type TokenResonance } from './shared';
import { loadText, type Text } from './text';

const NUM_LAYERS = 30;
const NUM_KV_HEADS = 3;
const HEAD_DIM = 64;
const TOP_K = 50;
const TOP_P = 0.95;
const REP_PENALTY = 1.1;

interface KVState {
  ids: number[];
  kv: Array<{ k: ort.Tensor; v: ort.Tensor }>;
}

let tokenizer: Text | null = null;
let session: ort.InferenceSession | null = null;

/** KV caches live in the worker, keyed by stream name ('steered' / 'orig'). */
const states = new Map<string, KVState>();
const stateFor = (key: string) => {
  let s = states.get(key);
  if (!s) states.set(key, (s = { ids: [], kv: [] }));
  return s;
};

/** Download the model with progress; keep it in the Cache API (absent on insecure origins) so reloads are instant. */
async function fetchWithCache(
  url: string,
  onProgress: (loaded: number, total: number) => void
): Promise<ArrayBuffer> {
  const cache = 'caches' in self ? await caches.open('steerlm-onnx-v1') : null;
  const hit = await cache?.match(url);
  if (hit) return hit.arrayBuffer();

  const res = await fetch(url);
  if (!res.ok) throw new Error(`Model fetch failed (HTTP ${res.status})`);
  const total = Number(res.headers.get('content-length') || 0);
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  const reader = res.body!.getReader();
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onProgress(loaded, total);
  }
  const merged = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) {
    merged.set(c, off);
    off += c.byteLength;
  }
  await cache?.put(url, new Response(merged.slice())).catch(() => {}); // a full quota must not break the app
  return merged.buffer;
}

export async function ensureLoaded(
  modelUrl: string,
  onStatus: (msg: string, pct?: number) => void
): Promise<{ threads: number }> {
  const threads = Math.max(1, Math.min(4, Math.floor((navigator.hardwareConcurrency || 2) / 2)));
  if (tokenizer && session) return { threads };

  if (!tokenizer) {
    onStatus('Loading tokenizer...', 5);
    tokenizer = await loadText();
  }

  if (!session) {
    onStatus('Loading SmolLM2-135M...', 10);
    const buf = await fetchWithCache(modelUrl, (loaded, total) => {
      const mb = (loaded / 1e6).toFixed(1);
      const totMb = total ? (total / 1e6).toFixed(1) : '?';
      const pct = total ? Math.min(95, Math.round((loaded / total) * 90) + 5) : 50;
      onStatus(`Downloading model: ${mb} / ${totMb} MB`, pct);
    });

    onStatus('Initializing runtime...', 96);
    // Threads need SharedArrayBuffer (cross-origin isolation); otherwise ORT falls back to 1 thread on its own.
    ort.env.wasm.numThreads = threads;
    // Point ORT at emitted copies of its loader + wasm. Without this its thread workers re-load *this* worker
    // bundle instead of the loader and session creation hangs in production builds.
    ort.env.wasm.wasmPaths = {
      mjs: new URL('../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs', import.meta.url).href,
      wasm: new URL('../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm', import.meta.url).href,
    };
    session = await ort.InferenceSession.create(buf, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    onStatus('Ready', 100);
  }
  return { threads: self.crossOriginIsolated ? threads : 1 };
}

const piece = (id: number) => tokenizer!.piece(id);

export function prepare(prompt: string): TokenItem[] {
  if (!tokenizer) throw new Error('Tokenizer not loaded');
  const ids = tokenizer.prompt(prompt);
  const ts = tokenizer.pieces(ids);
  return ids.map((id, i) => ({ id, t: ts[i], k: 'p' as const }));
}

function sliceKVTensor(t: ort.Tensor, keepLen: number): ort.Tensor {
  const [, heads, curLen, dim] = t.dims;
  if (keepLen === curLen) return t;
  if (keepLen === 0) {
    return new ort.Tensor('float32', new Float32Array(0), [1, heads, 0, dim]);
  }
  const src = t.data as Float32Array;
  const dst = new Float32Array(heads * keepLen * dim);
  for (let h = 0; h < heads; h++) {
    const srcOff = h * curLen * dim;
    const dstOff = h * keepLen * dim;
    dst.set(src.subarray(srcOff, srcOff + keepLen * dim), dstOff);
  }
  return new ort.Tensor('float32', dst, [1, heads, keepLen, dim]);
}

function alignKVState(state: KVState, ids: number[]) {
  const n = ids.length;
  let lcp = 0;
  while (lcp < state.ids.length && lcp < n && state.ids[lcp] === ids[lcp]) {
    lcp++;
  }
  const keep = Math.min(lcp, n - 1);

  if (state.kv.length === NUM_LAYERS && keep < state.ids.length) {
    state.kv = state.kv.map(({ k, v }) => ({
      k: sliceKVTensor(k, keep),
      v: sliceKVTensor(v, keep),
    }));
    state.ids = state.ids.slice(0, keep);
  } else if (state.kv.length !== NUM_LAYERS) {
    state.kv = Array.from({ length: NUM_LAYERS }, () => ({
      k: new ort.Tensor('float32', new Float32Array(0), [1, NUM_KV_HEADS, 0, HEAD_DIM]),
      v: new ort.Tensor('float32', new Float32Array(0), [1, NUM_KV_HEADS, 0, HEAD_DIM]),
    }));
    state.ids = [];
  }
}

function sampleToken(
  logits: Float32Array,
  recentIds: number[],
  temperature: number,
  topP: number,
  topK: number,
  repPenalty: number
): number {
  const V = logits.length;
  const adj = new Float32Array(logits);

  if (repPenalty !== 1.0 && recentIds.length > 0) {
    const seen = new Set(recentIds.slice(-256));
    for (const id of seen) {
      const l = adj[id];
      adj[id] = l > 0 ? l / repPenalty : l * repPenalty;
    }
  }

  if (temperature <= 0) {
    let best = 0;
    for (let i = 1; i < V; i++) {
      if (adj[i] > adj[best]) best = i;
    }
    return best;
  }

  const k = Math.min(topK > 0 ? topK : V, V);
  // top-k by single pass (a full sort of the 49k vocab cost ~80 ms per token)
  const top: number[] = [];
  let floor = -Infinity;
  for (let i = 0; i < V; i++) {
    const v = adj[i];
    if (top.length === k && v <= floor) continue;
    let j = top.length;
    if (j < k) top.push(i);
    else j = k - 1;
    while (j > 0 && adj[top[j - 1]] < v) {
      top[j] = top[j - 1];
      j--;
    }
    top[j] = i;
    if (top.length === k) floor = adj[top[k - 1]];
  }

  const maxL = adj[top[0]] / temperature;
  const probs = new Float32Array(k);
  let sum = 0;
  for (let i = 0; i < k; i++) {
    const p = Math.exp(adj[top[i]] / temperature - maxL);
    probs[i] = p;
    sum += p;
  }
  for (let i = 0; i < k; i++) probs[i] /= sum;

  let cum = 0;
  let cutoff = k;
  let renorm = 0;
  for (let i = 0; i < k; i++) {
    cum += probs[i];
    renorm += probs[i];
    if (cum > topP) {
      cutoff = i + 1;
      break;
    }
  }

  let r = Math.random() * renorm;
  for (let i = 0; i < cutoff; i++) {
    r -= probs[i];
    if (r <= 0) return top[i];
  }
  return top[cutoff - 1];
}

async function stepState(
  state: KVState,
  allIds: number[],
  bias: BiasRange[],
  opts: GenerateOpts
): Promise<{ id: number; top3: TokenResonance[] } | null> {
  if (!session || !tokenizer) throw new Error('Model not loaded');
  const eosId = tokenizer.eos;
  const done = state.ids.length;
  const feed = allIds.slice(done);
  const q = feed.length;
  const kv = allIds.length;

  const biasVec = new Float32Array(kv);
  for (const [a, b, w] of bias) {
    const end = Math.min(b, kv);
    for (let j = Math.max(0, a); j < end; j++) {
      biasVec[j] += w;
    }
  }

  const mask = new Float32Array(q * kv);
  const pastLen = kv - q;
  for (let r = 0; r < q; r++) {
    const rowOff = r * kv;
    for (let c = 0; c < kv; c++) {
      mask[rowOff + c] = c > pastLen + r ? -1e9 : biasVec[c];
    }
  }

  const feeds: Record<string, ort.Tensor> = {
    input_ids: new ort.Tensor('int64', BigInt64Array.from(feed.map(BigInt)), [1, q]),
    attention_mask: new ort.Tensor('float32', mask, [1, 1, q, kv]),
    position_ids: new ort.Tensor(
      'int64',
      BigInt64Array.from(Array.from({ length: q }, (_, i) => BigInt(done + i))),
      [1, q]
    ),
  };
  for (let i = 0; i < NUM_LAYERS; i++) {
    feeds[`past_key_${i}`] = state.kv[i].k;
    feeds[`past_value_${i}`] = state.kv[i].v;
  }

  const outs = await session.run(feeds);
  state.ids = [...allIds];
  for (let i = 0; i < NUM_LAYERS; i++) {
    state.kv[i] = {
      k: outs[`present_key_${i}`],
      v: outs[`present_value_${i}`],
    };
  }

  const logits = outs.logits.data as Float32Array;
  const nextId = sampleToken(
    logits,
    allIds,
    opts.temperature,
    TOP_P,
    TOP_K,
    REP_PENALTY
  );
  if (nextId === eosId) return null;
  const top3 = computeTop3Resonance(
    outs[`present_key_${NUM_LAYERS - 1}`],
    allIds,
    biasVec
  );
  allIds.push(nextId);
  return { id: nextId, top3 };
}

function computeTop3Resonance(
  lastKeyTensor: ort.Tensor,
  allIds: number[],
  biasVec: Float32Array
): TokenResonance[] {
  const kv = allIds.length;
  if (kv < 2) return [];
  const data = lastKeyTensor.data as Float32Array;
  const curIdx = kv - 1;
  const scores = new Float32Array(curIdx);

  for (let h = 0; h < NUM_KV_HEADS; h++) {
    const headOff = h * kv * HEAD_DIM;
    const curOff = headOff + curIdx * HEAD_DIM;
    let curNorm = 0;
    for (let d = 0; d < HEAD_DIM; d++) curNorm += data[curOff + d] * data[curOff + d];
    curNorm = Math.sqrt(curNorm) || 1;

    for (let j = 0; j < curIdx; j++) {
      const jOff = headOff + j * HEAD_DIM;
      let dot = 0;
      let jNorm = 0;
      for (let d = 0; d < HEAD_DIM; d++) {
        const a = data[curOff + d];
        const b = data[jOff + d];
        dot += a * b;
        jNorm += b * b;
      }
      scores[j] += dot / (curNorm * (Math.sqrt(jNorm) || 1));
    }
  }

  for (let j = 0; j < curIdx; j++) {
    scores[j] = scores[j] / NUM_KV_HEADS + (biasVec[j] || 0) * 0.25;
  }

  let maxS = -Infinity;
  for (let j = 0; j < curIdx; j++) if (scores[j] > maxS) maxS = scores[j];
  let sumExp = 0;
  const weights = new Float32Array(curIdx);
  for (let j = 0; j < curIdx; j++) {
    const w = Math.exp((scores[j] - maxS) * 2.0);
    weights[j] = w;
    sumExp += w;
  }

  const indices = Array.from({ length: curIdx }, (_, i) => i);
  indices.sort((a, b) => weights[b] - weights[a]);

  return indices.slice(0, 3).map((idx) => ({
    index: idx,
    text: piece(allIds[idx]),
    score: weights[idx] / (sumExp || 1),
    bias: biasVec[idx] || 0,
  }));
}

/**
 * Runs one or two streams in lockstep interleaving so a single ORT WASM session
 * safely drives both Steered and Original columns side-by-side without contention.
 */
export async function generateStreams(
  streams: StreamSpec[],
  opts: GenerateOpts,
  signal: AbortSignal
): Promise<'length' | 'eos' | 'aborted'> {
  const done = new Set<StreamSpec>();
  const pend = new Map<StreamSpec, number[]>(); // token ids of a multi-byte character still incomplete
  for (const s of streams) {
    if (s.ids.length < 1 || s.ids.length >= MAX_TOTAL) {
      throw new Error('Invalid sequence length');
    }
    alignKVState(stateFor(s.key), s.ids);
    pend.set(s, []);
  }

  let count = 0;
  while (count < opts.maxNew) {
    if (signal.aborted) return 'aborted';

    let anyActive = false;
    for (const s of streams) {
      if (done.has(s) || s.ids.length >= MAX_TOTAL - 1) continue;
      anyActive = true;
      const step = await stepState(stateFor(s.key), s.ids, s.bias, opts);
      if (signal.aborted) return 'aborted';
      if (step === null) {
        done.add(s);
      } else {
        s.onToken(step.id, tokenizer!.streamPiece(pend.get(s)!, step.id), step.top3);
      }
      // Let the worker handle 'abort' messages between steps
      await new Promise((r) => setTimeout(r, 0));
    }

    if (!anyActive) return 'eos';
    count++;
  }

  return 'length';
}

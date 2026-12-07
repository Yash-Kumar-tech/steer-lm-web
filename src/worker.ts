// Inference worker: owns the model, tokenizer and KV caches so the UI thread never blocks.
import { ensureLoaded, generateStreams, prepare } from './engine';
import type { BiasRange, GenerateOpts } from './shared';

export type ToWorker =
  | { type: 'init'; modelUrl: string }
  | { type: 'prepare'; rid: number; prompt: string }
  | {
      type: 'generate';
      rid: number;
      streams: { key: string; ids: number[]; bias: BiasRange[] }[];
      opts: GenerateOpts;
    }
  | { type: 'abort' };

const post = (m: unknown) => (self as unknown as Worker).postMessage(m);
let ctl: AbortController | null = null;
let running: Promise<unknown> = Promise.resolve(); // a superseded run must finish its in-flight step before the next starts

self.onmessage = async (ev: MessageEvent<ToWorker>) => {
  const m = ev.data;
  try {
    if (m.type === 'init') {
      const { threads } = await ensureLoaded(m.modelUrl, (msg, pct) => post({ type: 'status', msg, pct }));
      post({ type: 'ready', threads });
    } else if (m.type === 'prepare') {
      post({ type: 'prepared', rid: m.rid, tokens: prepare(m.prompt) });
    } else if (m.type === 'generate') {
      ctl?.abort();
      const mine = (ctl = new AbortController());
      await running;
      if (mine.signal.aborted) return void post({ type: 'done', rid: m.rid, reason: 'aborted' }); // replaced while waiting
      const specs = m.streams.map((s, i) => ({
        ...s,
        onToken: (id: number, t: string, top3: unknown) => {
          if (!mine.signal.aborted) post({ type: 'tok', rid: m.rid, s: i, id, t, top3 });
        },
      }));
      const run = generateStreams(specs, m.opts, mine.signal);
      running = run.catch(() => {});
      const reason = await run;
      post({ type: 'done', rid: m.rid, reason });
    } else if (m.type === 'abort') {
      ctl?.abort();
    }
  } catch (e) {
    post({ type: 'error', rid: (m as any).rid ?? 0, message: String((e as Error)?.message ?? e) });
  }
};

// Main-thread proxy for the inference worker: promise/callback API over postMessage.
import type { GenerateOpts, StreamSpec, TokenItem } from './shared';
import type { ToWorker } from './worker';

let worker: Worker | null = null;
let ready = false;
let loading: Promise<void> | null = null;
let loadedUrl = '';
let rid = 0;
const pending = new Map<number, { ok: (v: any) => void; err: (e: Error) => void }>();
const streams = new Map<number, StreamSpec[]>();
let onStatus: ((msg: string, pct?: number) => void) | null = null;
let readyCb: { ok: () => void; err: (e: Error) => void } | null = null;
export let threads = 1;

const send = (m: ToWorker) => worker!.postMessage(m);

function failAll(e: Error) {
  readyCb?.err(e);
  readyCb = null;
  for (const p of pending.values()) p.err(e);
  pending.clear();
}

function spawn() {
  worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
  worker.onerror = (ev) => failAll(new Error(ev.message || 'worker crashed'));
  worker.onmessage = (ev: MessageEvent<any>) => {
    const m = ev.data;
    if (m.type === 'status') onStatus?.(m.msg, m.pct);
    else if (m.type === 'ready') {
      ready = true;
      threads = m.threads;
      readyCb?.ok();
      readyCb = null;
    } else if (m.type === 'tok') {
      const s = streams.get(m.rid)?.[m.s];
      s?.onToken(m.id, m.t, m.top3);
    } else if (m.type === 'prepared' || m.type === 'done') {
      pending.get(m.rid)?.ok(m);
      pending.delete(m.rid);
    } else if (m.type === 'error') {
      if (pending.has(m.rid)) {
        pending.get(m.rid)!.err(new Error(m.message));
        pending.delete(m.rid);
      } else failAll(new Error(m.message));
    }
  };
}

export const isReady = () => ready;

/** Load (or switch to) the model at `url`. Switching drops the old worker so its memory is freed. */
export function ensureLoaded(url: string, cb: (msg: string, pct?: number) => void): Promise<void> {
  onStatus = cb;
  if (ready && loadedUrl === url) return Promise.resolve();
  if (loading && loadedUrl === url) return loading;
  worker?.terminate();
  failAll(new Error('model switched'));
  ready = false;
  loadedUrl = url;
  spawn();
  loading = new Promise<void>((ok, err) => {
    readyCb = { ok, err };
    send({ type: 'init', modelUrl: url });
  }).finally(() => (loading = null));
  return loading;
}

export async function prepare(prompt: string): Promise<TokenItem[]> {
  const id = ++rid;
  const r = await new Promise<any>((ok, err) => {
    pending.set(id, { ok, err });
    send({ type: 'prepare', rid: id, prompt });
  });
  return r.tokens;
}

export function generateStreams(
  specs: StreamSpec[],
  opts: GenerateOpts,
  signal: AbortSignal
): Promise<'length' | 'eos' | 'aborted'> {
  const id = ++rid;
  streams.set(id, specs);
  const abort = () => send({ type: 'abort' });
  signal.addEventListener('abort', abort);
  return new Promise<any>((ok, err) => {
    pending.set(id, { ok, err });
    send({
      type: 'generate',
      rid: id,
      streams: specs.map(({ key, ids, bias }) => ({ key, ids, bias })),
      opts,
    });
  })
    .then((m) => m.reason)
    .finally(() => {
      signal.removeEventListener('abort', abort);
      streams.delete(id);
    });
}

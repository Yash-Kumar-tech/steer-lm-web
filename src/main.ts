import {
  MAX_TOTAL,
  MODELS,
  type BiasRange,
  type ModelKey,
  type StreamSpec,
  type TokenItem,
  type TokenResonance,
} from './shared';
import { ensureLoaded, generateStreams, isReady, prepare, threads } from './client';
import '@fontsource/inter/latin-400.css';
import '@fontsource/inter/latin-500.css';
import '@fontsource/inter/latin-600.css';
import '@fontsource/jetbrains-mono/latin-400.css';
import '@fontsource/jetbrains-mono/latin-500.css';
import '@fontsource/jetbrains-mono/latin-600.css';

interface Handle {
  a: number;
  b: number;
  s: number;
}

const $ = <T extends HTMLElement = HTMLElement>(id: string) =>
  document.getElementById(id) as T;

const COLORS = ['var(--h0)', 'var(--h1)', 'var(--h2)'];
const MAX_NEW = 140;
const TEMPERATURE = 0.8;

// ---------- theme ----------
function applyTheme(dark: boolean) {
  document.documentElement.classList.toggle('dark', dark);
  localStorage.setItem('steer-theme', dark ? 'dark' : 'light');
  const btn = document.getElementById('theme-toggle');
  if (btn) btn.textContent = dark ? 'light' : 'dark';
}
const savedTheme = localStorage.getItem('steer-theme');
const initialDark = savedTheme
  ? savedTheme === 'dark'
  : window.matchMedia('(prefers-color-scheme: dark)').matches;
applyTheme(initialDark);
$('theme-toggle').onclick = () => {
  applyTheme(!document.documentElement.classList.contains('dark'));
};

// ---------- model choice ----------
const modelSel = $<HTMLSelectElement>('model-sel');
for (const [k, m] of Object.entries(MODELS)) modelSel.add(new Option(m.label, k));
const savedModel = localStorage.getItem('steer-model');
modelSel.value = savedModel && savedModel in MODELS ? savedModel : 'int8';
const modelKey = () => modelSel.value as ModelKey;
let loadedKey: ModelKey | null = null;
modelSel.onchange = () => {
  localStorage.setItem('steer-model', modelSel.value);
  if (status === 'running') pause();
  $('status').textContent = 'model changes on next Generate';
};

// ---------- session state ----------
let seq: TokenItem[] = [];
let spans: Array<HTMLSpanElement | null> = [];
let resonanceLog: Array<TokenResonance[] | null> = [];
let origSeq: TokenItem[] = [];
let c = 0;
let promptEnd = 0;
let handles: Array<Handle | null> = [null, null, null];
let status: 'idle' | 'running' | 'paused' = 'idle';
let comparing = false;
let runId = 0;
let ctl: AbortController | null = null;


const doc = $('doc');
const docOrig = $('doc-orig');
const promptEl = $<HTMLTextAreaElement>('prompt');
const caret = document.createElement('span');
const dock = document.createElement('span');
caret.className = 'caret';
dock.className = 'dock';
const grip = document.createElement('span');
grip.className = 'grip';
caret.append(grip, dock);

const knobs = [0, 1, 2].map((h) => {
  const k = document.createElement('span');
  k.className = 'knob';
  k.style.color = COLORS[h];
  dock.append(k);
  k.addEventListener('pointerdown', (e) => startKnob(e, h, k));
  return k;
});

// ---------- words ----------
const region = (i: number) => seq[i].k;
const isStart = (i: number) =>
  i === 0 ||
  region(i) !== region(i - 1) ||
  /^\s/.test(seq[i].t) ||
  /^\s*$/.test(seq[i - 1].t);

function wordRange(i: number): [number, number] {
  let a = i;
  while (a > 0 && !isStart(a)) a--;
  let b = i + 1;
  while (b < seq.length && !isStart(b)) b++;
  return [a, b];
}

const wordStartBefore = (x: number) => {
  let i = x - 1;
  while (i > promptEnd && !isStart(i)) i--;
  return Math.max(promptEnd, i);
};

const wordStartAfter = (x: number) => {
  let i = x + 1;
  while (i < seq.length && !isStart(i)) i++;
  return Math.min(i, seq.length);
};

// ---------- rendering ----------
function renderTop3(tokText: string, top3: TokenResonance[]) {
  const bar = $('top3-bar');
  if (!top3.length) {
    bar.style.display = 'none';
    return;
  }
  bar.style.display = 'flex';
  bar.replaceChildren();
  const lbl = document.createElement('span');
  lbl.textContent = `top-3 (${tokText.trim() || tokText}):`;
  bar.append(lbl);
  for (const item of top3) {
    const p = document.createElement('span');
    p.className = 't3-pill' + (item.bias > 0 ? ' pos' : item.bias < 0 ? ' neg' : '');
    p.textContent = `${JSON.stringify(item.text)} ${(item.score * 100).toFixed(0)}%`;
    bar.append(p);
  }
}

function mkSpan(i: number): HTMLSpanElement {
  const t = seq[i];
  const s = document.createElement('span');
  s.className = 'tk ' + t.k;
  s.dataset.i = String(i);
  s.textContent = t.t;
  s.addEventListener('mouseenter', () => {
    const r = resonanceLog[i];
    if (r) renderTop3(t.t, r);
  });
  return s;
}

function renderAll() {
  doc.replaceChildren();
  spans = [];
  resonanceLog = [];
  $('top3-bar').style.display = 'none';
  seq.forEach((_, i) => {
    const s = mkSpan(i);
    spans[i] = s;
    doc.append(s);
  });
  promptEl.style.display = 'none';
  $('edit-prompt').style.display = 'inline-block';
  $('stage').style.display = 'block';
  placeCaret();
  paintHandles();
}

function renderOrig() {
  docOrig.replaceChildren();
  origSeq.forEach((t) => {
    const s = document.createElement('span');
    s.className = 'tk ' + t.k;
    s.textContent = t.t;
    docOrig.append(s);
  });
}

function placeCaret() {
  const ref = c < seq.length ? spans[c] : null;
  if (ref && ref.parentNode === doc) doc.insertBefore(caret, ref);
  else doc.append(caret);
  for (let i = 0; i < spans.length; i++) {
    spans[i]?.classList.toggle('after', i >= c);
  }
  knobs.forEach((k, h) => k.classList.toggle('on', !!handles[h]));
  draw();
}

function setStatus(s: 'idle' | 'running' | 'paused', msg?: string) {
  status = s;
  syncDock();
  doc.className = s === 'paused' ? 'paused' : s === 'running' ? 'running' : '';
  $<HTMLButtonElement>('pause').disabled = s === 'idle';
  $('pause').textContent = s === 'running' ? 'Pause' : 'Resume from cursor';
  $('status').textContent = msg ?? '';
}

let dragging = false;
function syncDock() {
  if (dragging) return;
  const want = status === 'running' ? $('stage') : caret;
  if (dock.parentNode !== want) want.append(dock);
}

// ---------- handles ----------
let painted: HTMLSpanElement[] = [];
function paintHandles() {
  painted.forEach((s) => s.classList.remove('h0', 'h1', 'h2'));
  painted = [];
  handles.forEach((h, i) => {
    if (!h) return;
    for (let j = h.a; j < h.b; j++) {
      const sp = spans[j];
      if (sp) {
        sp.classList.add('h' + i);
        painted.push(sp);
      }
    }
  });
  renderHandleChips();
  draw();
}

function renderHandleChips() {
  const bar = $('handles-bar');
  bar.replaceChildren();
  const active = handles.filter(Boolean);
  bar.style.display = active.length ? 'flex' : 'none';

  handles.forEach((h, i) => {
    if (!h) return;
    const chip = document.createElement('div');
    chip.className = 'hchip';

    const dot = document.createElement('span');
    dot.className = 'dot';
    dot.style.background = COLORS[i];

    const lbl = document.createElement('span');
    lbl.textContent = seq
      .slice(h.a, h.b)
      .map((t) => t.t)
      .join('')
      .trim();

    const rg = document.createElement('input');
    rg.type = 'range';
    rg.min = '-5';
    rg.max = '5';
    rg.step = '0.5';
    rg.value = String(h.s);

    const out = document.createElement('span');
    out.textContent = h.s > 0 ? `+${h.s}` : String(h.s);

    rg.oninput = () => {
      h.s = +rg.value;
      out.textContent = h.s > 0 ? `+${h.s}` : String(h.s);
    };
    rg.onchange = () => {
      if (status === 'running') resume();
    };

    const rm = document.createElement('button');
    rm.textContent = '×';
    rm.title = 'Remove handle';
    rm.onclick = () => {
      handles[i] = null;
      paintHandles();
      placeCaret();
      if (status === 'running') resume();
    };

    chip.append(dot, lbl, rg, out, rm);
    bar.append(chip);
  });
}

function startKnob(e: PointerEvent, h: number, knob: HTMLElement) {
  e.preventDefault();
  knob.setPointerCapture(e.pointerId);
  const wasRunning = status === 'running';
  dragging = true;
  if (wasRunning) pause();

  const g = document.createElement('div');
  g.className = 'ghost';
  g.style.background = COLORS[h];
  document.body.append(g);

  let hov: number | null = null;
  let hovRange: [number, number] = [0, 0];

  const clear = () => {
    if (hov !== null) {
      for (let j = hovRange[0]; j < hovRange[1]; j++) spans[j]?.classList.remove('over');
    }
    hov = null;
  };

  const move = (ev: PointerEvent) => {
    g.style.left = ev.clientX + 'px';
    g.style.top = ev.clientY + 'px';
    const t = document.elementFromPoint(ev.clientX, ev.clientY)?.closest('.tk') as HTMLElement | null;
    const i = t && t.parentElement === doc ? +t.dataset.i! : -1;
    if (i < 0 || i >= c || (hov !== null && i >= hovRange[0] && i < hovRange[1])) {
      if (i < 0 || i >= c) clear();
      return;
    }
    clear();
    hov = i;
    hovRange = wordRange(i);
    for (let j = hovRange[0]; j < hovRange[1]; j++) spans[j]?.classList.add('over');
  };

  move(e);
  const up = () => {
    knob.removeEventListener('pointermove', move);
    knob.removeEventListener('pointerup', up);
    knob.removeEventListener('pointercancel', up);
    const r = hov !== null ? hovRange : null;
    clear();
    g.remove();
    dragging = false;
    syncDock();
    if (r) {
      handles[h] = { a: r[0], b: r[1], s: handles[h]?.s ?? 3 };
      paintHandles();
      placeCaret();
    }
    if (wasRunning) resume();
  };

  knob.addEventListener('pointermove', move);
  knob.addEventListener('pointerup', up);
  knob.addEventListener('pointercancel', up);
}

// overlay: curves from caret to each handled word
let drawQ = false;
const draw = () => {
  if (drawQ) return;
  drawQ = true;
  requestAnimationFrame(() => {
    drawQ = false;
    drawNow();
  });
};

function drawNow() {
  const ov = $('ov');
  const st = $('stage').getBoundingClientRect();
  ov.replaceChildren();
  if (!seq.length) return;
  const cr = caret.getBoundingClientRect();
  const sx = cr.left - st.left;
  const sy = cr.top - st.top + 4;
  handles.forEach((h, i) => {
    if (!h) return;
    const sa = spans[h.a];
    const sb = spans[h.b - 1];
    if (!sa || !sb) return;
    const r1 = sa.getBoundingClientRect();
    const r2 = sb.getBoundingClientRect();
    const same = Math.abs(r1.top - r2.top) < 4;
    const ex = (r1.left + (same ? r2.right : r1.right)) / 2 - st.left;
    const ey = r1.top - st.top - 1;
    const lift = Math.max(26, Math.abs(sy - ey) * 0.3 + 26);

    const p = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    p.setAttribute('d', `M${sx},${sy} C${sx},${sy - lift} ${ex},${ey - lift} ${ex},${ey}`);
    p.setAttribute('fill', 'none');
    p.style.stroke = COLORS[i];
    p.setAttribute('stroke-width', '1.75');
    p.setAttribute('stroke-dasharray', '4 3');
    p.setAttribute('opacity', '.85');

    const d = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    d.setAttribute('cx', String(ex));
    d.setAttribute('cy', String(ey));
    d.setAttribute('r', '3.5');
    d.style.fill = COLORS[i];
    ov.append(p, d);
  });
}

addEventListener('resize', draw);

// ---------- cursor ----------
function setCursor(x: number) {
  c = Math.max(promptEnd, Math.min(seq.length, x));
  placeCaret();
}

function boundaryAt(ev: PointerEvent | MouseEvent): number | null {
  const t = document.elementFromPoint(ev.clientX, ev.clientY)?.closest('.tk') as HTMLElement | null;
  if (!t || t.parentElement !== doc) return null;
  const i = +t.dataset.i!;
  if (i < promptEnd) return promptEnd;
  const r = t.getBoundingClientRect();
  return ev.clientX < r.left + r.width / 2 ? i : i + 1;
}

doc.addEventListener('click', (e) => {
  if (status === 'idle') return;
  const b = boundaryAt(e);
  if (b === null) return;
  if (status === 'running') pause();
  setCursor(b);
});

grip.addEventListener('pointerdown', (e) => {
  e.preventDefault();
  if (status === 'running') pause();
  grip.setPointerCapture(e.pointerId);
  const mv = (ev: PointerEvent) => {
    const b = boundaryAt(ev);
    if (b !== null) setCursor(b);
  };
  const up = () => {
    grip.removeEventListener('pointermove', mv);
    grip.removeEventListener('pointerup', up);
  };
  grip.addEventListener('pointermove', mv);
  grip.addEventListener('pointerup', up);
});

addEventListener('keydown', (e) => {
  const tag = (e.target as HTMLElement)?.tagName;
  if ((/INPUT|TEXTAREA|BUTTON/.test(tag) && e.key !== ' ') || tag === 'TEXTAREA') return;
  if (status === 'idle') return;
  if (e.key === ' ') {
    e.preventDefault();
    status === 'running' ? pause() : resume();
    return;
  }
  if (status !== 'paused' || !['ArrowLeft', 'ArrowRight'].includes(e.key)) return;
  e.preventDefault();
  const L = e.key === 'ArrowLeft';
  setCursor(e.ctrlKey ? (L ? wordStartBefore(c) : wordStartAfter(c)) : c + (L ? -1 : 1));
});

// ---------- generation ----------
function biasSpec(): BiasRange[] {
  const out: BiasRange[] = [];
  handles.forEach((h) => {
    if (h && h.b <= c) out.push([h.a, h.b, h.s]);
  });
  return out;
}

function pause() {
  if (status !== 'running') return;
  runId++;
  ctl?.abort();
  setStatus('paused', 'paused');
}

async function resume() {
  if (status === 'running') {
    runId++;
    ctl?.abort();
  }
  if (!seq.length) return;

  for (let i = seq.length - 1; i >= c; i--) spans[i]?.remove();
  seq.length = c;
  spans.length = c;
  resonanceLog.length = c;
  handles = handles.map((h) => (h && h.b <= c ? h : null));
  paintHandles();
  placeCaret();

  if (c >= MAX_TOTAL - 1) {
    setStatus('paused', 'context limit');
    return;
  }

  const my = ++runId;
  ctl = new AbortController();
  setStatus('running', comparing ? 'generating (2 streams)...' : 'generating...');
  const t0 = performance.now();
  let n = 0;

  const streams: StreamSpec[] = [
    {
      key: 'steered',
      ids: seq.map((t) => t.id),
      bias: biasSpec(),
      onToken: (id, text, top3) => {
        if (my !== runId) return;
        seq.push({ id, t: text, k: 'g' });
        const i = seq.length - 1;
        resonanceLog[i] = top3;
        spans[i] = mkSpan(i);
        doc.append(spans[i]!);
        c = seq.length;
        placeCaret();
        renderTop3(text, top3);
        n++;
        $('bar-rate').textContent = `${(n / ((performance.now() - t0) / 1000)).toFixed(1)} tok/s`;
      },
    },
  ];

  if (comparing) {
    // Sync original stream to the same prefix up to cursor c
    origSeq = seq.slice(0, c).map((t) => ({ ...t }));
    renderOrig();
    streams.push({
      key: 'orig',
      ids: origSeq.map((t) => t.id),
      bias: [],
      onToken: (id, text) => {
        if (my !== runId) return;
        origSeq.push({ id, t: text, k: 'g' });
        const s = document.createElement('span');
        s.className = 'tk g';
        s.textContent = text;
        docOrig.append(s);
        n++;
        $('bar-rate').textContent = `${(n / ((performance.now() - t0) / 1000)).toFixed(1)} tok/s`;
      },
    });
  }

  try {
    const reason = await generateStreams(
      streams,
      { maxNew: MAX_NEW, temperature: TEMPERATURE },
      ctl.signal
    );
    if (my !== runId) return;
    if (reason === 'length') setStatus('paused', 'paused');
    else if (reason === 'eos') setStatus('paused', 'ended (EOS)');
    else setStatus('paused', 'paused');
    draw();
  } catch (e: any) {
    if (my === runId) setStatus('paused', 'error: ' + (e?.message || e));
  }
}

$('pause').onclick = () => (status === 'running' ? pause() : resume());

$('compare').onclick = () => {
  comparing = !comparing;
  $('wrap').classList.toggle('comparing', comparing);
  $('compare').classList.toggle('active', comparing);
  $('orig-col').style.display = comparing ? 'block' : 'none';
  draw();
  if (status === 'running') resume();
};

$('edit-prompt').onclick = () => {
  if (status === 'running') pause();
  status = 'idle';
  $('stage').style.display = 'none';
  $('orig-col').style.display = 'none';
  $('edit-prompt').style.display = 'none';
  promptEl.style.display = 'block';
  promptEl.focus();
  $<HTMLButtonElement>('pause').disabled = true;
  $('status').textContent = 'ready';
};

$('go').onclick = async () => {
  if (status === 'running') {
    runId++;
    ctl?.abort();
  }
  const goBtn = $<HTMLButtonElement>('go');
  goBtn.disabled = true;

  try {
    if (!isReady() || modelKey() !== loadedKey) {
      $('progress-wrap').style.display = 'block';
      loadedKey = modelKey();
      await ensureLoaded(MODELS[loadedKey].url, (msg, pct) => {
        $('status').textContent = msg;
        if (pct !== undefined) $('progress-bar').style.width = `${pct}%`;
      });
      $('progress-wrap').style.display = 'none';
      $('bar-rate').textContent = `${threads} thread${threads > 1 ? 's' : ''}`;
    }

    seq = await prepare(promptEl.value);
    promptEnd = seq.length;
    c = seq.length;
    handles = [null, null, null];
    if (comparing) $('orig-col').style.display = 'block';
    renderAll();
    resume();
  } catch (e: any) {
    $('progress-wrap').style.display = 'none';
    setStatus(status, 'error: ' + (e?.message || e));
  }
  goBtn.disabled = false;
};

// Help FAB toggle
$('fab').onclick = () => {
  $('help-card').classList.toggle('open');
};
document.addEventListener('click', (e) => {
  const t = e.target as HTMLElement;
  if (!t.closest('#fab') && !t.closest('#help-card')) {
    $('help-card').classList.remove('open');
  }
});

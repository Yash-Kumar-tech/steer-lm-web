# SteerLM Web

100% on-device browser app for **SteerLM**: generate text with [`SmolLM2-135M`](https://huggingface.co/Yash03813/SmolLM2-135M-Steer-ONNX) locally in your browser and steer it at inference time by dragging attention handles onto earlier words.

## Features
- **Zero backend:** Runs the model (INT8 ~250 MB by default, or FP32 ~653 MB via the header dropdown; cached in the browser's Cache API after first load) via `onnxruntime-web` (WASM) in a web worker, with `@huggingface/tokenizers` for tokenization.
- **Draggable attention handles:** Drag up to 3 colored knobs onto any earlier word (or saved context work) to add a pre-softmax attention bias ($w \in [0.5, 5.0]$).
- **Pause & cursor editing:** Press `Space` to pause, click any word or drag the caret (`←`/`→`, `Ctrl` by word) to rewind, and resume with KV-cache prefix reuse.
- **Library:** Save generated continuations in `localStorage` and tick up to 3 works as steering context.

## Development
```bash
npm install
npm run dev
npm run build
```

## Deployment (GitHub Pages)
Push to `main`; `.github/workflows/deploy.yml` builds and publishes `dist/`. Weights are fetched from the Hugging Face Hub at runtime, so nothing large is hosted.

Multi-threaded WASM needs cross-origin isolation (COOP/COEP), which GitHub Pages cannot set. `public/coi-serviceworker.js` adds the headers via a service worker (the page reloads once on the first visit). If it can't register, inference falls back to a single thread. The dev and preview servers send the headers directly. The header shows the active thread count.

See [GUIDE.md](GUIDE.md) for a map of the code.

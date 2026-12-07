# SteerLM Web

100% on-device browser app for **SteerLM**: run [`SmolLM2-135M`](https://huggingface.co/Yash03813/SmolLM2-135M-Steer-ONNX) locally in your browser via WebAssembly and steer text generation in real time by dragging attention handles onto earlier words.

<p>
  <a href="https://yash-kumar-tech.github.io/steer-lm-web/">
    <img src="https://img.shields.io/badge/Try_Live_Demo-Launch_App-059669?style=for-the-badge" alt="Try Live Demo" />
  </a>
  <a href="https://huggingface.co/Yash03813/SmolLM2-135M-Steer-ONNX">
    <img src="https://img.shields.io/badge/Model-SmolLM2--135M--Steer--ONNX-ffd21e?style=for-the-badge&logo=huggingface&logoColor=000" alt="Hugging Face Model" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT--0-blue?style=for-the-badge" alt="License: MIT-0" />
  </a>
</p>

## Features
- **Zero backend:** Runs the model (INT8 ~250 MB by default, or FP32 ~653 MB via the header dropdown; cached in the browser's Cache API after first load) via `onnxruntime-web` (WASM) in a web worker, with `@huggingface/tokenizers` for tokenization.
- **Draggable attention handles:** Drag up to 3 colored knobs onto any earlier word (or saved context work) to add a pre-softmax attention bias ($w \in [0.5, 5.0]$).
- **Pause & cursor editing:** Press `Space` to pause, click any word or drag the caret (`←`/`→`, `Ctrl` by word) to rewind, and resume with KV-cache prefix reuse.
- **Library & compare view:** Save generated continuations in `localStorage` and tick up to 3 works as steering context.

## How It Works
1. **In-browser inference:** A Web Worker loads the ONNX weights directly from Hugging Face Hub and caches them locally in the browser.
2. **Pre-softmax attention steering:** Placing a colored handle on a token injects a configurable attention bias ($w \in [0.5, 5.0]$) onto that token's key/value position before softmax, amplifying its influence on subsequent generated tokens without retraining.
3. **KV-cache prefix reuse:** Rewinding the cursor to an earlier word slices the cached key/value tensors rather than recomputing the entire prompt from scratch.

## Development
```bash
npm install
npm run dev
npm run build
```

## Deployment (GitHub Pages)
Push to `main`; [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml) builds and publishes `dist/`. Weights are fetched from the Hugging Face Hub at runtime, so nothing large is hosted in this repository.

Multi-threaded WASM needs cross-origin isolation (COOP/COEP), which GitHub Pages cannot set. `public/coi-serviceworker.js` adds the headers via a service worker (the page reloads once on the first visit). If it can't register, inference falls back to a single thread. The dev and preview servers send the headers directly. The header shows the active thread count.

## License
- **Web application code:** [MIT-0](LICENSE) (MIT No Attribution).
- **ONNX model weights:** Fetched at runtime from [`Yash03813/SmolLM2-135M-Steer-ONNX`](https://huggingface.co/Yash03813/SmolLM2-135M-Steer-ONNX) under the Apache-2.0 license.

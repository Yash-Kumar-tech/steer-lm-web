import { defineConfig } from 'vite';

// Multi-threaded WASM needs cross-origin isolation. dev/preview send the headers directly;
// on GitHub Pages public/coi-serviceworker.js adds them.
const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

export default defineConfig({
  base: './',
  server: { headers: isolation },
  preview: { headers: isolation },
  worker: { format: 'es' },
  build: { target: 'esnext' },
});

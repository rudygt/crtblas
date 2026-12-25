# Browser demos

A photo disappears in fog. Undoing the fog in `FP64` gives noise, and in `FP128` it gives the photo back. Everything runs on the visitor's GPU with WebGPU: [open the demo](https://rudygt.github.io/crtblas/).

The second demo calculates how a flat ice crystal scatters light: [open it](https://rudygt.github.io/crtblas/scattering/), or read [how it works](scattering/README.md).

- `crtblas-webgpu.js` — the `crtblas` method, rewritten for WebGPU. It has no dependencies and can be used on its own. It computes matrix products only, and its results are the same bits as those of `crtblas` in `fast` mode.
- `quad.cpp`, `quad.wasm` — prepares the matrices in `FP128` on the CPU. After a change, run `make web/quad.wasm` (needs [Zig](https://ziglang.org)).
- `demo.js`, `index.html` — the page.

The pages are published from the `gh-pages` branch, which holds the contents of this folder. To update it: `git fetch origin && git push origin "$(git commit-tree origin/main:web -p origin/gh-pages -m "Update the pages")":refs/heads/gh-pages`.

To try it locally, run `python3 -m http.server -d web` and open `http://localhost:8000`.

The photo of the [raccoon](https://pixnio.com/fauna-animals/raccoons/raccoon-procyon-lotor) is in the public domain.

## Limits

- The engine also has `FP64`, but a CPU can be faster at that: on an Apple M2, a tuned WebAssembly product was 3–4 times faster than the GPU. It is meant for `FP128`.
- Results below the normal range become zero, and NaN and infinity are not supported.

# Flat Ice Crystal Light Scattering (WebGPU `FP128` Demo)

Interactive browser demo of Waterman's Extended Boundary Condition Method (T-matrix) for face-on illumination of an oblate ice spheroid (refractive index `m = 1.311`, zero absorption, azimuthal mode `m = 1`).

- **`f128.js`** — Self-contained 128-bit mantissa floating-point arithmetic (arbitrary exponent range, zero overflow/underflow for spherical Hankel functions) with exact IEEE-754 `binary128` pack/unpack for [`../crtblas-webgpu.js`](../crtblas-webgpu.js).
- **`tmatrix.js`** — Runs the identical `m = 1` T-matrix calculation in both `FP64` and `FP128`, offloading the 8 quadrature matrix products to the visitor's GPU via `../crtblas-webgpu.js` (`f128`) and solving `Q * u = v_inc` with power-of-2 equilibrated iterative refinement (falling back to exact `FP128` LU if needed).
- **`index.html`, `demo.js`** — Live cross-section, polar scattering plot (`log₁₀` scale), and exact energy-conservation readout (`C_sca == C_ext`).

## Run locally

```bash
python3 -m http.server -d web
# open http://localhost:8000/scattering/
```

Requires no build step and no Zig/WASM toolchain. Falls back to CPU `f128` if WebGPU is unavailable.

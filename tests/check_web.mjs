// The Node.js part of check_web.py: runs the products with Dawn, the WebGPU library of Chrome.
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";

const [folder, packages] = process.argv.slice(2);
const entry = createRequire(path.resolve(packages, "package.json")).resolve("webgpu");
const { create, globals } = await import(pathToFileURL(entry));
Object.assign(globalThis, globals);
const { CrtGpu } = await import("../web/crtblas-webgpu.js");
globalThis.gpuRoot = create([]); // must not be garbage-collected

// The second one hides the built-in dot products, as in browsers that do not have them.
const roots = { "fast dot products": gpuRoot, "plain dot products": { requestAdapter: (o) => gpuRoot.requestAdapter(o) } };
const cases = JSON.parse(fs.readFileSync(path.join(folder, "cases.json")));
let failures = 0;
for (const [title, root] of Object.entries(roots)) {
  for (const format of ["f64", "f128"]) {
    const gpu = await CrtGpu.create(format, root, {});
    gpu.device.addEventListener("uncapturederror", (e) => { console.log(`GPU error: ${e.error.message}`); ++failures; });
    let count = 0;
    for (const { file, M, N, K } of cases.filter((c) => c.format === format)) {
      const [a, b, c] = ["a", "b", "c"].map((x) => fs.readFileSync(path.join(folder, `${file}-${x}`)));
      const A = gpu.buffer(M * K), B = gpu.buffer(K * N), C = gpu.buffer(M * N);
      gpu.write(A, a);
      gpu.write(B, b);
      gpu.matmul({ buffer: A, row: K, col: 1 }, { buffer: B, row: N, col: 1 }, M, N, K, C);
      if (Buffer.compare(Buffer.from(await gpu.read(C, M * N)), c) !== 0) {
        console.log(`  FAIL ${format} ${M}x${N}x${K} with ${title}`);
        ++failures;
      }
      count += M * N;
    }
    if (!failures) console.log(`  PASS ${format} with ${gpu.fastDot ? "fast" : "plain"} dot products: ${count} results are bit-identical`);
  }
}
// The ice crystal demo. Extinction, and brightness at 90 and 180 degrees, from examples/scattering.py
const { INDEX, SIZE, answer, integrals, largestOrder, pattern, quad } = await import("../web/scattering/tmatrix.js");
const { onGpu } = await import("../web/scattering/gpu.js");
const multiply = onGpu(await CrtGpu.create("f128", gpuRoot, {}));
if (SIZE !== 25 || INDEX !== 1.311) throw new Error("the expected values are for size 25 and index 1.311");
for (const [ratio, tolerance, ...expected] of [
  [1, 1e-7, 4242.397205, 22.6031501, 382.763970],
  [2.5, 1e-5, 6374.620014, 46.5791345, 464.386004],
  [4, 2e-3, 10508.93967, 9.41588342, 188.463910],
]) {
  const end = answer(await integrals(quad, ratio, multiply), largestOrder(ratio)), light = pattern(end);
  const error = Math.max(...[end.extinction, light[90], light[180]].map((x, i) => Math.abs(x / expected[i] - 1)));
  const lost = Math.abs(end.scattering / end.extinction - 1);
  if (!(error < tolerance && lost < 1e-5)) { console.log(`  FAIL ice crystal ${ratio}:1, error ${error}, lost light ${lost}`); ++failures; }
  else console.log(`  PASS ice crystal ${ratio}:1`);
}
console.log(failures ? "BROWSER ENGINE TESTS FAILED" : "ALL BROWSER ENGINE TESTS PASS!");
process.exit(failures ? 1 : 0);

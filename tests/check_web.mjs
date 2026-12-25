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
console.log(failures ? "BROWSER ENGINE TESTS FAILED" : "ALL BROWSER ENGINE TESTS PASS!");
process.exit(failures ? 1 : 0);

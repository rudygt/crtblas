// The same matrix products as onCpu() in tmatrix.js, on a GPU with crtblas-webgpu.js
import { quad } from "./tmatrix.js";

export const onGpu = (gpu) => async (jobs) => {
  const pack = (lists) => {
    const bytes = new Uint8Array(lists.length * lists[0].length * 16), buffer = gpu.buffer(lists.length * lists[0].length);
    lists.flat().forEach((x, i) => quad.writeBytes16(x, bytes, 16 * i));
    gpu.write(buffer, bytes);
    return buffer;
  };
  return Promise.all(jobs.map(async ([rows, columns]) => {
    const M = rows.length, N = columns.length, K = rows[0].length, a = pack(rows), b = pack(columns), out = gpu.buffer(M * N);
    gpu.matmul({ buffer: a, row: K, col: 1 }, { buffer: b, row: 1, col: K }, M, N, K, out);
    const bytes = await gpu.read(out, M * N);
    for (const buffer of [a, b, out]) buffer.destroy();
    return rows.map((_, i) => columns.map((_, k) => quad.readBytes16(bytes, 16 * (i * N + k))));
  }));
};

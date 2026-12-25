// FP64 and FP128 matrix products on WebGPU, with the same method as crtblas: every number is split into its
// remainders modulo 16 or 34 small numbers, the GPU multiplies these INT8 matrices, and the Chinese remainder theorem gives back
// the exact sums, which are then rounded once. The results are the same bits as those of crtblas.
//
// WGSL has no 64-bit integers, so unlike the Vulkan shaders, these use 32-bit arithmetic only.
// Results below the normal range become zero, and NaN and infinity are not supported.

const FORMATS = {
  f128: {
    moduli: [256, 253, 251, 249, 247, 241, 239, 235, 233, 229, 227, 223, 217, 211, 199, 197, 193,
      191, 181, 179, 173, 167, 163, 157, 151, 149, 139, 137, 131, 127, 113, 109, 107, 103],
    bytes: 16, bits: 113, limit: 252.5, scale: [114, 120],
    words: 8, // 32-bit words of the exact sums
    type: "vec4u", exponent: "(x.w >> 16u) & 0x7fffu", negative: "(x.w >> 31u) != 0u",
    mantissa: "vec4u(x.xyz, (x.w & 0xffffu) | 0x10000u)", bias: 16383, infinity: 0x7fff,
    result: `vec4u((h[4] >> 15u) | (h[5] << 17u), (h[5] >> 15u) | (h[6] << 17u), (h[6] >> 15u) | (h[7] << 17u),
                   ((h[7] >> 15u) & 0xffffu) | (u32(e) << 16u) | sign)`, zero: "vec4u(0u)", inf: "vec4u(0u, 0u, 0u, 0x7fff0000u | sign)",
  },
  f64: {
    moduli: [256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191],
    bytes: 8, bits: 53, limit: 123, scale: [48, 56],
    words: 4,
    type: "vec2u", exponent: "(x.y >> 20u) & 0x7ffu", negative: "(x.y >> 31u) != 0u",
    mantissa: "vec4u(x.x, (x.y & 0xfffffu) | 0x100000u, 0u, 0u)", bias: 1023, infinity: 0x7ff,
    result: "vec2u((h[2] >> 11u) | (h[3] << 21u), ((h[3] >> 11u) & 0xfffffu) | (u32(e) << 20u) | sign)",
    zero: "vec2u(0u)", inf: "vec2u(0u, 0x7ff00000u | sign)",
  },
};

function inverse(a, m) {
  for (let x = 1; x < m; ++x) if (Number((a % BigInt(m)) * BigInt(x) % BigInt(m)) === 1) return x;
  throw new Error("no inverse");
}
const limbs16 = (x, n) => Array.from({ length: n }, (_, i) => Number((x >> BigInt(16 * i)) & 0xffffn));
const list = (type, values) => `array<${type}, ${values.length}>(${values.map(v => v + (type === "u32" ? "u" : "")).join(", ")})`;

function shaders(f, dot) {
const CHANNELS = f.moduli.length;
const PRODUCT = f.moduli.reduce((p, m) => p * BigInt(m), 1n);
const PARTIAL = f.moduli.map(m => PRODUCT / BigInt(m));
const LIMBS = 2 * f.words;
const SPLIT_WORDS = f.words / 2;
// POWERS[4 c + w]: the remainders of 256^(4 w) .. 256^(4 w + 3) modulo m_c, one per byte
const POWERS = f.moduli.flatMap(m => [0, 1, 2, 3].map(w =>
  [0, 1, 2, 3].reduce((x, b) => x + Number((1n << BigInt(8 * (4 * w + b))) % BigInt(m)) * 2 ** (8 * b), 0)));

const tables = `
const CHANNELS = ${CHANNELS}u;
const MODULI = ${list("u32", f.moduli)};
`;

// Largest exponent of each row
const exponentShader = `
struct Params { rows: u32, K: u32, rows_pad: u32, K_words: u32, stride_r: u32, stride_k: u32, P: i32, pad: u32 }
@group(0) @binding(0) var<storage, read> X: array<${f.type}>;
@group(0) @binding(1) var<storage, read_write> exps: array<i32>;
@group(0) @binding(3) var<uniform> pc: Params;

@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= pc.rows) { return; }
  var top = 0u;
  for (var k = 0u; k < pc.K; k++) {
    let x = X[id.x * pc.stride_r + k * pc.stride_k];
    top = max(top, ${f.exponent});
  }
  exps[id.x] = select(i32(top) - ${f.bias - 1}, 0, top == 0u);
}`;

// Every number becomes an integer of at most P bits, and then 34 remainders of 8 bits
const splitShader = `${dot}${tables}
const POWERS = ${list("u32", POWERS)};
struct Params { rows: u32, K: u32, rows_pad: u32, K_words: u32, stride_r: u32, stride_k: u32, P: i32, pad: u32 }
@group(0) @binding(0) var<storage, read> X: array<${f.type}>;
@group(0) @binding(1) var<storage, read> exps: array<i32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@group(0) @binding(3) var<uniform> pc: Params;

fn shifted(m: vec4u, shift: i32) -> vec4u {
  if (shift >= 0) { // at most 7
    let s = u32(shift);
    if (s == 0u) { return m; }
    return (m << vec4u(s)) | (vec4u(0u, m.xyz) >> vec4u(32u - s));
  }
  let s = u32(-shift);
  if (s >= 128u) { return vec4u(0u); }
  var v = m;
  if ((s & 64u) != 0u) { v = vec4u(v.zw, 0u, 0u); }
  if ((s & 32u) != 0u) { v = vec4u(v.yzw, 0u); }
  let r = s & 31u;
  if (r != 0u) { v = (v >> vec4u(r)) | (vec4u(v.yzw, 0u) << vec4u(32u - r)); }
  return v;
}

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let row = id.y;
  let word = id.x;
  if (row >= pc.rows_pad || word >= pc.K_words) { return; }
  var mag: array<vec4u, 4>;
  var neg: array<bool, 4>;
  for (var j = 0u; j < 4u; j++) {
    let k = word * 4u + j;
    if (row < pc.rows && k < pc.K) {
      let x = X[row * pc.stride_r + k * pc.stride_k];
      let e = ${f.exponent};
      if (e != 0u) {
        mag[j] = shifted(${f.mantissa}, i32(e) - ${f.bias + f.bits - 1} + pc.P - exps[row]);
        neg[j] = ${f.negative};
      }
    }
  }
  for (var c = 0u; c < CHANNELS; c++) {
    let m = MODULI[c];
    var packed = 0u;
    for (var j = 0u; j < 4u; j++) {
      let v = mag[j];
      var r = (${Array.from({ length: SPLIT_WORDS }, (_, w) => `dotu(v[${w}], POWERS[4u * c + ${w}u])`).join(" + ")}) % m;
      if (neg[j] && r != 0u) { r = m - r; }
      if (r > m / 2u) { r = r - m; } // signed: wraps around in the lowest 8 bits
      packed |= (r & 0xffu) << (8u * j);
    }
    out[(c * pc.rows_pad + row) * pc.K_words + word] = packed;
  }
}`;

// 16 or 34 INT8 matrix products, as in shaders/gemm_dp4a.comp
const gemmShader = `${dot}
struct Params { M: u32, N: u32, M_pad: u32, N_pad: u32, K_words: u32 }
@group(0) @binding(0) var<storage, read> A: array<u32>;
@group(0) @binding(1) var<storage, read> B: array<u32>;
@group(0) @binding(2) var<storage, read_write> C: array<i32>;
@group(0) @binding(3) var<uniform> pc: Params;
var<workgroup> As: array<array<u32, 65>, 8>;
var<workgroup> Bs: array<array<u32, 65>, 8>;

@compute @workgroup_size(16, 16) fn main(@builtin(local_invocation_id) id: vec3u,
                                         @builtin(local_invocation_index) tid: u32,
                                         @builtin(workgroup_id) group: vec3u) {
  let tile_n = group.x * 64u;
  let tile_m = group.y * 64u;
  let a_base = (group.z * pc.M_pad + tile_m) * pc.K_words;
  let b_base = (group.z * pc.N_pad + tile_n) * pc.K_words;
  let row = tid >> 3u;
  let word = tid & 7u;
  var acc: array<vec4i, 4>;
  for (var k = 0u; k < pc.K_words; k += 8u) {
    As[word][row] = A[a_base + row * pc.K_words + k + word];
    As[word][row + 32u] = A[a_base + (row + 32u) * pc.K_words + k + word];
    Bs[word][row] = B[b_base + row * pc.K_words + k + word];
    Bs[word][row + 32u] = B[b_base + (row + 32u) * pc.K_words + k + word];
    workgroupBarrier();
    for (var w = 0u; w < 8u; w++) {
      let b0 = Bs[w][id.x];
      let b1 = Bs[w][id.x + 16u];
      let b2 = Bs[w][id.x + 32u];
      let b3 = Bs[w][id.x + 48u];
      ${[0, 1, 2, 3].map(i => `let a${i} = As[w][id.y + ${16 * i}u];
      acc[${i}] += vec4i(doti(a${i}, b0), doti(a${i}, b1), doti(a${i}, b2), doti(a${i}, b3));`).join("\n      ")}
    }
    workgroupBarrier();
  }
  let c_base = group.z * pc.M * pc.N;
  for (var i = 0u; i < 4u; i++) {
    let r = tile_m + id.y + 16u * i;
    if (r < pc.M) {
      for (var j = 0u; j < 4u; j++) {
        let n = tile_n + id.x + 16u * j;
        if (n < pc.N) { C[c_base + r * pc.N + n] = acc[i][j]; }
      }
    }
  }
}`;

// Chinese remainder theorem with 16-bit digits, then one rounding to pc.bits significant bits
const reconstructShader = `${tables}
const INVERSE = ${list("u32", f.moduli.map((m, i) => inverse(PARTIAL[i], m)))};
const PARTIAL = ${list("u32", PARTIAL.flatMap(p => limbs16(p, LIMBS)))};
const PRODUCT = ${list("u32", limbs16(PRODUCT, LIMBS + 1))};
struct Params { M: u32, N: u32, P: i32, bits: u32 }
@group(0) @binding(0) var<storage, read> sums: array<i32>;
@group(0) @binding(1) var<storage, read> exp_a: array<i32>;
@group(0) @binding(2) var<storage, read> exp_b: array<i32>;
@group(0) @binding(3) var<uniform> pc: Params;
@group(0) @binding(4) var<storage, read_write> out: array<${f.type}>;

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= pc.N || id.y >= pc.M) { return; }
  let at = id.y * pc.N + id.x;
  var t: array<u32, ${LIMBS + 1}>;
  var turns = 0.0;
  for (var c = 0u; c < CHANNELS; c++) {
    let m = i32(MODULI[c]);
    let r = sums[c * pc.M * pc.N + at] % m;
    let d = (u32(select(r, r + m, r < 0)) * INVERSE[c]) % u32(m);
    turns += f32(d) / f32(m);
    for (var i = 0u; i < ${LIMBS}u; i++) { t[i] += d * PARTIAL[${LIMBS}u * c + i]; } // stays below 2^30
  }
  // t - q PRODUCT is the sum itself: it is much smaller than PRODUCT / 2, so q cannot be rounded wrongly.
  let q = i32(round(turns));
  var carry = 0;
  for (var i = 0u; i < ${LIMBS + 1}u; i++) {
    let v = i32(t[i]) - q * i32(PRODUCT[i]) + carry;
    t[i] = u32(v) & 0xffffu;
    carry = v >> 16u;
  }
  let negative = carry < 0;
  var n: array<u32, ${f.words}>; // the magnitude, lowest word first
  var add = select(0u, 1u, negative);
  var top = ${f.words}u;
  for (var i = 0u; i < ${f.words}u; i++) {
    var w = t[2u * i] | (t[2u * i + 1u] << 16u);
    if (negative) {
      w = ~w + add;
      add = select(0u, 1u, add == 1u && w == 0u);
    }
    n[i] = w;
    if (w != 0u) { top = i; }
  }
  if (top == ${f.words}u) { out[at] = ${f.zero}; return; }

  // Move the highest bit to the top
  let msb = 32u * top + firstLeadingBit(n[top]);
  let shift = ${32 * f.words - 1}u - msb;
  let words = shift / 32u;
  let bits = shift % 32u;
  var h: array<u32, ${f.words}>;
  for (var i = 0u; i < ${f.words}u; i++) {
    if (i >= words) {
      h[i] = n[i - words] << bits;
      if (bits != 0u && i > words) { h[i] |= n[i - words - 1u] >> (32u - bits); }
    }
  }
  // Round: 'last' is the lowest bit that is kept
  let last = ${32 * f.words}u - pc.bits;
  let lw = last / 32u;
  let unit = 1u << (last % 32u);
  let hw = (last - 1u) / 32u;
  let half = 1u << ((last - 1u) % 32u);
  var sticky = h[hw] & (half - 1u);
  for (var i = 0u; i < hw; i++) { sticky |= h[i]; }
  let up = (h[hw] & half) != 0u && (sticky != 0u || (h[lw] & unit) != 0u);
  for (var i = 0u; i < lw; i++) { h[i] = 0u; }
  h[lw] &= ~(unit - 1u);
  var e = i32(msb) + exp_a[id.y] + exp_b[id.x] - 2 * pc.P + ${f.bias};
  if (up) {
    var add_up = unit;
    for (var i = lw; i < ${f.words}u; i++) {
      h[i] += add_up;
      add_up = select(0u, 1u, h[i] < add_up);
    }
    if (add_up != 0u) { h[${f.words - 1}] = 0x80000000u; e += 1; } // rounded up to a power of two
  }
  if (e <= 0) { out[at] = ${f.zero}; return; }
  let sign = select(0u, 0x80000000u, negative);
  if (e >= ${f.infinity}) { out[at] = ${f.inf}; return; }
  out[at] = ${f.result}; // the highest bit is not stored
}`;
return [exponentShader, splitShader, gemmShader, reconstructShader];
}

const nativeDot = `
fn dotu(a: u32, b: u32) -> u32 { return dot4U8Packed(a, b); }
fn doti(a: u32, b: u32) -> i32 { return dot4I8Packed(a, b); }
`;
const plainDot = `
fn dotu(a: u32, b: u32) -> u32 {
  return dot((vec4u(a) >> vec4u(0u, 8u, 16u, 24u)) & vec4u(255u), (vec4u(b) >> vec4u(0u, 8u, 16u, 24u)) & vec4u(255u));
}
fn doti(a: u32, b: u32) -> i32 {
  return dot(vec4i(vec4u(a) << vec4u(24u, 16u, 8u, 0u)) >> vec4u(24u), vec4i(vec4u(b) << vec4u(24u, 16u, 8u, 0u)) >> vec4u(24u));
}
`;

const roundUp = (x, m) => Math.ceil(x / m) * m;

// Matrix products in one format: "f64" or "f128"
export class CrtGpu {
  static async create(format, gpu = navigator.gpu, options = { powerPreference: "high-performance" }) {
    const adapter = await gpu?.requestAdapter(options);
    if (!adapter) throw new Error("WebGPU is not available");
    const want = Math.min(2 ** 30, adapter.limits.maxStorageBufferBindingSize, adapter.limits.maxBufferSize);
    const device = await adapter.requestDevice({
      requiredLimits: { maxStorageBufferBindingSize: want, maxBufferSize: want },
    });
    const self = new CrtGpu();
    self.device = device;
    self.info = adapter.info ?? {};
    self.maxBytes = want;
    self.format = FORMATS[format];
    self.channels = self.format.moduli.length;
    self.fastDot = !!gpu.wgslLanguageFeatures?.has("packed_4x8_integer_dot_product");
    const dot = self.fastDot ? "requires packed_4x8_integer_dot_product;\n" + nativeDot : plainDot;
    [self.exponents, self.splits, self.gemms, self.reconstructs] = await Promise.all(shaders(self.format, dot).map((code) =>
      device.createComputePipelineAsync({
        layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
      })));
    self.scratch = new Map();
    return self;
  }

  // Creates a buffer for `count` numbers.
  buffer(count) {
    return this.device.createBuffer({
      size: count * this.format.bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
  }

  write(buffer, bytes) { this.device.queue.writeBuffer(buffer, 0, bytes); }

  // Largest N x M result that fits in one buffer of sums
  fits(M, N, K) {
    const K_pad = roundUp(K, 32);
    return this.channels * 4 * M * N <= this.maxBytes && this.channels * Math.max(roundUp(M, 64), roundUp(N, 64)) * K_pad <= this.maxBytes;
  }

  #scratch(name, size) {
    let b = this.scratch.get(name);
    if (!b || b.size < size) {
      b?.destroy();
      b = this.device.createBuffer({ size, usage: GPUBufferUsage.STORAGE });
      this.scratch.set(name, b);
    }
    return b;
  }

  #run(encoder, pipeline, buffers, params, groups) {
    const uniform = this.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(uniform, 0, new Int32Array(params));
    const entries = Object.entries({ ...buffers, 3: uniform }).map(([binding, buffer]) => ({ binding: +binding, resource: { buffer } }));
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
    pass.dispatchWorkgroups(...groups);
    pass.end();
  }

  // out = A B, where A is M x K and B is K x N. Rounds to `bits` significant bits.
  // a and b are {buffer, row, col}: element (i, j) of the matrix is at index i * row + j * col.
  // `out` has N numbers per row.
  matmul(a, b, M, N, K, out, bits = this.format.bits) {
    if (!this.fits(M, N, K)) throw new Error("The matrices are too large for this GPU");
    const { limit, scale } = this.format, CHANNELS = this.channels;
    const P = K <= 1 ? scale[1] : Math.min(scale[1], Math.max(scale[0], Math.floor((limit - Math.log2(K)) / 2)));
    const K_words = roundUp(K, 32) / 4, M_pad = roundUp(M, 64), N_pad = roundUp(N, 64);
    const packA = this.#scratch("packA", CHANNELS * M_pad * K_words * 4), packB = this.#scratch("packB", CHANNELS * N_pad * K_words * 4);
    const expA = this.#scratch("expA", M_pad * 4), expB = this.#scratch("expB", N_pad * 4);
    const sums = this.#scratch("sums", CHANNELS * M * N * 4);
    const encoder = this.device.createCommandEncoder();
    for (const [x, rows, rows_pad, stride_r, stride_k, exp, pack] of [
      [a.buffer, M, M_pad, a.row, a.col, expA, packA], [b.buffer, N, N_pad, b.col, b.row, expB, packB]]) {
      const params = [rows, K, rows_pad, K_words, stride_r, stride_k, P, 0];
      this.#run(encoder, this.exponents, { 0: x, 1: exp }, params, [Math.ceil(rows / 64)]);
      this.#run(encoder, this.splits, { 0: x, 1: exp, 2: pack }, params, [Math.ceil(K_words / 8), Math.ceil(rows_pad / 8)]);
    }
    this.#run(encoder, this.gemms, { 0: packA, 1: packB, 2: sums }, [M, N, M_pad, N_pad, K_words, 0, 0, 0], [N_pad / 64, M_pad / 64, CHANNELS]);
    this.#run(encoder, this.reconstructs, { 0: sums, 1: expA, 2: expB, 4: out }, [M, N, P, bits], [Math.ceil(N / 8), Math.ceil(M / 8)]);
    this.device.queue.submit([encoder.finish()]);
  }

  async read(buffer, count) {
    const staging = this.device.createBuffer({ size: count * this.format.bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, count * this.format.bytes);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const bytes = new Uint8Array(staging.getMappedRange().slice(0));
    staging.destroy();
    return bytes;
  }
}

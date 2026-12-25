// Times one residue channel of a matrix product with native Metal kernels, and checks the results exactly.
//
//   swiftc -O metal_bench.swift -o metal_bench && ./metal_bench [<N>]
//
// fp32   signed residues of 10 bits (moduli up to 1023) stored as FP16, FP32 multiply-add with Metal's 8 x 8 matrices
// int13  signed residues of 13 bits (moduli up to 8191) stored as INT16, integer multiply-add, values shared by shuffles
// Both reduce their sums often enough for every K that the library allows. Only Apple's command line tools are needed: the
// kernels are compiled when the program runs.
import Foundation
import Metal
import MetalPerformanceShaders

let source = """
#include <metal_stdlib>
using namespace metal;
struct Size { uint N, K; int m; };

// One group of 32 threads computes 8 TA x 8 TB elements of C. Both inputs have one row per row of A or column of B.
template <int TA, int TB>
kernel void fp32(device const half *A [[buffer(0)]], device const half *B [[buffer(1)]], device float *C [[buffer(2)]],
                 constant Size &z [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint row = group.y * 8 * TA, col = group.x * 8 * TB;
    const float m = z.m, inverse = 1.0f / m;
    simdgroup_float8x8 c[TA][TB];
    #pragma clang loop unroll(full)
    for (int i = 0; i < TA * TB; ++i) c[i / TB][i % TB] = simdgroup_float8x8(0);
    for (uint k = 0; k < z.K;) {
        const uint end = min(k + 56, z.K); // 56 products and the rest of the last block fit in 24 bits
        for (; k < end; k += 8) {
            simdgroup_half8x8 a[TA], b[TB];
            #pragma clang loop unroll(full)
            for (int i = 0; i < TA; ++i) simdgroup_load(a[i], A + (row + 8 * i) * z.K + k, z.K);
            #pragma clang loop unroll(full)
            for (int j = 0; j < TB; ++j) simdgroup_load(b[j], B + (col + 8 * j) * z.K + k, z.K, ulong2(0), true);
            #pragma clang loop unroll(full)
            for (int e = 0; e < TA * TB; ++e) simdgroup_multiply_accumulate(c[e / TB][e % TB], a[e / TB], b[e % TB], c[e / TB][e % TB]);
        }
        #pragma clang loop unroll(full)
        for (int e = 0; e < TA * TB; ++e) { // every thread holds two elements of a matrix
            thread float2 &x = reinterpret_cast<thread float2 &>(c[e / TB][e % TB]);
            x = fma(-rint(x * inverse), m, x);
        }
    }
    for (int e = 0; e < TA * TB; ++e) simdgroup_store(c[e / TB][e % TB], C + (row + 8 * (e / TB)) * z.N + col + 8 * (e % TB), z.N);
}
template [[host_name("fp32_32x32")]] kernel void fp32<4, 4>(device const half *, device const half *, device float *, constant Size &, uint2);
template [[host_name("fp32_24x24")]] kernel void fp32<3, 3>(device const half *, device const half *, device float *, constant Size &, uint2);
template [[host_name("fp32_32x16")]] kernel void fp32<4, 2>(device const half *, device const half *, device float *, constant Size &, uint2);

template <int TA, int TB>
kernel void int13(device const short *A [[buffer(0)]], device const short *B [[buffer(1)]], device float *C [[buffer(2)]],
                  constant Size &z [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group.y * 8 * TA, col = group.x * 8 * TB;
    const uint r = lane / 4, p = lane % 4; // this thread computes row r and the columns 2 p and 2 p + 1 of every 8 x 8 block
    const float inverse = 1.0f / z.m;
    int2 c[TA][TB];
    #pragma clang loop unroll(full)
    for (int e = 0; e < TA * TB; ++e) c[e / TB][e % TB] = 0;
    for (uint k = 0; k < z.K;) {
        const uint end = min(k + 120, z.K); // 120 products and the rest of the last block fit in 32 bits
        for (; k < end; k += 8) {
            int a[TA], b[TB]; // two residues each
            #pragma clang loop unroll(full)
            for (int i = 0; i < TA; ++i) a[i] = as_type<int>(short2(*(device const packed_short2 *)(A + (row + 8 * i + r) * z.K + k + 2 * p)));
            #pragma clang loop unroll(full)
            for (int j = 0; j < TB; ++j) b[j] = as_type<int>(short2(*(device const packed_short2 *)(B + (col + 8 * j + r) * z.K + k + 2 * p)));
            #pragma clang loop unroll(full)
            for (uint q = 0; q < 4; ++q) {
                short2 x[TA], y0[TB], y1[TB];
                #pragma clang loop unroll(full)
                for (int i = 0; i < TA; ++i) x[i] = as_type<short2>(simd_shuffle(a[i], ushort(4 * r + q)));
                #pragma clang loop unroll(full)
                for (int j = 0; j < TB; ++j) {
                    y0[j] = as_type<short2>(simd_shuffle(b[j], ushort(8 * p + q)));
                    y1[j] = as_type<short2>(simd_shuffle(b[j], ushort(8 * p + 4 + q)));
                }
                #pragma clang loop unroll(full)
                for (int e = 0; e < TA * TB; ++e) {
                    const int i = e / TB, j = e % TB;
                    c[i][j].x += int(x[i].x) * int(y0[j].x);
                    c[i][j].x += int(x[i].y) * int(y0[j].y);
                    c[i][j].y += int(x[i].x) * int(y1[j].x);
                    c[i][j].y += int(x[i].y) * int(y1[j].y);
                }
            }
        }
        #pragma clang loop unroll(full)
        for (int e = 0; e < TA * TB; ++e) c[e / TB][e % TB] -= int2(rint(float2(c[e / TB][e % TB]) * inverse)) * z.m;
    }
    for (int e = 0; e < TA * TB; ++e) {
        device float *out = C + (row + 8 * (e / TB) + r) * z.N + col + 8 * (e % TB) + 2 * p;
        out[0] = c[e / TB][e % TB].x;
        out[1] = c[e / TB][e % TB].y;
    }
}
template [[host_name("int13_32x32")]] kernel void int13<4, 4>(device const short *, device const short *, device float *, constant Size &, uint2, uint);
template [[host_name("int13_24x24")]] kernel void int13<3, 3>(device const short *, device const short *, device float *, constant Size &, uint2, uint);
template [[host_name("int13_32x16")]] kernel void int13<4, 2>(device const short *, device const short *, device float *, constant Size &, uint2, uint);

// Peak rates: 64 multiply-adds per round, only between registers
#define PEAK(name, type, step) \\
kernel void name(device type *out [[buffer(0)]], constant type &y [[buffer(1)]], uint id [[thread_position_in_grid]]) { \\
    type x[8]; \\
    for (int i = 0; i < 8; ++i) x[i] = type(id + i); \\
    for (int n = 0; n < 512; ++n) { _Pragma("clang loop unroll(full)") for (int i = 0; i < 64; ++i) x[i % 8] = step(x[i % 8], y, x[(i + 1) % 8]); } \\
    type sum = 0; \\
    for (int i = 0; i < 8; ++i) sum += x[i]; \\
    out[id] = sum; \\
}
static int multiply16(int a, int b, int c) { return int(short(a)) * int(short(b)) + c; }
static int multiply32(int a, int b, int c) { return a * b + c; }
PEAK(peak_fp32, float, fma)
PEAK(peak_int16, int, multiply16)
PEAK(peak_int32, int, multiply32)
"""

let device = MTLCreateSystemDefaultDevice()!, queue = device.makeCommandQueue()!
let library = try! device.makeLibrary(source: source, options: nil)
let N = CommandLine.arguments.count > 1 ? Int(CommandLine.arguments[1])! : 2048, K = N

// Median and best GPU time in milliseconds
func time(_ encode: (MTLCommandBuffer) -> Void) -> (Double, Double) {
    var ms: [Double] = []
    var total = 0.0
    while ms.count < 7 || (total < 400 && ms.count < 200) {
        let commands = queue.makeCommandBuffer()!
        encode(commands)
        commands.commit()
        commands.waitUntilCompleted()
        if let error = commands.error { print(error); exit(1) }
        ms.append((commands.gpuEndTime - commands.gpuStartTime) * 1e3)
        total += ms.last!
    }
    ms.sort()
    return (ms[ms.count / 2], ms[0])
}
func text(_ x: Double, _ digits: Int) -> String { String(format: "%.\(digits)f", x) }

print("\(device.name), N = K = \(N)")
print("Peak rates of multiply-adds, in TMAC/s:")
for (name, label) in [("peak_fp32", "FP32"), ("peak_int16", "INT16 x INT16 + INT32"), ("peak_int32", "INT32")] {
    let pipeline = try! device.makeComputePipelineState(function: library.makeFunction(name: name)!)
    let threads = 1 << 17, out = device.makeBuffer(length: threads * 4, options: .storageModeShared)!
    let (median, _) = time { commands in
        let encoder = commands.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(out, offset: 0, index: 0)
        if name == "peak_fp32" { var y: Float = 0.999; encoder.setBytes(&y, length: 4, index: 1) } else { var y: Int32 = 12345; encoder.setBytes(&y, length: 4, index: 1) }
        encoder.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }
    print("  \(label): \(text(Double(threads) * 512 * 64 / median * 1e-9, 2))")
}

// Apple's own FP32 product, as a reference
do {
    let bytes = N * N * 4, d = MPSMatrixDescriptor(rows: N, columns: N, rowBytes: N * 4, dataType: .float32)
    let x = (0..<3).map { _ in MPSMatrix(buffer: device.makeBuffer(length: bytes, options: .storageModeShared)!, descriptor: d) }
    let product = MPSMatrixMultiplication(device: device, transposeLeft: false, transposeRight: true, resultRows: N, resultColumns: N, interiorColumns: N, alpha: 1, beta: 0)
    let (median, best) = time { product.encode(commandBuffer: $0, leftMatrix: x[0], rightMatrix: x[1], resultMatrix: x[2]) }
    let products = Double(N) * Double(N) * Double(N)
    print("Apple's FP32 product: \(text(median, 2)) ms = \(text(products / median * 1e-9, 2)) TMAC/s (best \(text(products / best * 1e-9, 2)))")
}

var seed: UInt64 = 1
func random() -> UInt64 { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed >> 11 }
for (kind, m, channels) in [("fp32", 1021, 26), ("int13", 8191, 20)] {
    // The largest residues in the first rows give the largest possible sums
    let values = (0..<2).map { _ in (0..<N * K).map { $0 < 8 * K ? -(m / 2) : Int(random() % UInt64(m)) - m / 2 } }
    let inputs = values.map { v -> MTLBuffer in
        kind == "fp32" ? device.makeBuffer(bytes: v.map { Float16($0) }, length: N * K * 2, options: .storageModeShared)!
                       : device.makeBuffer(bytes: v.map { Int16($0) }, length: N * K * 2, options: .storageModeShared)!
    }
    for (tile, rows, columns) in [("32x32", 32, 32), ("24x24", 24, 24), ("32x16", 32, 16)] {
        let pipeline = try! device.makeComputePipelineState(function: library.makeFunction(name: "\(kind)_\(tile)")!)
        let n = N / rows * rows // only whole tiles
        let c = device.makeBuffer(length: (N + 32) * N * 4, options: .storageModeShared)!
        let used = N / columns * columns
        let (median, best) = time { commands in
            let encoder = commands.makeComputeCommandEncoder()!
            encoder.setComputePipelineState(pipeline)
            for (k, buffer) in [inputs[0], inputs[1], c].enumerated() { encoder.setBuffer(buffer, offset: 0, index: k) }
            var size = (UInt32(N), UInt32(K), Int32(m))
            encoder.setBytes(&size, length: 12, index: 3)
            encoder.dispatchThreadgroups(MTLSize(width: used / columns, height: n / rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            encoder.endEncoding()
        }
        let result = c.contents().bindMemory(to: Float.self, capacity: N * N)
        var wrong = 0, checked = 0
        for i in stride(from: 0, to: n, by: 61) {
            for j in stride(from: 0, to: used, by: 67) {
                var sum = 0
                for k in 0..<K { sum += values[0][i * K + k] &* values[1][j * K + k] }
                let x = result[i * N + j]
                checked += 1
                if abs(x) > Float(m) || (sum - Int(x)) % m != 0 { wrong += 1 }
            }
        }
        let products = Double(n) * Double(used) * Double(K), rate = products / median * 1e-9
        print("  \(kind) tile \(tile): \(text(median, 2)) ms = \(text(rate, 2)) TMAC/s (best \(text(products / best * 1e-9, 2))) -> \(channels) channels: \(text(2e3 * rate / Double(channels), 0)) FP128 GFLOPS (\(wrong) of \(checked) wrong)")
    }
}

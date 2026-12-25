"""Write and compile matrix-product kernels for one residue channel, in the style of shaders/gemm_dp4a.comp.

    python gpu_kernels.py <output folder>

Needs glslangValidator in PATH, in the Vulkan SDK or in third_party/vulkan-local. gpu_bench.cpp times the kernels.

dp4a  today's kernel: residues of 8 bits, four per word, INT8 dot product. Moduli up to 256.
mads  signed residues of 13 bits, two per word, integer multiply-add. Moduli up to 8191.
madu  the same with unsigned residues
fp32  signed residues of 10 bits, two per word, FP32 fused multiply-add. Moduli up to 1023, and only for K <= 8192,
      because its sums are not split into two parts.

The sums of mads and madu are reduced modulo m at the end, so they fit in 16 bits. This is valid up to K = 131,071,
the limit of the library.
"""
import os
import pathlib
import shutil
import subprocess
import sys

DOT = """#extension GL_EXT_spirv_intrinsics : require
spirv_instruction(capabilities = [6019, 6018], id = 4450)
int sdot4x8(int a, int b, spirv_literal int fmt);"""
INT16 = "#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require"


def kernel(kind, tile):
    """GLSL source. Each of the 16 x 16 invocations computes (tile / 16)^2 elements of C."""
    fp32, dot = kind == "fp32", kind == "dp4a"
    n, blocks = range(tile // 16), range(tile // 32)
    elements = [(i, j) for i in n for j in n]
    word, words = ("float", 16) if fp32 else ("int", 8)
    s = f"""#version 460
{DOT if dot else INT16 if kind == "mads" else ""}
layout(local_size_x = 16, local_size_y = 16) in;
layout(std430, binding = 0) readonly buffer InA {{ uint A[]; }};
layout(std430, binding = 1) readonly buffer InB {{ uint B[]; }};
layout(std430, binding = 2) writeonly buffer OutC {{ int C[]; }};
layout(push_constant) uniform PC {{ uint M, N, K_words, m; }} pc;
shared {word} As[{words}][{tile + 1}];
shared {word} Bs[{words}][{tile + 1}];
void main() {{
  uint tx = gl_LocalInvocationID.x, ty = gl_LocalInvocationID.y, tid = ty * 16u + tx;
  uint tn = gl_WorkGroupID.x * {tile}u, tm = gl_WorkGroupID.y * {tile}u;
  uint lr = tid >> 3u, lw = tid & 7u;
"""
    for i, j in elements:
        s += f"  {word} c{i}{j} = {word}(0);"
        s += "" if dot else f" int lo{i}{j} = 0;" if fp32 else f" int lo{i}{j} = 0, hi{i}{j} = 0;"
        s += "\n"
    s += "  for (uint kw = 0u; kw < pc.K_words; kw += 8u) {\n"
    for b in blocks:
        for x, first in (("A", "tm"), ("B", "tn")):
            src = f"{x}[({first} + lr + {32 * b}u) * pc.K_words + kw + lw]"
            if fp32:
                s += f"    {{ int v = int({src}); {x}s[2u * lw][lr + {32 * b}u] = float(bitfieldExtract(v, 0, 16));"
                s += f" {x}s[2u * lw + 1u][lr + {32 * b}u] = float(v >> 16); }}\n"
            else:
                s += f"    {x}s[lw][lr + {32 * b}u] = int({src});\n"
    s += f"    barrier();\n    for (uint k = 0u; k < {words}u; ++k) {{\n"
    for i in n:
        s += f"      {word} a{i} = As[k][ty + {16 * i}u], b{i} = Bs[k][tx + {16 * i}u];\n"
        for x in "ab":
            if kind == "mads":
                s += f"      i16vec2 {x}v{i} = unpack16({x}{i});\n"
            if kind == "madu":  # the masks tell the compiler that 24-bit multiplications are enough
                s += f"      uint {x}l{i} = uint({x}{i}) & 0xFFFFu, {x}h{i} = uint({x}{i}) >> 16;\n"
    for i, j in elements:
        c = f"c{i}{j}"
        s += {
            "dp4a": f"      {c} += sdot4x8(a{i}, b{j}, 0);\n",
            "mads": f"      {c} += int(av{i}.x) * int(bv{j}.x); {c} += int(av{i}.y) * int(bv{j}.y);\n",
            "madu": f"      {c} = int(uint({c}) + al{i} * bl{j}); {c} = int(uint({c}) + ah{i} * bh{j});\n",
            "fp32": f"      {c} = fma(a{i}, b{j}, {c});\n",
        }[kind]
    s += "    }\n    barrier();\n"
    # Before a sum can overflow: after 128 products (mads) or 64 products (madu, fp32)
    if not dot:
        s += "    if ((kw & 56u) == 56u) {\n" if kind == "mads" else "    if ((kw & 24u) == 24u) {\n"
        for i, j in elements:
            c = f"c{i}{j}"
            if fp32:
                s += f"      lo{i}{j} += int({c}); {c} = 0.0;\n"
            else:
                high = f"{c} >> 16" if kind == "mads" else f"int(uint({c}) >> 16)"
                s += f"      lo{i}{j} += {c} & 0xFFFF; hi{i}{j} += {high}; {c} = 0;\n"
        s += "    }\n"
    s += "  }\n"
    for i, j in elements:
        # 4100 m makes the upper part positive for every K: % of a negative number is undefined in GLSL
        reduced = f"int((uint(hi{i}{j} + 4100 * int(pc.m)) % pc.m * (65536u % pc.m) + uint(lo{i}{j})) % pc.m)"
        value = f"c{i}{j}" if dot else f"lo{i}{j}" if fp32 else reduced
        row, col = f"tm + ty + {16 * i}u", f"tn + tx + {16 * j}u"
        s += f"  if ({row} < pc.M && {col} < pc.N) C[({row}) * pc.N + {col}] = {value};\n"
    return s + "}\n"


def main():
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    local = pathlib.Path(__file__).resolve().parents[3] / "third_party/vulkan-local/usr/bin/glslangValidator"
    sdk = pathlib.Path(os.environ.get("VULKAN_SDK", ".")) / "Bin/glslangValidator.exe"
    compiler = shutil.which("glslangValidator") or next((str(p) for p in (sdk, local) if p.exists()), None)
    for kind in ("dp4a", "mads", "madu", "fp32"):
        for tile in (64, 96, 128):
            source = out / f"{kind}_{tile}.comp"
            source.write_text(kernel(kind, tile))
            if compiler:
                spv = source.with_suffix(".spv")
                subprocess.run([compiler, "--target-env", "vulkan1.3", "-V", source, "-o", spv], check=True, stdout=subprocess.DEVNULL)
    print("compiled" if compiler else "glslangValidator not found: only the sources were written")


main()

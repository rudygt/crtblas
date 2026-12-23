#!/usr/bin/env python3
"""Embed compiled SPIR-V binaries into a single C++ header."""
import pathlib
import struct
import sys


def main() -> None:
    out_path = pathlib.Path(sys.argv[1])
    spv_files = [pathlib.Path(p) for p in sys.argv[2:]]
    lines = [
        "#pragma once",
        "#include <cstdint>",
        "#include <cstddef>",
        "namespace crtblas_spv {",
    ]
    for p in spv_files:
        data = p.read_bytes()
        assert len(data) % 4 == 0, f"{p}: SPIR-V size not multiple of 4"
        words = struct.unpack(f"<{len(data)//4}I", data)
        name = p.stem
        lines.append(f"static const uint32_t {name}_words[] = {{")
        for i in range(0, len(words), 8):
            chunk = ", ".join(f"0x{w:08x}u" for w in words[i:i+8])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append(f"static const size_t {name}_size = sizeof({name}_words);")
    lines.append("} // namespace crtblas_spv")
    out_path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

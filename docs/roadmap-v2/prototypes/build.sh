#!/bin/sh
# Builds the prototypes into build/roadmap-v2/ of the repository.
#
#   sh build.sh            for this computer (Linux on x86-64, or a Mac with an Apple chip)
#   sh build.sh windows    .exe files for Windows, with MinGW-w64 on Linux or WSL2
#
# Needs glslangValidator and the Vulkan headers, and for Windows also g++-mingw-w64-x86-64-posix. On a Mac, Apple's
# command line tools are enough, and only the programs for its CPU and for Metal are built.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
out="$root/build/roadmap-v2"
local="$root/third_party/vulkan-local/usr"
headers="$local/include"
[ -d "$headers/vulkan" ] || headers=/usr/include
mkdir -p "$out/include"
if [ "$(uname)" = Darwin ]; then
    cd "$out"
    clang++ -O3 -std=c++17 -mcpu=native "$here/cpu_channel_arm.cpp" -o cpu_channel_arm
    clang++ -O3 -std=c++17 -mcpu=native "$here/cpu_qgemm.cpp" -o cpu_qgemm
    swiftc -O "$here/metal_bench.swift" -o metal_bench
    echo "Built in $out"
    exit
fi
ln -sfn "$headers/vulkan" "$out/include/vulkan"
ln -sfn "$headers/vk_video" "$out/include/vk_video"

python3 "$here/gpu_kernels.py" "$out/kernels"
cd "$out"
if [ "${1:-}" = windows ]; then
    # GCC for Windows can put AVX variables at unaligned addresses (GCC bug 54412): use only unaligned moves.
    cxx="x86_64-w64-mingw32-g++-posix -O3 -std=c++17 -static -fopenmp -Wa,-muse-unaligned-vector-move"
    exe=.exe libs=
    $cxx -Iinclude -c "$here/gpu_bench.cpp" -o gpu_bench.o
    $cxx -march=haswell -Iinclude -c "$here/bigint_bench.cpp" -o bigint_bench.o
    functions=$(x86_64-w64-mingw32-nm -u gpu_bench.o bigint_bench.o | grep -o "vk[A-Z].*" | sort -u)
    { echo "LIBRARY vulkan-1.dll"; echo EXPORTS; echo "$functions"; } > vulkan-1.def
    x86_64-w64-mingw32-dlltool -d vulkan-1.def -l libvulkan-1.a
    $cxx gpu_bench.o libvulkan-1.a -o gpu_bench.exe
    $cxx bigint_bench.o libvulkan-1.a -o bigint_bench.exe
else
    cxx="g++ -O3 -std=c++17 -fopenmp"
    exe= libs=-ldl
    vulkan=$(ldconfig -p | awk '/libvulkan\.so\.1/{print $NF; exit}')
    $cxx -Iinclude "$here/gpu_bench.cpp" "${vulkan:--lvulkan}" -o gpu_bench
    $cxx -march=haswell -Iinclude "$here/bigint_bench.cpp" "${vulkan:--lvulkan}" -o bigint_bench
fi
$cxx -march=haswell "$here/cpu_qgemm.cpp" $libs -o "cpu_qgemm$exe"
$cxx -march=x86-64 "$here/cpu_channel.cpp" -o "cpu_channel_sse2$exe"
$cxx -march=haswell "$here/cpu_channel.cpp" -o "cpu_channel_avx2$exe"
$cxx -march=x86-64 -DUSE_8_BITS "$here/cpu_channel.cpp" -o "cpu_channel_sse2_8$exe"
$cxx -march=haswell -DUSE_8_BITS "$here/cpu_channel.cpp" -o "cpu_channel_avx2_8$exe"
avx512="-march=skylake-avx512 -mavx512vnni"
$cxx $avx512 "$here/cpu_channel.cpp" -o "cpu_channel_avx512$exe"
$cxx $avx512 -DUSE_13_BITS "$here/cpu_channel.cpp" -o "cpu_channel_avx512_13$exe"
echo "Built in $out"

# Roadmap v2: more hardware, same bits

How `crtblas` could run on older GPUs, on GPUs without FP64, on plain CPUs, on Macs and on some unusual chips, and which programs it could help. It is written so that the work can continue on another computer. Nothing here is decided or promised.

State: 25 December 2026, version 0.3.0 (`main` at `548112c`). This branch changes no library code. It adds these documents, the prototypes behind them, three patches for the library and the raw results.

| Document | Content |
| --- | --- |
| [gpus.md](gpus.md) | GPUs that are excluded today, why, and how to support them |
| [cpu.md](cpu.md) | A CPU backend with the same bits as the GPU |
| [other-hardware.md](other-hardware.md) | Macs, NPUs, Intel AMX, what to skip, and what the vendors' libraries cover |
| [library.md](library.md) | Improvements that don't need new hardware |
| [users.md](users.md) | Programs that could use the library, and tests with some of them |
| [prototypes/](prototypes/README.md) | Programs, patches and raw results |

## Main idea

The method needs only one thing from the hardware: exact sums of products of small integers. Almost every processor can do that. Today the library also demands a fast INT8 dot product, FP64, 64-bit integers and Vulkan 1.3, and this excludes many GPUs that people still use.

New GPUs are well served, because NVIDIA and AMD now have their own FP64 emulation for them. `crtblas` helps most where the vendors stopped: on older and cheaper hardware, and in FP128. For true FP128, a search found no other library that multiplies matrices on a GPU. The closest one is [MPLAPACK](other-hardware.md#what-the-vendors-cover), with a similar format on NVIDIA data center GPUs.

## Main findings

- **FP128 does not need FP64 on the GPU.** A small patch removes the requirement. The FP128 tests then pass on an Apple M2, whose GPU has no FP64, and on four other GPUs with FP64 switched off. On three of these the speed was compared, and it is the same or slightly better. On Windows, this is the only obstacle for Intel Iris Xe, UHD 7xx and Arc A-series.
- **GPUs without a fast INT8 dot product should already work for FP128.** Drivers with Vulkan 1.3 emulate it. This was tested on two such GPUs, an Intel Iris Plus 655 from 2018 and the Apple M2: all tests pass, and FP128 is 20 to 30 times faster than a plain loop on the processor. Only the requirement check of the library keeps such GPUs out.
- **A CPU can compute the same bits.** In a prototype, 0 of 76,609 FP128 results differ from those of four GPUs. It reaches 28 GFLOPS on a Ryzen 7 7800X3D, where a plain loop reaches 0.7, 18 instead of 0.35 on the Apple M2, and 8 instead of 0.2 on a laptop processor from 2018.
- **The CPU should start with the 8-bit residues that the GPU code uses today.** They are the fastest on ARM and with AVX-512. Older x86 processors would gain about 50% from 13 bits, but ARM would lose almost two thirds.
- **New GPU kernels are not worth it for old integrated graphics.** With ordinary integer multiply-adds and 13-bit residues, FP128 needs 20 channels instead of 34. But on the Iris Plus 655, such kernels reach 8 GFLOPS for the matrix product step, and the processor on the same chip reaches 19. For older discrete cards, the estimates are much higher (110 to 360 GFLOPS).
- **On a small Mac, the processor is almost as fast as the GPU.** The matrix product step reaches 60 GFLOPS on the CPU of an M2 and 75 on its GPU, with a [new Metal kernel](other-hardware.md#macs). A Metal version is interesting for the Max and Ultra chips and for the M5.
- **Long products may be stopped by the operating system.** Windows and Linux from 6.19 on (with AMD GPUs) allow 2 seconds per GPU job by default, and `crtblas` sends a whole product as one job. Slow GPUs reach this limit, and those are the ones to add.

- **Small scientific programs need this.** One that calculates how ice crystals scatter light is wrong by many orders of magnitude in FP64 for some shapes, and right in FP128. For such a shape, `crtblas` and a simple solver shorten the FP128 calculation from 5.7 to 2.4 seconds. Two programs for this in Python, pytmatrix and rustmatrix, only compute in FP64. For flat particles of ice, they stop at about half the size that FP128 can reach. NASA has a Fortran program in FP128 that needs no GPU. With a GPU, `crtblas` is about 3 to 4.5 times faster than this program on all CPU cores. [users.md](users.md) has the details and the limits.
- **A first light scattering program in Python works.** For a flat ice crystal that rustmatrix can't calculate, it needs 0.4 seconds on a GTX 1080. NASA's FP128 program needs 20 on one core. The two agree on all 11 particles that were compared. The program is not on GitHub yet. See [The program in Python](users.md#the-program-in-python).
- **FP128 is not always the only way.** For spheroids, TransitionMatrices.jl also has a better method that needs only FP64. It gets almost as far, and for very flat particles even further. It does not work for cylinders. See [How far FP64 and FP128 reach](users.md#how-far-fp64-and-fp128-reach).
- **Linear systems in FP128 need no new GPU code.** `crtblas.solve` has been part of the Python package since version 0.3.0. Its errors are about 10⁻³⁴, even for matrices for which FP64 gets no digit right. From about 150 unknowns on, a GTX 1080 is faster than the CPU library FLINT on 16 threads, and for 2000 unknowns about 10 times faster. A maintainer of SciPy has publicly asked for such a function. See [Linear systems in FP128](library.md#linear-systems-in-fp128).
- **The method also works for much longer numbers.** A prototype multiplies matrices of 1024-bit numbers exactly. At N = 2048, a GTX 1080 is more than 3 times faster than a CPU library for such numbers. See [More digits than FP128](library.md#more-digits-than-fp128).

## Proposed order

| | Step | Opens up | State |
| --- | --- | --- | --- |
| 1 | [FP128 without FP64](gpus.md#fp128-without-fp64), together with a [time limit per GPU job](library.md#limit-the-time-of-one-gpu-job) | Intel Iris Xe, UHD 7xx, Arc A-series, Meteor Lake and Arrow Lake. With an ARM64 build also Snapdragon X, and on Linux boards with an RK3588 | Patch works, also on an Apple M2, whose GPU has no FP64. Needs a test with Intel's Windows driver |
| 2 | [FP128 with an emulated dot product](gpus.md#fp128-with-an-emulated-dot-product) | Radeon RX 400 to RX 5700, Vega, GeForce GTX 750 to 900, Intel graphics before Iris Xe | All tests pass on an Iris Plus 655 and an Apple M2. Needs a few lines |
| 3 | [CPU backend](cpu.md) | Every PC and every Mac, also as a fallback, for CI, and to check GPU results | Prototype has the same bits. Measured on three processors |
| 4 | Finish the [light scattering program](users.md#the-plan) in Python, which uses [`crtblas.solve`](library.md#linear-systems-in-fp128) | Small scientific programs that need more digits than FP64 | `crtblas.solve` is published in version 0.3.0. A first version of the program works, but is not on GitHub yet |
| 5 | [13-bit channels](gpus.md#13-bit-channels) | More speed on older discrete cards, and the Radeon HD 7000 on Windows | Kernels measured. First run them on a real card of this kind, then write the rest |
| 6 | [More digits than FP128](library.md#more-digits-than-fp128), with the kernels of step 5 | Programs for which FP128 is not enough | Prototype is exact up to 5760 bits. The GPU should do more of the work |
| 7 | [Metal version](other-hardware.md#macs) | The GPUs of large Macs, and the INT8 units of the M5 | One kernel measured on an M2 |
| 8 | [FP64 products without FP64 hardware](gpus.md#fp64-products-without-fp64-hardware) | FP64 on the GPUs of step 1, mostly for the Arc A-series | Design only |
| 9 | Matrix units through `VK_KHR_cooperative_matrix` | More speed on AMD RDNA3 and RDNA4 and on Intel Arc | Exists on `feat/khr-coopmat`. Needs tests on this hardware |
| 10 | The other [gaps in FP128](library.md#gaps-in-fp128) | Programs that need more than plain products | Ideas |
| 11 | [No 64-bit integers](gpus.md#no-64-bit-integers) | The GPU of the Raspberry Pi 5 | The browser version already works like this. Its CPU is the better target |

Steps 1 and 2 only relax requirements and need no new kernels. Step 3 reaches the most people and can be tested on any computer. With the moduli of today's GPU code, both can check each other channel by channel. Step 4 is where the first real users are likely.

## Relation to the other plans

- `ROADMAP.md` on `feat/khr-coopmat` lists features: faster copies, batches, solvers, `crtblas-run` on Windows. `ROADMAP.md` on `docs/roadmap` is an older and longer list of the same kind. This folder only adds the hardware side and does not repeat them.
- `feat/khr-coopmat` also contains a function that times two kernels when a device is opened and keeps the faster one (`coopmat_is_faster`). Step 5 needs the same for more kernels, so it is best to merge that branch before.
- `ROADMAP.md` on `feat/khr-coopmat` also expects 75 to 100 GFLOPS in FP128 as the best case for the GPU of an M2. The measurements here agree.
- All patches apply to `main` and, with `git apply --3way`, to `feat/khr-coopmat`. The FP64 patch was tested on both.
- `feat/khr-coopmat` does not build with the packages of Ubuntu 22.04: its Vulkan headers, `glslangValidator` and `spirv-val` don't know the extension. It builds with headers 1.3.275 (the version in Ubuntu 24.04) and glslang 16.7.

## Working on this from Windows

The easiest way is WSL2 with Ubuntu 24.04. It builds the Windows library and test programs and can start them directly. They then use the Windows GPU driver, which WSL2 itself does not offer for Vulkan.

```bash
sudo apt install g++ make g++-mingw-w64-x86-64-posix glslang-tools spirv-tools libvulkan-dev mesa-vulkan-drivers liblapack-dev python3-numpy

make build/crtblas_eigh.dll          # the library for Windows
for t in test_crtblas test_edge_cases test_buffers test_split test_qgemm; do
  x86_64-w64-mingw32-g++-posix -std=c++17 -O3 -static -s -Iinclude -fext-numeric-literals -fopenmp \
    -o build/$t.exe tests/$t.cpp build/crtblas_eigh.dll -lquadmath
done
./build/test_crtblas.exe --list
./build/test_qgemm.exe --verify-edge 4070

make -j check                        # the Linux tests, on Mesa's CPU driver

sh docs/roadmap-v2/prototypes/build.sh windows
```

On Ubuntu 22.04, these commands built all the `.exe` files without errors. Running them on Windows is untested.

Things to know on Windows:

- **Clone inside WSL2,** not with Git for Windows. That usually changes the line endings to CRLF, and then `make` and the shell scripts fail.
- **Environment variables** reach an `.exe` file started from WSL2 only if `WSLENV` names them: `WSLENV=CRTBLAS_TEST_NO_FP64 CRTBLAS_TEST_NO_FP64=1 ./build/test_qgemm.exe --verify-edge`.
- **GTX 1080:** driver branch 580 is the last one for the GTX 900 and 10 series. The driver of the published RTX 4070 Ti SUPER results (621.47) is newer, so testing both cards under Windows takes a 58x driver.
- **AMD graphics:** AMD's Windows driver compiles shaders differently from Mesa, so the kernels must be timed again there. The graphics unit of the Ryzen is enough for that.
- **`test_zgemm.cpp`** does not compile for Windows, because it uses `dlfcn.h`. The tests of the BLAS shim are for Linux only.
- **AVX code from GCC can crash on Windows,** because variables on the stack may not be aligned to 32 bytes ([GCC bug 54412](https://gcc.gnu.org/bugzilla/show_bug.cgi?id=54412)). The option `-Wa,-muse-unaligned-vector-move` avoids it.
- **Different C library:** no `aligned_alloc` and no `dlfcn.h`, and `long` has 32 bits.

## What the numbers mean

- **Measured** numbers come from the three computers described in [prototypes/README.md](prototypes/README.md#test-system). The raw output is in `prototypes/results/`.
- **Estimated** numbers are calculated from measured ones or from data sheets, and the text says how. They can be wrong by a factor of two.
- **Reported** numbers come from others and have a link.
- GFLOPS for "the matrix product step" leave out the split and the reconstruction. Complete products are slower.

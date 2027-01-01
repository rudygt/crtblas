# How it works

Consumer GPUs are slow at FP64 and have no FP128 hardware, but they are very fast at multiplying small integers. `crtblas` uses Ozaki Scheme II: it scales the inputs to large integers, splits those into remainders modulo many small coprime numbers ("channels", 16 for FP64 and 34 for FP128), multiplies the INT8 matrices of each channel exactly with INT32 accumulation, and puts the results back together with the Chinese Remainder Theorem (CRT).

- **Two automatic compute paths (shared by both FP64 and FP128):**
  1. **Matrix-unit path (`VK_KHR_cooperative_matrix`, `SINT8 → SINT32`):** Works with the matrix sizes that the driver offers, such as `16×16×32` on NVIDIA and `16×16×16` on AMD, and launches all 16 or 34 channels in a single dispatch. Some drivers offer cooperative matrices on GPUs without fast matrix units, so opening a device times this path against DP4A and uses the faster one. NVIDIA drivers without this extension use `VK_NV_cooperative_matrix`.
  2. **Universal DP4A path (Vulkan 1.3 core `OpSDot` / `OpUDot`, `PackedVectorFormat4x8Bit`):** Runs on GPUs without Tensor Cores (e.g., Pascal GTX 1080 `IDP.4A`, AMD RDNA2 `v_dot4_i32_i8`).
- **Bit-reproducible CRT pipeline across vendors:** Pure integer bit-level scaling (FTZ-safe, no `ldexp` overflow), exact multi-limb CRT reconstruction (`7×19-bit` for FP64, `6×44-bit` for FP128), and single-step IEEE-754 round-to-nearest-even produce **0 bit differences** relative to the quantized CRT model across NVIDIA Pascal, NVIDIA Ada, AMD RDNA2, and the Python CPU reference.

## Moduli and reconstruction

- **FP64 (16 channels):** 16 pairwise coprime moduli $\le 256$ (`256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191`, $M > 2^{125.19}$), 2× `OpUDot` per element for 56-bit splitting, `7×19-bit` signed limb CRT reconstruction.
- **FP128 (34 channels):** 34 pairwise coprime moduli $\le 256$ (`256, 253, 251, 249, 247, 241, 239, 235, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191, 181, 179, 173, 167, 163, 157, 151, 149, 139, 137, 131, 127, 113, 109, 107, 103`, $M \approx 2^{254.95} < 2^{255}$), 4× `OpUDot` per element for 120-bit (15-byte) splitting, `6×44-bit` signed `int64` limb CRT reconstruction into 256-bit unsigned magnitude, and single-step exact IEEE-754 `binary128` RNE.
- Both precisions share the exact same `gemm_coopmat_khr.comp` / `gemm_coopmat.comp` / `gemm_dp4a.comp` INT8 matrix multiplication kernels (`Z = 16` or `Z = 34`).

### Choosing the CRT quotient

For a signed integer dot product $S$ and modulus product $M$, the exact limb sum is
$\sum_c q_c (M/m_c) = tM + S$, where $0 \le q_c < m_c \le 256$.
The split scale $P$ ensures $|S| \le K 2^{2P} < M/4$, so rounding
$\sum_c q_c / m_c$ to the nearest integer recovers $t$ with at least $1/4$ to spare.

Both reconstruction shaders use integer reciprocals $F_c = \mathrm{round}(2^{25}/m_c)$.
The error in $\sum_c q_c F_c / 2^{25}$ is at most $34 \cdot 255 / 2^{26} < 0.00013$,
so the rounded quotient is unchanged. The accumulator, including the rounding bias,
is bounded by $2^{24} + 34(2^{25} + 128) < 2^{31}$. Shifting it right by 25 gives
$t$. The shaders subtract $tM$ from the exact limb sum before rounding to IEEE format.

## Linear systems

`crtblas.solve` in the Python package solves `a @ x = b` with FP64 inverses from LAPACK and FP128 products:

- **Iterative refinement:** the FP64 inverse gives a rough solution `x`, and then corrects it by what is left, `b - a @ x`. Each step adds a few digits. FP128 is too short for this difference, because most of its digits cancel. But `crtblas` adds up exactly and rounds only once, so it gets the difference right as one product: `[a, b] @ [-x, 1]`. This is why all digits of `x` are correct in the end, and not only those that the condition number leaves (Demmel et al.).
- **Very ill-conditioned matrices:** above a condition number of about 1e16, no digit of the FP64 inverse is right. But multiplying the matrix by this inverse still makes its condition number up to 1e16 times smaller. `solve` repeats that, usually once or twice, until random test vectors show that the inverses together are good enough (Rump).

Before that, powers of two bring all rows and columns to a similar size.

## Linear systems with up to 1024 bits

`crtblas.solve_spd` is a Cholesky factorization of whole numbers. Powers of two bring the diagonal of the matrix to at most 1, so no entry of the matrix or its factor is larger than 1. Each can then be a whole number with a fixed number of bits after the binary point.

- **Remainders:** products are computed modulo primes below 8192. There are as many primes as the exact result needs, so more bits only mean more primes. The shaders use ordinary integers, not the INT8 kernels.
- **On the CPU:** only the blocks of 64 × 64 numbers on the diagonal. It factors each block and then inverts it, with extra digits so that the inverse costs no accuracy.
- **On the GPU:** everything below the diagonal. One shader computes the products of all finished columns, and another one multiplies by the inverse of the block, rounds the result, and splits it into remainders for the next steps.
- **Rounding** happens only once for each of these entries.

## References

- K. Ozaki, Y. Uchino, and T. Imamura, *"Ozaki Scheme II: A GEMM-oriented emulation of floating-point matrix multiplication using an integer modular technique"*, [arXiv:2504.08009](https://arxiv.org/abs/2504.08009).
- P. Mazumder, A. Calotoiu, and T. Hoefler, *"FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have"*, arXiv:2609.37693.
- T. Ogita and K. Aishima, *"Iterative refinement for symmetric eigenvalue decomposition"*, Japan J. Indust. Appl. Math. 35 (2018), [doi:10.1007/s13160-018-0310-3](https://doi.org/10.1007/s13160-018-0310-3), and *"II: clustered eigenvalues"*, 36 (2019), [doi:10.1007/s13160-019-00348-4](https://doi.org/10.1007/s13160-019-00348-4).
- J. Demmel et al., *"Error bounds from extra-precise iterative refinement"*, ACM Trans. Math. Softw. 32 (2006), [doi:10.1145/1141885.1141894](https://doi.org/10.1145/1141885.1141894).
- S. M. Rump, *"Inversion of extremely ill-conditioned matrices in floating-point"*, Japan J. Indust. Appl. Math. 26 (2009), [doi:10.1007/BF03186534](https://doi.org/10.1007/BF03186534).
- V. I. Korobov, *"Coulomb three-body bound-state problem: Variational calculations of nonrelativistic energies"*, Phys. Rev. A 61 (2000), [arXiv:physics/9912052](https://arxiv.org/abs/physics/9912052) (helium example).
- J. Zinn-Justin and U. D. Jentschura, *"Multi-instantons and exact results II"*, [arXiv:quant-ph/0501137](https://arxiv.org/abs/quant-ph/0501137) (tunnel splitting, eq. 8.13a).

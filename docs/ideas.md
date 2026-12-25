# Ideas: old tricks for exact arithmetic

Many ways to save work in linear algebra are rarely used, because they lose digits in floating point. `crtblas` multiplies remainders of whole numbers, and these products are exact. So such tricks cost no accuracy here, and only speed decides.

Nothing on this page is built. Numbers marked as estimates were calculated, not measured.

## Strassen's multiplication

Strassen's method splits each matrix into four parts and needs seven products of these parts instead of eight, but also 18 sums. In floating point the sums add errors. With remainders they add none. This is well known for exact computations: [FFLAS-FFPACK](https://arxiv.org/abs/cs/0601133) does it on CPUs. A paper from December 2026 uses similar methods to [train and run language models faster](https://arxiv.org/abs/2612.40290) on GPUs.

Estimates for one step of the method and an `FP128` product with `N = 4096`:

| GPU | Product today | Saved | Extra sums | Result |
| --- | ---: | ---: | ---: | --- |
| RTX 4070 Ti SUPER | 31.5 ms | 3 ms | 9 ms | slower |
| GTX 1080 | 530 ms | 65 ms | 20 ms | about 8% faster |

On GPUs with Tensor Cores, the products are so fast that reading and writing memory for the sums takes longer. It could pay off if the sums were part of the multiplication shader. `solve_spd` would gain nothing, because its blocks are only 64 columns wide.

## The other tricks

| Trick | What it saves | Verdict |
| --- | --- | --- |
| **Convert remainders on the GPU** | Splitting numbers into remainders and putting them together again is itself mostly a matrix product with a fixed small matrix. [Homomorphic encryption](https://doi.org/10.1007/978-3-319-69453-5_23) relies on such conversions. | **Best for `solve_spd`.** With `N = 2048` and 256 bits, the products take 0.06 s of 0.66 s, and putting the numbers together 0.17 s on the CPU. |
| **Keep the remainders of a matrix** | A matrix that is used in many products must be sent and split only once. | **Simple and certain.** For an `FP128` product with `N = 4096`, transfers and preparation take 82 of 114 ms. It needs a new function for prepared matrices. |
| **[Freivalds' check](https://doi.org/10.1007/3-540-09526-8_5)** | Tests `C = A B` with random vectors, as `A (B r) = C r`, which is far cheaper than a second product. In floating point it needs a tolerance. With remainders both sides must be equal. | **Good for trust,** not speed: it would find errors of the GPU or its driver. It must run before the final rounding. |
| **Three products for complex numbers (3M)** | One of four real products. | **Worth it** once complex products are needed. |
| **Fewer moduli** | Whole numbers or short inputs need fewer moduli than the fixed 16 or 34. Time on the GPU falls about in proportion. | **Useful for special inputs only.** |
| **Karatsuba's multiplication** | Splits each remainder of 13 bits in halves, so three INT8 products replace one large one. [SDPB](https://github.com/davidsd/sdpb) works on this. Tensor Cores could then do the products of `solve_spd`. | **Not yet:** these products are less than 10% of the time. |
| **Exact fractions ([Dixon](https://doi.org/10.1007/bf01459082))** | Solves systems of whole numbers exactly, for any condition number, with one inverse modulo a prime and many cheap steps. | **Niche.** The cheap steps multiply a matrix by a vector, where a GPU helps less, and FLINT already does this well. |

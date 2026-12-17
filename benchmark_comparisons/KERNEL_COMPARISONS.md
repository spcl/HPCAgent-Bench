# Kernel Comparisons — Triton vs. Optimized Library Implementations

Side-by-side comparison of the 12 Triton kernels in
`kernels_eval/khaled_kernels.txt` against the most comparable, optimized
library implementations. **No benchmarks run yet** — this document maps each
kernel to its optimized counterpart and the library/API used.

Each optimized module (in this folder) exposes the **same entry-function
signature** as the benchmark's `<module>_numpy.py` reference, so inputs/outputs
line up 1:1 for a fair comparison.

## Comparison table

| # | Kernel | Algorithm | Triton approach | Optimized counterpart | Library / API |
|---|--------|-----------|-----------------|----------------------|---------------|
| 1 | `subset_sum` | 0/1 subset-sum counting | per-lane DP over sum axis | vectorized DP over sum axis | `numpy` (int64) |
| 2 | `nqueens` | bitmask DFS count, blocked squares | prefix-parallel DFS lanes | CP-SAT constraint model | `ortools.sat.python.cp_model` |
| 3 | `qe_addusxx_g` | QE EXX augmented-charge build | per-atom/per-grid loops | vectorized tensor contraction | `numpy` (broadcasting) |
| 4 | `comet_int4_gemm` | INT4 (2-bit-pair) GEMM | dequant + int32 GEMM | INT8 tensor-core GEMM | `torch` (`_int_mm` / cuBLASLt) |
| 5 | `distribution_search` | dual-KL 3-level distribution | candidate scan + bisection | vectorized scan + bisection | `numpy` (fp64) |
| 6 | `eigh_generalized` | generalized Hermitian eigh `av=wbv` | mirror/gauge + torch eigh | Cholesky reduction + eigh | `scipy.linalg.eigh(a,b)` / `torch.linalg.eigh` |
| 7 | `householder_qr` | QR least-squares (tall-skinny) | tiled Householder | blocked Householder QR | `scipy.linalg.qr` / `torch.linalg.qr` (LAPACK/cuSOLVER) |
| 8 | `largest_eigenval` | largest-abs eigenvalue + eigvec | select kernel + torch eigh | symmetric eigh, pick max | `scipy.linalg.eigh` / `torch.linalg.eigh` (cuSOLVER) |
| 9 | `cloudsc_lu_solver` | KLON independent NCLV×NCLV LU | per-column unrolled LU | batched small LU + substitution | `torch.linalg.solve` / batched LU (cuSOLVER) |
| 10 | `mixed_precision_ir` | mixed-precision iterative refinement | fp32 LU + fp64 residual | fp32 LU + fp64 residual IR | `scipy.linalg.lu_factor` (fp32) + fp64 residual |
| 11 | `qe_newdxx_g` | QE potential projection build | per-atom/per-grid loops | vectorized tensor contraction | `numpy` (broadcasting) |
| 12 | `portfolio_optimization` | portfolio risk & return | risk/finish kernels | quadratic form | `numpy` / `torch` (cuBLAS gemv) |

## Rationale per kernel

### 1. `subset_sum` → numpy vectorized DP
The benchmark counts subsets (not just reachability), so the DP must carry
counts. The optimized version vectorizes the `ways[v:] += prev[:goal+1-v]`
update across the whole sum axis in one numpy op per item, instead of the
Triton per-lane loop. Comparable: same algorithm, library-grade vectorization.

### 2. `nqueens` → OR-tools CP-SAT
CP-SAT is the algorithmic ceiling for counting N-queens with blocked squares:
constraint propagation + symmetry breaking beat raw bitmask DFS. It is a CPU
solver, so this is an **algorithm/correctness** comparison, not GPU-vs-GPU.
Useful to show how far the Triton DFS is from the best known approach.

### 3. `qe_addusxx_g` → numpy vectorized contraction
Quantum-ESPRESSO EXX augmented-charge build: per-atom, per-grid loops with
complex phase factors (`eigqts`, `eigts1/2/3`). No library matches this fused
build, so the optimized version vectorizes the inner `ih/jh/ig` loops with
numpy broadcasting (batching the `qgm · becpsi_c` contraction over `ig`).

### 4. `comet_int4_gemm` → torch INT8 tensor-core GEMM
The numpy reference decodes 2-bit pairs to int32 and runs 4 int32 GEMMs. The
optimized version keeps the data packed and uses torch's INT8 tensor-core path
(`torch._int_mm` / cuBLASLt), which is what CoMet/Marlin-style kernels do on
consumer GPUs (your 5060 Ti has INT4/INT8 tensor cores).

### 5. `distribution_search` → numpy vectorized scan + bisection
Dual-KL 3-level distribution search: grid over (count_a, count_b, count_c),
scan for a sign change, bisect. The optimized version vectorizes the 64-point
scan and 64-step bisection across all 144 candidates in fp64 (matching the
kernel's fp64-only manifest).

### 6. `eigh_generalized` → scipy/torch generalized eigh
Generalized Hermitian eigenproblem `a v = w b v`. The optimized version calls
`scipy.linalg.eigh(a, b, lower=...)` (LAPACK `?sygv`/`?hegv`, Cholesky
reduction) or `torch.linalg.eigh` on GPU (cuSOLVER). This is exactly what the
Triton kernel's heavy path does, so it is the direct comparison.

### 7. `householder_qr` → scipy/torch QR
Tall-skinny QR least-squares. The optimized version uses
`scipy.linalg.qr(A, mode='economic')` (LAPACK `?geqrf` + `?ormqr`) or
`torch.linalg.qr` (cuSOLVER), then back-substitution for the least-squares
solution. Blocked Householder is what LAPACK/cuSOLVER use internally.

### 8. `largest_eigenval` → scipy/torch symmetric eigh
Largest-magnitude eigenvalue + eigenvector of a symmetric matrix. The optimized
version runs `scipy.linalg.eigh` / `torch.linalg.eigh` (cuSOLVER `?syevd`) and
picks the max-|eigenvalue|, applying the same sign convention (largest-magnitude
component positive).

### 9. `cloudsc_lu_solver` → torch batched LU
KLON independent tiny (NCLV×NCLV, NCLV=2..5) LU factorizations + substitution.
The optimized version batches the systems and uses `torch.linalg.solve` /
batched LU (cuSOLVER), or an unrolled small-matrix LU. Parallelism is entirely
in the column count, matching the kernel's design.

### 10. `mixed_precision_ir` → scipy fp32 LU + fp64 residual
Mixed-precision iterative refinement: factor in fp32, solve, then refine with
an fp64 residual. The optimized version uses `scipy.linalg.lu_factor` on the
fp32 cast (or `torch.linalg.lu_factor` on GPU) and keeps the residual in fp64,
exactly the kernel's structure.

### 11. `qe_newdxx_g` → numpy vectorized contraction
QE potential projection: per-atom, per-grid loops with complex phases, similar
structure to `qe_addusxx_g`. Optimized version vectorizes the inner loops with
numpy broadcasting.

### 12. `portfolio_optimization` → numpy/torch quadratic form
Portfolio risk `sqrt(w^T Σ w)` and return `w^T r`. The optimized version uses
`numpy` (or `torch` on GPU → cuBLAS gemv/gemm) for the quadratic form. Trivial
to express; the comparison is whether the Triton risk/finish kernels beat a
single cuBLAS call.

## Cross-cutting notes

- **GPU-first for dense LA** (kernels 4, 6, 7, 8, 9, 12): torch on CUDA
  (cuBLAS/cuSOLVER) is what a production GPU implementation calls. CPU
  scipy/LAPACK variants are noted where they are the more comparable baseline.
- **Irregular kernels** (1, 2, 3, 5, 10, 11): no single library call matches;
  the optimized version is a vectorized/algorithmic reimplementation.
- **Correctness first:** each module has a `__main__` self-check against the
  numpy reference on a tiny input before any timing.

## Status

- [x] Interfaces matched to the numpy references
- [x] Comparison document written
- [ ] Benchmarks run (NOT DONE — per request)

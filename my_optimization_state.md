# Current Optimization State (`my_optimization_state.md`)

Tracks the finalized optimization snapshot, algorithmic transformations (NumPy/Numba → GPU Triton), and specialized GPU library comparisons for all 12 kernels in `kernels_eval/my_kernels.txt` / `rooflining/benchmarks_my_kernels.txt` (detailed roofline derivations, audit, and full iteration logs live in [my_optimizations.md](my_optimizations.md)).

---

## Final Optimization & Library Comparison Summary (`XL`, `fp32-if-allowed`, RTX 5060 Ti)

* **Status — COMPLETE (12/12 Done & Validated):** All 12 Triton kernels and all 12 GPU library references validated cleanly against the compiled HPCAgent-Bench oracle (`results/libs_v2/lib_compare_XL_fp32-if-allowed.json`, live back-to-back GPU run, `warmup=1`, `repeat=10`).
* **Speedup vs. Euler CPU Numba (`Numba = 1.00x`):** Geomean jumped **`~10x`**, from **5.69x** (Triton baseline) to **`55.82x`** (live final Triton; **12 wins / 0 losses**, range `4.48x`–`10,921x`).
* **Speedup vs. Strongest GPU Library / Native CUDA (`Lib = 1.00x`):** Geomean **`0.74x`** across all 12 kernels (**`0.82x`** across the 9 exact-match kernels) — meaning our pure-Triton kernels average within **`1.36x`** of NVIDIA's closed-source CUDA Toolkit libraries and hand-written Blackwell DPX CUDA, and **beat NVIDIA cuBLAS/cuBLASLt** on `seissol_batched_gemm` (**`1.71x`**) and `dbcsr` (**`1.97x`**).

### Master Results Table (`Numba = 1.00x`, `Lib = 1.00x` — Higher Speedup = Faster Triton)

| Kernel | Dtype | Baseline Triton (ms) | Final Triton (ms) | Euler Numba (ms) | Best Lib / CUDA (ms) | vs. Base | **vs. Numba** (`Numba=1`) | **vs. Lib** (`Lib=1`) | Emp / Alg Roof |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gaussian` | `fp32` | `2153.26` | `46.49` | `4634.75` | `21.99` | `46.3x` | **`99.69x`** | **`0.47x`** | `44.2% / 15.9%` |
| `reduce_2d` | `fp32` | `5.27` | `5.33` | `29.40` | `5.16` | `0.99x` | **`5.52x`** | **`0.97x`** | `96.6% / 91.9%` |
| `seissol_batched_gemm` | `fp32` | `10.68` | `10.67` | `47.81` | `18.19` | `1.00x` | **`4.48x`** | **`1.71x`** | `90.3% / 87.5%` |
| `smith_waterman` | `int32` | `5544.54` | `57.33` | `3580.46` | `23.59`† | `96.7x` | **`62.46x`** | **`0.41x`** | `18.3% / 17.0%` |
| `needleman_wunsch` | `int32` | `6277.64` | `51.16` | `2029.28` | `23.55`† | `122.7x` | **`39.66x`** | **`0.46x`** | `20.6% / 19.0%` |
| `pagerank` | `fp32` | `493.54` | `494.55` | `10872.22` | `488.76` | `1.00x` | **`21.98x`** | **`0.99x`** | `96.1% / 96.2%` |
| `bellman_ford` | `fp32` | `34.47` | `11.03` | `500.86` | `10.06` | `3.12x` | **`45.39x`** | **`0.91x`** | `95.7% / 301%`* |
| `bfs` | `int64` | `52.47` | `0.429` | `4680.77` | `0.170` | `122.3x` | **`10921x`** | **`0.40x`** | `44.0% / 3630%`* |
| `triangle_count` | `int64` | `333.52` | `24.75` | `6628.37` | `13.33` | `13.5x` | **`267.87x`** | **`0.54x`** | `64.2% / 1.55%` |
| `sptrsv_level` | `fp64` | `238.65` | `15.75` | `79.10` | `9.17` | `15.2x` | **`5.02x`** | **`0.58x`** | `22.1% / 7.21%` |
| `dbcsr` | `fp64` | `891.07` | `385.34` | `17607.62` | `757.72` | `2.31x` | **`45.69x`** | **`1.97x`** | `94.0% / 83.5%` |
| `spgemm_hash` | `int64` | `344.69` | `42.28` | `9448.65` | `32.92` | `8.15x` | **`223.48x`** | **`0.78x`** | `30.2% / 2.99%` |
| **Geomean (All 12)** | — | — | — | — | — | — | **`55.82x`** | **`0.74x`** | *(`0.82x` on 9 exact)* |

*\*`bfs` and `bellman_ford` exceed `100%` dense-sweep Alg % Roof because frontier compaction skips inactive rows below the dense $N^2$ model's $B_{\min}$.*
*†`smith_waterman` (`23.59 ms`) and `needleman_wunsch` (`23.55 ms`) reflect the restored Round 1 `64×64` `__shared__` + Blackwell DPX kernel (reverted over Round 2's slower `37.2 ms` `32×64` 1-warp variant).*

---

## Per-Kernel Breakdown: GPU Algorithmic Changes & Library Reference Rationale

### 1. `gaussian` (`dense_linear_algebra`, FP32, $N = 6{,}307$)
* **Algorithmic Changes (NumPy/Numba → GPU Triton):**
  * *NumPy/Numba:* Unblocked rank-1 Gaussian elimination (`for k in range(N-1)`), streaming the entire trailing submatrix from memory on every single row `k` (BLAS-2, `AI = 0.25 FLOP/B`, `6,306` sequential steps).
  * *GPU Triton (`2153 ms → 46.49 ms`, `99.7x` vs. Numba):* Converted to **LAPACK right-looking blocked LU (`NB = 64`)** (Dongarra et al. / Volkov & Demmel). Each of the `99` macro-steps performs: (1) diagonal `64×64` panel factorization + `b` update, (2) left/upper panel triangular solves (`TRSM` for $L_{21}$ and $U_{12}$), and (3) a **BLAS-3 tiled GEMM trailing update** $A_{22} \leftarrow A_{22} - L_{21} U_{12}$ (`tl.dot`), raising arithmetic intensity `~32×` and cutting kernel launches from `12,612` to `393`.
* **Library Reference (`gaussian_lib.py`, `21.99 ms`, Triton = `0.47x` of Lib):**
  * *What & why:* **NVIDIA cuSOLVER + cuBLAS** (`cusolverDnSgetrf(..., devIpiv=NULL)` + `cublasStrsm`, timed-only, with thin `~1.2 ms` `cublasSgeam` row↔col transpose and lower-triangle zeroing).
  * *Why it makes sense:* Passing `devIpiv=NULL` disables pivoting to compute the **exact** unpivoted $A = LU$ factorization required by the benchmark, and `cublasStrsm` applies $L^{-1}b$. No single cuSOLVER call exists for row-major forward-elimination-only, so this is the exact minimal library composition. The `2.11x` gap reflects cuSOLVER's fused `__shared__` panel LU (zero Python launch loop) and native SASS `SGEMM`.

### 2. `reduce_2d` (`dense_linear_algebra`, FP32, $23{,}169 \times 23{,}169$)
* **Algorithmic Changes (NumPy/Numba → GPU Triton):**
  * *NumPy/Numba:* `np.sum(matrix, axis=1)` reduces each row across CPU threads.
  * *GPU Triton (`5.33 ms`, `5.52x` vs. Numba):* Maps one Triton program per row, streaming each row in coalesced `BLOCK_M` vectorized chunks into register accumulators and performing a single intra-block reduction (`tl.sum`) before one coalesced write to `out`, saturating `424 GB/s` (`96.6%` DRAM roof).
* **Library Reference (`reduce_2d_lib.py`, `5.16 ms`, Triton = `0.97x` of Lib):**
  * *What & why:* **Direct single library call** to **NVIDIA CUB (CCCL)** `cub::DeviceSegmentedReduce::Sum` (timed-only) using a zero-memory Thrust strided offset iterator (`i -> i * M`).
  * *Why it makes sense:* Exact row-wise FP32 reduction with zero extra HBM offset traffic. Triton matches NVIDIA CUB within `3.3%`.

### 3. `seissol_batched_gemm` (`dense_linear_algebra`, FP32, `batch = 454,500`, `(84, 9) @ (9, 9)`)
* **Algorithmic Changes (NumPy/Numba → GPU Triton):**
  * *NumPy/Numba:* Batched `Q[:] = Q + I @ star` broadcasting the shared `9×9` matrix across `454,500` elements.
  * *GPU Triton (`10.67 ms`, `4.48x` vs. Numba):* Flattens `(batch, 84, 9)` to a contiguous `(38,178,000, 9)` matrix, tiles the `38.2M` rows across SMs, loads the tiny `9×9` (`324 B`) `star` matrix once per CTA into registers/L1, and fuses `Q += I @ star` in a single coalesced pass (`396 GB/s`, `90.3%` DRAM roof).
* **Library Reference (`seissol_batched_gemm_lib.py`, `18.19 ms`, Triton = `1.71x` of Lib):**
  * *What & why:* **Direct single library call** to **NVIDIA cuBLASLt** `cublasLtMatmul` (`CUBLAS_COMPUTE_32F` strict IEEE FP32, `beta=1.0`, zero copies) with heuristic autotuning across row- and col-major layouts in `prepare_untimed` (mirroring `@triton.autotune`).
  * *Why it makes sense (and why Triton wins `1.71x`):* Reshaping contiguous `(B, 84, 9)` to `(84B, 9)` is an exact single tall-skinny GEMM. Precompiled cuBLASLt tiles waste `44%–72%` of lanes and lose 16 B alignment on tiny non-power-of-2 `N = K = 9`, achieving only `234 GB/s`—empirically reproducing why SeisSol built its own JIT code generator (`GemmForge`).

### 4. `smith_waterman` (`dynamic_programming`, INT32, $N = 32{,}270$)
* **Algorithmic Changes (NumPy/Numba → GPU Triton):**
  * *NumPy/Numba:* Pre-allocates an $N \times N$ `sub` matrix (`4.17 GB` extra!), then runs a strictly sequential row-major double loop `for i: for j:` with zero parallelism.
  * *GPU Triton (`5544 ms → 57.33 ms`, `62.5x` vs. Numba):* Eliminated `sub` completely (computed on-the-fly from `a[i] == b[j]`) and converted to a **single-launch persistent tiled anti-diagonal wavefront** (`TILE = 64`, `launch_cooperative_grid=True` + `grid_sync`). Cells along each anti-diagonal are independent and vectorized across lanes; a unified `ad_buf` caches anti-diagonals `d-1, d-2` in L2 and writes back completed tiles in coalesced row-major chunks (`1.15x` DRAM amp vs. `22.7x` in naive scattered stores).
* **Library Reference (`smith_waterman_lib.py`, `23.59 ms`†, Triton = `0.41x` of Lib):**
  * *What & why:* **Native CUDA C++ `64×64` `__shared__` persistent atomic-ticket wavefront + Blackwell hardware DPX `__vimax3_s32`** (timed-only; restored R1 over slower R2 `37.24 ms` `32×64` 1-warp variant).
  * *Why it makes sense:* **No maintained CUDA 13 bioinformatics library writes the full 4.17 GB `(N+1)×(N+1)` DP table** (`CUDASW++ 4.0`, `GASAL2`, `ADEPT`, `MASA-CUDAlign` are score-only or batched short-read). This native CUDA+DPX kernel solves the exact full-table problem and cleanly isolates the `2.43x` hardware-feature gap (user `__shared__` 2D arrays + single-cycle DPX `__vimax3_s32` unavailable in Triton).

### 5. `needleman_wunsch` (`dynamic_programming`, INT32, $N = 32{,}270$)
* **Algorithmic Changes (NumPy/Numba → GPU Triton):**
  * *NumPy/Numba:* Pre-allocates $N \times N$ `sub`, initializes row/col 0 to `-penalty * arange(N+1)`, then fills `H` sequentially row-by-row.
  * *GPU Triton (`6278 ms → 51.16 ms`, `39.7x` vs. Numba):* Same on-the-fly substitution + single-launch persistent `TILE = 64` cooperative wavefront + unified `ad_buf` L2 staging and coalesced writeback as `smith_waterman` (minus the `max(0, ·)` local-alignment clamp).
* **Library Reference (`needleman_wunsch_lib.py`, `23.55 ms`†, Triton = `0.46x` of Lib):**
  * *What & why:* **Rodinia-style native CUDA C++ `64×64` `__shared__` persistent wavefront + Blackwell DPX `__vimax3_s32`** (timed-only; restored R1 over slower R2 `37.26 ms`).
  * *Why it makes sense:* Matches the literal upstream Rodinia CUDA `nw` full-table problem upgraded with modern DPX and single-launch wavefront scheduling (no maintained CUDA 13 bio-library outputs the 4.17 GB table), isolating the `2.17x` `__shared__` + DPX ceiling.

### 6. `pagerank` (`graph_traversal`, FP32, $N = 22{,}819$, 100 sweeps)
* **Algorithmic Changes (NumPy/Numba → GPU Triton):**
  * *NumPy/Numba:* 100 iterations of dense `rank = teleport + damping * (trans @ rank); rank /= sum(rank)` on CPU.
  * *GPU Triton (`494.55 ms`, `22.0x` vs. Numba):* Maps rows of `trans` across GPU CTAs in a coalesced GEMV kernel (`_pagerank_gemv_kernel`, keeping `91 KB` `rank` hot in L1/L2) followed by GPU sum and normalization, saturating DRAM at `422 GB/s` (`96.1%` roof). *(Noted future algorithmic potential, not adapted yet: since `trans` is 15% nonzero and scanned 100×, an adaptive on-the-fly dense→CSR + 100× SpMV could cut runtime to `~160–190 ms`.)*
* **Library Reference (`pagerank_lib.py`, `488.76 ms`, Triton = `0.99x` of Lib):**
  * *What & why:* **Direct NVIDIA library calls** (`100× cublasSgemv` + `100× cub::DeviceReduce::Sum`, timed-only) plus two tiny `<0.5%` 1D epilogue kernels (`add_teleport`, `normalize_rank` avoiding host sync).
  * *Why it makes sense:* Exact dense power iteration without changing data representation (unlike `cugraph.pagerank`, which requires sparse CSR). Triton matches cuBLAS within `1.2%`.

### 7. `bellman_ford` (`graph_traversal`, FP32, $N = 30{,}000$, dense 15% edges = `135M`)
* **Algorithmic Changes (NumPy/Numba → GPU Triton):**
  * *NumPy/Numba:* Full dense min-plus sweep `np.min(dist[:, None] + graph, axis=0)` over ALL `30,000` rows every iteration (`3.6 GB` read per sweep, plus `3.6 GB` temporary array in NumPy!).
  * *GPU Triton (`34.47 ms → 11.03 ms`, `45.4x` vs. Numba):* Switched to **frontier-active relaxation** (`dist` improved flags → `active_u` compaction) so Sweep 1 reads only 1 row (`120 KB`), Sweep 2 reads ~`4,500` rows (`540 MB`), and Sweep 3 reads only updated rows, streaming `graph` in coalesced row-major chunks (`425 GB/s`, `95.7%` DRAM roof) with zero $N \times N$ temp buffer.
* **Library Reference (`bellman_ford_lib.py`, `10.06 ms`, Triton = `0.91x` of Lib):**
  * *What & why:* **CUDA C++ + NVIDIA CUB** (`cub::DeviceSelect::Flagged` frontier compaction + 4×-unrolled coalesced dense row-min, timed-only).
  * *Why it makes sense:* No GPU library offers dense tropical `(min, +)` GEMV. In Round 1 we tested **RAPIDS `pylibcugraph.sssp`** on pre-converted CSR and measured **`2,077.29 ms`** (+ `4.53 s` dense→CSR prep) because `cugraph.sssp` is designed for sparse low-degree graphs and suffers catastrophic `4,500`-way `atomicMin` contention on `135M` edges over `30k` vertices. Replacing cuGraph with dense CUDA+CUB gives a true, zero-caveat dense-input ceiling (`206×` faster than cuGraph), and Triton is within `9.7%` of it.

### 8. `bfs` (`graph_traversal`, INT64, $N = 30{,}000$, dense 15% edges = `135M`)
* **Algorithmic Changes (NumPy/Numba → GPU Triton):**
  * *NumPy/Numba:* Level-synchronous dense matrix-vector multiply `frontier @ graph` over the entire `7.2 GB` `int64` matrix on every level.
  * *GPU Triton (`52.47 ms → 0.429 ms`, `10,921x` vs. Numba):* Implemented **Beamer direction-optimizing (push/pull) BFS inside 1 single cooperative persistent kernel** (`grid_sync`). Level 0 runs **push** on row 0 (`240 KB`); Level 1 switches to **pull** over unvisited vertices and **early-exits** as soon as a vertex finds a single visited parent (~7 checks per vertex out of 30,000!), completing the entire GPU work in **`53 µs`** (avoiding 99.9% of the `7.2 GB` matrix; the remaining `~375 µs` is irreducible Python/Triton launch overhead).
* **Library Reference (`bfs_lib.py`, `0.170 ms`, Triton = `0.40x` of Lib):**
  * *What & why:* **Single-launch CUDA C++ cooperative push/pull dense BFS** (`cudaLaunchCooperativeKernel` + `__any_sync` warp early-exit, timed-only).
  * *Why it makes sense:* No prebuilt GPU library runs dense-matrix BFS. In Round 1 we tested **RAPIDS `pylibcugraph.bfs`** on pre-converted CSR and measured **`12.90 ms`** (+ `1.46 s` dense→CSR prep) because directed graphs disable cuGraph's direction optimization, forcing push-only traversal over `135M` CSR edges (`540 MB`). Native cooperative CUDA solves the exact dense problem (`76×` faster than cuGraph) and cleanly isolates Triton's `~0.26–0.38 ms` Python launch floor.

### 9. `triangle_count` (`graph_traversal`, INT64, directed CSR DAG: `NV=158k`, `NE=10.1M`)
* **Algorithmic Changes (NumPy/Numba → GPU Triton):**
  * *NumPy/Numba:* Sequential edge loop `for e in range(NE)` executing scalar 2-phase binary search over each edge's shorter neighbor list against the longer list.
  * *GPU Triton (`333.5 ms → 24.75 ms`, `268x` vs. Numba):* Replaced the naive baseline's $O(d_u \cdot d_v)$ all-pairs tile loop with **vectorized `int32` binary search** across 32 keys per warp (`BLOCK_U = 32, num_warps = 1`, 1 key per lane, zero idle warps), adding sorted-interval disjoint-range skipping (`l_max < s_min`), sorted early-exit, and CTA-level reduction (`7.51 TInst/s` = `64.2%` INT instruction roof).
* **Library Reference (`triangle_count_lib.py`, `13.33 ms`, Triton = `0.54x` of Lib):**
  * *What & why:* **Exact upstream GraphAIBench CUDA kernel** `triangle_bs_warp_edge` (1 warp per edge, cooperative 32-sample `__shared__` cache, 2-phase binary search, `__shfl_down_sync` warp reduction, timed-only).
  * *Why it makes sense:* `triangle_count_numpy.py` was literally ported from `GraphAIBench`'s `bs_warp_edge.cuh`. In Round 1 we tested **RAPIDS `pylibcugraph.triangle_count`**, which took **`168.55 ms`** (+ `410 ms` DAG symmetrization) because cuGraph requires an undirected `2×`-edge graph (`20.2M` edges) and performs per-vertex atomic counting. Upstream `triangle_bs_warp_edge` is `12.6×` faster, needs zero untimed symmetrization, and cleanly measures the `1.86x` gap from Triton lacking cooperative per-warp `__shared__` caches and warp-ballot reductions.

### 10. `sptrsv_level` (`sparse_linear_algebra`, FP64, CSR `boneS10`, $N = 915\text{k}$, $\text{NNZ}_L = 28.2\text{M}$, `2,367` levels)
* **Algorithmic Changes (NumPy/Numba → GPU Triton):**
  * *NumPy/Numba:* Outer sequential loop over `2,367` levels, inner loop over independent rows of each level (`perm[level_ptr[lvl]:level_ptr[lvl+1]]`).
  * *GPU Triton (`238.7 ms → 15.75 ms`, `5.02x` vs. Numba):* Eliminated `2,367` separate Python kernel launches (`18.1x` launch overhead) and the `level_ptr.cpu()` D2H sync by fusing **all `2,367` levels into 1 single persistent cooperative kernel** (`grid = 2 * num_sms`, `launch_cooperative_grid=True` + `grid_sync`), processing `BLOCK_R × BLOCK_K` rows concurrently with L2-coherent `.cg` loads of `x` (`1.03x` optimal DRAM traffic amp).
* **Library Reference (`sptrsv_level_lib.py`, `9.17 ms`, Triton = `0.58x` of Lib):**
  * *What & why:* **Direct single library call** to **NVIDIA cuSPARSE** (`cusparseSpSV_analysis` once in `prepare_untimed`, `cusparseSpSV_solve` timed, `cleanup_untimed` teardown).
  * *Why it makes sense:* Exact match to the benchmark's amortized analysis/solve contract (`sptrsv_level_analyze` runs outside timing in `initialize()`). The `6.58 ms` gap (`1.72x`) matches `2,367 × ~2.6 µs` global `grid_sync` barriers in Triton vs. cuSPARSE's thread/warp-level sync-free spin-wait.

### 11. `dbcsr` (`sparse_linear_algebra`, FP64, $574 \times 574 \times 574$ blocks of `22×22`, ~16.6% block density)
* **Algorithmic Changes (NumPy/Numba → GPU Triton):**
  * *NumPy/Numba:* Nested $O(|A| \cdot |B|)$ scan over flat block-index lists, multiplying matched `22×22` blocks and scattering into `C` with elementwise loops.
  * *GPU Triton (`891.1 ms → 385.34 ms`, `45.7x` vs. Numba):* Sorted `A` into BCSR (by row `i`) and `B` into BCSC (by col `j`) via pure-Triton scans, then used an **output-stationary two-pointer merge over `k`** on **`SUB = 8` sub-tiles** (`3×3` sub-tiles per `22×22` block) with exact-`K` outer-product DFMA (`for k in range(22)`). This eliminated the baseline's `32×32×32` `tl.dot` padding (`work_amp`: `3.08x → 1.19x`), kept `C_ij` in registers across all ~16 matching `k` blocks, and hit `94%` empirical FP64 roof (`301 GFLOP/s`).
* **Library Reference (`dbcsr_lib.py`, `757.72 ms`, Triton = `1.97x` of Lib):**
  * *What & why:* **NVIDIA cuBLAS** double-buffered outer-product `cublasDgemm((n_A(k)·22) × 22 @ 22 × (n_B(k)·22))` overlapped across two CUDA streams with race-free scatter-add into `C` (timed-only; upgraded from Round 1's `1192.6 ms` tiny-block `cublasDgemmBatched`).
  * *Why it makes sense (and why Triton wins `1.97x`):* CUDA 12/13 removed legacy `bsrgemm2` and `cusparseSpMM` BSR only supports `BSR × Dense` (`6×` extra FLOPs), so outer-product `cublasDgemm` is the strongest pure-cuBLAS zero-waste-FLOP baseline. Yet it must write `20 GB` of intermediate `P_k`, read `20 GB` back, and do `40 GB` of strided unaligned `C` RMWs (`47×` more output traffic than our output-stationary Triton kernel)—empirically reproducing why CP2K built its own JIT small-matrix library (`libsmm_acc`).

### 12. `spgemm_hash` (`sparse_linear_algebra`, INT64, boolean CSR $262\text{k} \times 262\text{k}$, `nnz_A=3.67M`, `nnz_B=4.19M`)
* **Algorithmic Changes (NumPy/Numba → GPU Triton):**
  * *NumPy/Numba:* Sequential 5-phase `nsparse`/`cuBool` transcription (row bound → histogram binning → per-row scalar open-addressing hash count → exclusive scan → re-bin + hash fill + scalar bitonic sort).
  * *GPU Triton (`344.7 ms → 42.28 ms`, `223.5x` vs. Numba):* Replaced the baseline's single-row-per-warp scalar hash + quadratic $O(\text{nnz}^2)$ global-memory insertion sort (`338.6 ms` = 92.7% of runtime!) with (1) **`BLOCK_R = 32` vectorized hash accumulation** (`num_warps=1`, 1 disjoint row & `int32` L2 hash table per warp lane — `32×` lane utilization, 100% race-free without `atomicCAS`), (2) pure-Triton 2-pass `tl.cumsum` scan, and (3) **decoupled exact power-of-2 bin-specialized `int32` `tl.sort`** (`4.9 ms`, `80.2%` DRAM roof), cutting instructions/IntOp `27×` (`2513 → 92.4`).
* **Library Reference (`spgemm_hash_lib.py`, `32.92 ms`, Triton = `0.78x` of Lib):**
  * *What & why:* **Direct NVIDIA cuSPARSE** `cusparseSpGEMM` (`workEstimation` + `compute` + `copy`, `CUSPARSE_INDEX_32I`, timed-only, with `~0.5 ms` `i64↔i32` cast and cached dummy `fp32` ones).
  * *Why it makes sense:* Standard readily available CUDA 13 CSR SpGEMM library (caveat: computes dummy `fp32` values in addition to boolean structure; exact boolean-only upstream library is `cuBool`, built from source). Being within `28%` (`0.78x`) of closed-source cuSPARSE without `__shared__` `atomicCAS` confirms pure-Triton optimality.

---

## Run Commands (Single Interactive GPU Session)

Run from the repository root (`cd ~/HPCAgent-Bench`). Because the student cluster allows **1 active GPU job at a time**, start **one** interactive `srun` session and invoke the scripts directly inside it (do **not** call `sbatch` from inside the interactive session).

### 1. Start Interactive GPU Session & Set Up Environment
*(One-time on the login node before `srun`, pre-cache `sptrsv_level`'s SuiteSparse matrices in case GPU compute nodes lack outbound internet: `UV_PROJECT_ENVIRONMENT=.venv-x86 uv run python -c 'from hpcagent_bench.support.helpers.sparse.generators import fetch_suitesparse; [fetch_suitesparse(m) for m in ("Schmid/thermal1","Um/offshore","Schmid/thermal2","Oberwolfach/boneS10")]'`)*
```bash
srun --gpus 5060ti:1 --pty -A dphpc -t 120 bash --login
cd ~/HPCAgent-Bench
source node_setup.sh
export HPCAGENT_BENCH_JUDGE_CPU_SLOTS_PER_NODE=1
```

### 2. Run Triton Evaluation (Produces Validated `median_ms` DB)
Using `-d fp32-if-allowed` matches `profile_roofline.sh`'s default precision policy (`float64` for `dbcsr` and `sptrsv_level`, `float32` for the remaining 10 kernels) and writes `results/triton_XL_fp32-if-allowed.db`:
```bash
./triton_eval.sh --file my_kernels.txt -p XL -r 10 -d fp32-if-allowed
```

### 3. Run Roofline Profiling & Plotting (Using Evaluation Timings)
```bash
CANON_DB=results/triton_XL_fp32-if-allowed.db \
    ./rooflining/profile_roofline.sh rooflining/benchmarks_my_kernels.txt |& tee roofline_eval.log
```

### 4. Run Specialized GPU Library Comparison (`*_lib.py`, Same Timing/Validation Protocol)
```bash
# Live back-to-back comparison (rebuilds libcuda_refs.so with restored 64x64 DPX kernel):
./lib_compare_eval.sh --rebuild --run-triton -p XL -r 10 -d fp32-if-allowed |& tee lib_compare_eval.log
```
Outputs: `results/lib_compare_XL_fp32-if-allowed.{csv,json}` and `results/plots/lib_compare_XL_fp32-if-allowed.{pdf,png}`.

### 5. Release the GPU Allocation Immediately After Completion
```bash
exit
```

---

## Numba Baseline on Euler & Database Merging

The Numba CPU baseline only needs to be measured **once** on Euler (at the exact same `-p XL` and `-d fp32-if-allowed` settings) and can then be reused across all Triton optimization iterations.

### 1. One-Time Setup on Euler (Skip if `~/hpcagent-bench` Already Exists)
```bash
ssh euler-cluster
module load stack/2024-06 gcc/12.2.0 python/3.12.8
python -m venv ~/hpcagent-bench
source ~/hpcagent-bench/bin/activate
pip install --upgrade pip
pip install "hpcagent-bench==1.0.5"
mkdir -p ~/numba_eval/kernels_eval
exit
```

### 2. Copy `numba_eval.sh` and `kernels_eval/my_kernels.txt` to Euler
```bash
scp numba_eval.sh euler-cluster:~/numba_eval/
scp kernels_eval/my_kernels.txt euler-cluster:~/numba_eval/kernels_eval/
```

### 3. Pre-Cache `sptrsv_level` Matrix & Submit Numba Batch Job on Euler
```bash
ssh euler-cluster
source ~/hpcagent-bench/bin/activate
python -c '
from hpcagent_bench.support.helpers.sparse.generators import fetch_suitesparse
for m in ("Schmid/thermal1", "Um/offshore", "Schmid/thermal2", "Oberwolfach/boneS10"):
    print("Cached:", fetch_suitesparse(m))
'

cd ~/numba_eval
chmod +x numba_eval.sh
sbatch numba_eval.sh --file my_kernels.txt -p XL -r 1 -t 1800 -d fp32-if-allowed
```

### 4. Copy Numba DB to Student Cluster, Merge, & Plot Speedups
```bash
# On local machine:
scp -3 euler-cluster:~/numba_eval/results/numba_XL_fp32-if-allowed.db \
       student-cluster:~/HPCAgent-Bench/results/
```

```bash
# On student-cluster login node:
cd ~/HPCAgent-Bench
source node_setup.sh

./data.sh merge --force results/merged_XL_fp32-if-allowed.db \
    results/triton_XL_fp32-if-allowed.db \
    results/numba_XL_fp32-if-allowed.db

./data.sh info results/merged_XL_fp32-if-allowed.db

uv run hpcagent-bench plot kernel-speedups \
    --canon-db results/merged_XL_fp32-if-allowed.db \
    --canon-columns triton \
    --baseline numba \
    --tag-file ./kernels_eval/my_kernels.txt \
    --out results/plots/my_kernels_speedups_XL_fp32-if-allowed.pdf
```

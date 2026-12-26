# High-Level GPU/Triton Kernel Algorithms & Worked Examples

A concise reference explaining the algorithm used in each of our 12 optimized Triton kernels—with what problem it solves, a one-sentence intuition, a high-level walkthrough, a small worked example, and a one-sentence explanation of why it suits a GPU / Triton implementation.

* **GPU & Triton Primer:** [0. GPU Processing Units, Memory Hierarchy & Triton Access](#0-gpu-processing-units-memory-hierarchy--triton-access)
* **Dense Linear Algebra:** [1. `gaussian`](#1-gaussian-dense_linear_algebra) · [2. `reduce_2d`](#2-reduce_2d-dense_linear_algebra) · [3. `seissol_batched_gemm`](#3-seissol_batched_gemm-dense_linear_algebra)
* **Dynamic Programming:** [4. `smith_waterman`](#4-smith_waterman-dynamic_programming) · [5. `needleman_wunsch`](#5-needleman_wunsch-dynamic_programming)
* **Graph Traversal:** [6. `pagerank`](#6-pagerank-graph_traversal) · [7. `bellman_ford`](#7-bellman_ford-graph_traversal) · [8. `bfs`](#8-bfs-graph_traversal) · [9. `triangle_count`](#9-triangle_count-graph_traversal)
* **Sparse Linear Algebra:** [10. `sptrsv_level`](#10-sptrsv_level-sparse_linear_algebra) · [11. `dbcsr`](#11-dbcsr-sparse_linear_algebra) · [12. `spgemm_hash`](#12-spgemm_hash-sparse_linear_algebra)

*(See [`triton_optimization_taxonomy.md`](triton_optimization_taxonomy.md) for the full 3-axis Triton optimization taxonomy, literature-backed classification rules, and verified bibliography, [`adrian_my_optimization_state.md`](adrian_my_optimization_state.md) for current performance/roofline comparisons, and [`adrian_my_optimizations.md`](adrian_my_optimizations.md) for the full iteration log.)*

---

## Taxonomy & Optimization Summary (12 Kernels)

Orthogonal 3-axis classification (**Axis 1:** Suitability Tier / `WA-Setup`; **Axis 2:** Transform Families `{Algo, Dataflow, Sched, Layout, Arith/Prec}`; **Axis 3:** Missing Triton Abstraction `{SMEM, Warp/ISA, Sync, Launch}` — rules & sources in [`triton_optimization_taxonomy.md`](triton_optimization_taxonomy.md)). Custom CUDA baselines are excluded from the main library column; `bfs` is flagged **`WA-Setup`** (`99.86%` skipped $\to$ `51.6 µs` GPU).

| Kernel | Axis 1: Tier | Axis 2: Transforms | Axis 3: Ceiling | Key Optimization & True Lib / Roofline | Concrete Paper(s) |
| :--- | :---: | :--- | :---: | :--- | :--- |
| `reduce_2d` | **Tier 1** | `Dataflow` | — | Coalesced 2D row reduction (`96.6%` Emp, `0.96×` CUB) | Harris '07; Ryoo '08 |
| `pagerank` | **Tier 1** | `Dataflow` | — | Fused 2D GEMV + pure-Triton norm (`96.1%` Emp, `0.99×` cuBLAS) | Bell & Garland '08/'09 |
| `seissol_batched_gemm` | **Tier 1** | `Layout`, `Dataflow` | — | Flattened tall-skinny fused GEMM (`90.0%` Emp, **`1.65×` cuBLASLt**) | Dorozhinskii '21; Yang '20 |
| `bellman_ford` | **Tier 2** | `Algo`, `Dataflow` | — | Active-frontier row compaction (`3.18×` vs. base, `96.5%` Emp) | Busato '16; Merrill '12 |
| `dbcsr` | **Tier 2** | `Layout`, `Dataflow`, `Algo` | — | BCSR×BCSC output-stationary + 1D `TILE_E=512` (`98.9%` Alg, **`2.32×` cuBLAS**) | Sivkov '19; Yang '20 |
| `gaussian` | **Tier 2** | `Algo`, `Dataflow`, `Sched` | *(minor `SMEM`)* | Blocked LU `NB=128` + `32×32` in-reg `TRTRI` (`81.1×` vs. base, `0.80×` cuSOLVER) | Volkov & Demmel '08; Tomov '10 |
| `spgemm_hash` | **Tier 3** | `Layout`, `Sched`, `Arith/Prec` | **`SMEM`** | 32-row/warp L2 hash + binned `int32` `tl.sort` (`8.5×` vs. base, `0.78×` cuSPARSE) | Nagasaka '17 (`nsparse`) |
| `sptrsv_level` | **Tier 3** | `Sched`, `Dataflow` | **`Sync`** | Persistent `grid_sync` + `.cg` loads (`16.0×` vs. base, `0.58×` cuSPARSE) | Naumov '11; Liu '16 |
| `smith_waterman` | **Tier 3** | `Algo`, `Sched`, `Dataflow` | **`SMEM`, `Warp/ISA`** | Persistent `64×64` wavefront + coalesced L1 `ad_buf` (`100.7×` vs. base, `18.3%` Emp) | Che '09; Schmidt '24; Gupta '12 |
| `needleman_wunsch` | **Tier 3** | `Algo`, `Sched`, `Dataflow` | **`SMEM`, `Warp/ISA`** | Same persistent `64×64` wavefront + L1 `ad_buf` (`127.8×` vs. base, `20.6%` Emp) | Che '09; Schmidt '24; Gupta '12 |
| `triangle_count` | **Tier 3** | `Algo`, `Arith/Prec`, `Sched` | **`SMEM`, `Warp/ISA`** | Vectorized `int32` binary search + range skip (`14.1×` vs. base, `65.1%` Emp INT) | Hu '18 (`TriCore`) |
| `bfs` | **`WA-Setup`** | `Algo`, `Sched` | **`Launch`** | Persistent bottom-up early exit (`132.7×` vs. base, `51.6 µs` GPU = 87% launch) | Beamer '12; Merrill '12; Gupta '12 |

---

## 0. GPU Processing Units, Memory Hierarchy & Triton Access

Reference hardware: **NVIDIA GeForce RTX 5060 Ti** (Blackwell CC 12.0 — `36 SMs`, `32 MB L2`, `16 GB GDDR7` at `~440 GB/s`, `23.3 TFLOP/s` FP32, `~363 GFLOP/s` FP64).

### Execution Hierarchy (Processing Units)

| Hardware / Logical Unit | Scope & Role | Triton Control |
| :--- | :--- | :--- |
| **GPU / Grid** | All `36 SMs` running a grid of independent thread blocks (CTAs). | **Direct:** `grid=(...)` launch dimensions; cooperative `grid_sync` via PTX helper. |
| **SM (Streaming Multiprocessor)** | Independent processor hosting 1+ CTAs, with its own register file, L1/`__shared__` SRAM, and warp schedulers. | **Indirect:** controlled via grid size, `num_warps`, and register/tile size. |
| **CTA / Thread Block** | One Triton program instance (`tl.program_id`), made of `num_warps × 32` threads on a single SM. | **Direct (primary abstraction):** you write CTA-level tile code, not per-thread code. |
| **Warp (`32` threads, SIMT)** | Lockstep execution unit executing one instruction across 32 lanes simultaneously. | **Indirect:** `num_warps` sets warps/CTA; no direct per-lane/warp intrinsics. |
| **FP32 / INT32 Cores** | Standard 32-bit float and integer ALU pipelines (INT64 is emulated at half rate). | **Direct:** standard arithmetic, `tl.dot(..., input_precision="ieee")`. |
| **FP64 Cores** | 64-bit double-precision units (`1/64` of FP32 throughput on consumer GPUs). | **Direct:** FP64 arithmetic / outer-product DFMA (`dbcsr`, `sptrsv_level`). |
| **Tensor Cores** | Matrix-multiply hardware for FP16/BF16/TF32 (not used when strict IEEE FP32/FP64 is required). | **Direct:** via `tl.dot` (when TF32/FP16 is allowed). |
| **DPX Units (Blackwell)** | Single-cycle 3-way integer `min`/`max` instructions (`__vimax3_s32`) for dynamic programming. | **Not accessible** in core Triton. |

### Memory Hierarchy (Fastest → Slowest)

| Memory Level | Scope | Size & Latency (RTX 5060 Ti) | Key Behavior | Triton Access |
| :--- | :--- | :--- | :--- | :--- |
| **Registers** | Private to 1 thread | `255 × 32-bit` regs/thread (`~1 cycle`) | Fastest storage; exceeding 255 regs **spills** to slow local memory (L1/L2/DRAM). | **Implicit:** holds tile variables & accumulators (compiler-allocated). |
| **Shared Memory (`__shared__`)** | Shared inside **1 CTA** (1 SM) | `~100 KB/SM` (`~20–30 cycles`) | Deterministic on-chip SRAM; **zero** traffic leaves the SM; cannot communicate across CTAs. | **Compiler-only:** used internally by `tl.dot`/`tl.trans`; **no user-addressable `__shared__` arrays or shared `atomicCAS`**. |
| **L1 Cache** | Private to **1 SM** | Shares SRAM pool with `__shared__` | Hardware-managed cache for global loads; **global stores write through to L2**. | **Indirect:** via global `tl.load`/`tl.store` + cache modifiers (`.ca`, `.cg`, `.cs`). |
| **L2 Cache** | Shared across **all 36 SMs** | `32 MB` (`~200 cycles`) | Cross-CTA coherence point; accessed via `.cg` loads and global atomics. | **Direct (via global pointers):** `.cg` loads, tile swizzling (`GROUP_M`), global atomics. |
| **Global Memory (GDDR7 DRAM)** | Shared across **all 36 SMs** | `16 GB`, `~440 GB/s` (`~400–600 cycles`) | Must be read/written in coalesced `32 B`/`128 B` bursts; half-duplex read/write bus. | **Direct:** `tl.load`, `tl.store`, `tl.atomic_*`. |

### Summary: What Triton Can vs. Cannot Access

* **What Triton excels at (accessible):** CTA-level 1D/2D tiled loads/stores, register-resident accumulators, kernel fusion, JIT specialization for exact problem sizes (`seissol_batched_gemm`, `dbcsr`), `tl.dot`/`tl.sum`/`tl.cumsum`/`tl.sort`, L2 tile swizzling, `.cg` L2-coherent loads, global atomics, and single-launch persistent cooperative grids (`grid_sync`).
* **What Triton cannot access (the recurring gaps vs. CUDA/libraries):**
  1. **User-managed `__shared__` arrays & shared-memory `atomicCAS`** → affects `gaussian` (diagonal panel), `smith_waterman` / `needleman_wunsch` (`64×64` DP tiles), `triangle_count` (32-sample search cache), and `spgemm_hash` (per-warp hash tables).
  2. **Explicit warp intrinsics (`__shfl_*_sync`, `__ballot_sync`, `__any_sync`)** → affects `smith_waterman`, `needleman_wunsch`, `bfs`, and `triangle_count`.
  3. **Blackwell DPX intrinsics (`__vimax3_s32`)** → affects `smith_waterman` and `needleman_wunsch`.
  4. **Thread/warp-level independent spin-waiting (sync-free scheduling)** — Triton is CTA-synchronous → affects `sptrsv_level` (forces global `grid_sync` barriers).
  5. **Non-power-of-2 tile dimensions** — `tl.arange` requires powers of 2 → forces padding in `seissol_batched_gemm` (`9 → 16`) and `dbcsr` (`484 → 512`).
  6. **C++-speed sub-100 µs kernel launches** — Python/Triton dispatch floor is `~0.34 ms` → dominates `bfs` (`52 µs` GPU work).

---

## Dense Linear Algebra

### 1. `gaussian` (`dense_linear_algebra`)

* **Problem Solved:** Reduces a diagonally dominant linear system $Ax = b$ in place to upper-triangular form ($Ux = b'$) via forward Gaussian elimination without pivoting.
* **Intuition:** Eliminates the matrix in chunks of 128 rows at a time—inverting each small diagonal block so the rest of the strip and remaining matrix can be updated with fast matrix multiplications instead of row-by-row passes.
* **High-Level Algorithm (Right-Looking Blocked LU + Explicit Triangular Inversion):**
  Instead of eliminating one pivot row at a time (`N - 1` sequential passes over the entire matrix), the matrix $A$ and vector $b$ are partitioned into panels of width `NB` (`128` in FP32). Each outer step executes four stages:
  1. **Diagonal panel LU + inversion (`_panel_diag_inv_blocked_fp32_kernel`):** Factorizes the `NB × NB` diagonal block $A_{11} = L_{11} U_{11}$ by splitting it into `32 × 32` in-register sub-blocks with `tl.dot` Schur complements, updates $b_1 \leftarrow L_{11}^{-1} b_1$, and explicitly computes $L_{11}^{-1}$ and $U_{11}^{-1}$.
  2. **Top-panel solve via GEMM (`_panel_trsm_u`):** Computes $U_{12} \leftarrow L_{11}^{-1} A_{12}$ in a single pass using `tl.dot` with in-register source tiles.
  3. **Left-panel solve via GEMM (`_panel_trsm_l`):** Computes multipliers $L_{21} \leftarrow A_{21} U_{11}^{-1}$ via `tl.dot`, zeroes $A_{21}$, and updates $b_2 \leftarrow b_2 - L_{21} b_1$.
  4. **Trailing matrix update (`_trailing_gemm`):** Updates the entire remaining submatrix $A_{22} \leftarrow A_{22} - L_{21} U_{12}$ with an L2-swizzled (`GROUP_M = 8`) Level-3 GEMM.

* **Worked Example ($4 \times 4$ matrix with block size `NB = 2`):**
  $$A = \begin{pmatrix} 4 & 1 & 1 & 0 \\ 2 & 5 & 1 & 1 \\ 1 & 1 & 5 & 1 \\ 0 & 2 & 1 & 4 \end{pmatrix}, \qquad b = \begin{pmatrix} 6 \\ 9 \\ 8 \\ 7 \end{pmatrix}$$
  * **Stage 1 (Diagonal $A_{11}$):** Eliminate row 1 using $m = 2/4 = 0.5$:
    $$U_{11} = \begin{pmatrix} 4 & 1 \\ 0 & 4.5 \end{pmatrix}, \quad b_1 = \begin{pmatrix} 6 \\ 6 \end{pmatrix}, \quad L_{11}^{-1} = \begin{pmatrix} 1 & 0 \\ -0.5 & 1 \end{pmatrix}, \quad U_{11}^{-1} = \begin{pmatrix} 0.25 & -1/18 \\ 0 & 2/9 \end{pmatrix}.$$
  * **Stage 2 (Top panel $U_{12} = L_{11}^{-1} A_{12}$):**
    $$U_{12} = \begin{pmatrix} 1 & 0 \\ -0.5 & 1 \end{pmatrix}\begin{pmatrix} 1 & 0 \\ 1 & 1 \end{pmatrix} = \begin{pmatrix} 1 & 0 \\ 0.5 & 1 \end{pmatrix}.$$
  * **Stage 3 (Left panel $L_{21} = A_{21} U_{11}^{-1}$, zero $A_{21}$, update $b_2$):**
    $$L_{21} = \begin{pmatrix} 1 & 1 \\ 0 & 2 \end{pmatrix} U_{11}^{-1} = \begin{pmatrix} 0.25 & 1/6 \\ 0 & 4/9 \end{pmatrix}, \qquad b_2 \leftarrow \begin{pmatrix} 8 \\ 7 \end{pmatrix} - L_{21}\begin{pmatrix} 6 \\ 6 \end{pmatrix} = \begin{pmatrix} 5.5 \\ 13/3 \end{pmatrix}.$$
  * **Stage 4 (Trailing GEMM $A_{22} \leftarrow A_{22} - L_{21} U_{12}$):**
    $$A_{22} \leftarrow \begin{pmatrix} 5 & 1 \\ 1 & 4 \end{pmatrix} - \begin{pmatrix} 1/3 & 1/6 \\ 2/9 & 4/9 \end{pmatrix} = \begin{pmatrix} 14/3 & 5/6 \\ 7/9 & 32/9 \end{pmatrix}.$$
  * Next step (`k0 = 2`) finishes the final $2 \times 2$ diagonal block $A_{22}$ and $b_2$ directly in Stage 1.

* **Why it suits GPU / Triton:** Blocking collapses `N - 1` memory-bound rank-1 sweeps into `N / NB` coarse steps where over 95% of FLOPs execute as high-throughput, L2-swizzled `tl.dot` matrix multiplications with `NB`-times less DRAM traffic.
* **Taxonomy & Optimization Papers:** **Tier 2** — Transforms: `Algo`, `Dataflow`, `Sched` *(borderline minor `SMEM` diagonal-panel tail; `0.80×` cuSOLVER)*. Refs: Volkov & Demmel (SC '08); Tomov, Dongarra & Baboulin (MAGMA, 2010).

---

### 2. `reduce_2d` (`dense_linear_algebra`)

* **Problem Solved:** Computes the sum of every row in a 2D matrix (`out[i] = sum_j matrix[i, j]`).
* **Intuition:** Assigns each GPU block a group of rows, streams across their columns in contiguous chunks while keeping a running sum in registers, and writes out one total per row.
* **High-Level Algorithm (2D-Tiled Row Reduction):**
  Computes `out[i] = sum_j matrix[i, j]` by assigning each Triton program (CTA) a horizontal strip of `BLOCK_M` rows. Each CTA loops across the `M` columns in coalesced chunks of width `BLOCK_K`, accumulates the `BLOCK_M × BLOCK_K` tile into a register accumulator vector via `tl.sum(tile, axis=1)`, and performs a single coalesced write of `BLOCK_M` results to `out`.

* **Worked Example ($4 \times 6$ matrix with `BLOCK_M = 2, BLOCK_K = 4`):**
  $$\text{matrix} = \begin{pmatrix} 1 & 2 & 3 & 4 & \mid & 5 & 6 \\ 2 & 0 & 1 & 1 & \mid & 3 & 2 \\ \hline 0 & 4 & 2 & 1 & \mid & 1 & 0 \\ 3 & 3 & 0 & 2 & \mid & 4 & 1 \end{pmatrix}$$
  * **CTA 0 (Rows 0–1)** and **CTA 1 (Rows 2–3)** run concurrently on separate SMs:
    * CTA 0 reads columns `0..3` → partial sums `[10, 4]`, then columns `4..5` (masked to `0` past `M=6`) → adds `[11, 5]` → writes `out[0:2] = [21, 9]`.
    * CTA 1 simultaneously reads columns `0..3` → `[7, 8]`, adds columns `4..5` → `[1, 5]` → writes `out[2:4] = [8, 13]`.

* **Why it suits GPU / Triton:** Streaming contiguous `BLOCK_M × BLOCK_K` tiles into register accumulators achieves 100% coalesced unit-stride DRAM reads with zero inter-CTA synchronization or atomics, saturating GDDR7 memory bandwidth.
* **Taxonomy & Optimization Papers:** **Tier 1** — Transforms: `Dataflow` (`96.6%` Emp DRAM roof, `0.96×` CUB). Refs: Harris (NVIDIA '07); Ryoo et al. (PPoPP '08).

---

### 3. `seissol_batched_gemm` (`dense_linear_algebra`)

* **Problem Solved:** Updates a batch of small dense matrices $Q_b \mathrel{+}= I_b \cdot \text{star}$ using a single shared $9 \times 9$ operator matrix `star` (SeisSol ADER-DG seismic wave simulation step).
* **Intuition:** Stacks all batched small matrices into one tall list of 9-element rows, caches the shared 9×9 multiplier once per GPU block, and streams through the rows to multiply and add in a single pass.
* **High-Level Algorithm (Row-Flattened Tall-Skinny Fused GEMM):**
  Computes $Q_b \mathrel{+}= I_b \cdot \text{star}$ across `batch` elements of shape `(84, 9)` sharing the same tiny `(9, 9)` matrix `star`. Because the batched dimension is contiguous in memory, `(batch, 84, 9)` is viewed as one tall-skinny `(batch * 84, 9)` matrix. Each CTA owns `BLOCK_M` rows, loads the entire `9 × 9` (`324 B`) `star` matrix **once** into registers/L1, streams its `BLOCK_M × 9` slice of `I`, multiplies via `tl.dot` (padded to `16 × 16` in FP32, or exact DFMA outer-product in FP64), and fuses the `Q += prod` accumulation in one pass.

* **Worked Example (`batch = 2`, `nb = 2`, tiny $2 \times 2$ `star`, `BLOCK_M = 2`):**
  $$\text{star} = \begin{pmatrix} 2 & 0 \\ 1 & 3 \end{pmatrix}, \quad I_{\text{flat}} = \begin{pmatrix} 1 & 2 \\ 0 & 1 \\ \hline 3 & 1 \\ 2 & 0 \end{pmatrix}, \quad Q_{\text{flat}} = \begin{pmatrix} 1 & 1 \\ 0 & 2 \\ \hline 1 & 0 \\ 0 & 1 \end{pmatrix}$$
  * **CTA 0 (rows 0–1)** loads `star` once, computes $\begin{pmatrix}1&2\\0&1\end{pmatrix}\text{star} = \begin{pmatrix}4&6\\1&3\end{pmatrix}$, and fuses `Q[0:2] += prod` → $\begin{pmatrix}5&7\\1&5\end{pmatrix}$.
  * **CTA 1 (rows 2–3)** concurrently computes $\begin{pmatrix}3&1\\2&0\end{pmatrix}\text{star} = \begin{pmatrix}7&3\\4&0\end{pmatrix}$ and writes `Q[2:4]` → $\begin{pmatrix}8&3\\4&1\end{pmatrix}$.

* **Why it suits GPU / Triton:** Flattening exposes millions of independent rows while Triton JIT-specializes for the tiny non-power-of-2 `9 × 9` inner dimension, keeping `star` resident per CTA and fusing `Q += I @ star` into a single bandwidth-bound pass that beats fixed-tile cuBLASLt.
* **Taxonomy & Optimization Papers:** **Tier 1** — Transforms: `Layout`, `Dataflow` (`90.0%` Emp DRAM roof, **`1.65×` cuBLASLt** via Triton JIT specialization). Refs: Dorozhinskii & Bader (HPC Asia '21, `gemmforge`); Yang et al. (ASPLOS '20, Interstellar).

---

## Dynamic Programming

### 4. `smith_waterman` (`dynamic_programming`)

* **Problem Solved:** Computes the full local sequence-alignment dynamic programming score table $H$ between two sequences (scoring the best-matching local subsequences).
* **Intuition:** Sweeps across the alignment grid in tiled diagonal waves—computing match scores on the fly, keeping only the two previous diagonals in fast scratch memory, and clamping negative scores to zero for local alignment.
* **High-Level Algorithm (Single-Launch Persistent 2D-Tiled Anti-Diagonal Wavefront):**
  Computes the full local sequence-alignment table $H_{i,j} = \max(0,\; H_{i-1,j-1} + s(a_i,b_j),\; H_{i-1,j} + g,\; H_{i,j-1} + g)$ without materializing an $N \times N$ substitution matrix (`s(a_i, b_j)` is evaluated on the fly). The DP grid is partitioned into `TILE × TILE` (`64 × 64`) tiles swept along **tile anti-diagonals** inside one persistent cooperative kernel (`grid_sync` between tile waves). Inside each tile, all cells along local anti-diagonal `d = r + c` are independent and computed in parallel as a 1D vector, reading `d - 1` and `d - 2` from a unified L1-resident scratch buffer `ad_buf[(r + c) * S + r]` before writing completed rows back to `H` in coalesced row-major strips.

* **Worked Example (`a = "ACG"`, `b = "AGG"`, match `+2`, mismatch `-1`, gap `-1`):**
  Border row 0 and col 0 are initialized to `0`. Cells are filled wave-by-wave along anti-diagonals $d = i + j$:
  ```text
        -   A   G   G
    - [ 0,  0,  0,  0 ]     d=2: (1,1)=2
    A [ 0,  2,  1,  0 ]     d=3: (1,2)=1, (2,1)=1          <- parallel!
    C [ 0,  1,  1,  0 ]     d=4: (1,3)=0, (2,2)=1, (3,1)=0 <- parallel!
    G [ 0,  0,  3,  3 ]     d=5: (2,3)=0, (3,2)=3          <- parallel!
                            d=6: (3,3)=3
  ```
  Each wave `d` only reads the two contiguous rows `ad_buf[d - 1]` and `ad_buf[d - 2]`, writes `ad_buf[d]` in one unit-stride store, and flushes completed tiles to `H` in coalesced row chunks.

* **Why it suits GPU / Triton:** Transforming row-major dependencies into 2D-tiled anti-diagonal wavefronts exposes massive parallel work across tiles and vector lanes inside a single cooperative launch while keeping active diagonals L1-resident and global writes coalesced.
* **Taxonomy & Optimization Papers:** **Tier 3** — Transforms: `Algo`, `Sched`, `Dataflow` $\to$ Ceilings: **`SMEM`, `Warp/ISA`** (`100.7×` vs. base, `18.3%` Emp INT; CUDA+DPX probe `0.42×`). Refs: Che et al. (IISWC '09, Rodinia `nw`); Schmidt et al. (BMC Bioinf. '24, `CUDASW++4.0`); Gupta et al. (InPar '12); Xiao & Feng (IPDPS '10).

---

### 5. `needleman_wunsch` (`dynamic_programming`)

* **Problem Solved:** Computes the full global sequence-alignment dynamic programming score table $H$ between two sequences (aligning both sequences end-to-end).
* **Intuition:** Sweeps across the alignment grid in the same tiled diagonal waves as `smith_waterman`, but starts from gap-penalized borders and keeps negative scores to align both sequences end-to-end.
* **High-Level Algorithm (Single-Launch Persistent 2D-Tiled Anti-Diagonal Wavefront):**
  Computes the full global sequence-alignment table $H_{i,j} = \max(H_{i-1,j-1} + s(a_i,b_j),\; H_{i-1,j} + g,\; H_{i,j-1} + g)$ with gap-penalty borders $H_{0,j} = j \cdot g$ and $H_{i,0} = i \cdot g$. Uses the exact same on-the-fly substitution, single-launch persistent cooperative `TILE = 64` tile-wavefront (`grid_sync`), unified L1-resident `ad_buf` anti-diagonal staging, and coalesced row-strip writeback as `smith_waterman`, omitting only the `max(0, ·)` local clamp.

* **Worked Example (`a = "ACG"`, `b = "ATG"`, match `+2`, mismatch `-1`, gap `-2`):**
  Borders are initialized to $0, -2, -4, -6$; anti-diagonals $d = i + j$ advance in parallel (note negative scores are preserved):
  ```text
        -    A    T    G
    - [  0,  -2,  -4,  -6 ]   d=2: (1,1)=2
    A [ -2,   2,   0,  -2 ]   d=3: (1,2)=0,  (2,1)=0             <- parallel!
    C [ -4,   0,   1,  -1 ]   d=4: (1,3)=-2, (2,2)=1, (3,1)=-2   <- parallel!
    G [ -6,  -2,  -1,   3 ]   d=5: (2,3)=-1, (3,2)=-1            <- parallel!
                              d=6: (3,3)=3
  ```

* **Why it suits GPU / Triton:** The 2D-tiled cooperative wavefront turns a strictly sequential $O(N^2)$ recurrence into one kernel launch of coalesced vectorized anti-diagonal updates with near-minimal DRAM traffic (`1.15×` writeback floor).
* **Taxonomy & Optimization Papers:** **Tier 3** — Transforms: `Algo`, `Sched`, `Dataflow` $\to$ Ceilings: **`SMEM`, `Warp/ISA`** (`127.8×` vs. base, `20.6%` Emp INT; CUDA+DPX probe `0.47×`). Refs: Che et al. (IISWC '09, Rodinia `nw`); Schmidt et al. (BMC Bioinf. '24); Gupta et al. (InPar '12).

---

## Graph Traversal

### 6. `pagerank` (`graph_traversal`)

* **Problem Solved:** Computes node importance scores on a directed graph via 100 iterations of dense damped PageRank power iteration.
* **Intuition:** Repeatedly streams the transition matrix row by row against the cached rank vector to compute each page's damped score and partial sum, then rescales all scores so they sum to one.
* **High-Level Algorithm (100% Pure-Triton Fused 2D-Tiled GEMV + L1 Normalization):**
  Runs 100 dense power iterations $\text{rank}^{(t+1)} = \frac{\tau + d \cdot (T \cdot \text{rank}^{(t)})}{\|\cdot\|_1}$ using two pure-Triton kernels per iteration:
  1. **Fused GEMV + partial sum (`_pagerank_gemv_kernel`):** Each CTA owns `BLOCK_M` rows of transition matrix `T`, streams `BLOCK_K` columns while keeping the small `rank` vector hot in L1/L2, fuses `teleport + damping * acc`, writes `new_rank`, and outputs one scalar partial sum per CTA.
  2. **Pure-Triton normalize (`_pagerank_norm_kernel`):** Reduces the tiny CTA partial-sum array in registers and scales `new_rank` in place without host synchronization.

* **Worked Example (4-node graph, damping $d = 0.85$, teleport $\tau = 0.15/4 = 0.0375$, `BLOCK_M = 2`):**
  With `rank = [0.25, 0.25, 0.25, 0.25]` and column-stochastic matrix $T$:
  $$T = \begin{pmatrix} 0 & 0 & 1 & 0 \\ 0.5 & 0 & 0 & 0 \\ \hline 0.5 & 1 & 0 & 1 \\ 0 & 0 & 0 & 0 \end{pmatrix}$$
  * **CTA 0 (rows 0–1)** computes `dot = [0.25, 0.125]` → `new[0:2] = [0.2500, 0.14375]`, writes `partial[0] = 0.39375`.
  * **CTA 1 (rows 2–3)** computes `dot = [0.625, 0.0]` → `new[2:4] = [0.56875, 0.0375]`, writes `partial[1] = 0.60625`.
  * **Norm kernel** sums `partial` (`1.000`) and divides `new` in place, then swaps buffers for the next sweep.

* **Why it suits GPU / Triton:** Streaming contiguous rows of `T` against an L1/L2-cached `rank` vector with a fused damping/teleport/partial-sum epilogue eliminates extra memory passes and saturates DRAM bandwidth at `96%` of hardware peak.
* **Taxonomy & Optimization Papers:** **Tier 1** — Transforms: `Dataflow` (`96.1%` Emp DRAM roof, `0.99×` cuBLAS+CUB; future `Layout` CSR option on 15%-dense input). Refs: Bell & Garland (NVR-2008-004 / SC '09).

---

### 7. `bellman_ford` (`graph_traversal`)

* **Problem Solved:** Finds the shortest-path distances from a single source vertex to all other vertices in a weighted graph given as a dense adjacency matrix.
* **Intuition:** Tracks only the nodes whose shortest distance just improved and streams only their rows of the weight matrix to relax outgoing edges until no distances change.
* **High-Level Algorithm (Active-Frontier Dense Min-Plus Relaxation):**
  Finds shortest-path distances from `source` on a dense $N \times N$ weight matrix without scanning all $N$ rows every iteration or allocating an $N \times N$ temporary array. Between sweeps, only vertices whose distance strictly improved are compacted into `active_u`. In each sweep, CTAs tile `(active_u, all_destinations)` into `BLOCK_M × BLOCK_N` tiles, streaming only the active rows of `graph` in coalesced chunks to compute `new_dist[v] = min(dist[v], min_{u in active} (dist[u] + graph[u, v]))`, stopping when `active_u` is empty.

* **Worked Example (4-node dense graph, `source = 0`):**
  $$\text{graph} = \begin{pmatrix} 0 & 4 & 10 & \infty \\ \infty & 0 & 2 & 7 \\ \infty & \infty & 0 & 1 \\ \infty & \infty & \infty & 0 \end{pmatrix}, \qquad \text{dist}^{(0)} = [0, \infty, \infty, \infty], \quad \text{active} = [0]$$
  * **Sweep 1 (reads only Row 0):** `dist = [0, 4, 10, ∞]` → vertices `1, 2` improved → `active = [1, 2]`.
  * **Sweep 2 (reads only Rows 1, 2):** col 2 improves `10 → min(10, 4+2) = 6`, col 3 improves `∞ → 11` → `dist = [0, 4, 6, 11]`, `active = [2, 3]`.
  * **Sweep 3 (reads only Rows 2, 3):** col 3 improves `11 → min(11, 6+1) = 7` → `dist = [0, 4, 6, 7]`, `active = [3]`.
  * **Sweep 4 (reads only Row 3):** no improvement → `active = []` → converged (rows 0 and 1 were skipped on sweeps 3–4).

* **Why it suits GPU / Triton:** Restricting coalesced 2D-tiled row reads exclusively to active frontier vertices avoids redundant matrix sweeps and temporary allocations while keeping active row reads at `96.5%` of peak DRAM bandwidth.
* **Taxonomy & Optimization Papers:** **Tier 2** — Transforms: `Algo`, `Dataflow` (`3.18×` vs. base, `96.5%` Emp / `75.7%` Alg DRAM floor). Refs: Busato & Bombieri (IEEE TPDS '16); Merrill et al. (PPoPP '12).

---

### 8. `bfs` (`graph_traversal`)

* **Problem Solved:** Computes the minimum hop count (unweighted shortest-path distance) from a source vertex to all reachable vertices in a graph stored as a dense adjacency matrix.
* **Intuition:** Runs all BFS levels in one GPU launch where groups of unvisited nodes scan active frontier rows and stop as soon as every node in the group finds a single visited neighbor.
* **High-Level Algorithm (Single-Launch Persistent Cooperative Bottom-Up Early-Exit BFS):**
  Computes unweighted shortest-path hop distances on a dense $N \times N$ adjacency matrix inside **one persistent cooperative kernel** (`grid_sync` between levels, ping-pong on-device frontier queues). At each level, CTAs partition destination vertices into tiles of `BLOCK_N` columns:
  1. Tiles where all vertices are already visited are skipped immediately.
  2. For tiles with unvisited vertices, the CTA scans active frontier rows `u` in blocks and checks `graph[u, v] != 0`, **exiting the loop immediately (`tl.min(hit) == 0` becomes false)** as soon as every unvisited vertex in the tile has found a single parent.
  3. Newly discovered vertices are compacted into the next frontier queue via `tl.cumsum` + `tl.atomic_add`, followed by `grid_sync`.

* **Worked Example (6-node graph, `source = 0`, destination tile size `2`):**
  Edges: `0 → {1, 2}`, `1 → {3, 4}`, `2 → {4, 5}`, `3 → {5}`.
  * **Level 0 (`frontier = [0]`):** Tiles `[0,1]`, `[2,3]`, `[4,5]` inspect only Row `0` → vertices `1, 2` get `dist = 1`, compacted into `next_frontier = [1, 2]`, `grid_sync`.
  * **Level 1 (`frontier = [1, 2]`):**
    * Tile `[0, 1]`: both already visited → **skipped** (`0` matrix reads).
    * Tile `[2, 3]`: vertex `2` is already visited; checking `frontier[0] = 1` finds `graph[1, 3] = 1` → vertex `3` gets `dist = 2` → whole tile satisfied → **early-exits without ever reading Row `2`**!
    * Tile `[4, 5]`: Row `1` hits `4`, Row `2` hits `5` → both get `dist = 2`.
  * On dense 15%-edge graphs, almost every tile early-exits after reading only `~7` frontier rows (`0.14%` of the `7.2 GB` matrix), finishing GPU work in `51 µs`.

* **Why it suits GPU / Triton:** Combining a single persistent cooperative launch with tile-level bottom-up early exit eliminates per-level launch loops and skips over 99.8% of the dense adjacency matrix in parallel across SMs.
* **Taxonomy & Optimization Papers:** **`WA-Setup` (Work-Avoidant / Setup-Limited)** — Transforms: `Algo`, `Sched` $\to$ Ceiling: **`Launch`** (`132.7×` vs. base, `51.6 µs` GPU = 87% Python launch floor). Refs: Beamer, Asanović & Patterson (SC '12); Merrill et al. (PPoPP '12); Gupta et al. (InPar '12).

---

### 9. `triangle_count` (`graph_traversal`)

* **Problem Solved:** Counts the total number of triangles (3-cliques) in a graph represented as a directed CSR adjacency list.
* **Intuition:** Assigns edges to GPU warps and has all 32 threads simultaneously binary-search the shorter neighbor list inside the longer one to count common neighbors (triangles).
* **High-Level Algorithm (Edge-Parallel Warp-Vectorized `int32` Binary Search):**
  Counts triangles in a directed CSR DAG by intersecting the sorted neighbor lists $N(u)$ and $N(v)$ for every edge $e = (u, v)$. Each single-warp CTA (`num_warps = 1`, `BLOCK_U = 32`) loops over edges in a grid-stride fashion:
  1. Picks the shorter list $S$ and longer list $L$, immediately skipping the edge if their sorted intervals are disjoint ($S_{\max} < L_{\min}$ or $L_{\max} < S_{\min}$).
  2. Loads `32` keys from $S$ at once (1 key per warp lane) in `int32` and runs a vectorized binary search of all 32 lanes simultaneously into $L$, breaking early once a tile's minimum key exceeds $L_{\max}$.
  3. Accumulates hits in a CTA-local scalar and executes at most **one** `tl.atomic_add` per CTA at the end.

* **Worked Example (5-vertex directed DAG CSR):**
  Neighbor lists: `0: [1, 2, 3]`, `1: [2, 3, 4]`, `2: [3, 4]`, `3: [4]`, `4: []`.
  * **Edge `(0, 1)`:** $S = N(0) = [1, 2, 3]$, $L = N(1) = [2, 3, 4]$. Ranges `[1..3]` and `[2..4]` overlap.
  * Three warp lanes take keys `1`, `2`, `3` concurrently and binary-search `[2, 3, 4]`:
    * Lane 0 (`1`) → miss (`0`); Lane 1 (`2`) → hit (`1`); Lane 2 (`3`) → hit (`1`) → **`2` triangles** `(0,1,2)` and `(0,1,3)`.
  * Repeating across all edges in parallel yields `2 + 1 + 0 + 2 + 1 + 1 = 7` total triangles.

* **Why it suits GPU / Triton:** Mapping one lookup key per warp lane in `int32` across thousands of independent edges keeps all 32 SIMD lanes busy with minimal global atomics, pushing the GPU to `65%` of its peak integer instruction issue rate.
* **Taxonomy & Optimization Papers:** **Tier 3** — Transforms: `Algo`, `Arith/Prec`, `Sched` $\to$ Ceilings: **`SMEM`, `Warp/ISA`** (`14.1×` vs. base, `65.1%` Emp INT / `1.57%` Alg). Refs: Hu, Liu & Huang (SC '18, `TriCore`).

---

## Sparse Linear Algebra

### 10. `sptrsv_level` (`sparse_linear_algebra`)

* **Problem Solved:** Solves a sparse lower-triangular linear system $Lx = b$ for $x$ using a precomputed dependency-level schedule.
* **Intuition:** Keeps the GPU alive in one launch and marches through pre-grouped independent rows level by level—solving all rows in a level in parallel, syncing through L2 cache, and advancing to the next level.
* **High-Level Algorithm (Single-Launch Persistent Cooperative Level-Scheduled Solver):**
  Solves lower-triangular $L x = b$ where precomputed dependency levels (`level_ptr`, `perm`) group independent rows that can be solved simultaneously. Instead of launching one kernel per level from Python (`2,367` launches), **all levels execute inside one persistent cooperative kernel** (`grid = 2 * num_sms`):
  1. For each level `lvl`, CTAs claim chunks of `BLOCK_R` rows from `perm[start:end]` in a grid-stride loop.
  2. Each CTA streams the row's CSR nonzeros in `BLOCK_K` tiles, loading previously computed `x[col]` values with L2-coherent `.cg` cache modifiers, subtracting `L_val * x[col]` from `b[row]`, and dividing by the diagonal entry `L[row, row]`.
  3. A global `grid_sync()` makes all `x` writes from level `lvl` visible in L2 before level `lvl + 1` starts.

* **Worked Example ($5 \times 5$ lower-triangular $L$ with 3 levels, `b = [4, 8, 6, 9, 5]`):**
  Nonzeros: Row 0 (`2x₀ = 4`), Row 1 (`4x₁ = 8`), Row 2 (`1x₀ + 2x₂ = 6`), Row 3 (`2x₁ + 5x₃ = 9`), Row 4 (`1x₂ + 1x₃ + 2x₄ = 5`).
  Schedule: `perm = [0, 1 | 2, 3 | 4]`, `level_ptr = [0, 2, 4, 5]`.
  * **Level 0 (parallel):** `x[0] = 4 / 2 = 2`, `x[1] = 8 / 4 = 2` → `grid_sync`.
  * **Level 1 (parallel, `.cg` reads of `x`):** `x[2] = (6 - 1·2) / 2 = 2`, `x[3] = (9 - 2·2) / 5 = 1` → `grid_sync`.
  * **Level 2:** `x[4] = (5 - 1·2 - 1·1) / 2 = 1` → solution `x = [2, 2, 2, 1, 1]`.

* **Why it suits GPU / Triton:** Fusing thousands of tiny level launches into a single persistent cooperative grid with `.cg` L2-coherent loads eliminates host launch overhead (`1.03×` launch ratio) and achieves minimal `1.03×` compulsory DRAM traffic.
* **Taxonomy & Optimization Papers:** **Tier 3** — Transforms: `Sched`, `Dataflow` $\to$ Ceiling: **`Sync`** (`16.0×` vs. base, `0.58×` cuSPARSE `SpSV`). Refs: Naumov (NVIDIA NVR-2011-001, 2011); Liu et al. (Euro-Par '16, sync-free contrast); Gupta et al. (InPar '12).

---

### 11. `dbcsr` (`sparse_linear_algebra`)

* **Problem Solved:** Multiplies two block-sparse FP64 matrices $C = A \cdot B$ composed of small dense `bs × bs` blocks into a dense output matrix $C$ (used in quantum chemistry / CP2K).
* **Intuition:** Sorts non-empty blocks so each output block walks a two-pointer merge over matching inner blocks, accumulating all block products in registers before writing the final block to memory once.
* **High-Level Algorithm (BCSR × BCSC Output-Stationary Two-Pointer Merge with 1D Warp-Aligned Tiling):**
  Multiplies two block-sparse FP64 matrices $C = A \cdot B$ of small `bs × bs` (`22 × 22`) blocks into dense output $C$:
  1. **Index sorting (GPU radix sort + pure-Triton prefix scan):** Sorts valid blocks of $A$ by row `i` (BCSR: each row stores sorted column indices `k`) and valid blocks of $B$ by column `j` (BCSC: each column stores sorted row indices `k`).
  2. **Output-stationary two-pointer merge (`_dbcsr_subtile_kernel`):** Launches one CTA per output block $(i, j)$ in L2-swizzled order (`GROUP_M = 8`). Each `bs × bs` (`484`-element) output block is flattened into a single warp-aligned 1D tile (`TILE_E = 512`, `5.8%` padding), keeping all 484 FP64 accumulators in registers while two pointers walk `A`'s row $i$ and `B`'s column $j$ to find matching `k` blocks.
  3. **Exact-`K` DFMA accumulation:** For each matching $(A_{i,k}, B_{k,j})$ pair, an exact `for kk in range(bs)` loop accumulates `acc += a_val * b_val` in registers, writing $C_{i,j}$ to DRAM **once** at the end.

* **Worked Example (Block row $i = 0$ of $A$ × block col $j = 1$ of $B$, `K_b = 3`):**
  * After BCSR/BCSC sorting: row 0 of $A$ has valid blocks at `a_cols = [0, 2]`; col 1 of $B$ has valid blocks at `b_rows = [0, 1, 2]`.
  * CTA `(0, 1)` initializes flattened register accumulator `acc = 0` and runs two-pointer merge (`pA = 0, pB = 0`):
    * `a_cols[0] = 0 == b_rows[0] = 0` → **match!** Accumulate `acc += A_{0,0} @ B_{0,1}` via exact-`K` DFMA; advance both (`pA = 1, pB = 1`).
    * `a_cols[1] = 2 > b_rows[1] = 1` → **skip** `B_{1,1}`; advance `pB = 2`.
    * `a_cols[1] = 2 == b_rows[2] = 2` → **match!** Accumulate `acc += A_{0,2} @ B_{2,1}`; done.
  * Store `C_{0,1} = acc` to DRAM **once**.

* **Why it suits GPU / Triton:** Keeping each output block stationary in registers across all matched `k` blocks eliminates outer-product scatter traffic, while flattening non-power-of-2 `22 × 22` blocks into a 1D `512`-lane tile minimizes SIMT padding to `5.8%` and hits `98.9%` of the GPU's FP64 roofline (`2.32×` faster than cuBLAS).
* **Taxonomy & Optimization Papers:** **Tier 2** — Transforms: `Layout`, `Dataflow`, `Algo` (**`97.0%` Emp / `98.9%` Alg FP64 roof, `2.32×` cuBLAS**). Refs: Sivkov, Lazzaro & Hutter (`arXiv:1910.04796`, `DBCSR`/`LIBCUSMM`); Yang et al. (ASPLOS '20, Interstellar).

---

### 12. `spgemm_hash` (`sparse_linear_algebra`)

* **Problem Solved:** Computes the sorted boolean sparsity pattern (CSR row pointers and column indices, without numeric values) of the sparse matrix product $C = A \cdot B$.
* **Intuition:** Gives each of the 32 threads in a warp its own row and private hash table to deduplicate nonzero column products in two passes (count, then fill), followed by sorting rows in size-matched bins.
* **High-Level Algorithm (Two-Pass 32-Row-Per-Warp Vectorized L2 Hash + Decoupled Binned `tl.sort`):**
  Computes the sorted boolean CSR sparsity pattern of $C = A \cdot B$ in four stages:
  1. **Pass 1 — Vectorized hash count (`_spgemm_count_vec_kernel`):** Each single-warp CTA (`num_warps = 1`, `BLOCK_R = 32`) processes `32` independent rows simultaneously — **1 row per warp lane**, each owning a strictly disjoint `int32` open-addressing hash table in L2 scratch (zero `atomicCAS` needed!). Each lane expands `k in A[i]`, hashes `col in B[k]` via `(col * 107) & mask` with linear probing, and counts distinct output columns `row_nnz[i]`.
  2. **Prefix scan (`_scan_blocks_kernel` + `_scan_add_carry_kernel`):** Pure-Triton 2-pass `tl.cumsum` exclusive scan turns `row_nnz` into `C_indptr`.
  3. **Pass 2 — Vectorized hash fill (`_spgemm_fill_vec_kernel`):** Re-runs the same 32-row-per-warp hashing, writing each newly inserted unique column directly into `C_indices` (unsorted).
  4. **Decoupled binned sorting (`_spgemm_sort_bin_kernel`):** Groups rows by power-of-2 length (`<= 32, 64, 128, 256, 512, 1024+`) and sorts each bin's `C_indices` rows in registers using exact-sized `int32` `tl.sort`.

* **Worked Example (2-row boolean CSR multiply, table size `4`, hash `h(c) = (c * 107) & 3`):**
  * `A`: row 0 = `[0, 2]`, row 1 = `[1, 2]`. `B`: row 0 = `[1, 3]`, row 1 = `[0, 3]`, row 2 = `[1, 2]`.
  * **Pass 1 (Lane 0 = row 0, Lane 1 = row 1 in parallel, disjoint tables):**
    * Lane 0 probes `B[0] = [1, 3]` and `B[2] = [1, 2]` → inserts `1`, `3`, deduplicates second `1`, inserts `2` → `row_nnz[0] = 3`.
    * Lane 1 probes `B[1] = [0, 3]` and `B[2] = [1, 2]` → inserts `0, 3, 1, 2` → `row_nnz[1] = 4`.
  * **Scan:** exclusive prefix sum of `[3, 4]` → `C_indptr = [0, 3, 7]`.
  * **Pass 2 (Fill):** writes deduplicated columns `C_indices[0:3] = [1, 3, 2]` and `C_indices[3:7] = [0, 3, 1, 2]`.
  * **Binned `tl.sort` (bin `<= 4`):** sorts both rows in registers → `C_indices = [1, 2, 3 | 0, 1, 2, 3]`.

* **Why it suits GPU / Triton:** Assigning one independent row and disjoint `int32` hash table to each warp lane unlocks full 32-lane SIMD utilization without shared-memory `atomicCAS`, while decoupling sorting into exact power-of-2 bins lets `tl.sort` run register-resident at `80%` of DRAM bandwidth.
* **Taxonomy & Optimization Papers:** **Tier 3** — Transforms: `Layout`, `Sched`, `Arith/Prec` $\to$ Ceiling: **`SMEM`** (`8.5×` vs. base, `0.78×` cuSPARSE). Refs: Nagasaka, Nukada & Matsuoka (ICPP '17, `nsparse`).



**A warp is smaller than a thread block**; a thread block is made up of one or more warps.

On NVIDIA GPUs, the hierarchy from smallest to largest is:
1. **Thread (lane):** a single scalar execution lane with its own registers.
2. **Warp = 32 threads:** the fundamental hardware scheduling unit. All 32 threads in a warp execute the same instruction in lockstep (**SIMT**) on different data (and if they take different `if/else` branches, that's *warp divergence*).
3. **Thread block (CTA / 1 Triton program):** a group of warps (e.g., in Triton `num_warps=4` → `4 × 32 = 128` threads per block) that run on the **same SM**, share fast **shared memory**, and can synchronize cheaply (`__syncthreads()`).
4. **Grid:** all thread blocks launched by one kernel across all SMs (36 SMs on your RTX 5060 Ti).
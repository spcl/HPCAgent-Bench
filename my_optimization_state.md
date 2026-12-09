# Current Optimization State (`my_optimization_state.md`)

Tracks the current optimization snapshot for the 12 kernels in `kernels_eval/my_kernels.txt` / `rooflining/benchmarks_my_kernels.txt` (detailed derivations, critical roofline audit, and iteration history live in [my_optimizations.md](my_optimizations.md)).

---

## Current Snapshot After Round 1 (`XL`, `fp32-if-allowed`, RTX 5060 Ti vs. Euler Numba)

* **Progress:** Geomean speedup jumped from **5.69x → 50.02x** (median `10.06x → 44.56x`, **10 wins / 0 losses** across the 10 validated kernels in `results/after_optimizing_round_1/results/merged_XL_fp32-if-allowed.db`, `ncu_roofline_10018`). Zero regressions on any working kernel.
* **Status:** **Round 2 code is now implemented & locally verified** (fixing the 2 Round 1 failures `sptrsv_level` and `spgemm_hash` and further accelerating `needleman_wunsch`, `smith_waterman`, `gaussian`, `triangle_count`, and `bfs`). Ready to push/sync and run on the cluster.

### A. Optimal / Near Physical Floor (5 Kernels — Keep As-Is)

| Kernel | Baseline (ms) | Round 1 (ms) | vs. Numba | Emp % Roof | Alg % Roof | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `pagerank` | `493.54` | `492.73` | `22.07x` | `95.7%` | `96.5%` | Untouched — optimal (`419 GB/s`). |
| `reduce_2d` | `5.27` | `5.31` | `5.54x` | `96.7%` | `92.3%` | Untouched — optimal (`424 GB/s`). |
| `seissol_batched_gemm` | `10.68` | `10.71` | `4.46x` | `90.2%` | `87.8%` | Untouched — optimal (`395 GB/s`). |
| `dbcsr` | `891.07` | **`362.89`** | **`48.52x`** | `94.1%` | **`86.2%`** | **Now Optimal!** (`2.46x` faster; `work_amp` `3.08x -> 1.19x`; FP64 SOL is `313 ms`). |
| `bellman_ford` | `34.47` | **`10.98`** | **`45.62x`** | `95.8%` | `299.3%`* | **Near DRAM floor** (`3.14x` faster; `424.7 GB/s` = `96.9%` BW on active sweeps). |

### B. Round 2 Fixes & Further Optimizations (7 Kernels — Ready for Cluster Run)

| Action | Kernel | Baseline (ms) | Round 1 (ms) | R1 vs. Numba | Round 1 Diagnosis | Round 2 Change Implemented |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **Fix** | `sptrsv_level` | `238.65` | *FAIL (`runtime_error`)* | — | `hasattr(dense_tensor, "crow_indices")` is `True` in PyTorch! | Check `is_sparse_csr`/`tocsr` + `int64` CSR casts + `2 * num_sms` persistent cooperative grid. |
| **Fix+Opt** | `spgemm_hash` | `344.69` | `132.32` *(FAIL val)* | — | `num_warps > 1` inter-warp race on `table_base` + `tl.sort(1024)` spilled `643 MB` (`120 ms`). | Strict `num_warps=1` hash (`NUM_BLOCKS=2048`) + decoupled bin-specialized `int32` `tl.sort`. |
| **Opt** | `needleman_wunsch` | `6277.64` | **`81.31`** | **`24.96x`** | `77x` win & `1.09x` DRAM amp (`10.3 ms` floor!), but `1 CTA/SM` + `% 3` + idle warps (`42` inst/iop). | `4 * num_sms` CTAs, `num_warps=1`, 3-offset rotation (no `% 3`), split upper/lower triangles. |
| **Opt** | `smith_waterman` | `5544.54` | **`82.29`** | **`43.51x`** | `67x` win & `1.09x` DRAM amp, same `25.2%` INT roof compute bottleneck. | Same `4 * num_sms` + `num_warps=1` + 3-offset rotation + split triangles. |
| **Opt** | `gaussian` | `2153.26` | **`45.24`** | **`102.46x`** | `47.6x` win, but `NB=64` caps GEMM AI at `16 FLOP/B` (`29.5 ms`) + scalar TRSM (`16.2 ms`). | 2-level blocked LU (`NB=128, SB=32`) + swizzled `128x128` GEMM (halves DRAM traffic). |
| **Opt** | `triangle_count` | `333.52` | **`31.37`** | **`211.28x`** | `10.6x` win, but `215.9B` insts from `int64` search + `num_warps=2..4` idle lanes. | `int32` binary search + `num_warps=1` (`BLOCK_U=32`) + sorted `first_k > s_max` early exit. |
| **Opt** | `bfs` | `52.47` | **`1.35`** | **`3456.18x`** | `38.7x` win (`0.086 ms` GPU!), but `15.7x` host overhead from 6 `torch.nonzero` syncs. | Single-launch persistent cooperative ping-pong BFS (`grid_sync`, zero D2H syncs). |

*\*`bfs` and `bellman_ford` exceed `100%` dense-sweep Alg % Roof because frontier compaction skips inactive rows below the dense $N^2$ model's $B_{\min}$.*

---

## Run Commands (Single Interactive GPU Session)

Run from the repository root (`cd ~/HPCAgent-Bench`). Because the student cluster allows **1 active GPU job at a time**, start **one** interactive `srun` session and invoke both `triton_eval.sh` and `profile_roofline.sh` directly as scripts inside it (do **not** call `sbatch` from inside the interactive session).

### 1. Start Interactive GPU Session & Set Up Environment
*(One-time on the login node before `srun`, pre-cache `sptrsv_level`'s SuiteSparse matrices in case GPU compute nodes lack outbound internet: `UV_PROJECT_ENVIRONMENT=.venv-x86 uv run python -c 'from hpcagent_bench.support.helpers.sparse.generators import fetch_suitesparse; [fetch_suitesparse(m) for m in ("Schmid/thermal1","Um/offshore","Schmid/thermal2","Oberwolfach/boneS10")]'`)*
```bash
srun --gpus 5060ti:1 --pty -A dphpc -t 120 bash --login
cd ~/HPCAgent-Bench
source node_setup.sh
```

### 2. Run Triton Evaluation (Produces Validated `median_ms` DB)
Using `-d fp32-if-allowed` matches `profile_roofline.sh`'s default precision policy (`float64` for `dbcsr` and `sptrsv_level`, `float32` for the remaining 10 kernels) and writes `results/triton_XL_fp32-if-allowed.db`:
```bash
./triton_eval.sh --file my_kernels.txt -p XL -r 10 -d fp32-if-allowed
```

### 3. Run Roofline Profiling & Plotting (Using Evaluation Timings)
Pass `CANON_DB=results/triton_XL_fp32-if-allowed.db` so `plot_roofline.py` uses the evaluation's validated `median_ms` wall times for all algorithmic roofline points (`_alg_fp32`, `_alg_fp64`, `_alg_int`) and launch-overhead ratios:
```bash
CANON_DB=results/triton_XL_fp32-if-allowed.db \
    ./rooflining/profile_roofline.sh rooflining/benchmarks_my_kernels.txt |& tee roofline_eval.log
```

### 4. Release the GPU Allocation Immediately After Completion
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
From your local machine (or via `-3` between `student-cluster` and `euler-cluster`):
```bash
# If copying from your local checkout:
scp numba_eval.sh euler-cluster:~/numba_eval/
scp kernels_eval/my_kernels.txt euler-cluster:~/numba_eval/kernels_eval/

# Or if copying from student-cluster to euler-cluster through your local machine:
scp -3 student-cluster:~/HPCAgent-Bench/numba_eval.sh euler-cluster:~/numba_eval/
scp -3 student-cluster:~/HPCAgent-Bench/kernels_eval/my_kernels.txt euler-cluster:~/numba_eval/kernels_eval/
```

### 3. Pre-Cache `sptrsv_level` Matrix & Submit Numba Batch Job on Euler
* **Pre-seed `sptrsv_level`'s SuiteSparse matrix on the Euler login node** (Euler compute nodes have no internet access, so `Oberwolfach/boneS10` for `XL`—and `Schmid/thermal1`, `Um/offshore`, `Schmid/thermal2` if testing `S`/`M`/`L`—must be fetched once on the login node before `sbatch`).
* **Pass `-t 1800` (30 min per kernel):** All 12 kernels have Numba implementations (`gaussian` and `bellman_ford` hand-written parallel overrides; the other 10 auto-generated by `NumpyToNumba`), but `dbcsr`, `smith_waterman`, and `needleman_wunsch` run sequential loop nests in Numba that can approach the default 600s hard timeout at `XL`.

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

# Monitor progress:
squeue -u "$USER"
tail -f numba-baseline-<JOBID>.out
```

### 4. Copy Numba DB to Student Cluster, Merge, & Plot Speedups
Run the copy from your **local machine**, then merge and plot on the **student cluster login node** (no GPU needed):
```bash
# On local machine: copy Numba DB from Euler to Student Cluster
scp -3 euler-cluster:~/numba_eval/results/numba_XL_fp32-if-allowed.db \
       student-cluster:~/HPCAgent-Bench/results/
```

```bash
# On student-cluster login node: merge Triton + Numba DBs & plot speedups
cd ~/HPCAgent-Bench
source node_setup.sh

./data.sh merge --force results/merged_XL_fp32-if-allowed.db \
    results/triton_XL_fp32-if-allowed.db \
    results/numba_XL_fp32-if-allowed.db

# Inspect merged rows & validation status (should list 12 triton + 12 numba rows)
./data.sh info results/merged_XL_fp32-if-allowed.db

# Plot Triton vs. Numba speedups for the 12 kernels
uv run hpcagent-bench plot kernel-speedups \
    --canon-db results/merged_XL_fp32-if-allowed.db \
    --canon-columns triton \
    --baseline numba \
    --tag-file ./kernels_eval/my_kernels.txt \
    --out results/plots/my_kernels_speedups_XL_fp32-if-allowed.pdf
```


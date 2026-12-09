# Current Optimization State (`my_optimization_state.md`)

Tracks the current optimization snapshot for the 12 kernels in `kernels_eval/my_kernels.txt` / `rooflining/benchmarks_my_kernels.txt` (detailed derivations, critical roofline audit, and iteration history live in [my_optimizations.md](my_optimizations.md)).

---

## Current Snapshot After Round 2 (`XL`, `fp32-if-allowed`, RTX 5060 Ti vs. Euler Numba)

* **Progress:** **12/12 validated**, **12 wins / 0 losses**, **49.46x geomean speedup** (up from **5.69x** baseline, median `10.06x → 44.15x`, in `results/after_optimizing_round_2/results/merged_XL_fp32-if-allowed.db`, `ncu_roofline_10761`).
* **Status:** **8 of 12 kernels are now DONE** (at or near their hardware/pure-Triton ceilings). **Round 3 code is implemented & locally verified for the final 4 kernels** (`gaussian`, `needleman_wunsch`, `smith_waterman`, `spgemm_hash`) and ready for the final cluster run.

### A. Done — Optimal or Near Pure-Triton Ceiling (8 Kernels — Keep As-Is)

| Kernel | Baseline (ms) | Round 2 (ms) | vs. Base | vs. Numba | Emp / Alg Roof | Why Done / Roofline Gap Explanation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `pagerank` | `493.54` | `494.80` | `1.00x` | `21.97x` | `96.1% / 95.8%` | Untouched — DRAM-saturated (`422 GB/s`). |
| `reduce_2d` | `5.27` | `5.32` | `0.99x` | `5.53x` | `96.2% / 91.8%` | Untouched — DRAM-saturated (`423 GB/s`). |
| `seissol_batched_gemm` | `10.68` | `10.71` | `1.00x` | `4.46x` | `90.1% / 87.6%` | Untouched — DRAM-saturated (`396 GB/s`). |
| `dbcsr` | `891.07` | `385.40` *(363 R1)* | `2.46x` | `45.69x` | `94.1% / 81.1%` | **Optimal!** `work_amp=1.19x` (FP64 SOL `313 ms`; `19%` gap is irreducible power-of-2 `24/22` Triton tile padding). |
| `bellman_ford` | `34.47` | `11.00` | `3.14x` | `45.54x` | `95.5% / 298%`* | **Near DRAM floor** (`424 GB/s` = `96.5%` BW on active sweeps; Sweep 2 must read ~96% of graph). |
| `bfs` | `52.47` | **`0.425`** | **`123.6x`** | **`11026x`** | `43.4% / 3859%`* | **Done!** GPU execution is only **`52 µs`** (1 launch); `0.37 ms` gap is irreducible Python/Triton launch floor. |
| `triangle_count` | `333.52` | **`24.69`** | **`13.5x`** | **`268.5x`** | `64.7% / 1.50%` | **Near pure-Triton ceiling** (`7.52 TInst/s` = `64.7%` INT peak); `1.5%` Alg gap is binary-search `O(log d)` vs linear merge (warp-ballot shared-mem merge-path unsupported in core Triton). |
| `sptrsv_level` | `238.65` | **`15.65`** | **`15.3x`** | **`5.06x`** | `21.9% / 6.98%` | **Done!** Optimal `1.032x` DRAM amp; `15.6 ms` vs `1.09 ms` DRAM floor is fundamental to `2,367` sequential `grid_sync` barriers + narrow-level `.cg` gathers (sync-free per-thread spin-wait unsupported in Triton). |

### B. Round 3 Final Optimizations (4 Kernels — Ready for Cluster Run)

| Action | Kernel | Baseline (ms) | R1 (ms) | R2 (ms) | Round 2 Diagnosis | Round 3 Change Implemented |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **Fix+Opt** | `gaussian` | `2153.26` | `45.24` | `82.99` *(regressed)* | 2-level `SB=32` cut GPU time (`33.5 ms`) & DRAM (`3.2 GB`), but exploded launches `393 -> 1,083` (`49 ms` host overhead!). | Clean 1-level `NB=128` (**`197` launches**) + 32-wide panel strips + swizzled `128x128` GEMM. |
| **Opt** | `needleman_wunsch` | `6277.64` | `81.31` | `83.84` | `2.3x` fewer insts (`116B`) didn't move `83 ms` due to `33.3 GB` scattered stride-63 L2 writes to `tile_base`! | Unified coalesced L1 `ad_buf[(2*TILE+1)x(TILE+4)]` (1 coalesced store/`ld`, `33x` fewer L2 write sectors). |
| **Opt** | `smith_waterman` | `5544.54` | `82.29` | `83.75` | Same `33.3 GB` scattered L2 store bottleneck as `needleman_wunsch`. | Same unified coalesced L1 `ad_buf` + border-only zeroing. |
| **Opt** | `spgemm_hash` | `344.69` | `132.32` *(FAIL)* | **`43.07`** | Validated & `8x` faster! Binned `tl.sort` is only `4.9 ms` (`80%` roof), leaving `88.2%` (`38.5 ms`) in 1-row/warp hashing. | Vectorize `BLOCK_R=32` disjoint rows per warp (`num_warps=1`, race-free) + keep binned `int32` `tl.sort`. |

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
export HPCAGENT_BENCH_JUDGE_CPU_SLOTS_PER_NODE=1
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


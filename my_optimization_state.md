# Current Optimization State (`my_optimization_state.md`)

Tracks the current optimization snapshot for the 12 kernels in `kernels_eval/my_kernels.txt` / `rooflining/benchmarks_my_kernels.txt` (detailed derivations, critical roofline audit, and iteration history live in [my_optimizations.md](my_optimizations.md)).

---

## Final Optimization State — COMPLETE (`XL`, `fp32-if-allowed`, RTX 5060 Ti vs. Euler Numba)

* **Optimization Complete (12/12 Done):** All 12 kernels validated cleanly with **12 wins / 0 losses** (up from **9 wins / 3 losses** at baseline).
* **Overall Speedup vs. Euler Numba:** Geomean jumped **`~10x`**, from **5.69x** (baseline) to **55.52x** (Round 3) and **~56.6x** (expected final after discarding the two Round 4 regressions: `gaussian` restored to Round 1 `45.24 ms`, `spgemm_hash` restored to Round 3 `41.06 ms`; median `46.5x`, range `4.45x`–`10,355x`).
* **Next Step (Optional Final Verification Run):** Commit/push the restored `gaussian_triton.py` (R1) + `spgemm_hash_triton.py` (R3) and run one clean final `triton_eval.sh` + `profile_roofline.sh` pass if you want a single combined DB/plot holding the ~56.6x geomean.

### Final Portfolio — All 12 Kernels at Hardware or Pure-Triton Ceiling

| Kernel | Baseline (ms) | Final Best (ms) | vs. Base | vs. Numba | Emp / Alg Roof | Final Version & Roofline Gap Explanation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `pagerank` | `493.54` | `493.23` | `1.00x` | `22.04x` | `96.1% / 96.2%` | **Baseline (Dense-Optimal):** DRAM-saturated (`422 GB/s`). *(Noted future potential, not adapted yet: on-the-fly dense→CSR + 100× SpMV on 15%-dense `trans` could reach `~160–190 ms`.)* |
| `reduce_2d` | `5.27` | `5.32` | `0.99x` | `5.52x` | `96.6% / 91.9%` | **Baseline (Optimal):** DRAM-saturated (`424 GB/s`). |
| `seissol_batched_gemm` | `10.68` | `10.73` | `1.00x` | `4.45x` | `90.3% / 87.5%` | **Baseline (Optimal):** DRAM-saturated (`396 GB/s`). |
| `dbcsr` | `891.07` | **`373.70`** | **`2.38x`** | **`47.12x`** | `94.0% / 83.5%` | **Iter 1 (Optimal):** `work_amp=1.19x`; `19%` gap vs. `313 ms` FP64 SOL is irreducible power-of-2 `24/22` Triton padding. |
| `bellman_ford` | `34.47` | **`10.90`** | **`3.16x`** | **`45.97x`** | `95.7% / 301%`* | **Iter 1 (Near DRAM floor):** `425 GB/s` (`96.8%` BW) on active sweeps; Sweep 2 reads ~96% of `graph`. |
| `bfs` | `52.47` | **`0.452`** | **`116.1x`** | **`10355x`** | `44.0% / 3630%`* | **Iter 2 (Done):** `53 µs` GPU time (1 launch); `0.40 ms` is irreducible Python/Triton launch floor. |
| `triangle_count` | `333.52` | **`23.94`** | **`13.9x`** | **`276.9x`** | **`64.2%` / `1.55%`** | **Iter 2 (Pure-Triton ceiling):** `7.51 TInst/s`; `1.55%` Alg gap is binary search $O(\log d)$ vs. linear merge (no warp-ballot shared-mem merge-path in Triton). |
| `sptrsv_level` | `238.65` | **`15.16`** | **`15.7x`** | **`5.22x`** | `22.1% / 7.21%` | **Iter 2 (Pure-Triton ceiling):** Optimal `1.03x` DRAM amp; gap to `1.09 ms` floor is `2,367` sequential `grid_sync` barriers + narrow-level gathers (no thread-level spin-wait in Triton). |
| `needleman_wunsch` | `6277.64` | **`49.92`** | **`125.8x`** | **`40.65x`** | `20.6% / 19.0%` | **Iter 3 (Pure-Triton ceiling):** `12.8` inst/iop, `1.15x` DRAM amp; gap to `10.3 ms` floor is lack of `__shfl_up_sync` / `DPX` / user `__shared__` in Triton. |
| `smith_waterman` | `5544.54` | **`55.92`** | **`99.2x`** | **`64.03x`** | `18.3% / 17.0%` | **Iter 3 (Pure-Triton ceiling):** `11.2` inst/iop, `1.15x` DRAM amp; same pure-Triton anti-diagonal barrier/L2 ceiling. |
| `gaussian` | `2153.26` | **`45.24`** | **`47.6x`** | **`102.5x`** | `44.2% / 15.9%` | **Iter 1 restored (Pure-Triton ceiling):** `NB=64` blocked LU (`393` launches); R2–R4 proved 2-level launch overhead (`83 ms`), `NB=128` panel doubling (`55 ms`), and `128x128` tail waste (`51 ms`). |
| `spgemm_hash` | `344.69` | **`41.06`** | **`8.39x`** | **`230.1x`** | `30.2% / 2.99%` | **Iter 3 restored (Pure-Triton ceiling):** `BLOCK_R=32` vectorized hash (`NUM_CTAS=256`, `92.4` inst/iop) + binned `int32` `tl.sort`; R4 (`93.2 ms`) proved hard L2-latency vs. capacity Pareto limit without `__shared__` `atomicCAS`. |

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

## Specialized GPU Library Reference Comparison (`*_lib.py`) — MEASURED (`XL`, RTX 5060 Ti)

* **Status:** **12/12 library references validated `True`** (`results/libs/lib_compare_XL_fp32-if-allowed.{json,csv}`).
* **Overall Result (`Lib / Triton`, `>1x` = Triton faster):** Geomean **`1.37x`** (`1.40x` with restored `gaussian`) across the 7 exact-match kernels and **`1.97x`** (**`2.13x`** with restored `gaussian` `45.24 ms` & `spgemm_hash` `41.06 ms`) across all 12 kernels!
* **Action Item (DB Hygiene):** Re-run `./triton_eval.sh` on `gaussian` and `spgemm_hash` so `results/triton_XL_fp32-if-allowed.db` updates from stale Round 4 (`51.41 ms` / `93.22 ms`) to the restored best versions (`45.24 ms` / `41.06 ms`).
* **Optional Library Baseline Tightening (if desired — details in `my_optimizations.md` §4.4):** `dbcsr_lib.py` (`cublasDgemmBatched` `1193 ms` → outer-product `cublasDgemm` or CP2K `libsmm_acc`), `triangle_count_lib.py` (cuGraph `168.6 ms` → upstream DAG `bs_warp_edge`/TriCore), `seissol_batched_gemm_lib.py` (`cublasLtMatmul`/GemmForge).

| Kernel | Hooks in `*_lib.py` | Best Triton (ms) | Lib Ref (ms) | Lib / Best | Match | Library & Takeaway |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `pagerank` | `timed` only | `493.23` | `488.81` | **`0.99x`** | Exact | cuBLAS+CUB — dead heat (`0.9%`, DRAM-bound). *(CSR potential noted, not adapted.)* |
| `reduce_2d` | `timed` only | `5.32` | `5.13` | **`0.96x`** | Exact | NVIDIA CUB — dead heat (`3.7%`, DRAM-bound). |
| `seissol_batched_gemm` | `timed` only | **`10.73`** | `18.38` | **`1.71x`** | Exact | cuBLAS — Triton wins (`cublasSgemm` underperforms on `m=9, k=9`). |
| `dbcsr` | `timed` only | **`376.97`** | `1192.58` | **`3.16x`** | Exact | cuBLAS batched — Triton wins (`22×22` batched cuBLAS hits 26% FP64 peak; adapt lib to outer-prod GEMM or `libsmm_acc`). |
| `triangle_count` | `untimed` + `timed` | **`24.23`** | `168.55` | **`6.96x`** | Exact | RAPIDS cuGraph — Triton wins (cuGraph pays 2× undirected edges + per-vertex atomics). |
| `bfs` | `untimed` + `timed` | **`0.452`** | `12.90` | **`28.53x`** | Caveat | RAPIDS cuGraph — Triton wins (directed cuGraph is push-only over `135M` edges; excludes `1.46 s` prep). |
| `bellman_ford` | `untimed` + `timed` | **`10.90`** | `2077.29` | **`190.64x`** | Caveat | RAPIDS cuGraph — Triton wins (catastrophic 4,500-way atomic contention on 15%-dense `135M` edges; excludes `4.53 s` prep). |
| `spgemm_hash` | `timed` only | `41.06`* | **`32.85`** | **`0.80x`** | Caveat | cuSPARSE — Triton only `1.25x` behind (`__shared__` `atomicCAS` gap). *(\*DB had stale R4 `93.22 ms`.)* |
| `sptrsv_level` | `untimed`+`timed`+`cleanup` | `15.28` | **`9.16`** | **`0.60x`** | Exact | cuSPARSE `SpSV` — `1.67x` gap = `6.1 ms` of `2,367` Triton `grid_sync` barriers vs. sync-free spin-wait. |
| `gaussian` | `timed` only | `45.24`* | **`21.97`** | **`0.49x`** | Exact | cuSOLVER+cuBLAS — `2.06x` gap (fused panel LU + SASS SGEMM). *(\*DB had stale R4 `51.41 ms`.)* |
| `needleman_wunsch` | `timed` only | `50.52` | **`23.55`** | **`0.47x`** | Caveat | CUDA C++ + DPX — `2.15x` gap (`__shared__` `64×64` tile + Blackwell `__vimax3_s32` DPX). |
| `smith_waterman` | `timed` only | `56.61` | **`23.59`** | **`0.42x`** | Caveat | CUDA C++ + DPX — `2.40x` gap (same `__shared__` + Blackwell DPX ceiling). |

### 1. One-Time Optional Install on Login Node (For `bfs`, `bellman_ford`, `triangle_count`)
The 9 CUDA Toolkit library references build automatically via `nvcc` (`module load cuda/13.4.1`). For the 3 RAPIDS cuGraph references, install the lightweight `pylibcugraph-cu13` wheel once on the student cluster login node (without it, the other 9 still run and those 3 are cleanly skipped):
```bash
cd ~/HPCAgent-Bench
uv pip install --python .venv-x86/bin/python pylibcugraph-cu13 \
    --extra-index-url https://pypi.nvidia.com
```

### 2. Run Library Reference Comparison on GPU Node
```bash
srun --gpus 5060ti:1 --pty -A dphpc -t 120 bash --login
cd ~/HPCAgent-Bench
source node_setup.sh
export HPCAGENT_BENCH_JUDGE_CPU_SLOTS_PER_NODE=1

# Optional fast smoke test on S preset (~30s, validates all 12 library refs against oracle):
./lib_compare_eval.sh -p S -r 3 -d fp32-if-allowed

# Full XL comparison against existing results/triton_XL_fp32-if-allowed.db:
./lib_compare_eval.sh -p XL -r 10 -d fp32-if-allowed |& tee lib_compare_eval.log

# Or time Triton and Library references live back-to-back in the same GPU session:
# ./lib_compare_eval.sh --run-triton -p XL -r 10 -d fp32-if-allowed |& tee lib_compare_eval.log

exit
```
Outputs written to `results/lib_compare_XL_fp32-if-allowed.csv`, `results/lib_compare_XL_fp32-if-allowed.json`, and `results/plots/lib_compare_XL_fp32-if-allowed.{pdf,png}`.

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


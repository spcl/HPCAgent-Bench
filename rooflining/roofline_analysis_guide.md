# Automated GPU Roofline Analysis (`rooflining/`)

This directory contains an automated, two-pass workflow for profiling `HPCAgent-Bench` Triton benchmarks with **NVIDIA Nsight Compute (`ncu`)** and plotting both **empirical hardware** and **algorithmic ("by-hand" theoretical)** log-log Roofline charts across all benchmark categories.

---

## 1. How the Dual Roofline Works

A Roofline plot maps **Achieved Performance** ($\text{Ops}/\text{s}$, Y-axis) against **Arithmetic Intensity** ($\text{Ops}/\text{DRAM Byte}$, X-axis) on a log-log scale.

### Theoretical Hardware Ceilings (The Roof)

`ncu` queries the target GPU's architectural counters and clock-locked frequencies during profiling to compute the theoretical speed-of-light envelope per precision (`fp32`, `fp64`, `fp16`):

$$P_{\text{roof}}(I) = \min(\pi,\; \beta \cdot I)$$

* **Compute Ceiling ($\pi$, Peak FLOP/s):**
  $$\pi = (\text{Peak FMA instructions per cycle across all SMs}) \times 2 \times f_{\text{SM}}$$
  With `--precision auto`, `plot_roofline.py` resolves each benchmark's executed precision from `.meta.json` (`resolved_dtype`) or `ncu` counters and evaluates `fp32` benchmarks against the FP32 roof and `fp64`-only benchmarks against the FP64 roof.
* **Memory Bandwidth Ceiling ($\beta$, Peak Bytes/s):**
  $$\beta = (\text{Peak DRAM bytes per cycle}) \times f_{\text{DRAM}}$$
* **Ridge Point ($I_{\text{ridge}} = \pi / \beta$):**
  Kernels to the left of $I_{\text{ridge}}$ are **memory-bound**; kernels to the right are **compute-bound**.

### Empirical vs. Algorithmic Coordinates

For each benchmark, `plot_roofline.py --theoretical` computes two points:

1. **Empirical Hardware Point (`ncu`, filled circle):**
   $$\left(\frac{W_{\text{ncu}}}{Q_{\text{DRAM}}},\; \frac{W_{\text{ncu}}}{t_{\text{ncu}}}\right)$$
   Measures how well the compiled Triton/PyTorch binary uses the GPU silicon (aggregated with per-kernel call-count weights $w_i$ in auto-discovery mode).
2. **Algorithmic Problem Bound (hollow diamond, arrow pointing to empirical):**
   $$\left(\frac{W_{\text{alg}}}{B_{\min}},\; \frac{W_{\text{alg}}}{t_{\text{alg}}}\right)$$
   Pairs analytical algorithmic operations ($W_{\text{alg}}$) and compulsory DRAM bytes ($B_{\min}$, auto-computed from materialized array bytes + `inout_args` overrides) against hardware runtime ($t_{\text{ncu}}$ for single-pass / per-cycle scopes, or Pass-1 `full_call_time_s` for non-uniform loops).

Comparing the two yields **Memory Traffic Amplification** ($Q_{\text{DRAM}} / B_{\min}$), **Work Amplification** ($W_{\text{ncu}} / W_{\text{alg}}$), and an automatic `triage_diagnosis` in `roofline_summary.csv`:

| Observation | `triage_diagnosis` | Next Optimization Step |
| :--- | :--- | :--- |
| Empirical `% of roof` $< 50\%$ | `Hardware/Codegen-bound` | Tune `BLOCK_SIZE`/`num_warps`/`num_stages`, fix coalescing, or use `tl.dot`. |
| Empirical `% of roof` $\ge 50\%$ and $Q_{\text{DRAM}} / B_{\min} > 1.5$ | `Memory-traffic/Fusion-bound` | Fuse multi-kernel stages, eliminate temporaries, or improve L2 reuse. |
| Empirical `% of roof` $\ge 50\%$ and $W_{\text{ncu}} / W_{\text{alg}} > 1.5$ | `Work/Padding-bound` | Cut redundant work/recomputation, tighten block padding, or hoist invariants. |
| Empirical `% of roof` $\ge 75\%$ and both ratios $\le 1.5$ | `Optimal` | Near both hardware and algorithmic speed-of-light. |

---

## 2. Files in `rooflining/`

* **`rooflining/profile_roofline.sh` (Slurm Batch Profiler):**
  * Reads benchmarks from an input file passed as `$1` (or `BENCHMARKS_FILE=...`) and validates upfront.
  * Runs **Pass 1** via `discover_kernels.py` to warm up Triton JIT/autotune and record `resolved_dtype`, `category`, `full_call_time_s`, `params`, and `data_stats` (plus the minimal unique GPU kernel set and launch counts when the right side of `|` is empty).
  * Runs **Pass 2** under `ncu --set roofline`: explicit entries use `--kernel-name "regex:^...$" --launch-count ...`; auto-discovered entries use `--kernel-id "::regex:^...$:1"` (1 invocation per unique kernel).
  * Continues past individual benchmark failures (logging `[FAIL]` to stdout and `<OUT_DIR>/profiled_kernels.log`) and automatically invokes `plot_roofline.py --precision auto --theoretical --per-category`.
* **`rooflining/discover_kernels.py` (Warmup, Runtime Stats & Kernel Discovery):**
  * Supports `--stats-only` (explicit mode) and full `torch.profiler` CUPTI discovery (auto mode).
* **`rooflining/theoretical_models.py` (Algorithmic Model Registry):**
  * Contains `ModelSpec` definitions (category, `op_kind`, scope, $W_{\text{alg}}$, `inout_args` / $B_{\min}$, and review `rationale`) for all 64 benchmarks.
* **`rooflining/plot_roofline.py` (Aggregator & Dual Roofline Plotter):**
  * Generates:
    * Overview plots: `<out-prefix>.png/.pdf` (plus `<out-prefix>_fp32` and `<out-prefix>_fp64` when mixed precisions are present).
    * Per-category plots (`--per-category`): `<out-prefix>_cat_<category>.png/.pdf` (e.g. `dense_linear_algebra`, `graph_traversal`, `structured_grids`, ...).
    * Tables: `<out-prefix>.csv` (empirical + algorithmic + amplification + triage + rationale) and `<out-prefix>_subkernels.csv`.
* **Pre-Built Input Files:**
  * `rooflining/benchmarks_triton_only.txt` — all 64 benchmarks with explicit `@triton.jit` subkernel names only.
  * `rooflining/benchmarks_all_kernels.txt` — all 64 benchmarks capturing all GPU kernel calls (explicit for pure-Triton/known pairs, auto-discover `|` for PyTorch/cuBLAS/cuSOLVER/CUB benchmarks).

---

## 3. Usage

### Run on the Slurm Cluster

```bash
# Profile only the actual Triton kernels
sbatch rooflining/profile_roofline.sh rooflining/benchmarks_triton_only.txt

# Profile all GPU kernel calls (Triton + PyTorch/cuBLAS/cuSOLVER)
sbatch rooflining/profile_roofline.sh rooflining/benchmarks_all_kernels.txt
```

Override Slurm resources or environment variables as needed:

```bash
OUT_DIR=results/ncu_gb10_all \
sbatch --gpus=gb10:1 --time=02:00:00 \
    rooflining/profile_roofline.sh rooflining/benchmarks_all_kernels.txt
```

Environment overrides: `BENCHMARKS_FILE`, `FRAMEWORK` (`triton`), `PRESET` (`M`), `DTYPE` (`fp32-if-allowed`), `CYCLES` (`1`), `LAUNCH_SKIP` (`0`), `TIMING_REPEATS` (`3`), `RUN_REPEATS` (`1`), `NCU_SAMPLES_PER_KERNEL` (`1` = mean-duration invocation; `>1` = stratified quantiles; `0` = all), `CANON_DB`, `CANON_RUN`, `CUDA_MODULE` (`cuda/13.4.1`), `OUT_DIR`.

### Re-Plot Standalone on the Login Node (No GPU Needed)

```bash
cd ~/HPCAgent-Bench/rooflining
export UV_PROJECT_ENVIRONMENT=../.venv-x86

uv run python plot_roofline.py \
    --input-dir results/ncu_roofline_<job_id> \
    --out-prefix results/ncu_roofline_<job_id>/roofline_summary \
    --precision auto \
    --theoretical \
    --per-category \
    --mode sum \
    --allow-inst-fallback \
    --canon-db results/canon.db \
    --canon-column triton
```

#### CLI Flags for `plot_roofline.py`

| Flag | Description |
| :--- | :--- |
| `--precision auto\|fp32\|fp64\|fp16` | Target precision (`auto`, default, selects `fp32`/`fp64` per benchmark from `.meta.json` or counters). |
| `--theoretical` | Computes algorithmic points ($W_{\text{alg}}, B_{\min}$), amplification ratios, `launch_overhead_ratio`, and `triage_diagnosis` from `theoretical_models.py`. |
| `--view both\|empirical\|algorithmic` | Selects which points to plot when `--theoretical` is enabled (default: `both`). |
| `--per-category` | Generates one dedicated Roofline plot per benchmark category (`<out-prefix>_cat_<category>.png/.pdf`). |
| `--canon-db <path>` | Optional HPCAgent-Bench SQLite results DB (`canon` table) supplying end-to-end `median_ms` wall runtimes (`wall_time_source=canon_db`). |
| `--canon-run <label>` / `--canon-column <col>` | Optional `run` and framework `column` (default: `triton`) filters for `--canon-db`. |
| `--mode sum\|dominant` | Aggregates across all matched subkernels (`sum`, default) or picks the single longest weighted launch (`dominant`). |
| `--allow-inst-fallback` | Falls back to executed thread instructions when an operation has `0` FP ops (integer/graph/FSM benchmarks). |
| `--list-kernels` | Prints every profiled launch inside each CSV. |
| `--kernel-filter "<regex>"` | Overrides `.meta.json` subkernel filtering with a custom regex. |
| `--peak-gflops <val>` / `--peak-gbs <val>` | Manual overrides for GPU peak compute or DRAM bandwidth ceilings. |

# Automated GPU Roofline Analysis (`rooflining/`)

This directory contains an automated, two-pass workflow for profiling `HPCAgent-Bench` Triton benchmarks with **NVIDIA Nsight Compute (`ncu`)** and plotting an end-to-end log-log Roofline chart across multiple benchmarks.

---

## 1. How `ncu` Calculates the Roofline

A Roofline plot maps **Achieved Performance** ($\text{Ops}/\text{s}$, Y-axis) against **Arithmetic Intensity** ($\text{Ops}/\text{DRAM Byte}$, X-axis) on a log-log scale.

### Theoretical Hardware Ceilings (The Roof)

`ncu` queries the target GPU's architectural counters and clock-locked frequencies during profiling to compute the theoretical speed-of-light envelope automatically:

$$P_{\text{roof}}(I) = \min(\pi,\; \beta \cdot I)$$

* **Compute Ceiling ($\pi$, Peak FLOP/s):**
  $$\pi = (\text{Peak FMA instructions per cycle across all SMs}) \times 2 \times f_{\text{SM}}$$
  Each fused multiply-add (`FFMA`) executes $2$ floating-point operations ($1\text{ multiply} + 1\text{ add}$). For example, on an **RTX 5060 Ti** ($36\text{ SMs} \times 128\text{ FP32 FMA/cycle} = 4{,}608\text{ FMA/cycle}$ at $f_{\text{SM}} = 2.566\text{ GHz}$), $\pi \approx 23{,}650\text{ GFLOP/s}$ ($23.65\text{ TFLOP/s}$).
* **Memory Bandwidth Ceiling ($\beta$, Peak Bytes/s):**
  $$\beta = (\text{Peak DRAM bytes per cycle}) \times f_{\text{DRAM}}$$
  On an **RTX 5060 Ti** ($32\text{ bytes/cycle}$ at $f_{\text{DRAM}} = 13.788\text{ GHz}$), $\beta \approx 441.2\text{ GB/s}$.
* **Ridge Point ($I_{\text{ridge}}$):**
  $$I_{\text{ridge}} = \frac{\pi}{\beta}$$
  Kernels to the left of $I_{\text{ridge}}$ are **memory-bound** ($\beta \cdot I < \pi$); kernels to the right are **compute-bound** ($\beta \cdot I > \pi$).

### Kernel Coordinates (The Data Points)

For each profiled kernel launch, `ncu` collects hardware SASS instruction counters, DRAM sector traffic, and pure device execution duration (`gpu__time_duration.sum`):

* **Floating-Point Operations ($\text{FLOPs}$):**
  * **CUDA 13.x / Blackwell:** $\text{FLOPs} = \text{op\_fp32\_pred\_on} + 0.5 \times \text{derived\_\_op\_ffma\_pred\_on\_x2}$ (counting every `FADD`/`FMUL` as $1\text{ FLOP}$ and every `FFMA` as $2\text{ FLOPs}$).
  * **CUDA 12.x:** $\text{FLOPs} = \text{fadd} + \text{fmul} + 2 \times \text{ffma}$.
  * *(If an entire benchmark performs $0$ floating-point operations—such as integer graph traversal, sorting, or FSM kernels—passing `--allow-inst-fallback` uses total executed thread instructions instead.)*
* **DRAM Traffic ($\text{Bytes}$):** Read from `dram__bytes.sum` (or `dram__bytes_read.sum + dram__bytes_write.sum`).
* **End-to-End Aggregation:** When an operation spans multiple subkernels, `plot_roofline.py` aggregates across one complete logical pass (using per-kernel call-count weights $w_i$ when auto-discovered):
  $$\text{AI}_{\text{e2e}} = \frac{\sum_i w_i \cdot \text{Ops}_i}{\sum_i w_i \cdot \text{DRAM Bytes}_i}, \qquad \text{Perf}_{\text{e2e}} = \frac{\sum_i w_i \cdot \text{Ops}_i}{\sum_i w_i \cdot t_i}$$

---

## 2. Files in `rooflining/`

### `rooflining/profile_roofline.sh` (Slurm Batch Profiler)
* **File-Driven Benchmark Selection:** Reads the list of benchmarks and target subkernels from an input file passed as `$1` (or `BENCHMARKS_FILE=...`). Validates the file upfront before loading modules or starting `ncu`.
* **Automatic Environment Setup:** Resolves the `HPCAgent-Bench` project root via `SLURM_SUBMIT_DIR`, loads `cuda/13.4.1` for `ncu`, selects `.venv-x86` or `.venv-arm64` from `uname -m`, defaults to `DTYPE=fp32-if-allowed` (`float32` where allowed, `float64` for `fp64`-only benchmarks), and sets the required ETH cluster Slurm/OpenMP flags.
* **Two-Pass Profiling (Explicit & Auto-Discover Modes):**
  * **Explicit mode (`benchmark | k1, k2, ...`):**
    1. **Pass 1 (Unprofiled):** Runs `hpcagent-bench run-framework` once with `TRITON_CACHE_AUTOTUNING=1` so Triton JIT-compiles and caches the winning autotune configuration in `$TRITON_CACHE_DIR`.
    2. **Pass 2 (Under `ncu`):** Profiles only the listed subkernels for `CYCLES` logical passes (`--kernel-name "regex:^...$"` + `--launch-count`).
  * **Auto-discover mode (`benchmark |`):**
    1. **Pass 1 (Warmup + Discovery):** Runs `rooflining/discover_kernels.py` to warm up Triton and trace one logical `kernel(...)` call with `torch.profiler` (`ProfilerActivity.CUDA`, zero replay), finding the minimal set of unique GPU kernels and their exact launch counts.
    2. **Pass 2 (Under `ncu`):** Profiles exactly **1 invocation per unique discovered kernel** using `--kernel-id "::regex:^(${joined_regex})$:1"` and records the exact call-count weights in `<benchmark>.meta.json`.
* **Detailed Logging & Exports:** Saves `<benchmark>.ncu-repz`, `<benchmark>.csv`, `<benchmark>.meta.json`, `<benchmark>.discovered.json` (in auto mode), and a consolidated `profiled_kernels.log` (recording mode, `ncu` filter, expected kernels/weights, every captured CSV launch, and any missing kernels) into `results/ncu_roofline_<job_id>/`, then automatically runs `plot_roofline.py`.

### `rooflining/discover_kernels.py` (Minimal Kernel Set Discovery)
* Traces one warmed-up benchmark call using `torch.profiler` (CUPTI), filters out `Memcpy`/`Memset` transfers, extracts unqualified base C++ function names matching `ncu`'s `--kernel-name-base function`, and prints a per-kernel summary table (calls, CUDA time ms, `%` time).

### `rooflining/plot_roofline.py` (CSV Aggregator & Roofline Plotter)
* **Parses `ncu` Raw CSVs:** Automatically handles unit scaling (`ns`/`ms`/`s`, `byte`/`gbyte`, `GHz`), extracts hardware compute/bandwidth ceilings directly from counters, and applies `subkernel_weights` from `.meta.json` when present.
* **Generates Publication Plots & Tables:**
  * `roofline_summary.png` & `roofline_summary.pdf`: Log-log roofline plot showing the theoretical ceilings, ridge point, and each benchmark color-coded as memory-bound or compute-bound.
  * `roofline_summary.csv`: Ranked table with Arithmetic Intensity, achieved GFLOP/s, achieved DRAM GB/s, `% of theoretical roof`, and bottleneck classification.
  * `roofline_summary_subkernels.csv`: Per-subkernel breakdown including `weight`, weighted runtime share (`pct_of_benchmark_time`), and individual `% of roof`.

### Pre-Built Roofline Input Files
* **`rooflining/benchmarks_triton_only.txt`:** All 64 benchmarks with explicit `@triton.jit` subkernel names only (excludes PyTorch / cuBLAS / cuSOLVER / CUB calls).
* **`rooflining/benchmarks_all_kernels.txt`:** All 64 benchmarks capturing all GPU kernel calls in the Triton implementations—explicit subkernels for pure-Triton benchmarks and known PyTorch pairs (e.g. `pagerank | _pagerank_gemv_kernel, reduce_kernel, elementwise_kernel`), and `benchmark |` auto-discovery for benchmarks that invoke PyTorch / cuBLAS / cuSOLVER / CUB ops.

---

## 3. How to Configure and Run

### Step 1: Input File Format

Each non-comment line uses `"benchmark_name | subkernel_1, subkernel_2, ..."` (inline `#` comments and blank lines are ignored):

```text
# Explicit subkernels (profiles len(subkernels) * CYCLES matching launches)
reduce_2d | _row_reduce_kernel
pagerank  | _pagerank_gemv_kernel, reduce_kernel, elementwise_kernel

# Auto-discover minimal unique GPU kernel set + exact call-count weights
eigh_generalized |
```

* **Right side populated:** `ncu` filters strictly to those kernel names and captures `len(subkernels) * CYCLES` launches. If a single logical pass calls a subkernel twice, list it twice (e.g., `rb_sor | _rb_half_sweep, _rb_half_sweep`).
* **Right side empty (`benchmark |`):** `discover_kernels.py` discovers the minimal unique GPU kernel set and launch counts in 1 warmed-up call; `ncu` profiles 1 invocation of each unique kernel (`--kernel-id ::regex:^...$:1`), and `plot_roofline.py` weights each kernel by its discovered call count.

### Step 2: Run the Slurm Batch Job

From `HPCAgent-Bench/` or `HPCAgent-Bench/rooflining/`:

```bash
# Profile only the actual Triton kernels
sbatch rooflining/profile_roofline.sh rooflining/benchmarks_triton_only.txt

# Profile all GPU kernel calls (Triton + PyTorch/cuBLAS/cuSOLVER)
sbatch rooflining/profile_roofline.sh rooflining/benchmarks_all_kernels.txt
```

You can override Slurm resources or environment variables on the command line:

```bash
# Example: ARM64 GB10 node with 2h wall time and explicit output dir
OUT_DIR=results/ncu_gb10_all \
sbatch --gpus=gb10:1 --time=02:00:00 \
    rooflining/profile_roofline.sh rooflining/benchmarks_all_kernels.txt
```

Supported environment overrides: `BENCHMARKS_FILE`, `FRAMEWORK` (default: `triton`), `PRESET` (default: `M`), `DTYPE` (default: `fp32-if-allowed`), `CYCLES` (default: `1`), `LAUNCH_SKIP` (default: `0`), `CUDA_MODULE` (default: `cuda/13.4.1`), `OUT_DIR`.

Monitor progress and inspect exactly which kernels were profiled:

```bash
squeue -u $USER
tail -f ncu_roofline_<job_id>.out
cat results/ncu_roofline_<job_id>/profiled_kernels.log
```

### Step 3: Re-Run `plot_roofline.py` Standalone (Login Node)

You can regenerate plots or inspect launch tables anytime on the login node without a GPU:

```bash
cd ~/HPCAgent-Bench/rooflining
export UV_PROJECT_ENVIRONMENT=../.venv-x86

# End-to-end aggregated roofline (default: --mode sum)
uv run python plot_roofline.py \
    --input-dir results/ncu_roofline_<job_id> \
    --out-prefix results/ncu_roofline_<job_id>/roofline_summary \
    --mode sum \
    --allow-inst-fallback
```

#### Useful CLI Flags for `plot_roofline.py`

| Flag | Description |
| :--- | :--- |
| `--mode sum` *(default)* | Aggregates Ops, DRAM bytes, and time across all subkernels (applying `subkernel_weights` when present) for an end-to-end operation roofline. |
| `--mode dominant` | Plots only the single longest-running (weighted) subkernel per benchmark. |
| `--precision fp32\|fp64\|fp16` | Selects the target floating-point precision counters and compute ceiling (default: `fp32`). |
| `--allow-inst-fallback` | Uses total thread instructions when a benchmark has `0` floating-point ops (integer/graph/FSM benchmarks). |
| `--list-kernels` | Prints every captured GPU launch, duration, FLOP/instruction count, and DRAM traffic in each CSV. |
| `--kernel-filter "<regex>"` | Overrides `.meta.json` subkernel filtering with a custom regular expression. |
| `--peak-gflops <val>` / `--peak-gbs <val>` | Manually overrides the auto-detected hardware compute or DRAM bandwidth ceilings. |

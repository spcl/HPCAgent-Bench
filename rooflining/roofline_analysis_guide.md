# Automated GPU Roofline Analysis (`rooflining/`)

This directory contains an automated, two-pass workflow for profiling `HPCAgent-Bench` Triton kernels with **NVIDIA Nsight Compute (`ncu`)** and plotting an end-to-end log-log Roofline chart across multiple benchmarks.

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
* **End-to-End Aggregation:** When an operation spans multiple subkernels, `plot_roofline.py` sums across one complete logical pass:
  $$\text{AI}_{\text{e2e}} = \frac{\sum_i \text{Ops}_i}{\sum_i \text{DRAM Bytes}_i}, \qquad \text{Perf}_{\text{e2e}} = \frac{\sum_i \text{Ops}_i}{\sum_i t_i}$$

---

## 2. What the Two Scripts Do

### `rooflining/profile_roofline.sh` (Slurm Batch Profiler)
* **Automatic Environment Setup:** Resolves the `HPCAgent-Bench` project root (`..`), loads the `cuda/13.4.1` module for `ncu`, selects `.venv-x86` or `.venv-arm64` based on node architecture, and sets the required ETH cluster Slurm/OpenMP flags.
* **Two-Pass Profiling (Eliminates `@triton.autotune` Overhead):**
  1. **Pass 1 (Unprofiled):** Runs the benchmark once at native speed with `TRITON_CACHE_AUTOTUNING=1` so Triton JIT-compiles and caches the winning autotune configuration to `$TRITON_CACHE_DIR`.
  2. **Pass 2 (Under `ncu`):** Re-runs using the cached autotune winner and profiles only the specified subkernels for one logical cycle (`--kernel-name` + `--launch-count`), preventing timeouts on iterative solvers like `pagerank`.
* **Exports:** Saves `<benchmark>.ncu-repz` (for opening in the Nsight Compute GUI), `<benchmark>.csv` (raw counters), and `<benchmark>.meta.json` (subkernel manifest) into `results/ncu_roofline_<job_id>/`, then automatically runs `plot_roofline.py`.

### `rooflining/plot_roofline.py` (CSV Aggregator & Roofline Plotter)
* **Parses `ncu` Raw CSVs:** Automatically handles unit scaling (`ns`/`ms`/`s`, `byte`/`gbyte`, `GHz`) and extracts the hardware compute/bandwidth ceilings directly from the profiled counters.
* **Generates Publication Plots & Tables:**
  * `roofline_summary.png` & `roofline_summary.pdf`: Log-log roofline plot showing the theoretical ceilings, ridge point, and each benchmark color-coded as memory-bound or compute-bound.
  * `roofline_summary.csv`: Ranked table with Arithmetic Intensity, achieved GFLOP/s, achieved DRAM GB/s, `% of theoretical roof`, and bottleneck classification.
  * `roofline_summary_subkernels.csv`: Per-subkernel breakdown showing each subkernel's runtime share (`pct_of_benchmark_time`) and individual `% of roof`.

---

## 3. How to Configure and Call Them

### Step 1: Configure Benchmarks in `rooflining/profile_roofline.sh`

Edit the `BENCHMARKS` array at the top of `rooflining/profile_roofline.sh` using the format `"benchmark_name | subkernel_1, subkernel_2, ..."`:

```bash
BENCHMARKS=(
    "reduce_2d | _row_reduce_kernel"
    "pagerank  | _pagerank_gemv_kernel, reduce_kernel, elementwise_kernel"
    "atax      |"
)
```

* **Right side populated:** `ncu` filters strictly to those kernel names and captures `len(subkernels) * CYCLES` launches (one complete logical pass). If a single logical pass calls a subkernel twice, list it twice.
* **Right side empty (`"atax |"`):** `ncu` captures all launches up to `FALLBACK_MAX_LAUNCHES` (default: `10`).

### Step 2: Run the Slurm Batch Job

From `HPCAgent-Bench/rooflining/` (or the project root):

```bash
cd ~/HPCAgent-Bench/rooflining
sbatch profile_roofline.sh
```

Monitor progress in real time:
```bash
squeue -u $USER
tail -f ncu_roofline_<job_id>.out
```

*(To profile on ARM64 GB10 nodes instead of RTX 5060 Ti, change `#SBATCH --gpus=5060ti:1` to `#SBATCH --gpus=gb10:1`.)*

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
| `--mode sum` *(default)* | Aggregates Ops, DRAM bytes, and time across all subkernels for an end-to-end operation roofline. |
| `--mode dominant` | Plots only the single longest-running subkernel launch per benchmark. |
| `--precision fp32\|fp64\|fp16` | Selects the target floating-point precision counters and compute ceiling (default: `fp32`). |
| `--allow-inst-fallback` | Uses total thread instructions when a benchmark has `0` floating-point ops (integer/graph/FSM kernels). |
| `--list-kernels` | Prints every captured GPU launch, duration, FLOP/instruction count, and DRAM traffic in each CSV. |
| `--kernel-filter "<regex>"` | Overrides `.meta.json` subkernel filtering with a custom regular expression. |
| `--peak-gflops <val>` / `--peak-gbs <val>` | Manually overrides the auto-detected hardware compute or DRAM bandwidth ceilings. |
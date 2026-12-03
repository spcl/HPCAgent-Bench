# Automated GPU Roofline Analysis (`rooflining/`)

This directory provides a two-pass GPU Roofline profiling and analysis pipeline for `HPCAgent-Bench` Triton benchmarks using **NVIDIA Nsight Compute (`ncu`)**, **`torch.profiler`**, and analytical algorithmic models.

---

## 1. Standard Single-Domain Roofline Plots Produced

To follow HPC Roofline best practices, **FP32, FP64, and Integer/Instruction (`INST`) benchmarks are never mixed on the same chart.** Every benchmark is assigned to one hardware-ceiling domain (`fp32`, `fp64`, `fp16`, or `int`), and `plot_roofline.py` produces:

1. **Empirical Hardware Roofline Overviews (`<prefix>_emp_{fp32,fp64,int}.{png,pdf}`):**
   Single-point scatter plots colored by benchmark category (dwarf), plotting executed GPU throughput vs. measured DRAM arithmetic/instruction intensity (`W_ncu / Q_DRAM`, `W_ncu / t_ncu`) against that domain's hardware ceiling.
2. **Algorithmic / Application Roofline Overviews (`<prefix>_alg_{fp32,fp64,int}.{png,pdf}`):**
   Single-point scatter plots colored by category, plotting **achieved useful performance** (`W_alg / t_alg`) at the problem's ideal arithmetic intensity (`W_alg / B_min`). The roof directly vertically above each point is the **theoretical upper bound** on useful performance for that problem.
3. **Single-Domain Per-Category Diagnostic Charts (`<prefix>_cat_<category>_<domain>.{png,pdf}`):**
   Small, clean charts split by `(category, domain)` (never mixing precisions or `FLOP`/`INST` units):
   * For floating-point domains (`fp32`, `fp64`, `fp16`), plots **Empirical (`●`)** and **Algorithmic Achieved (`◇`)** connected by arrows (`◇ → ●`): moving **left** indicates DRAM traffic amplification ($Q_{\text{DRAM}} > B_{\min}$), moving **up** indicates extra/padded FLOPs ($W_{\text{ncu}} > W_{\text{alg}}$) or host/launch overhead ($t_{\text{wall}} > t_{\text{ncu}}$).
   * For integer benchmarks (`int`), plots the **Empirical Instruction Roofline** (`GInst/s` vs. `Peak Instruction Issue Rate`) without unit-mixing arrows between `INST` and abstract `INT_OP`.
4. **Host / Launch Overhead Bar Chart (`<prefix>_launch_overhead.{png,pdf}`):**
   Ranks benchmarks with significant host/Python/launch overhead ($t_{\text{wall}} / t_{\text{device}} > 1.25$) separately from the Roofline charts.
5. **CSV Summary Tables:**
   `<prefix>.csv` (one row per benchmark with all empirical, algorithmic, amplification, and triage columns) and `<prefix>_subkernels.csv` (per-kernel launch breakdown).

---

## 2. Profiling Modes & How the Pipeline Works

* **Whole-Benchmark End-to-End ([benchmarks_all_kernels.txt](benchmarks_all_kernels.txt)):** Profiles all GPU kernels launched by each Triton benchmark (both `@triton.jit` kernels and PyTorch / cuBLAS / cuSOLVER / CUB calls).
* **Triton-Only Codegen ([benchmarks_triton_only.txt](benchmarks_triton_only.txt)):** Profiles strictly `@triton.jit` kernels to inspect Triton codegen, occupancy, and coalescing in isolation.

### Pass 1: Warmup, Timing & Minimal Kernel Discovery (`discover_kernels.py`)
1. Resolves precision (`fp32-if-allowed` → `float32` or `float64`), materializes preset inputs, and records `params` and `data_stats` (`array_bytes` for dense & CSR tensors + data-dependent counts such as `target_val`, `neighbor_boxes_sum`, `dbcsr_a/b_valid`, `qe_nh_sq_sum`, `avg_num_nucs`, `seissol_nb`).
2. Runs **1 unprofiled warmup call** with `TRITON_CACHE_AUTOTUNING=1` so Triton JIT-compiles and caches the winning `@triton.autotune` config in `$TRITON_CACHE_DIR`.
3. Times **`TIMING_REPEATS`** (default `3`) warmed-up calls with `torch.cuda.Event` and records the median as `full_call_time_s`.
4. **In auto-discover mode (`benchmark |`):**
   * Traces **1 call** under `torch.profiler` (`ProfilerActivity.CUDA`, zero replay), filters out `Memcpy`/`Memset`, strips C++ signatures to base function names matching `ncu`, and records exact per-kernel launch counts (`subkernel_weights`).
   * Picks **`NCU_SAMPLES_PER_KERNEL`** (default `1`) representative 1-based invocation(s) per unique kernel: `1` = closest to **mean** duration; `>1` = stratified duration quantiles; `0` = all invocations.

### Pass 2: Hardware Counter Profiling (`ncu --set roofline`)
* **Explicit mode (`benchmark | k1, k2, ...`):** Runs `ncu --kernel-name "regex:^(k1|k2|...)$" --launch-skip "$LAUNCH_SKIP" --launch-count $((len * CYCLES))`.
* **Auto-discover mode (`benchmark |`):** Groups kernels by invocation spec and runs `ncu --kernel-id "::regex:^(...)$:^(inv...)$"`, exporting uniform SI base units (`ncu --import ... --page raw --print-units base --csv`).
* Writes `<benchmark>.ncu-repz`, `<benchmark>.csv`, `<benchmark>.meta.json`, and logs requested vs. captured kernels (or `[FAIL]` if a benchmark errors, without aborting the job) to `<OUT_DIR>/profiled_kernels.log`.

---

## 3. How Every Variable Is Computed

### Hardware Ceilings (from `ncu` CSV counters, median across rows)
* **Peak Floating-Point Compute ($\pi_p$ for $p \in \{\text{fp32}, \text{fp64}, \text{fp16}\}$):**
  $$\pi_p = 2 \times \text{peak\_sustained\_fma\_per\_cycle}_p \times f_{\text{SM}}$$
  *(e.g. on RTX 5060 Ti: $\pi_{\text{FP32}} \approx 23.31\text{ TFLOP/s}$, $\pi_{\text{FP64}} \approx 364\text{ GFLOP/s}$).*
* **Peak Instruction Issue Rate ($\pi_{\text{int}}$ for the Instruction Roofline):**
  $$\pi_{\text{int}} = \text{peak\_sustained\_ffma\_per\_cycle} \times f_{\text{SM}} = \frac{\pi_{\text{FP32}}}{2}$$
  *(1 thread-slot instruction per lane per cycle; e.g. $\approx 11.65\text{ TInst/s}$ on RTX 5060 Ti).*
* **Peak DRAM Bandwidth ($\beta$):**
  $$\beta = \text{dram\_\_bytes.sum.peak\_sustained} \times f_{\text{DRAM}} \quad (\approx 440\text{ GB/s on RTX 5060 Ti})$$
* **Ridge Point ($I_{\text{ridge}, d}$):** $\pi_d / \beta$ for each domain $d \in \{\text{fp32}, \text{fp64}, \text{fp16}, \text{int}\}$.

### Empirical Hardware Metrics (`plot_roofline.py`)
Each captured launch $i$ of base kernel name $k_i$ has weight $w_i = \text{subkernel\_weights}[k_i] / n_{\text{profiled}}[k_i]$ in auto mode (or $w_i = 1$ in explicit mode):
* **Executed Floating-Point Ops ($W_{\text{ncu}, i}$):**
  * CUDA 13.x / Blackwell (`--set roofline`): $(\text{add} + \text{mul} + 2 \cdot \text{fma})_{\text{smsp}\dots\text{sum.per\_cycle\_elapsed}} \times \text{smsp\_\_cycles\_elapsed.avg}$ (never uses `derived__sm__..._x2`, which is peak sustained).
  * CUDA 12.x / raw totals: $\text{add.sum} + \text{mul.sum} + 2 \cdot \text{fma.sum}$ (or unified `op_fpXX_pred_on.sum`).
  * Precision auto-resolution (`--precision auto`): detects dominant executed precision (`fp32` vs. `fp64`) from weighted counters when FP work is non-trivial (correctly classifying mixed-precision solvers like `mixed_precision_ir` and surfacing accidental FP64 upcasts in `float32` kernels), falling back to `.meta.json`.
* **Executed Thread Instructions (`--allow-inst-fallback`, `domain = "int"`):**
  * Uses `sm__sass_thread_inst_executed.sum` if present, otherwise $(\text{sm\_\_inst\_executed.avg.pct\_of\_peak\_sustained\_elapsed} / 100) \times \text{peak\_slots\_per\_cycle} \times \text{sm\_\_cycles\_elapsed.avg}$.
* **Device Kernel Duration ($t_{\text{ncu}, i}$) & DRAM Bytes ($Q_{\text{DRAM}, i}$):**
  * `gpu__time_duration.sum` (cross-checked against `sm__cycles_elapsed.avg / sm__cycles_elapsed.avg.per_second`) and `dram__bytes.sum` or `dram__bytes.sum.per_second * t` (cross-checked against `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed * peak_bw * t`).
* **Aggregated Empirical Coordinates (`--mode sum`):**
  $$W_{\text{ncu}} = \sum_i w_i W_{\text{ncu}, i}, \quad Q_{\text{DRAM}} = \sum_i w_i Q_{\text{DRAM}, i}, \quad t_{\text{ncu}} = \sum_i w_i t_{\text{ncu}, i}$$
  $$\text{AI}_{\text{emp}} = \frac{W_{\text{ncu}}}{Q_{\text{DRAM}}}, \qquad \text{Perf}_{\text{emp}} = \frac{W_{\text{ncu}}}{t_{\text{ncu}}}, \qquad \%\text{Roof}_{\text{emp}} = 100 \cdot \frac{\text{Perf}_{\text{emp}}}{\min(\pi_d,\; \beta \cdot \text{AI}_{\text{emp}})}$$

### Algorithmic / Theoretical Metrics (`theoretical_models.py`)
* **Compulsory DRAM Bytes ($B_{\min}$):** Automatically summed from materialized `data_stats["array_bytes"]` (or `.yaml` shapes fallback), counting read-only inputs $1\times$, write-only outputs $1\times$, and in-place read-modify-write arrays (`inout_args`) $2\times$ (with per-step overrides for `pathfinder`, `hmm_forward`, `chebyshev_filter_subspace`).
* **Algorithmic Operations ($W_{\text{alg}}$):** Per-benchmark analytical formula in [theoretical_models.py](theoretical_models.py) over `(params, data_stats["extra"])`, tagged as `FLOP` or `INT_OP` with `model_rationale` exported to CSV.
* **Time Alignment ($t_{\text{alg}}$ via `--alg-time`):**
  * **`--alg-time wall` (default):** Uses end-to-end wall time (`canon_db` if passed, else Pass 1 `full_call_time_s`) with full-problem $(W_{\text{alg}}, B_{\min})$, capturing Python dispatch, launch gaps, and CPU–GPU syncs.
  * **`--alg-time ncu`:** Uses locked-clock GPU device time $t_{\text{ncu}}$ (weighted in auto mode) wherever `ncu` covers a valid scope, isolating pure on-GPU traffic and work amplification on the same clock as `●`.
  * **Amplification ratios (`mem_traffic_amp`, `work_amp`):** Always compare `ncu` counters against the exact scope `ncu` profiled (e.g., `CYCLES` iterations in explicit `per_cycle` mode), and suppress ratios for partial Triton-only runs on hybrid PyTorch/vendor benchmarks (`uses_vendor_or_torch=True`).
* **Algorithmic Coordinates & Diagnostics:**
  $$\text{AI}_{\text{alg}} = \frac{W_{\text{alg}}}{B_{\min}}, \qquad \text{Perf}_{\text{alg}} = \frac{W_{\text{alg}}}{t_{\text{alg}}}, \qquad P_{\text{upper}} = \min(\pi_d,\; \beta \cdot \text{AI}_{\text{alg}})$$
  $$\text{mem\_traffic\_amp} = \frac{Q_{\text{DRAM}}}{B_{\min}}, \qquad \text{work\_amp} = \frac{W_{\text{ncu}}}{W_{\text{alg}}} \;\; (\text{FLOP only}), \qquad \text{launch\_overhead\_ratio} = \frac{t_{\text{wall}}}{t_{\text{device, full}}}$$

---

## 4. Interpreting the Results

| Observation | `triage_diagnosis` | Meaning & Next Step |
| :--- | :--- | :--- |
| Empirical `% of roof` $< 50\%$ | `Hardware/Codegen-bound` | GPU silicon is underutilized (stalls, uncoalesced access, low occupancy, register spills). |
| Empirical `% of roof` $\ge 50\%$ & `mem_traffic_amp` $> 1.5$ | `Memory-traffic/Fusion-bound` | DRAM is busy moving redundant bytes (unblocked passes, unfused stages, temp buffers). |
| Empirical `% of roof` $\ge 50\%$ & `work_amp` $> 1.5$ *(FLOP)* | `Work/Padding-bound` | Extra FP ops beyond math minimum (`BLOCK_SIZE` padding, recomputation). |
| Empirical `% of roof` $\ge 75\%$ & both ratios $\le 1.5$ | `Optimal` | Near hardware and algorithmic speed-of-light. |
| `launch_overhead_ratio` $> 1.5$ | *(See `_launch_overhead` chart)* | End-to-end runtime dominated by Python loop / kernel-launch gaps or CPU–GPU syncs. |

### Known Modeling Caveats
1. **Unlocked boost clocks (`wall`) vs. `ncu` locked clocks:** Wall timers (`full_call_time_s`, `canon.db`) run at unlocked boost clocks (~5–15% faster than `ncu` locked clocks), so a near-optimal single-launch kernel can show `launch_overhead_ratio ≈ 0.9`.
2. **Cache reuse (`mem_traffic_amp < 1`):** Legitimate when working sets fit partially in L2 across iterations.
3. **Integer `INST` vs. `INT_OP`:** `INST` counts all warp instructions (derived from `sm__inst_executed.avg.pct_of_peak_sustained_elapsed`), whereas $W_{\text{alg}}$ counts high-level `INT_OP`s; `work_amp` is left blank and no `◇ → ●` arrows are drawn on `int` charts.
4. **Atomic float reductions (`icon_scatter`):** Triton `tl.atomic_add` compiles to L2/LSU `RED.ADD.F32` rather than SM FADD instructions, so `ncu` reports `0` SM FP32 FLOPs and `icon_scatter` appears on the Instruction Roofline (`int`).
5. **Input-dependent $W_{\text{alg}}$ approximations:** `nqueens`, `nfa_frontier`, and `cp2k_grid_integrate` use documented analytical estimates (`model_rationale`).

---

## 5. Usage & CLI Flags

### Running on the Slurm Cluster
```bash
# All GPU kernels (recommended, 3h limit, 5060ti:1 default)
sbatch rooflining/profile_roofline.sh rooflining/benchmarks_all_kernels.txt

# Triton kernels only
sbatch rooflining/profile_roofline.sh rooflining/benchmarks_triton_only.txt

# Optional overrides (e.g. 5 timing repeats, 3 quantile samples, GB10 ARM64)
TIMING_REPEATS=5 NCU_SAMPLES_PER_KERNEL=3 OUT_DIR=results/ncu_gb10_all \
sbatch --gpus=gb10:1 rooflining/profile_roofline.sh rooflining/benchmarks_all_kernels.txt
```
**Environment overrides:** `BENCHMARKS_FILE`, `FRAMEWORK` (`triton`), `PRESET` (`M`), `DTYPE` (`fp32-if-allowed`), `CYCLES` (`1`), `LAUNCH_SKIP` (`0`), `TIMING_REPEATS` (`3`), `RUN_REPEATS` (`1`), `NCU_SAMPLES_PER_KERNEL` (`1`), `CANON_DB`, `CANON_RUN`, `CUDA_MODULE` (`cuda/13.4.1`), `OUT_DIR`.

### Re-Plotting Offline
```bash
export UV_PROJECT_ENVIRONMENT=$PWD/.venv-x86   # or .venv-arm64

# Default: end-to-end algorithmic (--alg-time wall) + empirical overviews + single-domain per-category charts
uv run python rooflining/plot_roofline.py \
    --input-dir results/ncu_roofline_<job_id> \
    --out-prefix results/ncu_roofline_<job_id>/roofline_summary \
    --precision auto --theoretical --alg-time wall --per-category --mode sum --allow-inst-fallback

# Pure locked-clock GPU diagnostic (--alg-time ncu)
uv run python rooflining/plot_roofline.py \
    --input-dir results/ncu_roofline_<job_id> \
    --out-prefix results/ncu_roofline_<job_id>/roofline_ncu \
    --precision auto --theoretical --alg-time ncu --per-category --mode sum --allow-inst-fallback
```

| `plot_roofline.py` Flag | Description |
| :--- | :--- |
| `--precision auto\|fp32\|fp64\|fp16` | Target precision (`auto`, default, detects executed FP32/FP64 per benchmark). |
| `--theoretical` | Computes algorithmic coordinates ($W_{\text{alg}}, B_{\min}$), ratios, `launch_overhead`, and triage. |
| `--alg-time wall\|ncu` | Timer for `Perf_alg = W_alg / t_alg`: `wall` (default: `canon_db` or Pass 1 CUDA-event time) or `ncu` (locked-clock device time). |
| `--view both\|empirical\|algorithmic` | Which views to emit (default: `both`). |
| `--per-category` | Emits single-domain per-category charts (`<prefix>_cat_<category>_<domain>.png/.pdf`). |
| `--canon-db <path>` / `--canon-run` / `--canon-column` | Optional HPCAgent-Bench SQLite DB (`canon` table) for validated `median_ms` wall times. |
| `--mode sum\|dominant` | Weighted sum across subkernels (`sum`, default) or longest weighted launch (`dominant`). |
| `--allow-inst-fallback` | Places zero-FP benchmarks on a dedicated Instruction Roofline (`_emp_int`, `_alg_int`). |
| `--list-kernels` / `--kernel-filter "<regex>"` | Inspect all CSV launches or override `.meta.json` subkernel filtering. |
| `--peak-gflops <val>` / `--peak-gbs <val>` | Manual overrides for GPU peak compute or DRAM bandwidth ceilings. |

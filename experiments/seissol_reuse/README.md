# SeisSol input and intermediate reuse

These experiments use the repository's order-7 SeisSol volume update and its
original in-place ABI. The workload has 84 basis rows and nine elastic fields.
The official L and XL presets contain 90,762 and 442,500 cells, respectively.

| Source | Experiment |
| --- | --- |
| `tensor_reuse.py` | Widen the output row tile, share input slabs across directions, and test row-first scheduling. |
| `tensor_gluon.py` | Move the flux gather into warp shuffles and test retaining input slabs in registers or shared memory. |
| `flux_reuse.py` | Apply sparse flux first, reuse its intermediate across output rows, and test smaller reduction slabs and row-first scheduling. |
| `packed_reuse.py` | Split and pack the live stiffness tiles once per call, skip empty tiles, and vary the program order to encourage L2 reuse. |
| `fp32_reuse.py` and `fp32_wide.py` | Keep cell data warp-local and compare FP32 arithmetic, sparse stiffness, persistence, and coalesced field access. |

The driver registers experiment columns with HPCAgent-Bench. Its default
experimental variants use the benchmark field layout. Append `@native` to
provide Q and I at TensorForge's padded strides before timing. TensorForge
also prepares its own coefficient layout and pointer tables outside the timer.
Experimental kernels that pack coefficients or check sparsity inside their
entry points include that work in their measurements.

Submit from the repository root. This example stages a snapshot and runs two
Triton implementations against the NumPy and compiled references on L.

```bash
out="$PWD/results/seissol-reuse-L-$(date -u +%Y%m%dT%H%M%SZ)"
bash experiments/seissol_reuse/stage.sh "$out"
sbatch -A dphpc -p jobs --nodes=1 --ntasks=1 --gpus=5060ti:1 \
  --cpus-per-task=3 --mem=48G --time=00:30:00 --no-requeue \
  --output="$out/slurm-%j.log" \
  "$out/sources/experiments/seissol_reuse/run.sbatch" \
  "$out" L triton flux:flux32m64n
```

Use a fresh result directory and change `L` to `XL` for the final comparison.
Pass the `tensorforge` arm to use the reviewed CUDA build under
[`results/seissol-upstream-volume-review`](../../results/seissol-upstream-volume-review/README.md).
TensorForge defaults to `SEISSOL_TENSORFORGE_LAYOUT=benchmark-layout` and
gets the same ordinary Q and I as the ordinary Triton variants. This times
the device-side packing, generated CUDA volume update, and copy into the
original Q buffer. Set `SEISSOL_TENSORFORGE_LAYOUT=native-layout` for the
prepared-layout experiments. Host-to-device staging runs before the timer
for every GPU implementation. The optional `--with-archived` flag to `stage.sh`
freezes the historical case-study Triton versions as `archived:<name>` arms.
`SEISSOL_OFFICIAL_ONLY=1` checks all versions on the common official FP32
inputs for the case-study comparison.
`SEISSOL_PROFILE=1` enables the optional warm XL profiler captures. The run
logs record each variant's NumPy verdict and the CLI's compiled-reference
checks. The ledger retains the host and CUDA-event samples. The CSV summaries
use one warmup and 20 retained calls per round, with two rounds in opposite
order on XL. Median and speedup intervals use 9,999 percentile-bootstrap
draws, seed 0, and all samples.

## L screening

The four L runs recorded 59 distinct validated experimental configurations.
The two fastest families were flux-first Tensor Core tiles and the smaller
stiffness-first Tensor Core tiles. The widest tiles, dedicated shared-memory
input cache, and warp-per-cell FP32 designs took more time at L.

| Run | Best experimental GPU median | Installed Triton GPU median |
| --- | ---: | ---: |
| [Initial reuse](../../results/seissol-reuse-L-20261218T074545Z/summary.csv) | 3.681 ms | 4.775 ms |
| [Warp-local and guarded variants](../../results/seissol-reuse-L-followup-20261218T075141Z/summary.csv) | 3.683 ms | 4.749 ms |
| [Scheduling and reduction tiles](../../results/seissol-reuse-L-scheduling-20261218T075540Z/summary.csv) | 3.369 ms | 4.759 ms |
| [Flux tile tuning](../../results/seissol-reuse-L-fluxtuning-20261218T080143Z/summary.csv) | 3.328 ms | 4.770 ms |

Within the scheduling run, interleaving programs that read the same group of
cells reduced the otherwise matched flux-first runtime from 3.697 to 3.369 ms.
The final tuning run used 16-row reduction tiles and a shorter reduction for
the first 32 output rows. Its best median was 3.328 ms. TensorForge's native
layout took 2.530 and 2.533 ms in its two L runs.

With fields already in SeisSol's layout, aligning output tiles to multiples
of 32 basis rows improved the trimmed variant from 2.745 to 2.505 ms on L.
The first tile includes the zero stiffness row, which the sparsity check
verifies. The aligned variant uses vectorized stores along the basis
dimension. Native TensorForge took 2.579 ms in the same run.
[Native-layout L screen](../../results/seissol-reuse-L-native-20261218T082059Z/summary.csv)

## XL comparison

Job 17296 ran the L finalists and native TensorForge on the same RTX 5060 Ti.
All ten arms matched NumPy on the 442,500-cell FP32 workload, with identical
logical input hashes. The CLI validated the first and later calls against its
compiled reference in both rounds.

| Implementation | Round 1 GPU median | Round 2 GPU median |
| --- | ---: | ---: |
| Installed Triton | 21.414 ms | 21.367 ms |
| Flux first, original program order | 16.168 ms | 16.085 ms |
| Flux first, neighboring row programs, benchmark layout | 14.532 ms | 14.500 ms |
| Trimmed 16-row reduction, benchmark layout | 14.611 ms | 14.669 ms |
| Same trimmed reduction, native SeisSol field layout | 12.790 ms | 12.840 ms |
| TensorForge CUDA, native layout | 12.010 ms | 12.003 ms |

On the benchmark layout, giving adjacent programs the same group of cells
saved another 9.9–10.1% on the matched flux-first mapping. This reduced the
installed kernel's time by about 32%. The version with trimmed, smaller
reduction tiles was competitive on the benchmark layout and benefited from
the native layout. Giving the untrimmed interleaved variant those same field
strides increased its GPU time to 15.716 and 15.886 ms. On native data, the
trimmed variant took 6.5–7.0% longer than TensorForge.

[XL summary and variance](../../results/seissol-reuse-XL-20261218T080736Z/summary.csv) ·
[Raw CUDA-event and host samples](../../results/seissol-reuse-XL-20261218T080736Z/samples.csv) ·
[Speedup confidence intervals](../../results/seissol-reuse-XL-20261218T080736Z/speedups.csv) ·
[NumPy checks](../../results/seissol-reuse-XL-20261218T080736Z/numpy.jsonl)

### Warm GPU traffic

| Implementation | DRAM read | DRAM write | L2 traffic |
| --- | ---: | ---: | ---: |
| Installed Triton | 6.014 GB | 1.386 GB | 19.810 GB |
| Flux-first Triton, original program order | 4.059 GB | 1.468 GB | 15.244 GB |
| Trimmed Triton, native SeisSol field layout | 2.297 GB | 1.403 GB | 9.191 GB |
| TensorForge CUDA, native layout | 2.310 GB | 1.404 GB | 10.339 GB |

The trimmed Triton variant reduced measured DRAM reads by 62% and reached
roughly the same DRAM traffic as TensorForge. The remaining timing gap is
therefore unresolved by DRAM byte volume alone. Nsight Compute recorded one
warm application range per arm, with normal clocks and cache handling. The
unprofiled CLI runs provide the speed comparison.

[Installed Triton counters](../../results/seissol-reuse-XL-20261218T080736Z/profile-triton.csv) ·
[Flux-first counters](../../results/seissol-reuse-XL-20261218T080736Z/profile-flux-flux32m64n.csv) ·
[Trimmed Triton counters](../../results/seissol-reuse-XL-20261218T080736Z/profile-flux-flux32m64n_trim_chunk16_s1_loop_interleave@native.csv) ·
[TensorForge counters](../../results/seissol-reuse-XL-20261218T080736Z/profile-tensorforge.csv)

## Final native-layout XL comparison

Job 17301 repeated the comparison on the same physical RTX 5060 Ti with Q
and I already in the padded SeisSol layout for all four arms. Each had the
same logical FP32 inputs as the earlier XL run. Triton included its
coefficient packing and GPU sparsity check in the timed call. The reviewed
TensorForge baseline used its native coefficient format and pointer tables.

| Implementation | Round 1 GPU median | Round 2 GPU median |
| --- | ---: | ---: |
| Aligned, trimmed Triton | 11.571 ms | 11.521 ms |
| TensorForge CUDA | 11.961 ms | 11.937 ms |
| Trimmed Triton with unrolled direction loop | 11.964 ms | 11.888 ms |
| Previous trimmed Triton | 12.857 ms | 12.847 ms |

The aligned variant ran 1.034× and 1.036× as fast as TensorForge. The
within-round 95% bootstrap intervals were [1.030, 1.037] and [1.033, 1.041].
The alignment change reduced time by about 10% against the previous trimmed
variant with the same native field layout. In the warm Nsight Compute
application ranges, each of those Triton variants moved 3.70 GB at DRAM.
The aligned version used wider stores, reduced L2 traffic from 9.19 to
8.74 GB, and used 96 registers per thread in the volume kernel, down from
128. TensorForge moved 3.71 GB at DRAM in the same profile series.

The fastest variant is
`flux32m64n_trim_chunk16_s1_loop_aligned_interleave` in `flux_reuse.py`.
Use `flux:flux32m64n_trim_chunk16_s1_loop_aligned_interleave@native` in the
staged CLI runner. All 54 NumPy checks passed, including repeated updates,
FP64 and strided checks, and the Triton fallbacks for changed coefficient
patterns. The CLI compiled reference passed on the first and later call of
every timing series. The benchmark-layout result above remains a separate
comparison measured with the ordinary field strides.

[Final XL summary](../../results/seissol-reuse-XL-native-20261218T083253Z/summary.csv) ·
[Raw samples](../../results/seissol-reuse-XL-native-20261218T083253Z/samples.csv) ·
[Speedup confidence intervals](../../results/seissol-reuse-XL-native-20261218T083253Z/speedups.csv) ·
[Aligned Triton counters](../../results/seissol-reuse-XL-native-20261218T083253Z/profile-flux-flux32m64n_trim_chunk16_s1_loop_aligned_interleave@native.csv) ·
[NumPy checks](../../results/seissol-reuse-XL-native-20261218T083253Z/numpy.jsonl)

## Whole benchmark call on the ordinary layout

Use this comparison for the case-study runtime figure. Job 17369 reran the
nine archived Triton versions, two-stage FP16, the installed Triton kernel,
three flux-first variants, and TensorForge. All 15 arms used the same
442,500-cell FP32 inputs and CLI GPU-event timer on one RTX 5060 Ti. The
timer included the existing TensorForge adapter's packing, generated CUDA
kernel, and output copy-back. All 45 NumPy checks and the first and later
compiled-reference checks passed. There were 20 retained samples after one
warmup per arm per round, with the second round in reverse order.

| Implementation | Round 1 GPU median | Round 2 GPU median |
| --- | ---: | ---: |
| Original Triton port | 233.298 ms | 232.766 ms |
| Installed Triton | 21.292 ms | 21.302 ms |
| Flux-first reuse | 14.514 ms | 14.530 ms |
| Aligned flux variant | 14.619 ms | 14.640 ms |
| **Unrolled flux variant** | **12.698 ms** | **12.754 ms** |
| TensorForge with benchmark-layout adapter | 50.320 ms | 50.309 ms |

The best ordinary-layout variant is `flux32m64n_trim_chunk16_s1_interleave`.
Its speedup over the full TensorForge call was 3.963× and 3.944×, with
within-round 95% bootstrap intervals of [3.957, 3.967] and [3.934, 3.949].
The native-layout section reports the separate experiment in which all
field arrays were in SeisSol's layout at the start of the call.

[Matched GPU figure](../../case_study_data/figures/seissol_tensor_contraction_runtime_ordinary.pdf) ·
[All 15 timing summaries](../../results/seissol-reuse-XL-ordinary-all-20261218T124900Z/summary.csv) ·
[Raw samples](../../case_study_data/raw/seissol_xl_ordinary_samples.csv)

## Comparing both layouts in the report

On the ordinary CLI call, Triton took **12.73 ms** and TensorForge took
**50.31 ms**, including its input repacking and output copy-back. With Q and I
already stored in SeisSol's padded layout, the best Triton variant took
**11.55 ms** and TensorForge took **11.95 ms**. The two layouts favor different
Triton variants. Each comparison uses identical logical inputs within one
GPU allocation. The two allocations used different RTX 5060 Ti cards.

[Two-panel figure](../../case_study_data/figures/seissol_layout_comparison.pdf) ·
[Figure table and caption](../../case_study_data/figures/seissol_layout_comparison.md)

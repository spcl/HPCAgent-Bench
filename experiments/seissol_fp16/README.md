# SeisSol FP16 tensor-core experiment

This experiment keeps the order-seven in-place volume update and the archived
sparse flux kernel. The benchmark interface and scratch use FP32 for FP32 calls.
The stiffness GEMMs round each operand to FP16 and accumulate in FP32. The
compensated variants also multiply each operand's rounded residual by the other
operand's high part. FP64 calls use the archived sparse scalar fallback.

The masked stiffness tiles include the tail of the 84 basis rows and reduction
columns. The compact field layout maps tile column `n` to cell `n // 9` and
quantity `n % 9`. The explicitly padded variant uses a width of 16 per cell
and masks quantities 9 through 15 on load and store. Packed variants instead
collect each 16-row tile's union of live reduction indices and pack the high
and residual coefficient operands once per call.

For one real field position, across all three directions, the official mask
has 3,920 live stiffness products. Occupied 32-row tiles schedule 15,360
products per dot. Occupied 16-row tiles schedule 13,824, and packing the live
columns into 16-wide reduction tiles brings that count to 11,520. Compensation
uses three dots. Padding every cell to 16 quantities multiplies the field-axis
work by 16/9. These are mapping counts before any final field tile tail, as
opposed to dynamic instruction or DRAM estimates.

## Results

The 16-row, 32-column, two-warp tile is the default in the experimental source.
On the final 442,500-cell XL comparison on one RTX 5060 Ti, the device medians
were as follows.

| Stiffness path | Forward round (ms) | Reverse round (ms) |
| --- | ---: | ---: |
| Matched sparse scalar | 31.631 | 29.760 |
| Compensated FP16, two warps, 32 field columns | 29.831 | 29.394 |
| Compensated FP16, two warps, 64 field columns | 31.922 | 30.100 |
| Compensated FP16, four warps, 32 field columns | 33.139 | 33.029 |

The winning FP16 tile took 5.7% and 1.2% less time than scalar in its two
rounds. The within-round 95% bootstrap intervals for FP16 time divided by scalar
time were [0.935, 0.953] and [0.984, 0.995]. The forward-to-reverse shift
in the scalar median shows why those intervals should be read per round.
The Nsight Systems traces put median summed stiffness time at 21.19 ms
with four warps and 17.41 ms with two warps for the 32-column tile. The
respective flux times were 11.01 and 11.05 ms. PTX and SASS record FP16 inputs
with FP32 accumulation and `HMMA.16816.F32` for both tilings.
The archived XL sources corresponding to this table are saved under
`results/seissol-fp16-XL-warps-20261216T193333Z/sources/`.

Plain FP16 emitted tensor instructions but failed 13 of 34 NumPy checks in
the L screen. Compensation passed all 34 checks for the two-warp XL variants
and both harness validation rounds. The explicit per-cell 16-quantity layout
took about 44.2 ms in the first XL comparison. In the L screen at equal
32-row, 32-column geometry, this padding raised the FP16 time from 7.81 to
10.11 ms. Packing the live reduction columns also slowed down on L despite
reducing the scheduled tensor products.

## Reproduce

`stage.sh` freezes each variant into a new result directory and stages the
archived SeisSol harness, resident-input adapter and validation probe. The
runner checks the source hashes and requires a Slurm allocation. Use L to
screen layouts and XL for the final matched benchmark.

```bash
out="$PWD/results/seissol-fp16-L-$(date -u +%Y%m%dT%H%M%SZ)"
variants=(plain compensated compensated16 compensated64 padded16 scalar blockgemm)
bash experiments/seissol_fp16/stage.sh "$out" "${variants[@]}"
sbatch --account=dphpc --partition=jobs --gpus=5060ti:1 --nodelist=studgpu-node01 \
  --cpus-per-task=3 --mem=24G --time=00:35:00 --output="$out/slurm-%j.log" \
  "$out/run.sbatch" "$out" L "${variants[@]}"
```

Substitute XL for L and pass the selected L-validated sources and controls
for the final comparison. Freeze the exact validated sources in the new
directory and regenerate the source manifest if the working files have changed.
Set `SEISSOL_PROFILE_VARIANTS` to a space-separated list of variant names
to save Nsight Systems traces after XL timing.

The NumPy probe covers the full requested FP32 preset, smaller FP64 inputs,
strides, coefficient edge cases and repeated updates. The harness validates
the compiled reference on the first and a later call. Each round retains 20
calls after one configured warmup. XL runs in forward and reverse order
within the same allocation. Internal allocation and packing are part of the
ordinary GPU call. Setup JSON records initial upload, first call and input
refresh separately.

Run `.venv/bin/python experiments/seissol_fp16/analyze.py "$out"` after the
job. The archived summarizer exports raw host and device samples, variance,
and 95% percentile bootstrap intervals from the ledger. The analysis script
uses the same-round scalar samples for runtime ratio intervals and extracts
per-update CUDA kernel durations from any exported Nsight Systems traces.

## Measurement artifacts

| Slurm job | Workload | Result directory |
| --- | --- | --- |
| 16261 | L, precision and padding screen | [L screen](../../results/seissol-fp16-L-20261216T190320Z/) |
| 16263 | L, packed live columns | [Packed columns](../../results/seissol-fp16-L-packed-20261216T190514Z/) |
| 16272 | XL, four-warp FP16 and controls | [First XL comparison](../../results/seissol-fp16-XL-20261216T191216Z/) |
| 16282 | L, two-warp tile widths | [Warp screen](../../results/seissol-fp16-L-warps-20261216T192230Z/) |
| 16296 | XL, two-warp finalists and controls | [Warp comparison](../../results/seissol-fp16-XL-warps-20261216T193333Z/) |

Use `screen.tsv` and the NumPy JSON files for correctness, `status.csv` and
`samples.csv` for the compiled-reference timing campaign, and
`whole-summary.csv` and `time-relative-to-scalar.csv` for results. Read
`stage-samples.csv` as profiler data for interpreting kernel time. GPU UUID
and CPU affinity appear in each Slurm log. Compare ratios within a job and a
round. Bootstrap intervals reflect sample variability in that round.

## Fusion experiments

| Order | Variants | What changes |
| --- | --- | --- |
| Stiffness first, sparse flux | `stiff3`, `stiff2pad`, `stiff7` | Own complete cells inside a program. Gather the nine accumulated quantities for sparse flux. Compare 3 compact cells, 2 padded cells, and 7 compact cells. |
| Flux first | `flux3`, `fluxcompact` | Apply sparse flux to the input in FP32, then feed the result into the compensated stiffness dot. Compact packing can split a cell across programs because each program computes its own flux operands. |
| Coefficients first | `coeff32`, `coeffpack32` | Combine stiffness and flux into a block-sparse operator once per call. Compare native input strides with a basis-major packed FP16 high/residual layout. |
| Stiffness first, tensor flux | `tensorflux3`, `tensorflux2` | Use a block-diagonal flux tile, one block per cell, in a second compensated tensor product inside the program. Compare compact and padded cell layouts. |

On the official order-seven sparsity pattern, the two-stage control issues
124,416 stiffness product slots per real cell per dot before the final
field tile tail. Owning three cells in a 32-column tile raises that count
by about 18.5%. Seven cells in a 64-column tile increase it by about 1.6%.
Two cells padded to 16 quantities each increase it by about 77.8%.
The coefficient-first operator has 40,320 nonzero entries and schedules
110,592 product slots per cell per dot over the occupied 16-by-16 tiles. This
count excludes its per-call operator construction and optional input packing.
The original two-stage scratch is written and read between kernels. Removing
that scratch eliminates those logical global accesses. The DRAM savings depend
on cache reuse.

Stage the fusion variants the same way as the stiffness experiments, with
`twowarp32` as the control. Use `analyze.py --control twowarp32 "$out"` to
compare against the matching two-stage FP16 samples.

### L screen

All nine candidates passed the 34-case NumPy probe and both harness
compiled-reference checks on L. The table reports GPU event medians for
90,762 cells with 20 retained calls per variant. Each screen had its own
matching two-stage control.

| Screen | Variant | Variant (ms) | Control (ms) |
| --- | --- | ---: | ---: |
| Fusion order | Stiffness first, 3 compact cells | 4.977 | 6.637 |
| Fusion order | Stiffness first, 2 padded cells | 6.670 | 6.637 |
| Fusion order | Stiffness first, 7 compact cells | 4.781 | 6.637 |
| Fusion order | Flux first, 3 compact cells | 6.860 | 6.637 |
| Fusion order | Flux first, flat compact tile | 6.465 | 6.637 |
| Coefficients first | Native input strides | 81.208 | 6.673 |
| Coefficients first | Packed input | 24.554 | 6.673 |
| Tensor cores for flux | 3 compact cells | 5.690 | 6.618 |
| Tensor cores for flux | 2 padded cells | 7.001 | 6.618 |

The raw directories for the L screens are [fusion order](../../results/seissol-fp16-L-fusion-20261216T200352Z/),
[coefficients first](../../results/seissol-fp16-L-operator-20261216T200543Z/), and
[tensor flux](../../results/seissol-fp16-L-tensorflux-20261216T200741Z/).
The [XL run](../../results/seissol-fp16-XL-fusion-20261216T201430Z/) uses the
exact L sources for the two fastest shared-memory layouts and the fastest
tensor-flux layout, plus the two-stage control.

### XL benchmark

The seven-cell stiffness-first kernel is the default fusion variant.
All four arms passed 34/34 NumPy checks on XL, including the full FP32
442,500-cell input and the smaller FP64 cases. Each arm passed both
compiled-reference checks in each round.

| Variant | Forward device median (ms) | Reverse device median (ms) |
| --- | ---: | ---: |
| Two-stage FP16 control | 29.397 | 29.412 |
| Stiffness first, 7 compact cells with shared-memory exchange | 21.360 | 21.327 |
| Stiffness first, 3 compact cells with shared-memory exchange | 22.194 | 22.222 |
| Tensor cores for stiffness and flux, 3 compact cells | 26.062 | 26.053 |

Seven-cell fusion reduced median call time by 27.3% and 27.5%.
The corresponding within-round 95% intervals for fused time divided by
control time were [0.7255, 0.7282] and [0.7242, 0.7259]. Its FP32
stiffness accumulator is staged through shared memory and its binary uses
4,096 bytes of shared memory per program. The instruction-evidence.tsv
file records the full-XL binary hash and tensor instructions.
The Nsight Systems traces show 348 launches for the two-stage control
and three for the seven-cell variant, including coefficient and flux
metadata preparation. Median summed kernel durations were 17.43 ms
for control stiffness, 11.06 ms for control flux and 20.77 ms for the
combined stiffness and flux kernel.

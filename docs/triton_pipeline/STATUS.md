# Status

Last updated: 2026-11-29. Update this file in the same commit as the change it describes.

## Base

- HPCAgent-Bench **1.0.5** (upstream tag `v1.0.5`), branch `main` of `emirtom/HPCAgent-Bench`.
- Timing: the child clock (1.0.5's default). Only runs made with 1.0.5 are compared; everything measured before
  2026-11-28 is history.
- Upstream's shipped scientific Triton kernels are removed; every kernel is ours (see DECISIONS.md).

## Kernels

Done (14), all validated, all still to be **re-measured on 1.0.5**:

| kernel | dwarf | from | report |
|---|---|---|---|
| reduce_2d | dense_linear_algebra | ported from the pre-v1.0.0 work | - |
| conv_2d, harris_corner, laplacian_stencil_3d | structured_grids | ported | - |
| ls3df_fragment_patch_density, ls3df_lda_xc_potential, rk4_ensemble, rk45_ensemble | map_reduce | ported | - |
| jacobi_1d, jacobi_2d, heat_3d, fdtd_2d, hdiff, conv_3d | structured_grids | batch sg1 | [reports/sg1.md](reports/sg1.md) |

Pool: **158** kernels without a Triton file (`helpers/scripts/triton_pipeline/todo.sh --count`).

## Claims

Add a row before starting a batch and push it to `main`; remove it when the batch is merged or dropped.

| kernels | who | branch | since |
|---|---|---|---|
| - | - | - | - |

## Next

1. Re-measure the 14 done kernels on 1.0.5 (S, M, ncu) so later batches compare against 1.0.5 numbers.
2. Batch sg2, non-BLAS structured grids: vadv, stencil_3d, hotspot, hotspot_3d, max_filter, srad.
3. Build OpenBLAS on the student cluster (known-issues 6). About 65 pool kernels need BLAS and wait for it.
4. `probe.py`/ncu support for sparse inputs, before the sparse kernels.
5. Euler Numba baseline at L (`euler_cpu_baseline.sbatch`) once Euler's Slurm works; adapt
   `examples/sc_triton/gpu_triton.sbatch` to the student cluster for the GPU side of the L report.
6. Record the host (and the bench version) in every ledger row (known-issues 13).
7. Re-measure the L2 ceiling with reads and writes (laplacian reached 103% of the read-only 2096 GB/s).
8. bf16 numbers once HPCAgent-Bench 1.0.6 (bf16 fix, upstream issue spcl/HPCAgent-Bench#278) is released.

## Open questions for the supervisor

- CPU baseline: one NUMA domain or one socket per kernel? The code times one domain unless
  `judge.cpu_slots_per_node` is 1 (known-issues 2); our Euler job uses all 48 cores.
- The 1.0.5 Euler recipe's `run-framework` line has no `-p`, `-d` or `-r`; our job adds `-p L -d fp32-if-allowed
  -r 20` as in `docs/sample_sc_triton.md`. To confirm.

## Workstreams

- Pipeline and automation (toward one API call per kernel): two people.
- Kernels and benchmarks: one person, through the batch workflow.
- Experiments: pipeline iterations (hypothesis feedback loop) against independent LLM runs, one person.

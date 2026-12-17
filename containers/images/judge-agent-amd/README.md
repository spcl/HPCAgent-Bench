<!-- Copyright 2026 ETH Zurich and the HPCAgent-Bench authors. SPDX-License-Identifier: GPL-3.0-or-later -->
# judge-agent-amd: traps of the AMD images

The AMD judge and agent images (`judge-agent-amd` and `judge` roles, Beverin's `mi300` and `mi200` partitions) carry
fixes for defects that pass a build and fail only at run time, on another node or under a profiler. Read this before
changing the Dockerfile, the EDF templates, `mpi_gpu_check.sh` or `verify_image.py`. Building, verifying and promoting
the images: [containers/README.md](../../README.md#amd-beverin). What every image carries:
[IMAGE_REQUIREMENTS.md](../IMAGE_REQUIREMENTS.md).

## MPI and Slingshot

- MPICH is built against `hwloc +pci`, and the build gate refuses a hwloc without PCI support: without it MPICH finds
  no cxi NIC and every cross-node `MPI_Init` aborts in `mpir_hwtopo.c`. One-node checks pass either way, so a
  candidate passes `containers/images/mpi_two_node_check.sbatch` on two nodes before promotion.
- Ranks on one host start with `mpiexec -launcher fork -hosts localhost`. Without `-hosts`, Hydra reads the Slurm
  allocation and dies of SIGFPE in a one-node step of a multi-node job.
- The provider probe disables single-host mode, which skips cxi, and reads only MPICH's `libfabric provider:` line.
  On a Slingshot node a non-cxi provider fails the check.
- The build gate reads `libmpi.so`'s own NEEDED entries (`ldd` is transitive): it must NEED `libamdhip64`.

## Profilers

- Every traced child runs without `LD_PRELOAD` (`gpu_profiling.rocprof_env`) and with `OMP_TOOL=disabled`. Under the
  EDFs' mimalloc and hwloc preload, rocprofv3's ring buffer fails to mmap at exit and its signal handler hangs; as an
  OMPT tool it crashes OpenMP-offload builds.
- rocprofv3 hangs the same way when run from an unwritable directory. Every check runs from its probe's temporary
  directory, as the harness does.
- likwid is built from a pinned upstream commit with `ACCESSMODE=perf_event`: Ubuntu's likwid does not know the
  MI300A CPU, and a container reaches no MSR.

## Builds

- The Dockerfile names gcc's variants wherever it looks up the prefix: a bare `gcc@16.2.0` also matches the external
  gcc and `spack location -i` refuses it.
- `build_and_verify.sbatch` takes its node exclusively, at most one spack job per 8 GB, or the llvm and petsc links are
  OOM-killed.
- A failed verify of one role clears every role's pass, so no candidate is promoted on a stale marker.

## Operating

- Never wrap `build_and_verify.sbatch` or `verify_image.sbatch` in an `srun` step: their inner steps then wait for the
  outer step's CPUs until the time limit. Every inner step is `--nodes=1 --ntasks=1`.
- A push deletes the local `.oci.tar`; a verifier built after it takes its judge from the registry tag.
- Promotion renames the candidate. A run that must outlive it names a hard link to the candidate.
- The verifier records the checkout's HEAD: build from a clean tree at the release commit.
- The in-image unit suite follows CI's split: `tests/test_e2e_numerical.py` apart, one backend set per run, with
  `--timeout=900`.
- `tests/worker_slot.py` gives each xdist worker one GPU and its share of the cores before any device runtime loads.
  The jax and Triton reference tests each share one `xdist_group`: several jax or mixed GPU processes on one MI300A
  device fault every process on it. The judge runs one grade per GPU and is not affected.

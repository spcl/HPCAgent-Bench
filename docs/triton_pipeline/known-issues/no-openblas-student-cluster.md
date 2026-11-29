# No OpenBLAS on the student cluster: BLAS kernels can't be validated there (BLOCKER)

Status: open

- **What happens:** neither the login node nor the 5060 Ti compute nodes have OpenBLAS (`pkg-config openblas`
  fails; only the reference `libblas.so` is installed). Validating a kernel whose C reference calls `cblas_*` fails:
  `RuntimeError: gemm_fp64.c calls cblas_*, but no BLAS links for c here (libraries.yaml blas: pkg-config openblas and
  a trial link found none)`. Confirmed with `run-framework -f cc -b gemm -p S` on studgpu-node01, 2026-11-25.
- **Scope:** about 65 of the 163 pool kernels use matmul/dot/linalg in their NumPy reference (gemm, atax, cholesky,
  lu, cg, gmres, spmv, …). That's a heuristic count; every one of them likely hits this.
- **Fix (to do):** build OpenBLAS from source into `$PIPELINE_ROOT/opt/openblas` on a compute node and point
  `PKG_CONFIG_PATH` (and `LD_LIBRARY_PATH`) at it in `gpu_run.sh` and the final `gpu_triton` run. Until then, batch
  only kernels that don't need BLAS. Our 8 kernels are not affected.

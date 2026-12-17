<!-- Copyright 2026 ETH Zurich and the HPCAgent-Bench authors. SPDX-License-Identifier: GPL-3.0-or-later -->
# What every image must carry

The specification the Dockerfiles in this directory implement. Build commands are in
[`containers/README.md`](../README.md). Each image is built by one Dockerfile and carries the toolchains and the
Python it builds from source against them (numpy and scipy on its OpenBLAS, mpi4py on its MPICH, cupy for ROCm).
Every other locked Python package changes too often to bake: a job installs it at start from the job's `uv.lock`
into a node-local venv (`lib/launch_venv.sh`, the image's ENTRYPOINT; below). Nothing is reached through a
`PYTHONPATH`.

| image | base | serves |
|---|---|---|
| `judge-agent-amd` (targets `agent`, `judge`) | `rocm/pytorch` ROCm 7.2, py3.12, x86_64 | judge and agent on MI250X, MI300 and MI355X, one image |
| `judge-agent-cuda` (targets `agent`, `judge`) | NGC PyTorch 26.09 (CUDA 13.4.1, py3.12), aarch64 or x86_64 | judge and agent on GH200 (aarch64, sm_80-sm_120); on x86-64-v3 hosts with sm_75-sm_120 GPUs (x86_64) |
| `judge-agent-cpu` (targets `agent`, `judge`) | `ubuntu:24.04`, x86_64 or aarch64 | judge and agent on any CPU node |
| `sglang` | vendor SGLang ROCm 7.2 (MI300) | qwen38, kimi on beverin mi300 |
| `vllm` | official vLLM 0.28.0 ROCm | oss120b on mi300, qwen38 on mi200 |
| `vllm-cuda` | `vllm/vllm-openai:v0.28.0-aarch64-cu129` | qwen38, kimi, oss120b on Daint |

Neither target contains `hpcagent_bench` (it ships the references agents are graded against); the `judge` EDF mounts
the checkout at `/opt/hpcagent-bench` (`tests/test_judge_package_mount.py`), from which a judge job's launch venv
installs it editable and the judge reads `third_party/KernelBench`; an agent's never does. Held-out tests are in no image
(`helpers/scripts/checks/check_no_hidden_in_image.py`).

**The launch venv.** Every container step starts through `lib/launch_venv.sh` (EDF `entrypoint = true`). On a node's
first step it runs `uv sync --frozen` from the checkout's `uv.lock` with the image's `/opt/launch/sync.args` into a
venv under the host's `/dev/shm`, keyed by the lock, the arguments and the image build; later steps with the same pins
reuse it. A `.pth` lists the image's site-packages after the venv's own, and every wheel's bundled libgomp is linked to
the image's. `HPCAGENT_BENCH_IMAGE_PYTHON` names its python; the EDFs set no `PATH`, `VIRTUAL_ENV` or interpreter.

AMD and CUDA stay separate images: different base, architecture, compiler (`hipcc` vs `nvcc`), cupy build and library
backends. Every judge/agent image uses its base's Python 3.12 and installs Python only through `uv sync --frozen
--exact` from `uv.lock` into its own `/opt/venv`, so numpy, scipy and pandas are the versions the host grades with
(`/usr/local/share/image-provenance`). The host venv and CI run a newer Python: a result that differs between host
and container can be the interpreter.

## Toolchain (every judge/agent image)

The tables in this section and the next describe the GPU images (`judge-agent-amd`, `judge-agent-cuda`).
`judge-agent-cpu` is lightweight on purpose and carries a subset, listed under "Platform notes": binary LLVM 22 from
apt, no Open MPI, no ppcg, no PETSc, SLEPc, hypre or MAGMA. No kernel needs those to grade (`jfnk_bratu` names PETSc
only as provenance).

| what | requirement |
|---|---|
| compilers | gcc 16 with Graphite (host C/C++/Fortran; not an offload compiler), LLVM 22 with MLIR, Polly, flang and OpenMP offload; `CC`/`CXX`/`FC` set explicitly (a stale configure cache beats `PATH`) |
| vendor compiler | `amdclang` on AMD; NVHPC (`nvc`, `nvc++`, `nvfortran`) on CUDA, the only OpenACC path |
| BLAS | spack OpenBLAS 0.3.30 `threads=openmp +dynamic_dispatch` owns `libblas.so.3`, `liblapack.so.3`, `libcblas` and `liblapacke`, gated by `containers/images/lib/blas_gate.sh`; numpy and scipy are rebuilt from source against it (`lib/numpy_on_openblas.sh`) and numba runs `NUMBA_THREADING_LAYER=omp` |
| OpenMP | one runtime per process, chosen by toolchain family: an OpenMP context per family under `/opt/omp` (`lib/omp_contexts.sh`). `gnu` (the default) links every libgomp copy to the compiler's; `llvm` (clang, flang, hipcc, amdclang, Polly, offload, numba) uses libomp and a second spack view built `%llvm` of every library that reaches an OpenMP runtime; `nvhpc` (CUDA) uses libnvomp. `lib/openmp_gate.py` checks each context maps exactly one runtime, in the Dockerfile and in `verify_image.py`. See "Judge fault: a second OpenMP runtime" in `docs/anti_cheat.md` |
| MPI | spack MPICH, GPU-aware for the platform, `device=ch4 netmod=ofi` (no `+slurm`: built-in PMI-1/2, any host Slurm), wrappers in `/opt/view/bin` ahead of every other MPI; Open MPI 5 beside it under `OPENMPI_ROOT`, not on `PATH` |
| collectives | RCCL (`librccl.so` + `libnccl.so` alias) on AMD, NCCL on CUDA; no net plugin (see Fabric) |
| polyhedral | `polycc` (Pluto `dc46216`, clang 17) and `ppcg` (`7cbf785`, own prefix `/opt/ppcg-install` so its isl never replaces Pluto's `libisl.so.23`); ppcg emits CUDA only, so AMD also needs `hipify-perl` |
| profilers | `perf`; PAPI with `perf_event` (+ `cuda`/`nvml` on CUDA, `rocm`/`rocm_smi` on AMD); AMD `rocprofv3`, `rocprof-sys`, `rocprof-compute`; CUDA `ncu`, `nsys` |
| harnesses | baked: uv and node from `agent/harness/pins.env`; the CLI and the harness venvs install at launch (see "Agent harness pins" in `containers/README.md`); none of those venvs may import `hpcagent_bench` |
| crawl4ai | chromium's system libraries (`playwright install-deps`); the browser itself follows the locked playwright, so a judge with web search provisioned fetches it at start |

Offload matrix:

|  | AMD (gfx942, gfx90a) | NVIDIA (sm_90) |
|---|---|---|
| OpenMP offload | LLVM `amdgcn` | LLVM `nvptx` |
| OpenACC | not supported | NVHPC only |

Each is hard-gated by linking a binary that carries a device image (`nvc -acc` must report GPU code).

## Libraries (what DaCe codegen and agents can link)

Missing libraries become link errors at grading time. Source of truth for DaCe:
`dace/libraries/*/environments/`; for agents: `hpcagent_bench/envs/libraries.yaml`.

* **All images:** OpenBLAS, LAPACK, ScaLAPACK, tblis, HPTT, FFTW3, MPI, TBB, mimalloc, libmvec, SLEEF 3.8 (shared
  and static, `lib/install-sleef.sh`),
  ska_sort, Eigen, HDF5, PyTorch.
* **GPU judge/agent images:** MAGMA, SuiteSparse, SuperLU and SuperLU_DIST, MUMPS, STRUMPACK, PETSc
  and SLEPc (GPU-enabled in the llvm context, asserted `PETSC_HAVE_HIP`/`PETSC_HAVE_CUDA` and not MPIUNI), hypre,
  ARPACK-NG, METIS, ParMETIS, Scotch. PETSc builds in its own layer.
* **AMD:** rocBLAS, hipBLAS, rocSOLVER, rocFFT, hipFFT, hipSPARSE, hipTENSOR, hipCUB + rocPRIM,
  rocThrust, rocRAND. No Intel MKL: its libiomp5 would be a second OpenMP runtime.
* **CUDA:** cuBLAS, cuFFT, cuSOLVER, cuSPARSE, cuTENSOR, CUB, Thrust, cuRAND. No MKL.
* **CPU:** the sequential solvers from the distribution (UMFPACK, SuperLU, MUMPS-seq, ARPACK, METIS,
  Scotch) and MPICH-flavoured ScaLAPACK/HDF5; no distributed or GPU solvers.

A HIP build must never see vendored NVIDIA CUB; `gpucub.cuh` alone chooses the backend.

## Frameworks (judge/agent images)

Every adapter in `hpcagent_bench/frameworks/*_framework.py` must import: cupy, dace, jax, numba,
pluto, triton, tvm, plus numpy, scipy and torch as baselines, and the locked pythran. The final gate imports each
and prints the locked numpy/scipy/pandas/astunparse versions.

* cupy: the lock's wheel on CUDA, a HIP source build (part of the `amdgpu` extra) on AMD; jax: the plugin for the
  base's CUDA major, and AMD's ROCm 7.2 wheels (a flat index in `[tool.uv.index]`) on AMD.
* torch and triton: the lock's, from PyTorch's index on CPU and CUDA (cpu, cu132) and AMD's repo.radeon.com ROCm 7.2
  page on AMD, whose torch links the image's `/opt/rocm` rather than bundling a second HIP runtime and RCCL.
* dace: DaCe extended as the PyPI release `dace-extended` that `uv.lock` holds, installed by the launch venv: a
  moved pin needs no rebuild.
* islpy and z3 back `WavefrontSkew` and the `LoopToMap` dependence proof. islpy is a hard import of
  `dace.sdfg.analysis.polyhedral_isl`, so importing it is the check; the z3 gate fails closed and silent, so
  the build asserts `smt_dependence.has_z3()`, not merely the import.

## Load-bearing details

* **No `dace` directory in the CWD.** A plain `dace/` directory on `sys.path` shadows the installed
  dace with another source. `verify_image.py` probes from `/`, and the EDFs set
  `PYTHONSAFEPATH=1`, which keeps the CWD off `sys.path`.
* **rocprof-compute runs in its own venv.** ROCm installs the tool without its Python dependencies,
  and installing its `requirements.txt` into the image environment pins `astunparse==1.6.2` (moving
  the graded stack) and still fails on pandas 3. `/opt/rocprof-compute-venv` carries pandas 2 and
  that `requirements.txt`; `/opt/rocm/bin/rocprof-compute` is a wrapper exec'ing it. The build fails
  if the venv cannot import its stack.
* **`rocprof-sys-sample`, never `rocprof-sys-run`:** `-run` exits 0 and writes nothing.
* **Device counters come from `rocprofv3` / `nsys`, never PAPI.** PAPI counts host CPU events only; its
  `rocm_smi` component fails to initialize device tables.
* **libomp is one symlink**, `/usr/local/lib/libomp.so`, never the LLVM libdir: that libdir also
  holds LLVM's `libgomp.so.1` shim, which would replace GNU libgomp under every gcc OpenMP binary.
  The `llvm` context's `libgomp.so.1` link to libomp lives in `/opt/omp/llvm/lib` and is put on the
  loader path only for a grading child of the llvm family (`hpcagent_bench/openmp/context.py`).
* **LD_PRELOAD (mimalloc) and `PYTHONSAFEPATH=1` are set last**, after every `RUN`.
* **The EDF restates `PATH` and `LD_LIBRARY_PATH` absolutely** (the Container Engine drops the image
  `ENV`): `/opt/gcc/bin` and `/opt/view/bin` ahead of `/usr/bin`, and on AMD `/opt/venv/bin` (the base
  venv every `uv sync` lands in). A prefix missing there is missing at run time.
* **The build mirror rewrite is removed** from the shipped image's git config.

## Fabric

No image builds or ships libfabric, libcxi or a NCCL/RCCL net plugin: they come from the node
through the Container Engine hooks the EDF enables, and a build gate fails if any of them survives
in a prefix the Dockerfile controls (a copy in the image would be found first).

* AMD EDF templates: `com.hooks.netstack.source = "artifact"` with a pinned `version` and `name`,
  `com.hooks.cxi.enabled`, `com.hooks.aws_ofi_nccl.enabled = "true"` and `variant = "rocm6"`
  (read only in host mode). Host mode (the MPI/aiter check scripts) grafts host libraries built
  against glibc 2.38, so the images must keep glibc >= 2.38.
* GH200 EDFs: `com.hooks.cxi.enabled`, `com.hooks.aws_ofi_nccl.enabled`, `variant = "cuda13"` for
  `judge-agent-cuda` (CUDA 13.4.1) and `"cuda12"` for `vllm-cuda` (CUDA 12.9): a numbered variant
  must match the image's CUDA major.
* `judge-agent-*` build a providerless libfabric only for MPICH to link against, and delete it
  before the image ships: bound by RPATH it would win over the node's and abort `MPI_Init`.
* `judge-agent-cpu` EDFs: `com.hooks.cxi.enabled` and the GH200 EDFs' `FI_CXI_*` settings. MPICH builds against
  a compile-only libfabric whose library is deleted before the image ships, and `/opt/ofi-fallback` (verbs, shm, tcp)
  sits last on `LD_LIBRARY_PATH` for a host without the hook, so the node's libfabric is found first.
* `FI_PROVIDER=cxi` goes on inference EDFs only; MPICH inherits it and aborts.
* A missing `aws_ofi_nccl` hook does not fail: NCCL/RCCL fall back to TCP sockets over `hsn*` and are
  merely slow. Multi-node checks assert `NET/OFI` in the log, never just a correct result.

## Build defaults

`build.sh` (and so `build_and_verify.sbatch`) sources `build_common.sh`. Each default is an environment knob
(`docs/configuration.md` lists them):

* **The whole node.** `build_and_verify.sbatch` takes its node exclusively; spack runs at most one job per
  `CE_GB_PER_BUILD_JOB` GB of memory (`ce_spack_jobs`), or the llvm and petsc links are OOM-killed. A cold
  `judge-agent-cuda` build can need more than the script's 12 h: pass `--time`.
* **Caches on (`CE_BUILD_CACHE=1`, `CE_LAYER_CACHE=1`).** Every finished step also goes to a layer registry on scratch,
  so a failed build resumes from its last good layer on any node. The spack binary buildcache and the uv wheel cache
  live on scratch. `CE_BUILD_CACHE=0` builds cold. The spack buildcache is unsigned: one site's scratch mirror.
* **Pull first (`CE_PULL=1`).** The script fingerprints the build inputs (`ce_build_fingerprint`: the Dockerfile
  through the target stage, the build args, the base and every copied path) and pulls `$PULL_REPO:<tag>` when its
  `org.hpcagent-bench.build-inputs` label matches; otherwise every target builds and carries the label. Uncommitted
  edits under a copied path mean no pull. `CE_PULL=only` pulls whatever the label, `CE_PULL=0` always builds.
* **The pins key their steps, not the image.** No judge-agent stage copies `uv.lock`: the build arg
  `IMAGE_PYTHON_LOCK` (the source-built groups) stands for it in the fingerprint, so a moved wheel that only the launch
  venv installs rebuilds nothing. Re-verify such a pin with `VERIFY_ONLY=1`.

## Verification

`build_and_verify.sbatch` verifies every candidate it built inside itself (`verify_image.sbatch`,
under an EDF rendered from the role's production template) before writing the `.verified` marker
`registry.sh promote` requires: `verify_image.py` (the declared
toolchain, libraries and frameworks), `selfcontained_check.py` (nothing resolves outside the image)
and, for judge profiles, `tools_launch_check.py`. `mpi_gpu_check.sh` runs what the table can only
look for:

| check | proves |
|---|---|
| multi-rank | `mpiexec -n 4` forms one communicator of size 4 with a correct allreduce (a wrapper/launcher mismatch gives four singletons) |
| GPU-aware | `MPIX_GPU_query_support(MPIX_GPU_SUPPORT_HIP)` says yes and a device pointer survives an allreduce |
| libfabric, provider | which libfabric the process mapped (`/proc/self/maps`) and that the provider is `cxi` |
| RCCL plugin | the hook's plugin is selected (`NET/OFI`, not `NET/Socket`) |
| PETSc GPU | `PETSC_HAVE_HIP` in the llvm context's `petscconf.h` |

A one-node verify cannot see the fabric across nodes. Before a judge/agent image is promoted,
`mpi_two_node_check.sbatch` runs it under its production EDF on two nodes and passes only when one communicator spans
both, a host and a GPU-aware allreduce of device buffers return the expected sums, and MPICH opened provider `cxi`.
At build time each GPU image also requires `libmpi.so` itself to NEED the vendor runtime (`libcuda.so.1`,
`libamdhip64.so`): `ldd` is transitive, and an MPL built without GPU support passes it.

On MI300A (an APU) a device-pointer exchange succeeds even without GPU-aware MPI, so the verdict
comes from the query and the libraries `libmpi.so` links, not from the data. The GPU-aware query is
`MPIX_GPU_query_support` in MPICH's `mpi.h`; Open MPI's is `MPIX_Query_rocm_support` in
`mpi-ext.h`, and a missing query is UNKNOWN, never NO. Across nodes, ranks come from
`srun --mpi=pmi2` (`cray_shasta` silently yields singletons); every MPI job asserts the world size
it got.

## Serving images

Each rebuilt inference image is smoked against the experiment's serving arguments (the
`model.*` tables of `experiments.yaml`) before promotion, not just "the server started".

* **SGLang (beverin):** `/opt/venv/bin/python3` (named by the EDF's `HPCAGENT_BENCH_IMAGE_PYTHON`), aiter with its JIT
  prebuilt into `/opt/aiter-jit` (each op called, not imported), the ROCm triton attention backend,
  the tuned `moe-configs/`, and both `--reasoning-parser` and `--tool-call-parser` for kimi (with only
  one, turn 1 returns 400).
* **vLLM (beverin):** the official `vllm/vllm-openai-rocm` v0.28.0 image for oss120b, the same release
  as GH200. `--generation-config auto`, never `vllm` (which discards the model's sampling defaults).
* **vLLM (GH200):** the official arm64 image; its build asserts the engine version, a CUDA 12.9 torch
  built for `sm_90`, every parser name the serving configs use, and that no NCCL net plugin ships.

## Platform notes

**judge-agent-cuda.** CUDA is the base's 13.4.1, a spack external whose supported host compilers include the image's
gcc 16 and LLVM 22, so no compiler waiver is set. Targets are sm_80, sm_90, sm_100 and sm_120. MPICH has no `+slurm`:
its built-in PMI-1/2 client serves any host `srun --mpi=pmi2`. NVHPC and cuTENSOR come from NVIDIA's apt repos; the
NGC base's HPC-X Open MPI stays off `PATH`. No MKL, likwid or msr-tools.

**judge-agent-cpu.** Binary packages except gcc and the MPI stack: gcc 16.2.0 from spack (the GPU images'
release), clang/flang 22 with Polly from apt.llvm.org (host OpenMP only), and spack MPICH `~slurm` with ScaLAPACK,
HDF5, Scotch, MUMPS and the GPU images' OpenBLAS. Absent by design: ROCm, CUDA, GPU-aware MPI, PETSc, SLEPc, hypre,
MAGMA and the other distributed solvers, NVHPC, ppcg, cupy and triton; a column that needs one declines. Compare
numbers within one image, never across images.

## Platform differences by design

These differ between the images on purpose; aligning them would break the platform they serve.

| difference | where | why |
|---|---|---|
| Polygeist | AMD only | its column (`polygeist_gpu`) lowers through ROCDL, which targets AMD GPUs only |
| NVHPC | CUDA only | the only OpenACC compiler |
| `MPIR_CVAR_ENABLE_GPU` and a stub `libcuda` at build time | CUDA only | the build machine has no CUDA driver |
| `FI_MR_CACHE_MONITOR` | `disabled` on AMD, `userfaultfd` on CUDA, unset on CPU | the memory-registration monitor each platform's fabric stack supports |
| netstack hook annotation | AMD only | a beverin site setting: the hook's host mode does not land there (see the AMD EDF) |
| hwloc `+pci` | required in the AMD and CUDA spack configs, `^hwloc +pci` in the CPU MPICH spec | MPICH finds the cxi NIC by its PCI bus id; every EDF also preloads the distro `libhwloc.so.15` |

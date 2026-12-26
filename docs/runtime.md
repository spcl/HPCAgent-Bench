# Runtime: install, container backends, parallelism

## Install (no sudo)

```bash
uv sync --extra dace-extended                # hpcagent_bench, the numpyto_* translators and DaCe extended
uv sync --extra cpu   # or --extra amdgpu / --extra nvgpu: everything for that hardware
uv sync --extra dev --extra gym              # tests and lint (pyright checks harness/gym_env.py, which imports gymnasium)
uv run hpcagent-bench-install-apptainer      # unprivileged Apptainer into ~/.local, optional
```

Everything except the container runtimes installs with uv. Rootless `podman` is a system package.

## Platforms

Linux and WSL2 run everything. macOS runs the native, no-container path only: Apptainer on macOS
runs inside a Linux VM, whose timings compare to neither host. `hpcagent_bench/osinfo.py` adapts
the build and run layer: `spawn` instead of `fork` for isolated calls, per-OS `ru_maxrss`, the
per-rep timeout and `RLIMIT_AS` cap on Linux only, and `-mcpu=native`/plain `-fopenmp` in place of
Linux-only flags. macOS needs a real GCC for the C/C++/Fortran baselines:

```bash
brew install gcc libomp mpich
```

A missing compiler is a scored build failure, not a crash.

## Container backends (`runtime.backend`)

The images are the `judge-agent-{cpu,cuda,amd}` Dockerfiles under `containers/images/`, tagged
`hpcagent_bench:<cpu|nvidia|amd>` (agent) and `hpcagent_bench:judge[-nvidia|-amd]` (judge); build
commands without the Container Engine are in
[containers/README.md](../containers/README.md#without-the-container-engine). Four backends run them;
select one with `runtime.backend` or `HPCAGENT_BENCH_RUNTIME_BACKEND`. The value is a runtime from the
table, `native`, or a family (`oci`, `sif`, `ce`, `native`) resolved to its first installed member in
`containers.KNOWN_BACKENDS` order; a family with no installed member resolves to its first member.
`config.yaml` sets `oci`: docker when installed, else podman, else docker.

| backend | runs | rootless | Harbor provider | use |
|---|---|---|---|---|
| `podman` | the OCI tag | yes | `podman` | laptop and HPC login node |
| `docker` | the OCI tag | no (daemon) | `docker` | laptop, cloud VM |
| `apptainer` | a SIF converted from the OCI image | yes | `singularity` | shared/HPC sites |
| `ce` | the OCI image as a SquashFS file | n/a | none | CSCS Alps; chosen by `srun --environment=<edf>`, no wrapper command |

`helpers/scripts/run_agent_in_container.sh` probes the `exec` rows in table order (`docker`, `podman`, `apptainer`)
when no backend is pinned. A Harbor run needs `docker` or `podman`: the generated tasks are compose tasks,
which Harbor's `singularity` provider cannot build, and `ce` has no Harbor provider.

```bash
# run the agent CLI inside the image; the device flags (--nv, --rocm + kfd/dri) are added per hardware
helpers/scripts/run_agent_in_container.sh cpu -- stub --kernels gemm --preset S
```

For NVIDIA GPUs podman uses `--device nvidia.com/gpu=all`,
docker `--gpus all` (`hpcagent_bench/container_backends.txt`).

## Adding a backend

A backend that wraps the command is one block of rows in `hpcagent_bench/container_backends.txt` plus one line in
`config_codes.ContainerRuntime`, which refuses a name it does not know. No shell changes. A backend is registered in this
repository; a plugin cannot add one.

| field | meaning |
|---|---|
| `family`, `kind` | what it implements; `kind=exec` is a wrapper. Row order is preference order |
| `verb` | the words after the program name |
| `programs` | the executables that implement the row, first on PATH wins (default: the row's name); apptainer's lists `singularity` too |
| `bind`, `workdir`, `env` | its flags for a mount, the working directory and a forwarded name |
| `inherits_env=1` | the runtime inherits the environment, so no `env` flag is passed |
| `rootfs_ro`, `tmpfs` | the read-only rootfs flag and the tmpfs flag of an AGENT step under `isolation.agent_rootfs=read-only`; empty names none: an image form immutable by default (a SIF), or scratch mounted as binds instead |
| `agent_hostfs` | the flags that keep the runtime's default host binds (apptainer: the home and the working directory) out of an AGENT step; empty for a runtime that binds nothing by default |
| `gpu.nvidia`, `gpu.amd` | device flags of the local launcher, which refuses other hardware without them |
| `image_form`, `image_default` | `tag` or `sif`, and the name with `{hw}` |
| `harbor_env` | its Harbor provider, empty for none |

The cluster launcher takes GPU flags from `CONTAINER_GPU_FLAGS` instead, and refuses a runtime with no `exec` row at
the first step of the job. A `kind=srun_env` backend needs shell work: EDF rendering is specific to `ce`.

## Cluster launcher: one container seam

The experiment launcher (`hpcagent_bench/cluster/run_cluster.sh` and `hpcagent_bench/launch/prepare.py`) starts every role step and
every in-container helper step through one command, `hpcagent-bench container wrap`
(`hpcagent_bench/launch/container.py`). It prints the srun options and command prefix of a role's step for the runtime
given as `--runtime` (the launchers pass `CONTAINER_RUNTIME`), so no caller branches on it:

| `CONTAINER_RUNTIME` | the step is | image |
|---|---|---|
| `ce` (default) | `srun --environment=<EDF>`, the EDF rewritten per role with that role's mounts | `*_CE_ENV` names a registered EDF |
| `apptainer` | `apptainer run --no-eval [GPU flags] --bind <mount> ... <image>` (`exec` skips the launch hook) | `INFERENCE_IMAGE`, `BENCH_IMAGE`: a `.sif` |
| `podman`, `docker` | `<runtime> run --rm --network host --env NAME ... [GPU flags] --volume <mount> <image>`; podman adds `--security-opt unmask=ALL` for the seal, docker `--security-opt seccomp=unconfined --security-opt systempaths=unconfined` (its default seccomp profile refuses the seal's namespaces, so a docker step filters no syscalls: the seal is the isolation) | an image reference |

The agent's root filesystem (the preinstalled libraries) is the one hardening a site opts into:
`isolation.agent_rootfs` (`HPCAGENT_BENCH_ISOLATION_AGENT_ROOTFS`; `writable`, the default and today's behavior,
or `read-only`) starts an AGENT step of docker or podman with `--read-only` and its scratch (`/tmp`, `/dev/shm`)
as writable tmpfs (`rw,nosuid,nodev,exec`: the launch venv's binaries and the JIT's objects run and load from
`/tmp`), and an apptainer agent with that scratch as binds (a SIF rootfs is immutable by default, so its table row
names no rootfs flag). The Container Engine's agent is read-only unconditionally (`writable = false`, set by
`container.derived_edf`), so the switch only ever hardens, never relaxes, and non-agent steps mount nothing of it. A value
that is neither spelling refuses the agent step, and the effective mode is stamped per episode in the worker's
`tokens.json` (`agent_rootfs`, the driver's `agent_rootfs_mode`) and from there in the results database
(`episodes.agent_rootfs`, `user_version` 24).

The judge image carries no `hpcagent_bench` code: its launch venv installs the package editable from
`/opt/hpcagent-bench`, with `third_party/KernelBench` read from there too, so every role
that runs it (the judge and each helper step that imports the package) gets the checkout mounted there, in addition to
its own repo mount, and the agent and the engine, which run other images, do not. The OpenMP catalog ships in the image
(`/opt/omp/catalog.json`, written at build); the CI replay and the scaling grade copy the EDF so that its
`/opt/hpcagent-bench` mount names the checkout under test. The ENTRYPOINT is the launch hook, so a container started
by hand needs what a step gets: bind the checkout there, or set `HPCAGENT_BENCH_LAUNCH_VENV=0` for the image's toolchain
and Python alone. `helpers/scripts/run_agent_in_container.sh` binds it.

All four apply one mount policy per role (the agent sees its tools and launch directory read-only and never the
checkout), keep host networking, and take site GPU flags verbatim from `CONTAINER_GPU_FLAGS`. MPI gangs
(`JUDGE_GANG_NODES`) are Container Engine only: their ranks are fresh containers the batch shell starts through the
gang relay with the Engine's fabric hooks (cxi, aws-ofi-nccl), which the other runtimes lack, so a rank would
fall back to TCP; `container gang-check` refuses them with that reason. `tests/test_container_runtime.py` builds
each runtime's command line without the runtime installed.

## HPC notes

Build off-cluster, run on-cluster. An unprivileged build needs `newuidmap`/`newgidmap` and
`/etc/subuid` ranges, which HPC systems often lack; build the SIF on a machine you control and copy
it. Running needs none of that: `module load apptainer` then `apptainer run image.sif`, or rootless
`podman`. `tests/test_packaging.py::test_apptainer_builds_and_imports` runs only where `apptainer` is on `PATH` and skips when the host lacks that tooling.

## MPI

The images ship a spack-built MPICH (with ScaLAPACK, in `/opt/view`) and `mpi4py` built against
it. MPICH is ABI-compatible with cray-mpich and runs under the Slingshot/CXI libfabric on
Alps, so one image runs single-node locally and multi-node on the cluster. The approach follows
[spcl/xaas-containers-artifact](https://github.com/spcl/xaas-containers-artifact).

```bash
# local, oversubscribed; the .mpich/.hydra wrappers never resolve to a system Open MPI
HPCAGENT_BENCH_LAUNCH_VENV=0 apptainer run hpcagent_bench-cpu.sif mpirun.mpich --oversubscribe -n 4 ./bench ...
```

Multi-node launch is in [launch.md](launch.md#problem-decomposition-p-ranks-one-kernel).

- **Residency per array.** a `place` operation puts an array in `host` or `device` memory;
  `mpi.residency` is the default. The harness scatters on the host, then copies each device tile
  to the GPU untimed. Device arrays need a `cuda`/`hip` `kernel_mpi` (or the python mpi4py + cupy
  delivery); a plain `c`/`cpp`/`fortran` kernel with a device array is a scored config error. A
  kernel may communicate through the provided comm, NCCL (nvidia image) or RCCL (amd image).
- **Distributions.** `block`, and `block_cyclic`/`cyclic` on an equal-edge processor hypercube:
  the agent picks the dimensionality, the edge follows from the rank count (`hypercube_grid`).
  Every scheme satisfies `gather(scatter(A)) == A` bit-exactly.
- **hwloc hang.** `HWLOC_COMPONENTS=-opencl,-levelzero,-gl` (`mpi.env` config key, and a default in `harness/mpi_call.py`)
  skips the hwloc plugins that hang `MPI_Init` in some sandboxes.

Single-node residency follows the delivery: `device` for `cuda`, `hip` and an OpenMP-offload setup,
`host` otherwise ([abi_contract.md](../hpcagent_bench/docs/abi_contract.md) Sec. 10).

## Parallelism: many agents, one timer

Solving and correctness checks run in parallel; timing needs the whole CPU. For Harbor runs, set
`measurement.timing_lock` to a shared path: the grader `flock`s it around each grade
(`hpcagent_bench/export/harbor.py grade`), so exactly one measurement runs at a time while agents keep solving.
The cluster deployment instead gives each judge its own node ([launch.md](launch.md)).

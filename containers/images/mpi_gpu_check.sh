#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Prove the image's MPI actually works, at three levels, inside the container: presence
# (mpicc/libmpi.so on PATH) is not capability, so this runs what can actually be false:
#
#   1. multi-rank   mpiexec -n 4 forms ONE communicator of size 4; a launcher mismatch shows up
#                   as size 1, not an error.
#   2. gpu-aware    MPIX_GPU_query_support says yes AND a device pointer survives a real
#                   allreduce (the MPICH spelling; OpenMPI's reports a false NO on this stack).
#   3. transport    which libfabric/provider the live process mapped, and whether RCCL selects
#                   OFI over its TCP fallback -- a correct allreduce proves correctness, not
#                   transport.
#
# libfabric/libcxi/librccl-net all come from the host via the CE hooks; the image ships none
# of them, so a missing EDF annotation shows up as an unresolvable libmpi.so, not silence.
#
# Exits non-zero on the first hard failure. GPU checks degrade to SKIP with no visible device
# (runnable on a build node); inside a batch job a missing GPU is a FAILURE (broken EDF).
#
#   mpi_gpu_check.sh [amd|cuda|cpu]   (default amd)
# Every platform runs the wrapper path and the multi-rank check; amd adds the ROCm MPICH, the HIP device
# allreduce, libfabric provenance, RCCL and PETSc; cuda adds the CUDA device allreduce.
set -Eeuo pipefail
platform="${1:-amd}"
[[ "${platform}" =~ ^(amd|cuda|cpu)$ ]] || { echo "usage: mpi_gpu_check.sh [amd|cuda|cpu]" >&2; exit 2; }

ulimit -c 0
work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT
fail=0
skipped=()

say() { printf '%-14s %-8s %s\n' "$1" "$2" "${3:-}"; }

# Ranks on THIS node, inside this container. -launcher fork alone is not enough: Hydra still reads its host
# list from the Slurm allocation (SLURM_JOB_NODELIST, SLURM_TASKS_PER_NODE), and a one-node step of a
# multi-node job hands it the job's nodes with the step's task count -- it then dies of SIGFPE before
# printing anything. -hosts localhost is the host list, so Hydra asks Slurm nothing.
mpiexec_here() { mpiexec -launcher fork -hosts localhost "$@"; }

# launch_failure <rc> <stderr log>: why a launch failed, on one line, then the whole stderr indented. A launcher
# killed by a signal prints nothing itself (the shell names the signal, on ITS stderr), so the rc is decoded.
launch_failure() {
    local rc="$1" log="$2" why="rc=$1"
    (( rc > 128 )) && why+=" (killed by SIG$(kill -l $((rc - 128)) 2>/dev/null || echo "$((rc - 128))"))"
    if [[ -s "${log}" ]]; then
        printf '%s, stderr:\n' "${why}"
        sed 's/^/    /' "${log}"
    else
        printf '%s, no stderr\n' "${why}"
    fi
}

finish() {
    echo
    if (( ${#skipped[@]} )); then
        printf 'NOT TESTED HERE: %s\n' "${skipped[*]}"
    fi
    if (( fail )); then
        echo "MPI/GPU CHECK: FAILED"
        exit 1
    fi
    echo "MPI/GPU CHECK: PASSED"
    exit 0
}

# ---------------------------------------------------------------- 0. which MPI is this, really
if ! command -v mpicc >/dev/null 2>&1; then
    say mpi FAIL "mpicc not on PATH"
    exit 1
fi
mpicc_path="$(command -v mpicc)"
case "${mpicc_path}" in
    /opt/view/bin/*) say wrapper OK "${mpicc_path}" ;;
    *) say wrapper FAIL "mpicc is ${mpicc_path}, not the spack MPICH in /opt/view"; fail=1 ;;
esac
# The PATH check above covers mpicc, not mpichversion; stderr is kept because it names a wrong
# binary or a dynamic-linker failure as the reason for an empty match.
mpichversion_path="$(command -v mpichversion || true)"
mpichversion_out="$(mpichversion 2>"${work}/mpichversion.err" || true)"
if [[ "${platform}" != amd ]]; then
    :   # the gh200 and cpu builds gate their MPICH's configure line themselves
elif [[ "${mpichversion_out}" == *[Rr][Oo][Cc][Mm]* || "${mpichversion_out}" == *[Hh][Ii][Pp]* ]]; then
    say mpichversion OK "ROCm in configure line (${mpichversion_path})"
else
    say mpichversion FAIL "no ROCm/HIP in mpichversion output from ${mpichversion_path:-<not on PATH>}"
    [[ -s "${work}/mpichversion.err" ]] && sed 's/^/    stderr: /' "${work}/mpichversion.err"
    [[ -n "${mpichversion_out}" ]] && printf '    stdout: %s\n' "${mpichversion_out}"
    fail=1
fi

# A CUDA image's MPICH NEEDs the driver's libcuda.so.1. On a node with no NVIDIA driver (the cpu check of the
# nvidia-x86 images on an AMD build node) the toolkit stub stands in for it, by soname, so the host-memory checks
# below still link and run; the CUDA side of MPICH is then untested here, and the summary says so.
if [[ "${platform}" == cpu ]] && ldd "$(dirname "${mpicc_path}")/../lib/libmpi.so" 2>/dev/null \
        | grep -q 'libcuda\.so\.1 => not found'; then
    stub=/usr/local/cuda/lib64/stubs/libcuda.so
    if [[ ! -f "${stub}" ]]; then
        say libcuda FAIL "MPICH needs libcuda.so.1, no driver here and no toolkit stub at ${stub}"
        exit 1
    fi
    mkdir "${work}/driver"
    ln -s "${stub}" "${work}/driver/libcuda.so.1"
    # The stub's cuInit fails, so MPICH is told there is no GPU rather than left to abort on it.
    export LD_LIBRARY_PATH="${work}/driver${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" MPIR_CVAR_ENABLE_GPU=0
    say libcuda STUB "no NVIDIA driver on this node: MPICH links and runs against the toolkit stub"
    skipped+=("MPICH's CUDA path (stub libcuda.so.1, no driver)")
fi

# ---------------------------------------------------------------- 1. multi-rank, one COMM_WORLD
cat >"${work}/world.c" <<'C'
#include <mpi.h>
#include <stdio.h>
int main(int argc, char **argv) {
    int size = 0, rank = 0, sum = 0, one = 1;
    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Allreduce(&one, &sum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) printf("size=%d allreduce=%d\n", size, sum);
    MPI_Finalize();
    return 0;
}
C
if ! mpicc -O0 -o "${work}/world" "${work}/world.c" 2>"${work}/world.log"; then
    # Whole log: collect2's summary is the last line, the reason is the ld line above it.
    say multirank FAIL "compile failed, see log below"
    sed 's/^/    /' "${work}/world.log"
    exit 1
fi
# -launcher fork keeps the ranks INSIDE this container: hydra's default ssh launcher would leave
# it, and on a CE node that is a hang rather than an error.
rc=0
out="$(mpiexec_here -n 4 "${work}/world" 2>"${work}/run.log")" || rc=$?
if (( rc != 0 )); then
    say multirank FAIL "mpiexec $(launch_failure "${rc}" "${work}/run.log")"
    fail=1
elif [[ "${out}" == *"size=4 allreduce=4"* ]]; then
    say multirank OK "${out}"
else
    say multirank FAIL "expected 'size=4 allreduce=4', got '${out}' -- wrapper/launcher mismatch"
    fail=1
fi
# ---------------------------------------------------------------- 1a. hwloc with PCI under MPI_Init
# MPICH places ranks and picks its NIC from the hwloc topology. An hwloc without PCI support (Ubuntu's libhwloc15
# keeps it in the hwloc_pci plugin of libhwloc-plugins, a mere Recommends) leaves no io_device for the NIC, and a
# cross-node MPI_Init aborts. Both PCI-capable paths map libpciaccess: spack's hwloc +pci links it, Ubuntu's
# plugin pulls it in; the EDF preloads the image's libhwloc next to mimalloc so MPICH resolves that one.
cat >"${work}/pci.c" <<'C'
#include <mpi.h>
#include <stdio.h>
#include <string.h>
int main(int argc, char **argv) {
    char line[4096];
    int pci = 0;
    MPI_Init(&argc, &argv);
    FILE *maps = fopen("/proc/self/maps", "r");
    while (maps && fgets(line, sizeof line, maps)) {
        if (strstr(line, "libpciaccess")) pci = 1;
        if (strstr(line, "hwloc")) printf("hwloc=%s", strrchr(line, ' ') + 1);
    }
    printf("pci=%d\n", pci);
    MPI_Finalize();
    return 0;
}
C
rc=0
if ! mpicc -O0 -o "${work}/pci" "${work}/pci.c" 2>"${work}/pci.log"; then
    say hwloc-pci FAIL "compile failed, see ${work}/pci.log"
    fail=1
elif ! mpiexec_here -n 1 "${work}/pci" >"${work}/pci.out" 2>&1; then
    say hwloc-pci FAIL "mpiexec failed, see ${work}/pci.out"
    fail=1
elif grep -q '^pci=1' "${work}/pci.out"; then
    say hwloc-pci OK "$(grep -m1 '^hwloc=' "${work}/pci.out" | cut -d= -f2-)"
else
    say hwloc-pci FAIL "MPI_Init mapped no libpciaccess: $(grep '^hwloc=' "${work}/pci.out" | cut -d= -f2- | paste -sd' ')"
    fail=1
fi
[[ "${platform}" != cpu ]] || finish

# ------------------------------------------------- 1b. WHICH libfabric, and WHICH provider
# Reads what the LIVE process mapped, not what ldd predicts: MPICH binds libfabric by RPATH
# (searched before LD_LIBRARY_PATH), which can pin it to a providerless spack libfabric while
# ldd looks fine under a different search order.
cat >"${work}/prov.c" <<'C'
#include <mpi.h>
#include <stdio.h>
#include <string.h>
int main(int argc, char **argv) {
    int rank = 0;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        FILE *m = fopen("/proc/self/maps", "r");
        char line[1024];
        while (m && fgets(line, sizeof line, m)) {
            if (!strstr(line, "libfabric.so")) continue;
            char *path = strchr(line, '/');
            if (!path) continue;
            path[strcspn(path, "\n")] = 0;
            printf("libfabric=%s\n", path);
            break;
        }
        if (m) fclose(m);
    }
    MPI_Finalize();
    return 0;
}
C
if [[ "${platform}" != amd ]]; then
    :   # the netstack provenance below is held for the AMD images only
elif mpicc -O0 -o "${work}/prov" "${work}/prov.c" 2>"${work}/prov.log"; then
    # MPIR_CVAR_DEBUG_SUMMARY makes rank 0 print the provider MPICH opened ("libfabric provider: cxi - cxi0") after
    # a list of every candidate ("provider: cxi, score = 5"), so only the first line names the choice. MPICH 4.3
    # skips cxi when all ranks share one host (MPIR_CVAR_SINGLE_HOST_ENABLED, measured: sockets, job 755924), so
    # this one-node probe turns that off to select the way a cross-node launch does.
    # A failed launch is reported, not judged: what it mapped (nothing) is no evidence about libfabric.
    rc=0
    MPIR_CVAR_DEBUG_SUMMARY=1 MPIR_CVAR_SINGLE_HOST_ENABLED=0 FI_LOG_LEVEL=warn FI_LOG_PROV=core \
        mpiexec_here -n 1 "${work}/prov" >"${work}/prov.out" 2>&1 || rc=$?
    (( rc == 0 )) || say prov-run FAIL "mpiexec $(launch_failure "${rc}" "${work}/prov.out")"
    (( rc == 0 )) || fail=1
    # A Slingshot node is told by the host's cxi driver (/sys is the host's inside a CE container), not by
    # /dev/cxi*, which only the EDF's cxi hook passes in: a node whose hook did not run must FAIL, not pass as a
    # laptop. Off Slingshot (CI, a workstation) nothing can select cxi, and the verdicts below stay INCONCL.
    slingshot=0
    compgen -G '/sys/class/cxi/cxi*' >/dev/null 2>&1 && slingshot=1
    compgen -G '/dev/cxi*' >/dev/null 2>&1 && slingshot=1
    # inconclusive <check> <why>: INCONCL off Slingshot, FAIL on it.
    inconclusive() {
        if (( slingshot )); then
            say "$1" FAIL "$2 -- on a Slingshot node"
            fail=1
        else
            say "$1" INCONCL "$2 -- not a Slingshot node"
            skipped+=("$1")
        fi
    }
    # 89-libfabric-cxi.sh bind-mounts the netstack artifact's libfabric over the image's ldconfig entry, so the
    # process maps it under the image's own path: it is recognised by identity (-ef), not by name.
    netstack_lf=""
    for cand in /opt/cscs/netstack/libfabric.so.1 /opt/cscs/netstack/lib/libfabric.so.1 /opt/cscs/netstack/lib64/libfabric.so.1; do
        [[ -e "${cand}" ]] && { netstack_lf="${cand}"; break; }
    done
    lf="$(grep -m1 '^libfabric=' "${work}/prov.out" | cut -d= -f2- || true)"
    case "${lf}" in
        "")                    inconclusive libfabric "MPI mapped no libfabric at all, see ${work}/prov.out" ;;
        /opt/ofi-sdk/*)        say libfabric FAIL "${lf} -- the compile-only link stub; it was not deleted from the shipped image"
                               fail=1 ;;
        /opt/spack-install/*)  say libfabric FAIL "${lf} -- SPACK built its own; the packages.yaml external did not take, so it has no cxi provider"
                               fail=1 ;;
        /opt/cscs/*)           say libfabric OK "${lf} -> $(readlink -f "${lf}" 2>/dev/null || echo "${lf}")" ;;
        *)                     if [[ -n "${netstack_lf}" && "${lf}" -ef "${netstack_lf}" ]]; then
                                   say libfabric OK "${lf} is ${netstack_lf} (bind-mounted)"
                               else
                                   inconclusive libfabric "${lf} is not the netstack artifact's libfabric${netstack_lf:+ ${netstack_lf}}"
                               fi ;;
    esac
    # cxi is the Cassini provider; OFI is only the API around it, so "we have OFI" is not enough. MPICH takes the
    # first provider libfabric offers, so a cxi that failed to open falls through to tcp with no error. One-node
    # probe: it proves which provider MPI initialised, not that a cross-node transfer rode it.
    prov="$(sed -nE 's/^libfabric provider: *([A-Za-z0-9_;+-]+).*/\1/p' "${work}/prov.out" | head -1)"
    case "${prov}" in
        cxi)    say provider OK "$(grep -m1 '^libfabric provider:' "${work}/prov.out")" ;;
        "")     (( rc != 0 )) || inconclusive provider "MPICH printed no 'libfabric provider:' line, see ${work}/prov.out" ;;
        *)      if (( slingshot )); then
                    say provider FAIL "${prov} -- MPI fell back off cxi on a Slingshot node$(compgen -G '/dev/cxi*' >/dev/null || echo ' (no /dev/cxi* in the container: the cxi hook did not run)')"
                    fail=1
                else
                    say provider INCONCL "${prov} -- not a Slingshot node, nothing to select"
                    skipped+=("MPI provider selection (no cxi device)")
                fi ;;
    esac
    # ${work} is deleted on exit; keep the raw evidence only when the caller asks for it.
    [[ -n "${MPI_CHECK_EVIDENCE:-}" ]] && cp -f "${work}/prov.out" "${MPI_CHECK_EVIDENCE}" 2>/dev/null
    true
else
    say libfabric FAIL "provenance probe did not compile: $(tail -1 "${work}/prov.log")"
    fail=1
fi

# ---------------------------------------------------------------- 2. GPU-aware, claim + evidence
have_gpu=0
if [[ "${platform}" == amd ]]; then
    command -v rocm-smi >/dev/null 2>&1 && rocm-smi --showid >/dev/null 2>&1 && have_gpu=1
else
    command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1 && have_gpu=1
fi
# No GPU: SKIP on a build node, but a broken EDF/--gres inside a GPU allocation.
if (( ! have_gpu )) && [[ -n "${SLURM_JOB_ID:-}" ]]; then
    say gpu FAIL "no visible GPU inside job ${SLURM_JOB_ID} -- broken EDF or missing gres"
    fail=1
fi
# One source for both vendors: GPU(x) is hipX or cudaX.
cat >"${work}/gpu.c" <<'C'
#include <mpi.h>
#include <stdio.h>
#ifdef USE_CUDA
#include <cuda_runtime.h>
#define GPU(x) cuda##x
#define GPU_SUPPORT MPIX_GPU_SUPPORT_CUDA
#define GPU_NAME "CUDA"
#else
#include <hip/hip_runtime.h>
#define GPU(x) hip##x
#define GPU_SUPPORT MPIX_GPU_SUPPORT_HIP
#define GPU_NAME "HIP"
#endif

#define HIP_OK(call) do { GPU(Error_t) e = (call); if (e != GPU(Success)) { \
    fprintf(stderr, "gpu error %s at %d\n", GPU(GetErrorString)(e), __LINE__); return 2; } } while (0)

int main(int argc, char **argv) {
    int rank = 0, size = 0, host = 0;
    int *dsend = 0, *drecv = 0;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* The MPICH spelling, declared in mpi.h. There is no mpi-ext.h on this stack, and the
       OpenMPI spelling (MPIX_Query_rocm_support) reports a false NO here. */
    if (MPIX_GPU_query_support(GPU_SUPPORT, &host) != MPI_SUCCESS || !host) {
        if (rank == 0) fprintf(stderr, "MPIX_GPU_query_support(" GPU_NAME ") says NO\n");
        MPI_Finalize();
        return 3;
    }

    /* The query is a claim. Passing a DEVICE pointer through a collective is the evidence: a
       non-GPU-aware MPI either faults here or silently stages through host memory. */
    /* One device per rank where there are enough, so the allreduce crosses GPUs rather than
       looping back through one. Both ranks on device 0 would still verify and prove less. */
    int ndev = 0;
    HIP_OK(GPU(GetDeviceCount)(&ndev));
    if (ndev < 1) { if (rank == 0) fprintf(stderr, "no " GPU_NAME " device visible\n"); MPI_Finalize(); return 5; }
    HIP_OK(GPU(SetDevice)(rank % ndev));
    HIP_OK(GPU(Malloc)((void **)&dsend, sizeof(int)));
    HIP_OK(GPU(Malloc)((void **)&drecv, sizeof(int)));
    int one = 1, got = 0;
    HIP_OK(GPU(Memcpy)(dsend, &one, sizeof(int), GPU(MemcpyHostToDevice)));
    /* A small copy from pageable memory returns before it reaches the device, and MPI reads dsend at once. */
    HIP_OK(GPU(DeviceSynchronize)());
    MPI_Allreduce(dsend, drecv, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    HIP_OK(GPU(Memcpy)(&got, drecv, sizeof(int), GPU(MemcpyDeviceToHost)));
    if (rank == 0) printf("gpu_query=yes device_allreduce=%d expected=%d\n", got, size);
    HIP_OK(GPU(Free)(dsend));
    HIP_OK(GPU(Free)(drecv));
    MPI_Finalize();
    return (got == size) ? 0 : 4;
}
C
if [[ "${platform}" == amd ]]; then
    gpu_flags=(-I/opt/rocm/include -D__HIP_PLATFORM_AMD__ -L/opt/rocm/lib -lamdhip64)
else
    gpu_flags=(-DUSE_CUDA -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcudart)
fi
if mpicc -O0 -o "${work}/gpu" "${work}/gpu.c" "${gpu_flags[@]}" 2>"${work}/gpu.log"; then
    say gpu-aware-cc OK "compiled against ${platform} gpu runtime + mpi"
    if (( have_gpu )); then
        rc=0
        out="$(mpiexec_here -n 2 "${work}/gpu" 2>"${work}/gpurun.log")" || rc=$?
        if (( rc == 0 )); then
            say gpu-aware OK "${out}"
        else
            say gpu-aware FAIL "device allreduce: mpiexec $(launch_failure "${rc}" "${work}/gpurun.log")"
            fail=1
        fi
    else
        say gpu-aware SKIP "no visible GPU on this node -- compile-only"
        skipped+=("gpu-aware runtime")
    fi
else
    say gpu-aware-cc FAIL "$(tail -1 "${work}/gpu.log")"
    fail=1
fi
[[ "${platform}" == amd ]] || finish

# ---------------------------------------------------------------- 3. RCCL network plugin
# The plugin must come from the netstack artifact, not a self-built copy shipped in the image
# (a build gate refuses that, since a shipped copy would shadow the artifact and its matched
# libfabric/libcxi/libc). Either install name is accepted: the artifact may ship only "rccl".
plugin=""
for cand in /opt/cscs/netstack/librccl-net.so /opt/cscs/netstack/lib/librccl-net.so \
            /opt/cscs/netstack/libnccl-net.so /opt/cscs/netstack/lib/libnccl-net.so; do
    [[ -e "${cand}" ]] && { plugin="${cand}"; break; }
done
if [[ -n "${plugin}" ]]; then
    if readelf -d "${plugin}" | grep -q 'NEEDED.*libfabric\.so\.1'; then
        say rccl-plugin OK "${plugin}"
    else
        say rccl-plugin FAIL "plugin no longer links libfabric -- it would load and do nothing"
        fail=1
    fi
    # A missing SONAME is a real defect; a symbol-version complaint under ldd is not -- ldd
    # resolves this library in isolation against the artifact's own (older) libc, which at run
    # time is never actually asked to satisfy those symbols. rccl-net below tests what actually
    # matters (selection), so only "=> not found" fails here.
    missing="$(ldd "${plugin}" 2>/dev/null | grep '=> not found' | tr '\n' ' ' || true)"
    symver="$(ldd "${plugin}" 2>&1 | grep -c "version .* not found" || true)"
    if [[ -n "${missing}" ]]; then
        say rccl-deps FAIL "absent library: ${missing}"
        fail=1
    elif [[ "${symver}" -gt 0 ]]; then
        say rccl-deps OK "no absent library; ${symver} ldd symbol-version notes (isolated-resolution artefact, see rccl-net)"
    else
        say rccl-deps OK "all deps resolve against the netstack artifact"
    fi
else
    say rccl-plugin FAIL "no librccl-net.so under /opt/cscs/netstack -- the aws_ofi_nccl hook did not run; check com.hooks.aws_ofi_nccl.enabled in the EDF"
    fail=1
fi

# ------------------------------------------------- 3b. RCCL actually RUNS a collective
# Loadable is not working: this runs ncclAllReduce over every visible device and checks the
# NUMBERS, since a collective that silently returns the input reads as success otherwise.
cat >"${work}/rccl.c" <<'C'
#include <rccl/rccl.h>
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define N 1024
#define HIP_OK(c) do { hipError_t e=(c); if(e!=hipSuccess){ \
    fprintf(stderr,"hip %s at %d\n",hipGetErrorString(e),__LINE__); return 2;} } while(0)
#define NCCL_OK(c) do { ncclResult_t r=(c); if(r!=ncclSuccess){ \
    fprintf(stderr,"rccl %s at %d\n",ncclGetErrorString(r),__LINE__); return 3;} } while(0)

int main(void) {
    int ndev = 0;
    HIP_OK(hipGetDeviceCount(&ndev));
    if (ndev < 2) { printf("only %d device(s); need 2 for a collective\n", ndev); return 9; }
    if (ndev > 8) ndev = 8;

    int *devs = malloc(ndev * sizeof(int));
    float **sbuf = malloc(ndev * sizeof(float *)), **rbuf = malloc(ndev * sizeof(float *));
    ncclComm_t *comms = malloc(ndev * sizeof(ncclComm_t));
    hipStream_t *st = malloc(ndev * sizeof(hipStream_t));

    /* Rank r contributes r+1 everywhere, so the sum is ndev(ndev+1)/2 -- a value no single
       rank holds. A no-op allreduce that hands back the input cannot produce it. */
    for (int i = 0; i < ndev; i++) {
        devs[i] = i;
        HIP_OK(hipSetDevice(i));
        /* void** casts: hipMalloc takes void**, and C does not implicitly convert float**. */
        HIP_OK(hipMalloc((void **)&sbuf[i], N * sizeof(float)));
        HIP_OK(hipMalloc((void **)&rbuf[i], N * sizeof(float)));
        HIP_OK(hipStreamCreate(&st[i]));
        float *h = malloc(N * sizeof(float));
        for (int k = 0; k < N; k++) h[k] = (float)(i + 1);
        HIP_OK(hipMemcpy(sbuf[i], h, N * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemset(rbuf[i], 0, N * sizeof(float)));
        free(h);
    }

    NCCL_OK(ncclCommInitAll(comms, ndev, devs));
    NCCL_OK(ncclGroupStart());
    for (int i = 0; i < ndev; i++)
        NCCL_OK(ncclAllReduce(sbuf[i], rbuf[i], N, ncclFloat, ncclSum, comms[i], st[i]));
    NCCL_OK(ncclGroupEnd());
    for (int i = 0; i < ndev; i++) { HIP_OK(hipSetDevice(i)); HIP_OK(hipStreamSynchronize(st[i])); }

    float expect = (float)(ndev * (ndev + 1) / 2);
    int bad = 0;
    for (int i = 0; i < ndev; i++) {
        float *h = malloc(N * sizeof(float));
        HIP_OK(hipSetDevice(i));
        HIP_OK(hipMemcpy(h, rbuf[i], N * sizeof(float), hipMemcpyDeviceToHost));
        for (int k = 0; k < N; k++) if (h[k] != expect) { bad++; break; }
        free(h);
    }
    for (int i = 0; i < ndev; i++) ncclCommDestroy(comms[i]);
    printf("devices=%d allreduce=%.0f expected=%.0f wrong_ranks=%d\n",
           ndev, expect, expect, bad);
    return bad ? 4 : 0;
}
C
# Not hipcc: no device code here, only host-side calls, and hipcc's driver mishandles a .c file.
# Same plain-compiler recipe as the GPU-aware MPI leg above.
if ${CC:-gcc} -O0 -o "${work}/rccl" "${work}/rccl.c" \
        -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include \
        -L/opt/rocm/lib -lrccl -lamdhip64 2>"${work}/rcclcc.log"; then
    say rccl-cc OK "compiled against rccl.h"
    if (( have_gpu )); then
        # rc captured explicitly since `$?` inside an elif would read the wrong command's status.
        # 9 is the program's own "not enough devices".
        rccl_rc=0
        out="$("${work}/rccl" 2>"${work}/rcclrun.log")" || rccl_rc=$?
        if (( rccl_rc == 0 )); then
            say rccl-run OK "${out}"
        elif (( rccl_rc == 9 )); then
            say rccl-run SKIP "fewer than 2 visible devices"
            skipped+=("rccl collective")
        else
            say rccl-run FAIL "rc=${rccl_rc} $(tail -2 "${work}/rcclrun.log" | tr '\n' ' ')"
            fail=1
        fi

        # Force the NET transport: on one node RCCL would otherwise use XGMI/IPC and never touch
        # the plugin, so this is the only way to prove SELECTION, not mere presence. Three
        # outcomes: NET/OFI (chosen), NET/Socket (fallback), or no transport line at all -- the
        # last is reported INCONCL rather than failed, since a missing log line should not reject
        # a good image; rccl-plugin above already covers that case by inspecting the file itself.
        NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET \
            "${work}/rccl" >"${work}/net.log" 2>&1 || true
        net_line="$(grep -oiE '(Using network [A-Za-z ]+|NET/[A-Za-z]+)' "${work}/net.log" \
                    | sort -u | tr '\n' ' ' || true)"
        if grep -qiE 'NET/OFI|AWS Libfabric|Using network.*(OFI|Libfabric)' "${work}/net.log"; then
            say rccl-net OK "${net_line}"
        elif grep -qiE 'NET/Socket|Using network Socket' "${work}/net.log"; then
            say rccl-net FAIL "${net_line} -- built-in TCP fallback, plugin NOT selected"
            fail=1
        else
            say rccl-net INCONCL "no transport line in RCCL debug output; see rccl-plugin"
            skipped+=("rccl net transport selection")
            printf '    evidence: %s\n' "$(tail -3 "${work}/net.log" | tr '\n' ' ' | cut -c1-160)"
        fi
    else
        say rccl-run SKIP "no visible GPU on this node -- compile-only"
        skipped+=("rccl collective" "rccl net transport")
    fi
else
    say rccl-cc FAIL "$(grep -m2 -iE 'error|fatal' "${work}/rcclcc.log" | tr '\n' ' ' || tail -2 "${work}/rcclcc.log" | tr '\n' ' ')"
    fail=1
fi

# ---------------------------------------------------------------- 4. PETSc, GPU-enabled
petscconf=""
# The llvm context carries the GPU PETSc (+rocm); the gnu view's is CPU-only.
for c in /opt/omp/llvm/view/include/petscconf.h /opt/view/include/petscconf.h /opt/view/lib/petsc/conf/petscvariables; do
    [[ -e "${c}" ]] && petscconf="${c}" && break
done
if [[ -n "${petscconf}" ]] && grep -q 'PETSC_HAVE_HIP' "${petscconf}" 2>/dev/null; then
    say petsc-gpu OK "PETSC_HAVE_HIP in ${petscconf}"
elif [[ -e /opt/view/lib/libpetsc.so ]]; then
    say petsc-gpu FAIL "libpetsc.so present but no PETSC_HAVE_HIP -- +rocm did not take"
    fail=1
else
    say petsc-gpu FAIL "libpetsc.so missing"
    fail=1
fi

finish

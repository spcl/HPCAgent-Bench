#!/bin/bash
#SBATCH --job-name=verify-image
#SBATCH --nodes=1
#SBATCH --hint=nomultithread
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=0
#SBATCH --time=00:40:00
#SBATCH --output=%x-%j.out
#SBATCH --no-requeue
# Verify one image INSIDE itself, mounted exactly as production mounts it, and fail the job on any
# required failure. The one verification entry: build_and_verify.sbatch runs this body in its own
# allocation for every role it built.
#
#   ROLE=judge hpcagent-bench job submit containers/images/verify_image.sbatch   # on the role's partition
#   ROLE=judge sbatch containers/images/verify_image.sbatch                 # the role's candidate
#   ROLE=judge IMAGE=$SCRATCH/ce-images/<file>.sqsh sbatch ...              # any squashfs as that role
#   ROLE=judge-agent-amd sbatch --partition=mi200 --gpus-per-node=8 ...     # a portable AMD image on
#                                                                             # the other partition
#                                                                             # (job submit --partition mi200)
#
# ROLE is an images.env role: it names the verify_image.py profile, the production EDF template, the
# platform and the partition. The EDF is rendered from that template (build_common.sh
# ce_render_edf, as install_edfs.sh renders ~/.edf) into a temporary file, never into ~/.edf: a
# checked-in EDF pointing at a candidate is how a candidate goes live by accident. Judge and agent
# roles also get the checkout's agent/ tree bound where run_cluster.sh binds it (images carry no
# tool scripts). Checks: verify_image.py (required libraries), selfcontained_check.py (nothing
# resolves outside the image), the tools launch check (judge/agent roles), a multi-rank MPI run on
# every platform (judge/agent roles), on AMD the GPU-arch agreement and the GPU-aware MPI/RCCL/PETSc
# legs, on GH200 the CUDA device allreduce and a device and profiler probe (judge/agent roles);
# sglang's kernel launch check is reported, not counted.
set -euo pipefail
ulimit -c 0
: "${SCRATCH:?set SCRATCH}"
ROLE="${ROLE:?set ROLE to an images.env role}"
# The checkout whose checks and tools are verified; build_and_verify.sbatch passes its own.
REPO="${REPO:-${SLURM_SUBMIT_DIR:?submit from the checkout root or set REPO}}"
# shellcheck source=build_common.sh
source "${REPO}/containers/images/build_common.sh"
# HPCAGENT_BENCH_DATA_ROOTS for selfcontained_check.py: ce_render_edf sources this too, but in a pipeline
# subshell whose exports never reach the srun below.
# shellcheck source=../../helpers/scripts/cache_env.sh
source "${REPO}/helpers/scripts/cache_env.sh"
IMAGE="${IMAGE:-${CE_IMAGES:?}/$(ce_image "${ROLE}" candidate)}"
test -f "${IMAGE}"
PROFILE="$(ce_image "${ROLE}" profile)"
PLATFORM="$(ce_image "${ROLE}" platform)"
PARTITION="${SLURM_JOB_PARTITION:-$(ce_image "${ROLE}" partition || echo -)}"
preload=""
[[ ",$(ce_image "${ROLE}" flags || true)," =~ ,preload=([^,]+), ]] && preload="${BASH_REMATCH[1]}"
# An agent role also gets the checkout's pins over the image's, as container_runtime.sh agent_ro_binds does.
case "${PROFILE}" in
    *agent*) agent_mount=("${REPO}/agent:/opt/hpcagent-bench-agent"
                          "${REPO}/uv.lock:/opt/hpcagent-bench/uv.lock"
                          "${REPO}/pyproject.toml:/opt/hpcagent-bench/pyproject.toml") ;;
    judge*)  agent_mount=("${REPO}/agent:/opt/hpcagent-bench-agent") ;;
    *)       agent_mount=() ;;
esac

# Every step names its CPUs: srun inherits no --cpus-per-task (nor SRUN_CPUS_PER_TASK on this site), so a step of
# an exclusive build_and_verify job would get one core and every threading check would fail. Every step is also one
# task on one node: an unsized step of a multi-node job asks for all its nodes and waits while any one is busy.
step=(srun --nodes=1 --ntasks=1 "--cpus-per-task=${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-1}}")
EDF="${SCRATCH}/.tmp/verify-${SLURM_JOB_ID:-$$}-${ROLE}.toml"
mkdir -p "$(dirname "${EDF}")"
# Probes run from `/`, so a `dace` directory in a CWD cannot shadow the image's own.
ce_render_edf "$(ce_image "${ROLE}" template)" "${IMAGE}" "${PARTITION}" "${preload}" "${agent_mount[@]}" \
    | sed -e 's|^workdir = .*|workdir = "/"|' > "${EDF}"
trap 'rm -f "${EDF}"' EXIT

# Partition table, image stamp and rocminfo must agree before anything runs, or device code built for
# another arch imports fine and fails only at first launch.
if [[ "${PLATFORM}" == amd ]]; then
    bash "${REPO}/containers/images/gpu_arch_check.sh" "${EDF}"
fi

echo "=== verifying ${IMAGE} as role=${ROLE} profile=${PROFILE} ==="
rc=0
"${step[@]}" --environment="${EDF}" python3 "${REPO}/containers/images/verify_image.py" --profile "${PROFILE}" --verbose \
    || rc=$?

# An image reaching a host directory for a library it "has" is not reproducible.
echo "=== self-containment: nothing may resolve outside the image ==="
case "${PROFILE}" in
    sglang)  sc_modules="numpy,torch,sglang,flydsl,triton,cupy" ;;
    vllm*)   sc_modules="numpy,torch,vllm,triton" ;;
    *)       sc_modules="" ;;   # the checker's own default list
esac
sc=0
"${step[@]}" --environment="${EDF}" python3 -P "${REPO}/containers/images/selfcontained_check.py" \
    ${sc_modules:+--modules "${sc_modules}"} || sc=$?

# What a driverless build cannot show: devices visible to cupy/jax/torch and PAPI's cuda component enumerating
# events. An x86_64 NVIDIA image is built wherever there is room, so a node without its GPUs says it proved nothing.
nvidia_probe=0
case "${PLATFORM}" in
    gh200) nvidia_probe=1 ;;
    nvidia-x86)
        if [[ -e /dev/nvidiactl ]]; then
            nvidia_probe=1
        else
            echo "=== GPU probe SKIPPED: no NVIDIA device on $(hostname), the image's CUDA stack is unproven ==="
        fi
        ;;
esac

# MPI presence is not capability: running it catches a wrapper/launcher mismatch on every platform, and proves the
# device-pointer path where there are GPUs (and on AMD the RCCL net plugin and PETSc's HIP support).
mpi_rc=0
mpi_platform=cpu
[[ "${PLATFORM}" != amd ]] || mpi_platform=amd
[[ "${nvidia_probe}" != 1 ]] || mpi_platform=cuda
if [[ ${#agent_mount[@]} -gt 0 ]]; then
    echo "=== MPI (${mpi_platform}): multi-rank$([[ "${mpi_platform}" == cpu ]] || echo ", GPU-aware") ==="
    "${step[@]}" --environment="${EDF}" "${REPO}/containers/images/mpi_gpu_check.sh" "${mpi_platform}" || mpi_rc=$?
fi

if [[ "${nvidia_probe}" == 1 && ${#agent_mount[@]} -gt 0 ]]; then
    echo "=== GPU probe: cupy/jax/torch devices, PAPI cuda events, Nsight ==="
    "${step[@]}" --environment="${EDF}" bash -c '
        # pipefail: a profiler that fails behind `| tail` must fail the probe.
        set -euo pipefail
        ulimit -c 0
        nvidia-smi -L
        python3 -c "import cupy; n = cupy.cuda.runtime.getDeviceCount(); print(\"cupy devices\", n); assert n > 0"
        python3 -c "import jax; d = jax.devices(); print(\"jax devices\", d); assert d[0].platform == \"gpu\""
        python3 -c "import torch; assert torch.cuda.is_available(); print(\"torch\", torch.cuda.get_device_name(0))"
        papi_native_avail 2>/dev/null | grep -c "cuda:::" || { echo "PAPI cuda component enumerated no events" >&2; exit 1; }
        # tail, not head: head exiting early would SIGPIPE the profiler and pipefail would count that.
        ncu --version | tail -1
        nsys --version | tail -1
        # A version string is not a working profiler: both profile one kernel launch of a tiny program.
        work="$(mktemp -d)"
        printf "%s\n" "__global__ void bump(float *a, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) a[i] += 1.0f; }" \
            "int main() { float *a; if (cudaMalloc(&a, 4096 * sizeof(float))) return 1; bump<<<16, 256>>>(a, 4096);" \
            "  return cudaDeviceSynchronize() != cudaSuccess; }" > "${work}/probe.cu"
        nvcc -arch=native -o "${work}/probe" "${work}/probe.cu"
        "${work}/probe"
        nsys profile --trace=cuda --sample=none --cpuctxsw=none -o "${work}/probe" "${work}/probe" > "${work}/nsys.log" 2>&1 \
            || { cat "${work}/nsys.log" >&2; exit 1; }
        test -s "${work}/probe.nsys-rep" || { echo "nsys wrote no report" >&2; exit 1; }
        echo "nsys traced the probe: $(du -h "${work}/probe.nsys-rep" | cut -f1)"
        ncu_rc=0
        ncu --metrics gpu__time_duration.sum "${work}/probe" > "${work}/ncu.log" 2>&1 || ncu_rc=$?
        if grep -q ERR_NVGPUCTRPERM "${work}/ncu.log"; then
            # The host driver keeps GPU counters to admins (NVreg_RestrictProfilingToAdminUsers): a site setting.
            echo "WARN ncu: this host restricts GPU performance counters; ncu ran, the image is not at fault"
        elif (( ncu_rc != 0 )) || ! grep -q "gpu__time_duration.sum" "${work}/ncu.log"; then
            cat "${work}/ncu.log" >&2
            echo "ncu measured no kernel (rc=${ncu_rc})" >&2
            exit 1
        else
            echo "ncu measured the probe: $(grep -m1 gpu__time_duration.sum "${work}/ncu.log" | tr -s " ")"
        fi
        rm -rf "${work}"
    ' || mpi_rc=$((mpi_rc + 1))
fi

# Tools load at launch, so the image must import the bound checkout's tools with its own deps.
tools_rc=0
if [[ ${#agent_mount[@]} -gt 0 ]]; then
    echo "=== tools: the checkout's agent and judge tools load in this image ==="
    "${step[@]}" --environment="${EDF}" python3 "${REPO}/containers/images/tools_launch_check.py" \
        --agent-dir /opt/hpcagent-bench-agent \
        --judge-web-search "${REPO}/hpcagent_bench/harness/judge_web_search.py" || tools_rc=$?
fi

# An import loads device code without launching it: this launches sgl_kernel/triton ops on the GPU.
if [[ "${PROFILE}" == sglang ]]; then
    launch_rc=0
    "${step[@]}" --environment="${EDF}" python3 "${REPO}/containers/inference/sglang_kernel_launch_check.py" \
        || launch_rc=$?
    echo "=== sglang: launch check rc=${launch_rc} reported, not counted ==="
fi

echo "=== required failures: ${rc}; resolving outside the image: ${sc}; mpi/gpu: ${mpi_rc}; tools: ${tools_rc} ==="
exit $(( rc + sc + mpi_rc + tools_rc > 0 ))

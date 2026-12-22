#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Inference only: one OpenAI-compatible endpoint, served as a job's inference role serves it (launch/engine.py).
#   serve-only.sbatch                                      serve MODEL's env (default qwen38)
#   MODEL=<m> SUBMIT=0 serve-only.sbatch                   print submission without submitting
#   PREWARM=1 MODEL=<m> serve-only.sbatch                  run served shapes once, fill caches, exit
#   ACCESS=alps ... SERVE_BASE_ENV=<exp>:<model> serve-only.sbatch  keyed endpoint (SGLang, below)
#   SERVE_BENCH=<name> MODEL=<m> serve-only.sbatch         benchmark load for bench.<name>, exit
# ACCESS=open (default) serves every interface keyless; alps binds the node address with KEY_FILE, metrics
# off, mode-700 dir, and publishes endpoint.json for INFERENCE_SOURCE=endpoint setups before stopping.
# Derives --nodes from the environment; time limit is SERVE_TIME (default 04:00:00).
#SBATCH --job-name=serve-only
#SBATCH --ntasks-per-node=1
#SBATCH --hint=nomultithread
#SBATCH --mem=0
# NODE_FAIL auto-requeue reruns this job id into the same RUN_DIR and stacks rows.
#SBATCH --no-requeue
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out

set -euo pipefail

# The soft core floor comes from site_env.sh, sourced below; never floor the hard limit here.

# Under sbatch BASH_SOURCE is the spooled copy, not this file.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    SCRIPT_DIR="${CLUSTER_SCRIPT_DIR:-${HPCAGENT_BENCH_REPO:-${SLURM_SUBMIT_DIR}}/hpcagent_bench/cluster}"
fi
export SCRIPT_DIR
REPO_DIR="${HPCAGENT_BENCH_REPO:-$(cd -- "${SCRIPT_DIR}/../.." && pwd)}"

# Source the idempotent job defaults and host-python layers before env_spec needs HPCAGENT_BENCH_HOST_PYTHON.
. "${REPO_DIR}/helpers/scripts/site_env.sh"
. "${REPO_DIR}/helpers/scripts/host_python.sh"
# The same replica-stride validator staging and run_cluster.sh use.
# shellcheck source=setup_nodes.sh
. "${SCRIPT_DIR}/setup_nodes.sh"

MODEL="${MODEL:-qwen38}"
# <experiment>:<model> (experiments.yaml) or an env file
BASE_ENV="${SERVE_BASE_ENV:-experiment:${MODEL}}"
# Optional: an env file of extra overrides, sourced last.
SERVE_ENV="${SERVE_ENV_FILE:-}"
[[ -z "${SERVE_ENV}" || -f "${SERVE_ENV}" ]] || { echo "missing env file ${SERVE_ENV}" >&2; exit 2; }

# Precedence: experiment base, `serve` role split, SERVE_ENV_FILE last.
. "${SCRIPT_DIR}/env_layers.sh"
BASE_FLAT="$(render_env "${BASE_ENV}")" || exit 2
SERVE_FLAT="$(env_spec serve)" || exit 2
BENCH_FLAT=""
if [[ -n "${SERVE_BENCH:-}" ]]; then
    BENCH_FLAT="$("${HPCAGENT_BENCH_HOST_PYTHON}" -m hpcagent_bench.cluster.serve_args bench "${SERVE_BENCH}" \
        --base "${BASE_ENV}" ${BENCH_FORCE_RULES:+--force-rules})" || exit 2
fi
# Enforce serving rules (serve_args.RULES) before holding a node.
[[ -n "${BENCH_FORCE_RULES:-}" ]] || "${HPCAGENT_BENCH_HOST_PYTHON}" -m hpcagent_bench.cluster.serve_args check \
    <(printf '%s\n' "${BASE_FLAT}" "${SERVE_FLAT}" "${BENCH_FLAT}"; [[ -z "${SERVE_ENV}" ]] || cat -- "${SERVE_ENV}") || exit 2
set -a
# shellcheck disable=SC1090
. <(printf '%s\n' "${BASE_FLAT}")
# shellcheck disable=SC1090
. <(printf '%s\n' "${SERVE_FLAT}" "${BENCH_FLAT}")
# shellcheck disable=SC1090
[[ -z "${SERVE_ENV}" ]] || . "${SERVE_ENV}"
set +a

# CE_IMAGE_RELEASE appends the frozen serving EDF suffix, as submit.sh does.
INFERENCE_CE_ENV="${INFERENCE_CE_ENV:-}${INFERENCE_CE_ENV:+${CE_IMAGE_RELEASE:+-${CE_IMAGE_RELEASE}}}"
ACCESS="${ACCESS:-open}"
# A pool's setups read its server files with no key (launch_fused.sbatch inference pools).
[[ -z "${SERVE_POOL:-}" || "${ACCESS}" == open ]] || { echo "serve-only: SERVE_POOL serves open, not ACCESS=${ACCESS}" >&2; exit 2; }
if [[ "${ACCESS}" == alps ]]; then
    refuse() {
        printf 'serve-only: refusing: %s\n' "$*" >&2
        exit 2
    }
    # shellcheck source=../../containers/inference/private_endpoint.sh
    . "${REPO_DIR}/containers/inference/private_endpoint.sh"
    [[ "${INFERENCE_ENGINE:-vllm}" == sglang ]] \
        || refuse "ACCESS=alps: ${INFERENCE_ENGINE:-vllm} serves /metrics and other routes without the key"
    KEY_FILE="${KEY_FILE:-${HOME}/.config/hpcagent-bench/${MODEL}-endpoint.key}"
    private_key "${KEY_FILE}"
    # Serve without the keyless routes (serve_args.KEYLESS_ROUTES); refuse any other keyed server argument.
    SGLANG_EXTRA_ARGS="$("${HPCAGENT_BENCH_HOST_PYTHON}" -m hpcagent_bench.cluster.serve_args private "${SGLANG_EXTRA_ARGS:-}")" \
        || exit 2
    read -r -a kept_words <<<"${SGLANG_EXTRA_ARGS}"
    private_refuse_words SGLANG_EXTRA_ARGS "${kept_words[@]}"
    [[ "${PREWARM:-0}" != 1 ]] || refuse "ACCESS=alps: PREWARM=1 fills the caches of an open server; prewarm without ACCESS"
elif [[ "${ACCESS}" != open ]]; then
    echo "ACCESS must be open or alps, got '${ACCESS}'" >&2
    exit 2
fi
INFERENCE_NODES="${INFERENCE_NODES:-1}"
INFERENCE_MODE="${INFERENCE_MODE:-replicas}"
VLLM_PORT="${VLLM_PORT:-8000}"
export VLLM_SERVED_MODEL="${VLLM_SERVED_MODEL:-hpcagent-bench-vllm}"
# Same precedence as the cluster path; allow multi-node pipeline startup (~4200 s slowest stage).
READY_TIMEOUT="${AGENT_READY_TIMEOUT_SECONDS:-${VLLM_READY_TIMEOUT_SECONDS:-7200}}"
RUN_ROOT="${RUN_ROOT:?RUN_ROOT must name a writable directory}"

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    shape="$("${HPCAGENT_BENCH_HOST_PYTHON}" -m hpcagent_bench job options)" || exit 2
    mapfile -t shape <<<"${shape}"
    gpus_per_node="$("${HPCAGENT_BENCH_HOST_PYTHON}" -m hpcagent_bench job options --print gpus_per_node)" || exit 2
    # Pass values through sbatch's environment, never --export (Slurm cancels such jobs).
    submit=(env MODEL="${MODEL}" GPUS_PER_NODE="${gpus_per_node}" CLUSTER_SCRIPT_DIR="${SCRIPT_DIR}"
        sbatch --nodes="${INFERENCE_NODES}" --time="${SERVE_TIME:-04:00:00}" --nice="${NICE:-${HPCAGENT_BENCH_NICE}}"
        "${shape[@]}"
        "${SCRIPT_DIR}/serve-only.sbatch")
    if [[ "${SUBMIT:-1}" != 1 ]]; then
        if [[ "${CONTAINER_RUNTIME:-ce}" == ce ]]; then served_image="${INFERENCE_CE_ENV:-unset}"
        else served_image="${INFERENCE_IMAGE:-unset}"; fi
        printf 'would serve %s on %s node(s)\n' "${MODEL}" "${INFERENCE_NODES}"
        printf '  env      %s + `serve`%s\n' "${BASE_ENV##*/}" "${SERVE_ENV:+ + ${SERVE_ENV##*/}}"
        printf '  image    %s\n' "${served_image}"
        printf '  access   %s%s\n' "${ACCESS}" "${KEY_FILE:+, key ${KEY_FILE}}"
        printf '  engine   %s (%s), port %s, model name %s\n' \
            "${INFERENCE_ENGINE:-vllm}" "${INFERENCE_MODE}" "${VLLM_PORT}" "${VLLM_SERVED_MODEL}"
        printf '  weights  %s\n' "${VLLM_MODEL:-unset}"
        printf '  submit   %s\n' "${submit[*]}"
        exit 0
    fi
    mkdir -p "${RUN_ROOT}/slurm" "${SCRATCH:?}/inference-server/slurm"
    exec "${submit[@]}"
fi

mapfile -t nodes < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
if (( ${#nodes[@]} != INFERENCE_NODES )); then
    echo "allocation has ${#nodes[@]} nodes; ${BASE_ENV##*/} asks for ${INFERENCE_NODES}" >&2
    echo "submit with hpcagent_bench/cluster/serve-only.sbatch, which derives --nodes from that env" >&2
    exit 2
fi

# Resolve cache roots as run_cluster.sh does.
. "${SCRIPT_DIR}/env.sh"
RUN_DIR="${RUN_ROOT}/${HPCAGENT_BENCH_RUN_ID:-${SLURM_JOB_ID}}"
SERVER_PID=""
if [[ "${ACCESS}" == alps ]]; then
    # Mode 700 before secrets land (the server log prints the key). Remove endpoint.json before stopping
    # the server, then secrets.
    private_dir "${RUN_DIR}"
    cleanup_alps() {
        rm -f -- "${RUN_DIR}/endpoint.json"
        if [[ -n "${SERVER_PID}" ]]; then
            kill "${SERVER_PID}" 2>/dev/null || true
            wait "${SERVER_PID}" 2>/dev/null || true
        fi
        rm -f -- "${RUN_DIR}/sglang-auth.yaml" "${RUN_DIR}/api.key" "${RUN_DIR}/auth.header"
    }
    trap cleanup_alps EXIT
    # scancel sends TERM: leave through the EXIT trap so the endpoint and the secrets go.
    trap 'exit 143' TERM INT
    private_secrets "${RUN_DIR}"
    printf '{"model": "%s", "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 16}\n' \
        "${VLLM_SERVED_MODEL}" >"${RUN_DIR}/hello.json"
fi
mkdir -p "${RUN_DIR}"
# The merged env this server runs on. ACCESS=alps replaces its server arguments.
{ printf '%s\n' "${BASE_FLAT}" "${SERVE_FLAT}" "${BENCH_FLAT}"; [[ -z "${SERVE_ENV}" ]] || cat -- "${SERVE_ENV}"
  printf 'GPUS_PER_NODE=%s\nINFERENCE_CE_ENV=%s\n' "${GPUS_PER_NODE:?}" "${INFERENCE_CE_ENV}"
  [[ "${ACCESS}" != alps ]] \
      || printf 'SGLANG_EXTRA_ARGS="%s"\n' "${SGLANG_EXTRA_ARGS}"
} >"${RUN_DIR}/serve.env"
freeze_job_run "${RUN_DIR}/serve.env" "${RUN_DIR}/run.json" || exit 2
export HPCAGENT_BENCH_RUN="${RUN_DIR}/run.json"

export HPCAGENT_BENCH_REPO="${HPCAGENT_BENCH_REPO:-${REPO_DIR}}"
export VLLM_MASTER_HOST="${nodes[0]}"
# plan-roles places the pipelines on these nodes.
INFERENCE_NODELIST="$(IFS=,; printf '%s' "${nodes[*]}")"
export INFERENCE_NODELIST
BASE_URL="http://${VLLM_MASTER_HOST}:${VLLM_PORT}"
# Serving endpoints: every node in replicas mode, else each pipeline's first.
# The same divisibility rule as setup_nodes.sh at staging and run_cluster.sh at job start: a zero
# or non-dividing replica count used to divide by zero here and publish the wrong endpoints.
validate_replica_stride "${INFERENCE_NODES}" "${INFERENCE_REPLICAS:-1}" "${INFERENCE_MODE}" || exit 2
stride=$(( INFERENCE_NODES / ${INFERENCE_REPLICAS:-1} ))
[[ "${INFERENCE_MODE}" != replicas ]] || stride=1
endpoints=()
for (( i = 0; i < INFERENCE_NODES; i += stride )); do endpoints+=("http://${nodes[i]}:${VLLM_PORT}/v1"); done
auth=()
[[ "${ACCESS}" != alps ]] || auth=(-H "@${RUN_DIR}/auth.header")

cat <<EOF
job:     ${SLURM_JOB_ID}
model:   ${VLLM_MODEL:-unset} as "${VLLM_SERVED_MODEL}"
engine:  ${INFERENCE_ENGINE:-vllm} (${INFERENCE_MODE}) on ${INFERENCE_NODES} node(s): ${nodes[*]}
image:   ${INFERENCE_CE_ENV:-unset}
logs:    ${RUN_DIR}
EOF

# CE serves from a registered EDF whose GPU arch must match the partition; an exec-image runtime
# serves the image INFERENCE_IMAGE names and has no EDF to check.
if [[ "${CONTAINER_RUNTIME:-ce}" == ce ]]; then
    bash "${HPCAGENT_BENCH_REPO}/containers/images/gpu_arch_check.sh" \
        "${INFERENCE_CE_ENV:?INFERENCE_CE_ENV must name a registered EDF for CONTAINER_RUNTIME=ce}"
else
    [[ -n "${INFERENCE_IMAGE:-}" ]] \
        || { echo "serve-only: CONTAINER_RUNTIME=${CONTAINER_RUNTIME} needs INFERENCE_IMAGE (there is no EDF to check)" >&2; exit 2; }
fi

# Derived inference EDF: single-node/replica servers disable fabric hooks that fail local TP init.
export RUN_ROOT RUN_DIR SHARED_HOST_DIR="${RUN_DIR}/shared" SHARED_MOUNT=/shared
GENERATED_CACHE_HOST="${HPCAGENT_BENCH_GENERATED_CACHE_HOST:-${HPCAGENT_BENCH_REPO}/.cache/generated}"
mapfile -d '' -t CONTAINER_ARGV < <("${HPCAGENT_BENCH_HOST_PYTHON}" -m hpcagent_bench.launch container wrap \
    --runtime="${CONTAINER_RUNTIME:-ce}" --role=vllm-node --ce-env="${INFERENCE_CE_ENV}" --image="${INFERENCE_IMAGE:-}" \
    --inference-nodes="${INFERENCE_NODES}" --mode="${INFERENCE_MODE}" \
    --gpu-flags="${CONTAINER_GPU_FLAGS:-}" --mounts="${CONTAINER_MOUNTS:-}" \
    --memory="${HPCAGENT_BENCH_CONTAINER_MEMORY:-}" --cpus="${HPCAGENT_BENCH_CONTAINER_CPUS:-}")
wait "$!" || exit 2
STEP_CORES="$("${HPCAGENT_BENCH_HOST_PYTHON}" -m hpcagent_bench.launch container step-cores)" || exit 2
# RUN_DIR/plan: each rank's command line, and the files the engine image runs. The key goes in by SGLang's config.
plan=(--run "${RUN_DIR}/run.json" --engine-only)
[[ "${ACCESS}" != alps ]] || plan+=(--auth-config "${RUN_DIR}/sglang-auth.yaml")
"${HPCAGENT_BENCH_HOST_PYTHON}" -m hpcagent_bench.launch plan-roles "${plan[@]}" || exit 2
mapfile -d '' -t ROLE_ENTRY < <("${HPCAGENT_BENCH_HOST_PYTHON}" -m hpcagent_bench.launch role-entry inference --run-dir="${RUN_DIR}")
wait "$!" || exit 2

# The step needs the node's physical cores (without --cpus-per-task it gets one); fused runs use their slice.
srun --nodes="${INFERENCE_NODES}" --ntasks="${INFERENCE_NODES}" --ntasks-per-node=1 \
    ${HPCAGENT_BENCH_RUN_ID:+--nodelist="${SLURM_JOB_NODELIST}"} \
    --cpus-per-task="${STEP_CORES}" --hint=nomultithread --exclusive --kill-on-bad-exit=1 \
    --export=ALL --output="${RUN_DIR}/server-%t.log" --error="${RUN_DIR}/server-%t.log" \
    "${CONTAINER_ARGV[@]}" \
    "${ROLE_ENTRY[@]}" &
SERVER_PID=$!
if [[ -n "${SERVE_POOL:-}" ]]; then
    # TERM may arrive during load: unpublish the pool file first so no episode targets a dead server.
    pool_file=""
    cleanup_pool() {
        [[ -z "${pool_file}" ]] || rm -f -- "${pool_file}"
        kill "${SERVER_PID}" 2>/dev/null || true
        wait "${SERVER_PID}" 2>/dev/null || true
    }
    trap cleanup_pool EXIT
    trap 'exit 143' TERM INT
fi

echo "waiting for the API (up to ${READY_TIMEOUT}s); weight load dominates this"
deadline=$(( $(date +%s) + READY_TIMEOUT ))
# Each probe is bounded; the deadline is checked between attempts.
for endpoint in "${endpoints[@]}"; do
until curl -sf --connect-timeout 10 --max-time 60 "${auth[@]}" "${endpoint}/models" -o "${RUN_DIR}/models.json"; do
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
        echo "FAIL: the serving step exited before the API came up" >&2
        tail -n 40 "${RUN_DIR}"/server-*.log >&2 || true
        exit 1
    fi
    if (( $(date +%s) > deadline )); then
        echo "FAIL: API not ready within ${READY_TIMEOUT}s" >&2
        tail -n 40 "${RUN_DIR}"/server-*.log >&2 || true
        exit 1
    fi
    sleep 15
done
done

api_up=$(( $(date +%s) - deadline + READY_TIMEOUT ))
if [[ -n "${SERVE_BENCH:-}" ]]; then
    # BENCH mode replaces the endpoint; the guard only reports.
    echo "bench: API up after ${api_up} s; config ${SERVE_BENCH}"
    rc=0
    # BENCH_PREFIX_TOKENS: one load per prefix size on the same server.
    for prefix in ${BENCH_PREFIX_TOKENS:-30000}; do
        name="${SERVE_BENCH}"
        [[ "${prefix}" == 30000 ]] || name="${SERVE_BENCH}-prefix${prefix}"
        KV_GUARD=warn "${HPCAGENT_BENCH_HOST_PYTHON}" -m hpcagent_bench.cluster.serve_bench run --base "${BASE_URL}" \
            --model "${VLLM_SERVED_MODEL}" --name "${name}" --run-dir "${RUN_DIR}" --api-up-s "${api_up}" \
            --concurrency ${BENCH_CONCURRENCY:-20 40} --seconds "${BENCH_SECONDS:-900}" --prefix-tokens "${prefix}" || rc=$?
    done
    grep -a "PP0 TP0] Decode batch" "${RUN_DIR}"/server-0.log | tail -n 3 || true
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
    exit "${rc}"
fi
# Fail early on a KV pool below the floor (serve_guard.py); KV_GUARD=warn only reports.
"${HPCAGENT_BENCH_HOST_PYTHON}" -m hpcagent_bench.cluster.serve_guard check --env "${RUN_DIR}/serve.env" --run-dir "${RUN_DIR}" || {
    echo "FAIL: the KV pool is below the floor (KV_GUARD=warn serves anyway)" >&2
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
    exit 1
}

if [[ "${PREWARM:-0}" == 1 ]]; then
    # Prewarm runs the served shapes once so aiter/Triton JIT kernels land in persistent caches, then exits.
    echo "prewarm: API up after ${api_up} s"
    gates="${HPCAGENT_BENCH_REPO}/containers/inference"
    py="${HPCAGENT_BENCH_HOST_PYTHON:-python3}"
    rc=0
    "${py}" "${gates}/verify-tools-reasoning.py" --base "${BASE_URL}" --model "${VLLM_SERVED_MODEL}" || rc=1
    "${py}" "${gates}/accuracy-gate.py" --base "${BASE_URL}" --model "${VLLM_SERVED_MODEL}" || rc=1
    body="{\"model\":\"${VLLM_SERVED_MODEL}\",\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":\"Count to twenty.\"}]}"
    seq 48 | xargs -P 48 -I{} curl -sf -o /dev/null -H 'Content-Type: application/json' -d "${body}" \
        "${BASE_URL}/v1/chat/completions" || rc=1
    printf 'prewarm: %s aiter builds this boot; cache %s\n' \
        "$(grep -ah 'start build' "${RUN_DIR}"/server-*.log | wc -l)" \
        "$(du -sh "${JIT_CACHE_ROOT:?helpers/scripts/cache_env.sh exports it}"/.aiter/aiter-* 2>/dev/null | tr '\n' ' ')"
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
    exit "${rc}"
fi

if [[ "${ACCESS}" == alps ]]; then
    for endpoint in "${endpoints[@]}"; do
        private_auth_check "${endpoint%/v1}" "${RUN_DIR}/hello.json" "${RUN_DIR}/auth.header" \
            || { echo "FAIL: ${endpoint} did not answer 401 without the key and 200 with it" >&2; exit 1; }
    done
    VLLM_REPLICA_URLS="$(IFS=,; printf '%s' "${endpoints[*]}")" \
        INFERENCE_CE_ENV="${INFERENCE_CE_ENV}" INFERENCE_KEY_FILE="${KEY_FILE}" \
        "${HPCAGENT_BENCH_HOST_PYTHON}" "${SCRIPT_DIR}/inference_service.py" --write-endpoint "${RUN_DIR}/endpoint.json" \
        || exit 1
    cat <<EOF

===== keyed endpoint is live =====
endpoint:   ${RUN_DIR}/endpoint.json
replicas:   ${endpoints[*]}
model name: ${VLLM_SERVED_MODEL}
key file:   ${KEY_FILE}
server log: ${RUN_DIR}/server-0.log (in a mode-700 dir: it prints the key)

A setup of yours on another partition reads it (docs/serving/cross-partition.md). In its YAML set:
  run: {endpoint_file: ${RUN_DIR}/endpoint.json}
It stays up until this job ends, which deletes endpoint.json first; scancel ${SLURM_JOB_ID} to stop it.
Only your own jobs: do not share the key, endpoint.json or these URLs with anyone, project members included.
EOF
    wait "${SERVER_PID}"
    exit
fi

if [[ -n "${SERVE_POOL:-}" ]]; then
    # Publish a pool server once all replicas answered; cleanup_pool unpublishes it.
    pool_file="$(VLLM_REPLICA_URLS="$(IFS=,; printf '%s' "${endpoints[*]}")" \
        INFERENCE_CE_ENV="${INFERENCE_CE_ENV}" VLLM_MODEL="${VLLM_MODEL:-}" INFERENCE_ENGINE="${INFERENCE_ENGINE:-vllm}" \
        "${HPCAGENT_BENCH_HOST_PYTHON}" "${SCRIPT_DIR}/inference_service.py" --write-pool "${SERVE_POOL}")" || exit 1
    echo "pool server live in ${SERVE_POOL}: ${endpoints[*]}"
    wait "${SERVER_PID}"
    exit
fi

cat <<EOF

===== endpoint is live =====
base URL:   ${endpoints[0]}
model name: ${VLLM_SERVED_MODEL}
replicas:   ${endpoints[*]}
health:     curl -s ${BASE_URL}/v1/models
metrics:    curl -s ${BASE_URL}/metrics
server log: ${RUN_DIR}/server-0.log

curl -s ${BASE_URL}/v1/chat/completions \\
  -H 'Content-Type: application/json' \\
  -d '{"model":"${VLLM_SERVED_MODEL}","max_tokens":128,"messages":[{"role":"user","content":"Say hi."}]}'

The endpoint takes no API key. It stays up until this job ends; scancel ${SLURM_JOB_ID} to stop it.
EOF

wait "${SERVER_PID}"

#!/usr/bin/env bash
# Private serving of Qwen3.8-27B on one beverin node; PRESET picks hardware and engine:
#   mi300: mi300 partition, 4x MI300A, SGLang (hpcagent-bench-sglang-mi300-latest), LEGS tp4:0.306
#   mi200: mi200 partition, 8x MI250X, vLLM (hpcagent-bench-vllm-mi200-latest), LEGS tp8:0.85
# MODE=smoke (default) tests each LEGS spec and stops; MODE=serve holds the first and writes endpoint.json for
# ACCESS=alps. ACCESS=tunnel (default) binds 127.0.0.1; ACCESS=alps (SGLang only) binds
# HPCAGENT_BENCH_BIND_IFACE and disables the unauthenticated /metrics route.
# The key comes from KEY_FILE (mode 600, owned by the caller), never enters argv, and secret files in the mode-700
# run dir are removed on exit. Never binds a wildcard address; --host/--port are last on the command line.
# Usage: openssl rand -hex 32 > ~/.config/hpcagent-bench/<preset>-endpoint.key; chmod 600 <that file>
#   PRESET=mi300 hpcagent-bench job submit containers/inference/serve-private.sbatch
#   PRESET=mi300 sbatch --partition=mi300 --gpus-per-node=4 containers/inference/serve-private.sbatch
#   PRESET=mi300 MODE=serve DRY_RUN=1 bash containers/inference/serve-private.sbatch
# See docs/serving/private-endpoint.md.
#SBATCH --job-name=serve-private
#SBATCH --nodes=1
#SBATCH --hint=nomultithread
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
#SBATCH --no-requeue

set -Eeuo pipefail
ulimit -c 0

refuse() {
    printf 'serve-private: refusing: %s\n' "$*" >&2
    exit 2
}

use_preset() {  # sets the PRESET_* values; key file, triton cache and run root derive from the name
    case "${PRESET:-}" in
        mi300)  # the qwen38 experiment line (llrbase-c:qwen38, experiments.yaml); 0.306 is node-wide on the APU
            PRESET_PARTITION=mi300 PRESET_GPUS=4 PRESET_ENGINE=sglang PRESET_MODEL=Qwen/Qwen3.8-27B
            PRESET_EDF=hpcagent-bench-sglang-mi300-latest PRESET_LEGS="tp4:0.306"
            PRESET_FLAGS=(--attention-backend aiter)
            PRESET_ENV=(SGLANG_USE_AITER=1 SGLANG_SET_CPU_AFFINITY=0 SGLANG_WARMUP_TIMEOUT=1800)
            ;;
        mi200)  # MI250X: no aiter gfx90a kernels, no FP8; the AMD vLLM image (`hardware.mi200.models.qwen38`).
            # TRITON_ATTN: 3.4x the default backend at 40 agents, both gates pass (docs/serving/mi200-endpoint.md)
            PRESET_PARTITION=mi200 PRESET_GPUS=8 PRESET_ENGINE=vllm PRESET_MODEL=Qwen/Qwen3.8-27B
            PRESET_EDF=hpcagent-bench-vllm-mi200-latest PRESET_LEGS="tp8:0.85"
            PRESET_FLAGS=(--dtype bfloat16 --attention-backend TRITON_ATTN)
            PRESET_ENV=(VLLM_ROCM_USE_AITER=0)
            ;;
        *) refuse "PRESET must be mi300 or mi200, got '${PRESET:-}'" ;;
    esac
}

MODE="${MODE:-smoke}"
DRY_RUN="${DRY_RUN:-0}"
use_preset
[[ "${MODE}" == smoke || "${MODE}" == serve ]] || refuse "MODE must be smoke or serve, got '${MODE}'"
ACCESS="${ACCESS:-tunnel}"
[[ "${ACCESS}" == tunnel || "${ACCESS}" == alps ]] || refuse "ACCESS must be tunnel or alps, got '${ACCESS}'"
[[ "${ACCESS}" == tunnel || "${PRESET_ENGINE}" == sglang ]] \
    || refuse "ACCESS=alps: ${PRESET_ENGINE} serves /metrics and other routes without the key; use the tunnel"
[[ -n "${SLURM_JOB_ID:-}" || "${DRY_RUN}" == 1 ]] \
    || refuse "submit with sbatch, or DRY_RUN=1 to check without launching"
[[ -z "${SLURM_JOB_ID:-}" || "${SLURM_JOB_PARTITION:-}" == "${PRESET_PARTITION}" ]] \
    || refuse "PRESET=${PRESET} runs on partition ${PRESET_PARTITION}, not '${SLURM_JOB_PARTITION:-}'"

# Under sbatch BASH_SOURCE is the spooled copy; the checkout is where the job was submitted from.
REPO="${REPO:-$(git -C "${SLURM_SUBMIT_DIR:-${PWD}}" rev-parse --show-toplevel 2>/dev/null || true)}"
GATE="${REPO}/containers/inference/verify-tools-reasoning.py"
[[ -n "${REPO}" && -f "${GATE}" ]] || refuse "no checkout: set REPO or submit from inside one"
# shellcheck source=private_endpoint.sh
. "${REPO}/containers/inference/private_endpoint.sh"

KEY_FILE="${KEY_FILE:-${HOME}/.config/hpcagent-bench/${PRESET}-endpoint.key}"
EDF="${EDF:-${PRESET_EDF}}"
LEGS="${LEGS:-${PRESET_LEGS}}"
VLLM_MODEL="${VLLM_MODEL:-${PRESET_MODEL}}"
VLLM_SERVED_MODEL="${VLLM_SERVED_MODEL:-hpcagent-bench-vllm}"
API_PORT="${API_PORT:-30000}"
VLLM_READY_TIMEOUT_SECONDS="${VLLM_READY_TIMEOUT_SECONDS:-3600}"
LOAD_CONCURRENCY="${LOAD_CONCURRENCY:-16}"
REASONING_EFFORT="${REASONING_EFFORT:-}"
# Operator words placed before --host/--port; they may not name the host, port, key or config.
EXTRA_ARGS="${EXTRA_ARGS:-}"
. "${REPO}/helpers/scripts/cache_env.sh"
RUN_ROOT="${RUN_ROOT:-${SCRATCH:?set SCRATCH}/inference-server/${PRESET}-private}"
RUN_DIR="${RUN_ROOT}/${SLURM_JOB_ID:-dry-$$}"
SERVE_CPUS="${SLURM_CPUS_ON_NODE:-$(nproc)}"
NODE="${SLURMD_NODENAME:-${HOSTNAME%%.*}}"
SERVER_PID=""
MONITOR_PID=""
# The interpreter of the preset's image, which runs the tools gate.
declare -A IMAGE_PYTHON=([sglang]=/opt/venv/bin/python3 [vllm]=/usr/bin/python3)
ENGINE_PYTHON="${IMAGE_PYTHON[${PRESET_ENGINE}]}"

parse_leg() {  # sets LEG_TP and LEG_FRAC
    [[ "$1" =~ ^tp(1|2|4|8):(0\.[0-9]+)$ ]] || refuse "leg '$1' is not tp<1|2|4|8>:<0.fraction>"
    LEG_TP="${BASH_REMATCH[1]}"
    LEG_FRAC="${BASH_REMATCH[2]}"
    ((LEG_TP <= PRESET_GPUS)) || refuse "leg '$1' needs ${LEG_TP} GPUs; ${PRESET} nodes have ${PRESET_GPUS}"
}

use_access() {  # sets BIND_HOST and METRICS_FLAGS
    if [[ "${ACCESS}" == tunnel ]]; then
        BIND_HOST=127.0.0.1
        METRICS_FLAGS=(--enable-metrics)
        return 0
    fi
    # sglang serves /metrics without the key, so off the loopback metrics stay off.
    METRICS_FLAGS=()
    [[ "${VLLM_SERVED_MODEL}${KEY_FILE}${NODE}" != *[\"\\]* ]] \
        || refuse "ACCESS=alps: VLLM_SERVED_MODEL, KEY_FILE and the node name may not contain a quote or a backslash"
    local iface="${HPCAGENT_BENCH_BIND_IFACE:-}"
    [[ -n "${iface}" ]] || refuse "ACCESS=alps: set HPCAGENT_BENCH_BIND_IFACE (site layer) to the interface to bind"
    BIND_HOST="$(ip -4 -o addr show dev "${iface}" 2>/dev/null | awk '{ split($4, a, "/"); print a[1]; exit }')"
    [[ "${BIND_HOST}" =~ ^[0-9]+(\.[0-9]+){3}$ ]] || refuse "ACCESS=alps: ${NODE} has no ${iface} IPv4 address"
}

sglang_argv() {  # sglang_argv <tp> <fraction> <port>: sets SERVER_ARGV
    # shellcheck disable=SC2206 # EXTRA_ARGS is an operator word list
    SERVER_ARGV=(/opt/venv/bin/python3 -m sglang.launch_server
        --config "${RUN_DIR}/sglang-auth.yaml"
        --model-path "${VLLM_MODEL}" --served-model-name "${VLLM_SERVED_MODEL}"
        --tp-size "$1" --mem-fraction-static "$2" "${PRESET_FLAGS[@]}"
        --chat-template "${REPO}/containers/inference/chat-template-qwen38.jinja" --trust-remote-code --language-only --kv-cache-dtype fp8_e4m3
        --watchdog-timeout 1800 --context-length 262144 --mamba-full-memory-ratio 0.5 --max-running-requests 128
        "${METRICS_FLAGS[@]}" --reasoning-parser qwen3 --tool-call-parser qwen3_coder --enable-cache-report
        ${EXTRA_ARGS}
        --host "${BIND_HOST}" --port "$3")
}

vllm_argv() {  # vllm_argv <tp> <fraction> <port>: sets SERVER_ARGV
    # The key enters the environment inside the server step from the mode-600 file; argv carries only its path.
    # shellcheck disable=SC2016,SC2206 # single quotes: expanded by the inner bash; EXTRA_ARGS is a word list
    SERVER_ARGV=(bash -c 'VLLM_API_KEY="$(cat "$1")"; export VLLM_API_KEY; shift; exec "$@"' key-loader
        "${RUN_DIR}/api.key"
        /usr/bin/python3 -m vllm.entrypoints.cli.main serve "${VLLM_MODEL}" --served-model-name "${VLLM_SERVED_MODEL}"
        --tensor-parallel-size "$1" --gpu-memory-utilization "$2" "${PRESET_FLAGS[@]}"
        --chat-template "${REPO}/containers/inference/chat-template-qwen38.jinja" --trust-remote-code
        --max-model-len 262144 --max-num-seqs 128
        --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
        ${EXTRA_ARGS}
        --host "${BIND_HOST}" --port "$3")
}

server_argv() {  # server_argv <tp> <fraction> <port>: sets SERVER_ARGV for the preset's engine
    "${PRESET_ENGINE}_argv" "$@"
}

without_key() {  # filter stdin: drop any line carrying the key (sglang logs server_args)
    grep -avFf "${RUN_DIR}/api.key" || true
}

wait_ready() {  # wait_ready <port> <dir>
    local deadline code
    deadline=$(($(date +%s) + VLLM_READY_TIMEOUT_SECONDS))
    while :; do
        code="$(curl -s -o /dev/null -w '%{http_code}' "http://${BIND_HOST}:$1/health" || true)"
        [[ "${code}" == 200 ]] && return 0
        if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
            echo "server step exited before /health answered" >&2
            tail -40 "$2/server.log" 2>/dev/null | without_key >&2
            return 1
        fi
        if (($(date +%s) > deadline)); then
            echo "not ready within ${VLLM_READY_TIMEOUT_SECONDS}s" >&2
            return 1
        fi
        sleep 15
    done
}

record_memory() {  # record_memory <dir>
    grep -aE 'KV Cache is allocated|max_total_num_tokens|Mamba Cache|GPU KV cache size|Maximum concurrency' \
        "$1/server.log" 2>/dev/null \
        | without_key > "$1/memory.txt" || true
    cat "$1/memory.txt"
}

auth_checks() {  # auth_checks <port> <dir>
    private_auth_check "http://${BIND_HOST}:$1" "${RUN_DIR}/hello.json" "${RUN_DIR}/auth.header" | tee "$2/auth.txt"
}

tools_gate() {  # tools_gate <port> <dir>
    local rc=0
    srun --overlap --ntasks=1 --cpus-per-task=4 --export=ALL --environment="${EDF}" \
        "${ENGINE_PYTHON}" "${GATE}" --base "http://${BIND_HOST}:$1" --model "${VLLM_SERVED_MODEL}" \
        --api-key-file "${RUN_DIR}/api.key" --reasoning-effort "${REASONING_EFFORT}" \
        > "$2/tools-reasoning.out" 2>&1 || rc=$?
    cat "$2/tools-reasoning.out"
    return "${rc}"
}

load_probe() {  # load_probe <port> <dir>: LOAD_CONCURRENCY authenticated chats, 256 tokens each
    local i start wall ok tokens pids=()
    start="$(date +%s.%N)"
    for ((i = 0; i < LOAD_CONCURRENCY; i++)); do
        curl -s -o "$2/load-${i}.json" -w '%{http_code}\n' --max-time 1800 -H 'Content-Type: application/json' \
            -H "@${RUN_DIR}/auth.header" --data-binary "@${RUN_DIR}/load.json" \
            "http://${BIND_HOST}:$1/v1/chat/completions" > "$2/load-${i}.status" 2>/dev/null &
        pids+=("$!")
    done
    wait "${pids[@]}" || true
    wall="$(awk -v a="${start}" -v b="$(date +%s.%N)" 'BEGIN { printf "%.1f", b - a }')"
    ok="$(cat "$2"/load-*.status | grep -cx 200 || true)"
    tokens="$(cat "$2"/load-*.json 2>/dev/null | grep -oE '"completion_tokens": *[0-9]+' | grep -oE '[0-9]+$' \
        | awk '{ s += $1 } END { print s + 0 }' || true)"
    printf 'load: %s/%s requests 200, %s completion tokens in %ss (%s tok/s)\n' "${ok}" "${LOAD_CONCURRENCY}" \
        "${tokens}" "${wall}" "$(awk -v t="${tokens}" -v w="${wall}" 'BEGIN { printf "%.1f", (w > 0 ? t / w : 0) }')" \
        | tee "$2/load.txt"
    [[ "${ok}" == "${LOAD_CONCURRENCY}" ]]
}

stop_server() {
    local i
    [[ -n "${SERVER_PID}" ]] || return 0
    kill -TERM "${SERVER_PID}" 2>/dev/null || true
    for ((i = 0; i < 60; i++)); do
        kill -0 "${SERVER_PID}" 2>/dev/null || break
        sleep 2
    done
    kill -KILL "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
    SERVER_PID=""
}

start_leg() {  # start_leg <index> <spec>: sets LEG_PORT and LEG_DIR, prints argv, launches unless DRY_RUN
    parse_leg "$2"
    LEG_PORT=$((API_PORT + $1))
    LEG_DIR="${RUN_DIR}/leg$1-${2/:/-}"
    mkdir -p -- "${LEG_DIR}"
    server_argv "${LEG_TP}" "${LEG_FRAC}" "${LEG_PORT}"
    printf '\n===== leg %s: %s tp=%s memory fraction=%s port=%s =====\n' \
        "$1" "$2" "${LEG_TP}" "${LEG_FRAC}" "${LEG_PORT}"
    printf 'argv: %s\n' "${SERVER_ARGV[*]}"
    [[ "${DRY_RUN}" != 1 ]] || return 0
    srun --ntasks=1 --cpus-per-task="${SERVE_CPUS}" --export=ALL --environment="${EDF}" \
        --output="${LEG_DIR}/server.log" --error="${LEG_DIR}/server.log" \
        env "${PRESET_ENV[@]}" HF_HUB_OFFLINE=1 "HF_HOME=${HF_HOME}" \
        "TRITON_CACHE_DIR=${FAST_SCRATCH}/triton-cache-${PRESET_ENGINE}-${PRESET}" "${SERVER_ARGV[@]}" &
    SERVER_PID=$!
}

run_leg() {  # run_leg <index> <spec>: one smoke leg, server stopped at the end
    local failed=0
    start_leg "$1" "$2"
    [[ "${DRY_RUN}" != 1 ]] || return 0
    wait_ready "${LEG_PORT}" "${LEG_DIR}" || failed=1
    record_memory "${LEG_DIR}"
    if ((failed == 0)); then
        auth_checks "${LEG_PORT}" "${LEG_DIR}" || failed=1
        tools_gate "${LEG_PORT}" "${LEG_DIR}" || failed=1
        load_probe "${LEG_PORT}" "${LEG_DIR}" || failed=1
    fi
    stop_server
    # Released GPU memory before the next leg allocates.
    sleep 30
    return "${failed}"
}

tunnel_help() {  # tunnel_help <port>: laptop lines naming the key file, never its content
    local node="${NODE}" key_name="${KEY_FILE##*/}" login="${HPCAGENT_BENCH_LOGIN_HOST:-<login host>}"
    local hops="${HPCAGENT_BENCH_SSH_JUMP:+${HPCAGENT_BENCH_SSH_JUMP},}${login}"
    local laptop_key="~/.config/hpcagent-bench/${key_name}" header_name="${key_name%.key}.header"
    cat <<EOF

===== private endpoint is live: 127.0.0.1:$1 on ${node}, job ${SLURM_JOB_ID:-dry run} =====
On your laptop, while this job runs (docs/serving/private-endpoint.md):
  umask 077; mkdir -p ~/.config/hpcagent-bench
  scp ${login}:${KEY_FILE} ~/.config/hpcagent-bench/
  printf 'Authorization: Bearer %s\n' "\$(cat ${laptop_key})" \\
    > ~/.config/hpcagent-bench/${header_name}
  ssh -N -J ${hops} -L 127.0.0.1:$1:127.0.0.1:$1 ${USER:-$(id -un)}@${node}
  curl -s http://127.0.0.1:$1/v1/chat/completions -H 'Content-Type: application/json' \\
    -H "@\$HOME/.config/hpcagent-bench/${header_name}" \\
    -d '{"model": "${VLLM_SERVED_MODEL}", "max_tokens": 128, "messages": [{"role": "user", "content": "Say hi."}]}'
Stop: Ctrl-C the tunnel, then scancel ${SLURM_JOB_ID:-<jobid>}.
Do not share the key, the header file or this endpoint with anyone, project members included.
EOF
}

write_endpoint_file() {  # write_endpoint_file <port>: what alps-endpoint.sh reads; the key path, never the key
    local url="http://${BIND_HOST}:$1/v1"
    (umask 077 && printf '{"url": "%s", "served_model": "%s", "key_file": "%s", "node": "%s", "job_id": "%s"}\n' \
        "${url}" "${VLLM_SERVED_MODEL}" "${KEY_FILE}" "${NODE}" "${SLURM_JOB_ID:-dry-run}" > "${RUN_DIR}/endpoint.json")
}

alps_help() {  # alps_help <port>: how your own jobs elsewhere on Alps connect; never the key
    cat <<EOF

===== alps endpoint is live: http://${BIND_HOST}:$1/v1 on ${NODE}, job ${SLURM_JOB_ID:-dry run} =====
endpoint.json: $(cat "${RUN_DIR}/endpoint.json")
In your job on Daint (or another Alps cluster), while this job runs (docs/serving/private-endpoint.md):
  source ${REPO}/containers/inference/alps-endpoint.sh ${RUN_DIR}/endpoint.json
Stop: scancel ${SLURM_JOB_ID:-<jobid>}. endpoint.json is deleted when this job ends.
Only your own jobs: do not share the key, endpoint.json or this URL with anyone, project members included.
EOF
}

serve_leg() {  # serve_leg <spec>: one server, auth-checked, held until the job ends or is cancelled
    start_leg 0 "$1"
    if [[ "${DRY_RUN}" != 1 ]]; then
        wait_ready "${LEG_PORT}" "${LEG_DIR}" || return 1
        record_memory "${LEG_DIR}"
        auth_checks "${LEG_PORT}" "${LEG_DIR}" || return 1
    fi
    if [[ "${ACCESS}" == alps ]]; then
        write_endpoint_file "${LEG_PORT}"
        alps_help "${LEG_PORT}"
    else
        tunnel_help "${LEG_PORT}"
    fi
    [[ "${DRY_RUN}" != 1 ]] || return 0
    wait "${SERVER_PID}"
}

cleanup() {
    # First, so a Daint job stops finding an endpoint that is going away.
    rm -f -- "${RUN_DIR}/endpoint.json"
    stop_server
    [[ -z "${MONITOR_PID}" ]] || kill -TERM "${MONITOR_PID}" 2>/dev/null || true
    rm -f -- "${RUN_DIR}/sglang-auth.yaml" "${RUN_DIR}/api.key" "${RUN_DIR}/auth.header"
}

private_key "${KEY_FILE}"
# shellcheck disable=SC2086 # EXTRA_ARGS is an operator word list
private_refuse_words EXTRA_ARGS ${EXTRA_ARGS}
use_access
read -r -a LEG_SPECS <<< "${LEGS}"
((${#LEG_SPECS[@]} > 0)) || refuse "LEGS is empty"
for spec in "${LEG_SPECS[@]}"; do parse_leg "${spec}"; done
[[ "${MODE}" == smoke ]] || LEG_SPECS=("${LEG_SPECS[0]}")
[[ -d "${HF_HOME}/hub/models--${VLLM_MODEL//\//--}" ]] || refuse "no ${VLLM_MODEL} under ${HF_HOME}/hub"
# Partition table, image stamp and rocminfo agree before any secret is written or weights load.
[[ "${DRY_RUN}" == 1 ]] || bash "${REPO}/containers/images/gpu_arch_check.sh" "${EDF}"

private_dir "${RUN_DIR}"
trap cleanup EXIT
# scancel sends TERM: leave through the EXIT trap so the secret files go.
trap 'exit 143' TERM INT
private_secrets "${RUN_DIR}"
printf '{"model": "%s", "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 16}\n' \
    "${VLLM_SERVED_MODEL}" > "${RUN_DIR}/hello.json"
filler="$(printf 'The kernel iterates over the array and accumulates into the result buffer. %.0s' {1..200})"
printf '{"model": "%s", "messages": [{"role": "user", "content": "%s Explain loop tiling."}], "max_tokens": 256, "ignore_eos": true}\n' \
    "${VLLM_SERVED_MODEL}" "${filler}" > "${RUN_DIR}/load.json"

cat <<EOF
job:      ${SLURM_JOB_ID:-dry run}
preset:   ${PRESET} (partition ${PRESET_PARTITION}), mode ${MODE}
model:    ${VLLM_MODEL} as "${VLLM_SERVED_MODEL}" (HF_HOME=${HF_HOME})
image:    ${EDF}
engine:   ${PRESET_ENGINE}, env ${PRESET_ENV[*]}
access:   ${ACCESS}, --host ${BIND_HOST}
legs:     ${LEG_SPECS[*]}
run dir:  ${RUN_DIR} (mode $(stat -c %a -- "${RUN_DIR}"))
EOF

if [[ "${DRY_RUN}" != 1 ]]; then
    ROLE=vllm OUT_DIR="${RUN_DIR}/monitor" INTERVAL=10 bash "${REPO}/hpcagent_bench/cluster/node_monitor.sh" &
    MONITOR_PID=$!
fi

if [[ "${MODE}" == serve ]]; then
    if ! serve_leg "${LEG_SPECS[0]}"; then
        printf '\nSERVE FAILED leg: %s\nlogs: %s\n' "${LEG_SPECS[0]}" "${RUN_DIR}" >&2
        exit 1
    fi
    exit 0
fi

FAILURES=()
index=0
for spec in "${LEG_SPECS[@]}"; do
    run_leg "${index}" "${spec}" || FAILURES+=("${spec}")
    index=$((index + 1))
done

if ((${#FAILURES[@]} > 0)); then
    printf '\nSMOKE FAILED legs: %s\nlogs: %s\n' "${FAILURES[*]}" "${RUN_DIR}" >&2
    exit 1
fi
printf '\nSMOKE PASSED legs: %s\nlogs: %s\n' "${LEGS}" "${RUN_DIR}"

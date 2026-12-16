#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Check a private endpoint (serve-private.sbatch) on its node over ssh, so it stays on loopback and the key
# stays on the node. Usage: ping-endpoint.sh <node> <preset>
# Hops: HPCAGENT_BENCH_SSH_JUMP then HPCAGENT_BENCH_LOGIN_HOST, skipped when empty.
# PORT (default 30000), KEY_FILE (~/.config/hpcagent-bench/<preset>-endpoint.key), MAX_TOKENS.
# Checks /health 200, unauthenticated POST 401, authenticated chat completion 200; exit 1 on failure.
set -euo pipefail
ulimit -c 0

#: The first leg's port (serve-private.sbatch API_PORT).
DEFAULT_PORT=30000
#: The name the server answers to (serve-private.sbatch VLLM_SERVED_MODEL).
VLLM_SERVED_MODEL=hpcagent-bench-vllm
#: A completion long enough to time, short enough to answer in seconds.
DEFAULT_MAX_TOKENS=128
#: Seconds one request may take; a loaded server answers well inside it.
REQUEST_TIMEOUT_S=300

node="${1:?usage: ping-endpoint.sh <node> <preset>}"
preset="${2:?usage: ping-endpoint.sh <node> <preset>}"
[[ "${preset}" =~ ^[a-z0-9]+$ ]] || { echo "ping-endpoint: preset must be a name like mi200, got '${preset}'" >&2; exit 2; }
port="${PORT:-${DEFAULT_PORT}}"
key_file="${KEY_FILE:-~/.config/hpcagent-bench/${preset}-endpoint.key}"
hops="${HPCAGENT_BENCH_SSH_JUMP:+${HPCAGENT_BENCH_SSH_JUMP},}${HPCAGENT_BENCH_LOGIN_HOST:-}"
hops="${hops%,}"
jump=(${hops:+-J "${hops}"})

ssh "${jump[@]}" -o BatchMode=yes "${node}" bash -s -- \
    "${port}" "${key_file}" "${VLLM_SERVED_MODEL}" "${MAX_TOKENS:-${DEFAULT_MAX_TOKENS}}" "${REQUEST_TIMEOUT_S}" <<'ON_NODE'
set -euo pipefail
port=$1 key_file=${2/#\~/$HOME} model=$3 max_tokens=$4 timeout=$5
url="http://127.0.0.1:${port}"
[[ -r "${key_file}" ]] || { echo "FAIL: no key file ${key_file} on $(hostname)" >&2; exit 1; }
header=$(mktemp)
trap 'rm -f "${header}"' EXIT
printf 'Authorization: Bearer %s\n' "$(cat "${key_file}")" > "${header}"
body=$(printf '{"model": "%s", "max_tokens": %d, "messages": [{"role": "user", "content": "Explain in two sentences what a stencil kernel is."}], "chat_template_kwargs": {"enable_thinking": false}}' "${model}" "${max_tokens}")

check() {  # check <what> <want> <got>
    printf '%-26s %s (want %s)\n' "$1" "$3" "$2"
    [[ "$3" == "$2" ]] || { echo "FAIL: $1" >&2; exit 1; }
}
check "health" 200 "$(curl -s -o /dev/null -w '%{http_code}' -m "${timeout}" "${url}/health")"
check "POST without the key" 401 "$(curl -s -o /dev/null -w '%{http_code}' -m "${timeout}" \
    -H 'Content-Type: application/json' -d "${body}" "${url}/v1/chat/completions")"
answer=$(mktemp)
trap 'rm -f "${header}" "${answer}"' EXIT
timing=$(curl -s -o "${answer}" -w '%{http_code} %{time_total}' -m "${timeout}" -H 'Content-Type: application/json' \
    -H "@${header}" -d "${body}" "${url}/v1/chat/completions")
check "chat completion with key" 200 "${timing%% *}"
python3 - "${answer}" "${timing##* }" <<'REPORT'
import json, sys
reply = json.load(open(sys.argv[1]))
seconds = float(sys.argv[2])
text = reply["choices"][0]["message"]["content"] or ""
tokens = reply["usage"]["completion_tokens"]
if not text.strip():
    sys.exit("FAIL: the completion is empty")
print(f"completion                 {tokens} tokens in {seconds:.2f} s = {tokens / seconds:.1f} tok/s")
print(text.strip())
REPORT
ON_NODE

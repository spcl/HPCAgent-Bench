#!/bin/bash
#SBATCH --job-name=ncu_roofline
#SBATCH -A dphpc
#SBATCH --gpus=5060ti:1            # Switch to gb10:1 for ARM64
#SBATCH --time=01:00:00
#SBATCH --output=ncu_roofline_%j.out
#SBATCH --error=ncu_roofline_%j.err

set -euo pipefail

# ==============================================================================
# 0. Resolve Project Root (this script lives in <PROJECT_ROOT>/rooflining/)
# ==============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$SCRIPT_DIR}"
ORIG_PWD="$(pwd)"

is_project_root() {
    [[ -f "$1/pyproject.toml" || -d "$1/hpcagent_bench" ]]
}

REPO_ROOT=""
for base_dir in "$SUBMIT_DIR" "$SCRIPT_DIR" "$(pwd)"; do
    if [[ "$(basename "$base_dir")" == "rooflining" ]]; then
        parent_dir="$(cd "$base_dir/.." && pwd)"
        if is_project_root "$parent_dir"; then
            REPO_ROOT="$parent_dir"
            break
        fi
    fi
    if is_project_root "$base_dir"; then
        REPO_ROOT="$(cd "$base_dir" && pwd)"
        break
    fi
    parent_dir="$(cd "$base_dir/.." 2>/dev/null && pwd || true)"
    if [[ -n "$parent_dir" ]] && is_project_root "$parent_dir"; then
        REPO_ROOT="$parent_dir"
        break
    fi
done

if [[ -z "$REPO_ROOT" ]]; then
    echo "ERROR: Could not locate HPCAgent-Bench project root one level above '$SUBMIT_DIR'." >&2
    exit 1
fi

cd "$REPO_ROOT"
ROOFLINE_DIR="$REPO_ROOT/rooflining"
PLOT_SCRIPT="$ROOFLINE_DIR/plot_roofline.py"
DISCOVER_SCRIPT="$ROOFLINE_DIR/discover_kernels.py"
echo "Project root:   $REPO_ROOT"
echo "Rooflining dir: $ROOFLINE_DIR"

# ==============================================================================
# 1. Load Benchmark Tuples from Input File
#    Usage: sbatch profile_roofline.sh <benchmarks_file>
#       or: BENCHMARKS_FILE=<benchmarks_file> sbatch profile_roofline.sh
#
#    File line format: "benchmark_name | subkernel_1, subkernel_2, ..."
#    - benchmark_name: HPCAgent-Bench framework name passed to `-b`
#    - subkernels:     Comma-separated GPU kernel names that together form one
#                      logical end-to-end operation. `ncu` profiles 1 call per
#                      listed subkernel (so `launch-count = len(subkernels)`) and
#                      `plot_roofline.py` aggregates them into one end-to-end
#                      roofline point (summed FLOPs, DRAM bytes, and runtime).
#    - Leave the right side empty ("eigh_generalized |") to auto-discover the
#      minimal set of unique GPU kernels (and exact call counts) in 1 warmed-up
#      call via `discover_kernels.py`, then profile 1 invocation of each unique
#      kernel with `ncu --kernel-id` and weight by call count in `plot_roofline.py`.
# ==============================================================================
RAW_BENCHMARKS_FILE="${1:-${BENCHMARKS_FILE:-}}"
if [[ -z "$RAW_BENCHMARKS_FILE" ]]; then
    echo "ERROR: No benchmarks input file provided." >&2
    echo "Usage: $0 <benchmarks_file>" >&2
    echo "   or: BENCHMARKS_FILE=<benchmarks_file> sbatch $0" >&2
    echo "Available input files in $ROOFLINE_DIR:" >&2
    ls -1 "$ROOFLINE_DIR"/*.txt >&2 2>/dev/null || true
    exit 1
fi

BENCHMARKS_FILE=""
for cand in \
    "$RAW_BENCHMARKS_FILE" \
    "$ORIG_PWD/$RAW_BENCHMARKS_FILE" \
    "$SUBMIT_DIR/$RAW_BENCHMARKS_FILE" \
    "$ROOFLINE_DIR/$RAW_BENCHMARKS_FILE" \
    "$REPO_ROOT/$RAW_BENCHMARKS_FILE"; do
    if [[ -f "$cand" ]]; then
        BENCHMARKS_FILE="$(cd "$(dirname "$cand")" && pwd)/$(basename "$cand")"
        break
    fi
done

if [[ -z "$BENCHMARKS_FILE" ]]; then
    echo "ERROR: Benchmarks input file not found: '$RAW_BENCHMARKS_FILE'" >&2
    exit 1
fi

mapfile -t BENCHMARKS < "$BENCHMARKS_FILE"
echo "Benchmarks file: $BENCHMARKS_FILE"

trim_ws() {
    local s="$1"
    s="${s#"${s%%[![:space:]]*}"}"
    s="${s%"${s##*[![:space:]]}"}"
    printf '%s' "$s"
}

# Validate input file upfront and count explicit vs auto-discovered entries
EXPLICIT_COUNT=0
AUTO_COUNT=0
VALIDATION_ERRORS=0
for idx in "${!BENCHMARKS[@]}"; do
    line_no=$((idx + 1))
    entry="${BENCHMARKS[$idx]%$'\r'}"
    trimmed_entry="$(trim_ws "${entry%%#*}")"
    [[ -z "$trimmed_entry" ]] && continue

    if [[ "$trimmed_entry" == *"|"* ]]; then
        raw_bench="${trimmed_entry%%|*}"
        raw_subs="${trimmed_entry#*|}"
    else
        raw_bench="$trimmed_entry"
        raw_subs=""
    fi

    kernel="$(trim_ws "$raw_bench")"
    if [[ -z "$kernel" ]]; then
        echo "ERROR: ${BENCHMARKS_FILE}:${line_no}: empty benchmark name: '$trimmed_entry'" >&2
        VALIDATION_ERRORS=$((VALIDATION_ERRORS + 1))
        continue
    fi

    has_sub=0
    IFS=',' read -ra _parts <<< "$raw_subs"
    for p in "${_parts[@]}"; do
        if [[ -n "$(trim_ws "$p")" ]]; then
            has_sub=1
            break
        fi
    done
    if [[ "$has_sub" -eq 1 ]]; then
        EXPLICIT_COUNT=$((EXPLICIT_COUNT + 1))
    else
        AUTO_COUNT=$((AUTO_COUNT + 1))
    fi
done

if [[ "$VALIDATION_ERRORS" -gt 0 ]]; then
    echo "ERROR: $VALIDATION_ERRORS invalid line(s) in '$BENCHMARKS_FILE'." >&2
    exit 1
fi
TOTAL_COUNT=$((EXPLICIT_COUNT + AUTO_COUNT))
if [[ "$TOTAL_COUNT" -eq 0 ]]; then
    echo "ERROR: No active benchmark entries found in '$BENCHMARKS_FILE'." >&2
    exit 1
fi
echo "Validated $TOTAL_COUNT benchmark entries in $BENCHMARKS_FILE (explicit=$EXPLICIT_COUNT, auto-discover=$AUTO_COUNT)."

FRAMEWORK="${FRAMEWORK:-triton}"          # Tag recorded in metadata (can be extended for lib baselines later)
PRESET="${PRESET:-M}"                     # Preset M gives representative GPU workloads (S is usually too small)
DTYPE="${DTYPE:-fp32-if-allowed}"         # float32 where allowed, else float64 for fp64-only kernels
CYCLES="${CYCLES:-1}"                     # Number of full subkernel cycles to capture (default: 1 logical pass)
LAUNCH_SKIP="${LAUNCH_SKIP:-0}"           # Matching launches to skip before capturing (default: 0; Pass 1 already warms up)
CUDA_MODULE="${CUDA_MODULE:-cuda/13.4.1}"  # Matches Blackwell (5060 Ti / GB10) and .ncu-repz format
OUT_DIR="${OUT_DIR:-$REPO_ROOT/results/ncu_roofline_${SLURM_JOB_ID:-local}}"
mkdir -p "$OUT_DIR"
PROFILE_LOG="${OUT_DIR}/profiled_kernels.log"
: > "$PROFILE_LOG"
echo "# Profiled kernels log — $(date -Iseconds)" >> "$PROFILE_LOG"
echo "# Input file: $BENCHMARKS_FILE (framework=$FRAMEWORK, preset=$PRESET, dtype=$DTYPE)" >> "$PROFILE_LOG"

# ==============================================================================
# 2. Load CUDA Module (provides `ncu`) & Verify
# ==============================================================================
if ! command -v module >/dev/null 2>&1; then
    [[ -f /etc/profile.d/modules.sh ]] && source /etc/profile.d/modules.sh
fi

module load "$CUDA_MODULE"
echo "Loaded module: $CUDA_MODULE"
echo "Using ncu: $(command -v ncu)"
ncu --version | head -n 2

# ==============================================================================
# 3. Cluster & Triton Cache Environment Setup
# ==============================================================================
export PYTHONUNBUFFERED=1

ARCH="$(uname -m)"
if [[ "$ARCH" == "aarch64" ]]; then
    export UV_PROJECT_ENVIRONMENT="$REPO_ROOT/.venv-arm64"
else
    export UV_PROJECT_ENVIRONMENT="$REPO_ROOT/.venv-x86"
fi

# Persist Triton compiled binaries AND autotuning winners across separate runs!
export TRITON_CACHE_DIR="${SCRATCH:-$HOME}/.triton_cache_${ARCH}"
export TRITON_CACHE_AUTOTUNING=1
export TRITON_PRINT_AUTOTUNING=1
mkdir -p "$TRITON_CACHE_DIR"

# HPCAgent-Bench required environment variables on the ETH student cluster
ulimit -s "$(ulimit -H -s)"
export OMP_STACKSIZE=512M
export OMP_THREAD_LIMIT="$(nproc)"
export HPCAGENT_BENCH_GRADING_SEAL=false
export HPCAGENT_BENCH_MEASUREMENT_PARENT_CLOCK=false

# ==============================================================================
# 4. Two-Pass Workflow per Benchmark Tuple:
#    Pass 1 (No Profiler):
#      - Explicit subkernels: Warm up JIT & cache best @triton.autotune config
#      - Empty subkernels:    Warm up + auto-discover minimal unique kernel set
#                             and exact call counts via `discover_kernels.py`
#    Pass 2 (Under ncu):
#      - Explicit subkernels: Profile listed subkernels for CYCLES logical passes
#      - Auto-discovered:     Profile 1 invocation of each unique discovered
#                             kernel (`--kernel-id ::regex:^...$:1`) and record
#                             call-count weights in `<kernel>.meta.json`
# ==============================================================================
SUCCEEDED_BENCHMARKS=()
FAILED_BENCHMARKS=()

record_failure() {
    local bench="$1"
    local mode="$2"
    local reason="$3"
    local msg="[FAIL] ${bench} (mode=${mode}): ${reason}"
    echo "$msg"
    printf '%s\n\n' "$msg" >> "$PROFILE_LOG"
    FAILED_BENCHMARKS+=("${bench} (${reason})")
}

for entry in "${BENCHMARKS[@]}"; do
    # Strip CR, inline/full-line comments, and whitespace
    entry="${entry%$'\r'}"
    trimmed_entry="$(trim_ws "${entry%%#*}")"
    [[ -z "$trimmed_entry" ]] && continue

    if [[ "$trimmed_entry" == *"|"* ]]; then
        raw_bench="${trimmed_entry%%|*}"
        raw_subs="${trimmed_entry#*|}"
    else
        raw_bench="$trimmed_entry"
        raw_subs=""
    fi
    kernel="$(trim_ws "$raw_bench")"

    SUBKERNELS=()
    if [[ -n "$(trim_ws "$raw_subs")" ]]; then
        IFS=',' read -ra _parts <<< "$raw_subs"
        for p in "${_parts[@]}"; do
            item="$(trim_ws "$p")"
            [[ -n "$item" ]] && SUBKERNELS+=("$item")
        done
    fi

    REP_FILE="${OUT_DIR}/${kernel}"
    CSV_FILE="${OUT_DIR}/${kernel}.csv"
    META_FILE="${OUT_DIR}/${kernel}.meta.json"
    DISCOVER_JSON="${OUT_DIR}/${kernel}.discovered.json"

    echo "=================================================================="
    echo "[$(date +%H:%M:%S)] Benchmark: $kernel (framework=$FRAMEWORK, preset=$PRESET, dtype=$DTYPE)"

    DISCOVERY_MODE="explicit"
    SUBKERNEL_WEIGHTS_JSON="{}"
    DISCOVERED_TOTAL_LAUNCHES="null"

    if [[ ${#SUBKERNELS[@]} -gt 0 ]]; then
        echo "  Mode: explicit (${#SUBKERNELS[@]} subkernel entry/entries): ${SUBKERNELS[*]}"
        echo "=================================================================="

        # --- Pass 1: Unprofiled warmup + autotuning + runtime stats capture ---
        echo "--> Pass 1/2: Warming up Triton autotune cache & collecting runtime stats..."
        if ! uv run python "$DISCOVER_SCRIPT" \
            -b "$kernel" \
            -f "$FRAMEWORK" \
            -p "$PRESET" \
            -d "$DTYPE" \
            --stats-only \
            --out-json "$DISCOVER_JSON"; then
            record_failure "$kernel" "$DISCOVERY_MODE" "Pass 1 warmup/stats capture failed"
            continue
        fi

        # --- Build ncu filtering flags (explicit mode) ---
        joined_regex="$(uv run python -c 'import re, sys; print("|".join(re.escape(s) for s in sys.argv[1:]))' "${SUBKERNELS[@]}")"
        launch_count=$(( ${#SUBKERNELS[@]} * CYCLES ))
        NCU_FILTER_ARGS=(
            --kernel-name "regex:^(${joined_regex})$"
            --launch-skip "$LAUNCH_SKIP"
            --launch-count "$launch_count"
        )
        NCU_FILTER_DESC="--kernel-name regex:^(${joined_regex})$ --launch-skip $LAUNCH_SKIP --launch-count $launch_count"
        echo "--> Pass 2/2: Profiling explicit set: $NCU_FILTER_DESC"
    else
        DISCOVERY_MODE="auto"
        echo "  Mode: auto-discover minimal GPU kernel set (torch.profiler)"
        echo "=================================================================="

        # --- Pass 1: Warmup + auto-discover minimal unique kernel set & call counts ---
        echo "--> Pass 1/2: Warming up & discovering minimal GPU kernel set..."
        if ! uv run python "$DISCOVER_SCRIPT" \
            -b "$kernel" \
            -f "$FRAMEWORK" \
            -p "$PRESET" \
            -d "$DTYPE" \
            --out-json "$DISCOVER_JSON"; then
            record_failure "$kernel" "$DISCOVERY_MODE" "Pass 1 auto-discovery failed"
            continue
        fi

        mapfile -t SUBKERNELS < <(uv run python -c '
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
for s in d["subkernels"]:
    print(s)
' "$DISCOVER_JSON")
        if [[ ${#SUBKERNELS[@]} -eq 0 ]]; then
            record_failure "$kernel" "$DISCOVERY_MODE" "auto-discovery found 0 GPU kernels"
            continue
        fi
        SUBKERNEL_WEIGHTS_JSON="$(uv run python -c '
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print(json.dumps(d["subkernel_weights"]))
' "$DISCOVER_JSON")"

        # --- Build ncu filtering flags (1st invocation of each unique discovered kernel) ---
        joined_regex="$(uv run python -c 'import re, sys; print("|".join(re.escape(s) for s in sys.argv[1:]))' "${SUBKERNELS[@]}")"
        inv_nr=$(( LAUNCH_SKIP + 1 ))
        NCU_FILTER_ARGS=(
            --kernel-id "::regex:^(${joined_regex})$:${inv_nr}"
        )
        NCU_FILTER_DESC="--kernel-id ::regex:^(${joined_regex})$:${inv_nr} (1 launch per unique kernel; weights=$SUBKERNEL_WEIGHTS_JSON)"
        echo "--> Pass 2/2: Profiling minimal discovered set (${#SUBKERNELS[@]} unique kernels): $NCU_FILTER_DESC"
    fi

    # Remove any stale report files from previous runs in the same OUT_DIR
    rm -f "${REP_FILE}.ncu-repz" "${REP_FILE}.ncu-rep"

    if ! ncu --set roofline \
        --target-processes all \
        "${NCU_FILTER_ARGS[@]}" \
        --force-overwrite \
        -o "$REP_FILE" \
        uv run hpcagent-bench run-framework \
            -f "$FRAMEWORK" \
            -b "$kernel" \
            -p "$PRESET" \
            -d "$DTYPE" \
            -r 1; then
        record_failure "$kernel" "$DISCOVERY_MODE" "Pass 2 ncu run failed"
        continue
    fi

    # Handle both .ncu-repz (CUDA 13.x compressed) and .ncu-rep (uncompressed)
    if [[ -f "${REP_FILE}.ncu-repz" ]]; then
        ACTUAL_REP="${REP_FILE}.ncu-repz"
    elif [[ -f "${REP_FILE}.ncu-rep" ]]; then
        ACTUAL_REP="${REP_FILE}.ncu-rep"
    else
        record_failure "$kernel" "$DISCOVERY_MODE" "no .ncu-repz/.ncu-rep report written (no matching kernels profiled — check .err log)"
        continue
    fi

    if ! ncu --import "$ACTUAL_REP" --page raw --csv > "$CSV_FILE"; then
        rm -f "$CSV_FILE"
        record_failure "$kernel" "$DISCOVERY_MODE" "ncu --import failed on $ACTUAL_REP"
        continue
    fi

    # Write sidecar metadata merging Pass 1 stats/discovery with ncu manifest
    uv run python - "$META_FILE" "$DISCOVER_JSON" "$kernel" "$FRAMEWORK" "$PRESET" "$DTYPE" "$DISCOVERY_MODE" "$CYCLES" "${SUBKERNELS[@]}" <<'PY'
import json, sys

meta_path, disc_path, bench, impl, preset, dtype, mode, cycles = sys.argv[1:9]
subkernels = sys.argv[9:]
disc = json.load(open(disc_path, encoding="utf-8"))

meta = {
    "benchmark": bench,
    "category": disc.get("category", "unknown"),
    "implementation": impl,
    "preset": preset,
    "dtype": dtype,
    "resolved_dtype": disc.get("resolved_dtype", dtype),
    "discovery_mode": mode,
    "cycles": int(cycles),
    "full_call_time_s": disc.get("full_call_time_s"),
    "discovered_total_launches": disc.get("total_launches"),
    "subkernels": subkernels,
    "subkernel_weights": disc.get("subkernel_weights", {}) if mode == "auto" else {},
    "params": disc.get("params", {}),
    "data_stats": disc.get("data_stats", {}),
}
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
    f.write("\n")
PY

    # Log exact kernels captured in the exported ncu CSV (to stdout and profiled_kernels.log)
    uv run python - "$kernel" "$DISCOVERY_MODE" "$CSV_FILE" "$META_FILE" "$PROFILE_LOG" "$NCU_FILTER_DESC" <<'PY'
import csv, json, sys

bench, mode, csv_path, meta_path, log_path, filter_desc = sys.argv[1:7]
meta = json.load(open(meta_path, encoding="utf-8"))
expected = list(dict.fromkeys(meta.get("subkernels", [])))
weights = meta.get("subkernel_weights") or {}

with open(csv_path, encoding="utf-8", errors="replace", newline="") as f:
    lines = [ln for ln in f if not ln.startswith("==")]

captured = []
if len(lines) >= 3:
    reader = csv.reader(lines)
    headers = [h.strip() for h in next(reader)]
    units = [u.strip() for u in next(reader)]
    u_map = {headers[i]: (units[i] if i < len(units) else "") for i in range(len(headers))}
    for raw in reader:
        if len(raw) < 2:
            continue
        row = {headers[i]: (raw[i].strip() if i < len(raw) else "") for i in range(len(headers))}
        kname = row.get("Kernel Name", "<unknown>")
        dur = row.get("gpu__time_duration.sum", "?")
        dur_u = u_map.get("gpu__time_duration.sum", "")
        captured.append((kname, dur, dur_u))

captured_names = {k for k, _, _ in captured}
missing = [s for s in expected if s not in captured_names]

summary_lines = [
    f"[profiled] {bench} (mode={mode}) | filter: {filter_desc}",
    f"           expected ({len(expected)} unique): {expected}" + (f" | weights={weights}" if weights else ""),
    f"           captured ({len(captured)} launches):",
]
for i, (kname, dur, dur_u) in enumerate(captured):
    w_str = f" | weight={weights[kname]}" if kname in weights else ""
    summary_lines.append(f"             [{i:>2}] {kname} ({dur} {dur_u}{w_str})")
if missing:
    summary_lines.append(f"           [WARN] missing expected kernel(s): {missing}")

text = "\n".join(summary_lines)
print(text)
with open(log_path, "a", encoding="utf-8") as lf:
    lf.write(text + "\n\n")
PY

    SUCCEEDED_BENCHMARKS+=("$kernel")
    echo "--> Saved: ${ACTUAL_REP}, ${CSV_FILE}, and ${META_FILE}"
done

echo "=================================================================="
echo "Profiling summary: ${#SUCCEEDED_BENCHMARKS[@]} succeeded, ${#FAILED_BENCHMARKS[@]} failed"
if [[ ${#FAILED_BENCHMARKS[@]} -gt 0 ]]; then
    echo "Failed benchmarks:"
    for fb in "${FAILED_BENCHMARKS[@]}"; do
        echo "  - $fb"
    done
fi
echo "=================================================================="

# ==============================================================================
# 6. Generate End-to-End Aggregated Roofline Chart & Summary Tables
# ==============================================================================
if [[ ${#SUCCEEDED_BENCHMARKS[@]} -eq 0 ]]; then
    echo "[WARN] No benchmarks succeeded; skipping roofline plot generation."
elif [[ -f "$PLOT_SCRIPT" ]]; then
    echo "=================================================================="
    echo "Generating end-to-end aggregated roofline plot using $PLOT_SCRIPT..."
    echo "=================================================================="
    uv run python "$PLOT_SCRIPT" \
        --input-dir "$OUT_DIR" \
        --out-prefix "${OUT_DIR}/roofline_summary" \
        --precision auto \
        --theoretical \
        --per-category \
        --mode sum \
        --allow-inst-fallback
else
    echo "[WARN] Expected $PLOT_SCRIPT not found; skipping automatic plot generation."
fi

echo "Done! All outputs are in: $OUT_DIR"

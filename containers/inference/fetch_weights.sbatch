#!/usr/bin/env bash
# Download serving weights under FAST_SCRATCH and restripe them for Lustre.
# Download runs inside the container (huggingface_hub); audit/restripe runs on the host (lfs exists only there).
# PFL defaults are not inherited by hf download, so every new model is restriped and verified.
# MODELS lists repositories, each with the commit to fetch after an @ (inference.model_revision), else the hub's current.
# Knobs: MODELS, AUDIT_ONLY=1, EDF or INFERENCE_CE_ENV, ALLOW_SLOW_SCRATCH=1. Submit it through `job submit`, which
# exports the system's fast_scratch (hpcagent_bench/cluster/systems.yaml) as FAST_SCRATCH. Example:
#   INFERENCE_CE_ENV=hpcagent-bench-sglang-mi300-latest hpcagent-bench job submit containers/inference/fetch_weights.sbatch
#   MODELS="Qwen/Qwen3.8-27B@<commit>" hpcagent-bench job submit containers/inference/fetch_weights.sbatch
#   MODELS="moonshotai/Kimi-K2.7-Code" AUDIT_ONLY=1 hpcagent-bench job submit containers/inference/fetch_weights.sbatch
#SBATCH --job-name=fetch-weights
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --hint=nomultithread
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --no-requeue

set -Eeuo pipefail
ulimit -c 0

SCRATCH="${SCRATCH:?set SCRATCH}"
REPO="${REPO:-$(git -C "${SLURM_SUBMIT_DIR:-${PWD}}" rev-parse --show-toplevel 2>/dev/null || true)}"
[[ -n "${REPO}" && -f "${REPO}/helpers/scripts/cache_env.sh" ]] || { echo "FAIL: no checkout: set REPO or submit from inside one" >&2; exit 1; }
. "${REPO}/helpers/scripts/cache_env.sh"
AUDIT_ONLY="${AUDIT_ONLY:-0}"
if [[ "${FAST_SCRATCH_NAMED}" != 1 && "${ALLOW_SLOW_SCRATCH:-0}" != 1 ]]; then
    echo "FAIL: no system names fast_scratch, so weights would land on \$SCRATCH (${SCRATCH}); submit with" \
        "hpcagent-bench job submit on a system that names it (ALLOW_SLOW_SCRATCH=1 to accept \$SCRATCH)" >&2
    exit 1
fi

# Every model the experiment serves. Weights are ~1.5 TB in total, so the default is the full set
# only because a partial one is the thing that bites six hours into an experiment.
MODELS="${MODELS:-moonshotai/Kimi-K2.7-Code Qwen/Qwen3.8-27B openai/gpt-oss-120b}"
for model in ${MODELS}; do
    [[ "${model}" =~ ^[^@]+(@[0-9a-f]{40})?$ ]] || { echo "FAIL: '${model}' is no <repo> or <repo>@<40-digit commit>" >&2; exit 2; }
done

STRIPE_SIZE_BYTES="$(numfmt --from=iec "${WEIGHTS_STRIPE_SIZE}")"
MIN_BLOB_BYTES="${MIN_BLOB_BYTES:-1073741824}"   # only wide-stripe what is worth striping

mkdir -p "${HF_HOME}/hub" "${SCRATCH}/ce-images/logs"
echo "job:     ${SLURM_JOB_ID}"
echo "HF_HOME: ${HF_HOME}"
echo "layout:  past 64 MiB, ${WEIGHTS_STRIPE_COUNT} OSTs (-1: every OST) in ${WEIGHTS_STRIPE_SIZE} stripes"
echo "models:  ${MODELS}"
echo "mode:    $([ "${AUDIT_ONLY}" = 1 ] && echo 'AUDIT ONLY' || echo 'download + restripe')"
echo

# The PFL default. Harmless when it does not take (see the header) and correct for anything that
# does honour it, so it stays -- it is just not TRUSTED.
if command -v lfs >/dev/null 2>&1; then
    hpcagent_bench_site stripe-weights "${HF_HOME}/hub" 2>/dev/null \
        && echo "PFL default set on ${HF_HOME}/hub" \
        || echo "note: setstripe failed on ${HF_HOME}/hub (non-Lustre?) -- continuing"
else
    echo "note: no lfs on this host; layout cannot be checked or fixed here"
fi
echo

# ---- 1. download, inside the container, where huggingface_hub lives ---------------------------
if [ "${AUDIT_ONLY}" != 1 ]; then
    EDF="${EDF:-${EDF_PATH%%:*}/${INFERENCE_CE_ENV:?set EDF (an EDF name or .toml path) or INFERENCE_CE_ENV (an EDF name)}.toml}"
    for model in ${MODELS}; do
        echo "=== downloading ${model}"
        MODEL="${model}" srun --environment="${EDF}" --cpus-per-task="${SLURM_CPUS_ON_NODE:-96}" \
            bash -c 'exec "${HPCAGENT_BENCH_IMAGE_PYTHON:?the EDF names its interpreter}" -' <<'PY'
import os
from huggingface_hub import snapshot_download

repo, unused, revision = os.environ["MODEL"].partition("@")
# max_workers is the download parallelism, not a thread pool for one file; 8 is what the experiment
# path uses and what the mirror tolerates.
path = snapshot_download(repo_id=repo, revision=revision or None, max_workers=8)
print(f"resolved {os.environ['MODEL']} -> {path}", flush=True)
PY
    done
    echo
fi

# ---- 2. audit and fix the layout, on the HOST, where lfs exists -------------------------------
command -v lfs >/dev/null 2>&1 || { echo "no lfs: skipping layout audit"; exit 0; }

rc=0
MIN_STRIPES="$(hpcagent_bench_site min-stripes "${HF_HOME}/hub")"
for model in ${MODELS}; do
    repo="${model%@*}"
    dir="${HF_HOME}/hub/models--${repo//\//--}"
    if [ ! -d "${dir}" ]; then
        echo "=== ${repo}: NOT PRESENT at ${dir}" >&2
        rc=1
        continue
    fi
    echo "=== ${repo}"
    total=0; narrow=0; fixed=0; still=0

    # Use process substitution, not xargs: lfs needs stdin from /dev/null, which would starve xargs.
    while read -r blob; do
        total=$((total + 1))
        # Digits only, then the last: lfs getstripe prints a TRAILING BLANK LINE (a bare tail -1 reads "" and every
        # numeric guard then calls the blob narrow), and a PFL file prints one value per instantiated component.
        sc="$(lfs getstripe -c "${blob}" </dev/null 2>/dev/null | grep -E '^[0-9]+$' | tail -1)"
        ss="$(lfs getstripe -S "${blob}" </dev/null 2>/dev/null | grep -E '^[0-9]+$' | tail -1)"
        case "${sc}" in ''|*[!0-9]*) sc=0 ;; esac
        [ "${sc}" -ge "${MIN_STRIPES}" ] && [ "${ss:-0}" = "${STRIPE_SIZE_BYTES}" ] && continue
        narrow=$((narrow + 1))
        if [ "${AUDIT_ONLY}" = 1 ]; then continue; fi
        # Safe ONLY because nothing is serving this model right now. A migrate under a running
        # server is what the "while nothing reads them" warning in run_cluster.sh is about.
        lfs migrate -c "${WEIGHTS_STRIPE_COUNT}" -S "${WEIGHTS_STRIPE_SIZE}" "${blob}" </dev/null >/dev/null 2>&1 || true
        sc2="$(lfs getstripe -c "${blob}" </dev/null 2>/dev/null | grep -E '^[0-9]+$' | tail -1)"
        ss2="$(lfs getstripe -S "${blob}" </dev/null 2>/dev/null | grep -E '^[0-9]+$' | tail -1)"
        case "${sc2}" in ''|*[!0-9]*) sc2=0 ;; esac
        if [ "${sc2}" -ge "${MIN_STRIPES}" ] && [ "${ss2:-0}" = "${STRIPE_SIZE_BYTES}" ]; then fixed=$((fixed + 1)); else still=$((still + 1)); fi
    # -L + readlink -f: a blob may be a link into a shared content store (hub/blobs/<xx>/), which
    # -type f alone never lists; the store file is what gets audited and restriped.
    done < <(find -L "${dir}/snapshots" -type f -size +"${MIN_BLOB_BYTES}"c -exec readlink -f {} + 2>/dev/null | sort -u)

    printf '  blobs>1G=%s  narrow=%s  restriped=%s  STILL NARROW=%s\n' \
           "${total}" "${narrow}" "${fixed}" "${still}"
    # VERIFY rather than trust the migrate exit code, which is 0 even when it moved nothing.
    if [ "${still}" -gt 0 ]; then
        echo "  FAIL: ${still} blob(s) did not reach ${MIN_STRIPES} stripes of ${WEIGHTS_STRIPE_SIZE}" >&2
        rc=1
    elif [ "${total}" -eq 0 ]; then
        echo "  FAIL: no blobs over 1G found -- the download did not land here" >&2
        rc=1
    else
        echo "  OK: every blob >1G spans >= ${MIN_STRIPES} OSTs in ${WEIGHTS_STRIPE_SIZE} stripes"
    fi
done

echo
if [ "${rc}" -eq 0 ]; then echo "WEIGHTS READY: downloaded and wide-striped under ${HF_HOME}"
else echo "WEIGHTS NOT READY -- see the failures above" >&2; fi
exit "${rc}"

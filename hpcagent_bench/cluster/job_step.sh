#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Launch helpers for `hpcagent-bench <verb>` job steps; sourced by job scripts, defines functions only.
#
# job_step_judge_edf <path>  judge EDF (JUDGE_EDF) with this checkout mounted and removed on shell exit.
# job_step <srun-args> -- <argv>
#                               one srun step running `python -m hpcagent_bench <argv>` in every task. A dead task takes
#                               no other down (--kill-on-bad-exit=0) and an OOM kills only its victim (--oom-kill-step=0
#                               where srun has it, Slurm 24.05+), whatever the site's slurm.conf says; memory is bound
#                               to the cores' NUMA domain. In the task, the main thread's stack goes to its hard limit
#                               and OMP_THREAD_LIMIT is re-derived from the task's own cores: the batch shell's value
#                               (env.sh's, the whole node) would loosen every graded child's RLIMIT_DATA cap by the
#                               stacks of threads the task does not own (native_call.thread_stack_reserve).
#                               The interpreter is the image's in the judge EDF, else JOB_STEP_PYTHON
#                               (default ${HPCAGENT_BENCH_PYTHON:-python3}). JOB_STEP_ENV holds the NAME=value pairs
#                               a container step must be handed (its environment is sanitised), never a config key.
#                               JOB_STEP_KEYS holds the dotted=value config keys the batch shell computed: they reach
#                               the step through its run file (job_step_run_file), HPCAGENT_BENCH_RUN.
# job_step_paths <flag>... -- <argv>
#                             make the value of each named flag absolute in JOB_STEP_ARGS.
# run_job_shards <argv>       one overlapping step per shard (SLURM_NTASKS) with its own node, GPU slot
#                             and socket-major core mask; returns the last failing shard status.

# A core dump lands in the crashing process's CWD (the checkout) and Slurm propagates the
# SUBMITTER's core limit, so the floor has to be set here.
ulimit -S -c 0  # soft core floor only; a judge-core setup can raise its own
#: The checkout this file belongs to: its .cache holds the step run files, and every step's container mounts it.
JOB_STEP_CHECKOUT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
# The batch shell freezes each step's run file with the host interpreter.
. "${JOB_STEP_CHECKOUT}/helpers/scripts/host_python.sh"
JOB_STEP_EDF=""
JOB_STEP_ENV=()
JOB_STEP_KEYS=()
JOB_STEP_ARGS=()

#: Step task shell: raise stack to hard limit, derive OMP_NUM_THREADS from the widest NUMA domain
#: (loaded once by numpy and kept by graded children), then exec the verb. Contains no single quotes
#: because job_step passes it through bash -c.
JOB_STEP_SCRIPT='ulimit -s "$(ulimit -H -s)"
export PYTHONUNBUFFERED=1
# HPCAGENT_BENCH_DACE_CHECKOUT: a dace checkout every DaCe column imports ahead of the image'"'"'s dace (a run on the
# latest dace-extended); the CPF cache then keys on its HEAD (cpf.canonical.dace_commit).
[[ -z "${HPCAGENT_BENCH_DACE_CHECKOUT:-}" ]] || export PYTHONPATH="${HPCAGENT_BENCH_DACE_CHECKOUT}${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_THREAD_LIMIT="$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)"
declare -A core_of
for range in $(sed -n "s/^Cpus_allowed_list:[[:space:]]*//p" /proc/self/status | tr , " "); do
    for (( cpu = ${range%-*}; cpu <= ${range#*-}; cpu++ )); do
        node=(/sys/devices/system/cpu/cpu"${cpu}"/node[0-9]*)
        core_of["${node[0]##*node}:$(< /sys/devices/system/cpu/cpu"${cpu}"/topology/thread_siblings_list)"]=1
    done
done 2>/dev/null
(( ${#core_of[@]} )) && export OMP_NUM_THREADS="$(printf "%s\n" "${!core_of[@]}" | cut -d: -f1 | sort | uniq -c |
    sort -n | tail -n 1 | awk "{ print \$1 }")"
exec "${JOB_STEP_PYTHON:-${HPCAGENT_BENCH_IMAGE_PYTHON:?no image python}}" -m hpcagent_bench "$@"'

job_step_judge_edf() {
    local out="$1" repo="${HPCAGENT_BENCH_REPO:?job_step_judge_edf: no HPCAGENT_BENCH_REPO}" image_sha
    local -a container=("${HPCAGENT_BENCH_HOST_PYTHON}" -m hpcagent_bench.launch container)
    mkdir -p "$(dirname "${out}")"
    HPCAGENT_BENCH_REPO="${repo}" "${container[@]}" edf-checkout "${JUDGE_EDF:?job_step_judge_edf: no JUDGE_EDF}" \
        "${repo}" "${out}" || return 2
    "${container[@]}" judge-store >/dev/null || return 2
    # Judge image digest (disk_cache.image_key): race keys must match the run judge's.
    if [[ -z "${HPCAGENT_BENCH_IMAGE_SHA:-}" ]]; then
        image_sha="$("${container[@]}" image-sha "${JUDGE_EDF}")" || return 2
        [[ -z "${image_sha}" ]] || export HPCAGENT_BENCH_IMAGE_SHA="${image_sha}"
    fi
    JOB_STEP_EDF="${out}"
    trap 'rm -f "${JOB_STEP_EDF}"' EXIT
}

job_step_paths() {
    local -a flags=()
    while (($#)) && [[ "$1" != -- ]]; do flags+=("$1"); shift; done
    shift
    JOB_STEP_ARGS=()
    while (($#)); do
        if [[ " ${flags[*]} " != *" ${1%%=*} "* ]]; then
            JOB_STEP_ARGS+=("$1")
            shift
        elif [[ "$1" == *=* ]]; then
            JOB_STEP_ARGS+=("${1%%=*}" "$(realpath -m "${1#*=}")")
            shift
        else
            JOB_STEP_ARGS+=("$1" "$(realpath -m "${2:?$1 needs a path}")")
            shift 2
        fi
    done
}

job_step() {
    local -a srun_args=(--kill-on-bad-exit=0 --mem-bind=local)
    # Slurm before 24.05 rejects --oom-kill-step.
    [[ "$(srun --help 2>/dev/null)" == *--oom-kill-step* ]] && srun_args+=(--oom-kill-step=0)
    while (($#)) && [[ "$1" != -- ]]; do srun_args+=("$1"); shift; done
    shift
    # A fused-allocation run owns only its node slice; srun would otherwise pick any job node. One-task
    # steps use the slice's first node.
    if [[ -n "${HPCAGENT_BENCH_RUN_ID:-}" && " ${srun_args[*]} " != *" --nodelist="* ]]; then
        local slice="${SLURM_JOB_NODELIST:?job_step: no SLURM_JOB_NODELIST}"
        [[ " ${srun_args[*]} " != *" --ntasks=1 "* && " ${srun_args[*]} " != *" --nodes=1 "* ]] \
            || slice="$(scontrol show hostnames "${slice}" | head -1)"
        srun_args+=(--nodelist="${slice}")
    fi
    local -a env_args=(-u OMP_THREAD_LIMIT)
    if [[ -n "${JOB_STEP_EDF}" ]]; then
        srun_args+=(--environment="${JOB_STEP_EDF}")
        # Forward the judge store root (disk_cache.root) and the image identity to the container.
        env_args+=(-u JOB_STEP_PYTHON ${FAST_SCRATCH:+FAST_SCRATCH="${FAST_SCRATCH}"}
            ${HPCAGENT_BENCH_IMAGE_SHA:+HPCAGENT_BENCH_IMAGE_SHA="${HPCAGENT_BENCH_IMAGE_SHA}"}
            ${HPCAGENT_BENCH_DACE_CHECKOUT:+HPCAGENT_BENCH_DACE_CHECKOUT="${HPCAGENT_BENCH_DACE_CHECKOUT}"})
    else
        env_args+=(JOB_STEP_PYTHON="${JOB_STEP_PYTHON:-${HPCAGENT_BENCH_PYTHON:-python3}}")
    fi
    local step_run
    step_run="$(job_step_run_file "${JOB_STEP_KEYS[@]}")" || return 2
    srun "${srun_args[@]}" env "${env_args[@]}" "${JOB_STEP_ENV[@]}" HPCAGENT_BENCH_RUN="${step_run}" \
        bash -c "${JOB_STEP_SCRIPT}" job-step "$@"
}

# job_step_run_file <dotted=value>... -> the run file a step reads (hpcagent_bench.run_file): the assignments over
# the batch shell's own run file (HPCAGENT_BENCH_RUN, else config.yaml), frozen under the checkout's .cache
# (JOB_STEP_CHECKOUT).
job_step_run_file() {
    local dir="${JOB_STEP_CHECKOUT}/.cache/run"
    mkdir -p -- "${dir}"
    "${HPCAGENT_BENCH_HOST_PYTHON}" -m hpcagent_bench.run_file derive \
        --out "${dir}/step-${SLURM_JOB_ID:-local}-${RANDOM}${RANDOM}.json" \
        ${HPCAGENT_BENCH_RUN:+--base "${HPCAGENT_BENCH_RUN}"} "$@"
}

# job_step_cpf_cache -> the CPF cache a step renders into: the job's run file's cpf.cache, else the site's
# (helpers/scripts/cache_env.sh, through env.sh). A step gets it as cpf.cache in JOB_STEP_KEYS.
job_step_cpf_cache() {
    local cache
    cache="$("${HPCAGENT_BENCH_HOST_PYTHON}" -m hpcagent_bench.run_file get cpf.cache ${HPCAGENT_BENCH_RUN:+"${HPCAGENT_BENCH_RUN}"})" \
        || return 2
    printf '%s\n' "${cache:-${HPCAGENT_BENCH_CPF_CACHE:?job_step_cpf_cache: source env.sh first}}"
}

job_step_core_mask() {
    # job_step_core_mask <slot> <cores-per-slot> -> hex mask_cpu of the first thread of each socket-major core block.
    lscpu -p=CPU,CORE,SOCKET | grep -v '^#' | sort -t, -k3,3n -k2,2n -k1,1n | awk -F, -v slot="$1" -v per="$2" '
        BEGIN { top = 0 }
        seen[$3 "," $2]++ { next }
        { n++ }
        n > slot * per && n <= (slot + 1) * per {
            cpu = $1 + 0
            nib[int(cpu / 4)] += 2 ^ (cpu % 4)
            if (int(cpu / 4) > top) top = int(cpu / 4)
        }
        END {
            if (n < (slot + 1) * per) exit 1
            mask = "0x"
            for (k = top; k >= 0; k--) mask = mask sprintf("%x", nib[k])
            print mask
        }'
}

run_job_shards() {
    local ntasks="${SLURM_NTASKS:?run_job_shards: no SLURM_NTASKS}"
    local cpus="${SLURM_CPUS_PER_TASK:?run_job_shards: no --cpus-per-task: name the cores a shard grades on}"
    local -a nodes masks pids
    mapfile -t nodes < <(scontrol show hostnames "${SLURM_JOB_NODELIST:?run_job_shards: no SLURM_JOB_NODELIST}")
    # A failed scontrol leaves an empty list (mapfile hides its status).
    if (( ${#nodes[@]} == 0 || ntasks % ${#nodes[@]} != 0 )); then
        echo "run_job_shards: ${ntasks} tasks do not split evenly over ${#nodes[@]} nodes" >&2
        return 2
    fi
    local per_node=$(( ntasks / ${#nodes[@]} )) slot shard pid status=0
    for (( slot = 0; slot < per_node; slot++ )); do
        masks[slot]="$(job_step_core_mask "${slot}" "${cpus}")" || {
            echo "run_job_shards: a node has fewer than ${per_node} x ${cpus} cores" >&2
            return 2
        }
    done
    # jobs.bind_task reads the shard core count from SLURM_CPUS_PER_TASK.
    local -a step_env=("${JOB_STEP_ENV[@]}" SLURM_CPUS_PER_TASK="${cpus}")
    # Request the cores the shards use, not SLURM_CPUS_ON_NODE (which counts SMT siblings and exceeds
    # the job's --cpus-per-task).
    local step_cpus=$(( per_node * cpus ))
    for (( shard = 0; shard < ntasks; shard++ )); do
        slot=$(( shard % per_node ))
        # --overlap shares the job's GPUs/memory/cpuset across shard steps; the mask keeps cores apart
        # (srun refuses --cpu-bind beside the job's --hint).
        (
            unset SLURM_HINT
            JOB_STEP_ENV=("${step_env[@]}")
            job_step --overlap --nodes=1 --ntasks=1 --nodelist="${nodes[shard / per_node]}" --mem=0 \
                --cpus-per-task="${step_cpus}" --cpu-bind="mask_cpu:${masks[slot]}" -- \
                job --shard "${shard}" --shards "${ntasks}" --slot "${slot}" "$@"
        ) &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "${pid}" || status=$?; done
    return "${status}"
}

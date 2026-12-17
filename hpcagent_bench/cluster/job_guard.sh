#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Keep long steps off a hung shared filesystem (capstor/Lustre): a stuck node I/O call cannot be
# SIGKILLed, so a job waiting on it to its time limit ends with every node drained.
#
# job_guard_local_dirs <name>   put unset TMPDIR and DACE_default_build_folder on node /tmp/<name>-<job>;
#                               caller-set values stay.
# job_guard_deadline [margin]   seconds left before job end minus margin (default 600), at least 60;
#                               nothing outside a job or without Slurm end time.

ulimit -S -c 0  # Slurm propagates the submitter's core limit; floor the soft limit only
job_guard_local_dirs() {
    [[ -n "${SLURM_JOB_ID:-}" ]] || return 0
    export TMPDIR="${TMPDIR:-/tmp}"
    export DACE_default_build_folder="${DACE_default_build_folder:-${TMPDIR}/${1:?name}-${SLURM_JOB_ID}/dacecache}"
}

job_guard_deadline() {
    local end="${SLURM_JOB_END_TIME:-}" left
    [[ -n "${SLURM_JOB_ID:-}" ]] || return 0
    [[ -n "${end}" ]] || end=$(scontrol show job "${SLURM_JOB_ID}" 2>/dev/null | sed -n 's/.*EndTime=\([^ ]*\).*/\1/p' | head -n 1 |
        xargs -r -I{} date -d {} +%s 2>/dev/null) || true
    [[ "${end}" =~ ^[0-9]+$ ]] || return 0
    left=$(( end - $(date +%s) - ${1:-600} ))
    echo $(( left > 60 ? left : 60 ))
}

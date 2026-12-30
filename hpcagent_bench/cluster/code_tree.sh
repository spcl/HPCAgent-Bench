#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Frozen code trees: each job runs the commit it was staged at from a shared worktree with its own venv,
# so moving the checkout cannot stop pending jobs or change code under running ones. Data roots stay on
# the live tree. freeze_code_tree prints the tree; gc_code_trees removes unused ones.

# Slurm propagates the submitter's core limit into steps. Soft only: the hard limit is the judge's to raise.
ulimit -S -c 0

#: Minutes a tree stays after its last freeze/reuse; the requesting submission may not be queued yet.
CODE_TREE_GRACE_MINUTES="${CODE_TREE_GRACE_MINUTES:-60}"
#: Marker of a complete tree; a tree without it is a dead freeze and is rebuilt.
CODE_TREE_MARKER=".frozen"

# A Slurm host (a job id or cluster name is set) must not read a missing squeue as "no queue": warn once, naming
# the host facts and the options, so a caller cannot silently skip a queue check. A non-Slurm host stays quiet.
# Defined here because submit_common.sh sources this file, and `code_tree.sh gc` sources it as a script.
warn_squeue_absent() {
    [[ -n "${SLURM_JOB_ID:-}${SLURM_CLUSTER_NAME:-}" ]] || return 0
    [[ -z "${HPCAGENT_BENCH_SQUEUE_ABSENCE_WARNED:-}" ]] || return 0
    HPCAGENT_BENCH_SQUEUE_ABSENCE_WARNED=1
    echo "$1: a Slurm host without squeue on PATH (SLURM_JOB_ID='${SLURM_JOB_ID:-}', " \
        "SLURM_CLUSTER_NAME='${SLURM_CLUSTER_NAME:-}'): put squeue on PATH, or unset both to run as a local host" >&2
}

# code_tree_root -> one tree per commit: <scratch>/code.
code_tree_root() { printf '%s\n' "${HPCAGENT_BENCH_SCRATCH:?source env.sh}/code"; }

# frozen_submodules <checkout> <tree> -- fill submodules from the checkout's local clones (no network).
frozen_submodules() {
    local checkout="$1" tree="$2" key name path source
    [[ -f "${tree}/.gitmodules" ]] || return 0
    git -C "${tree}" submodule init -q || return 2
    while read -r key path; do
        name="${key#submodule.}" name="${name%.path}"
        source="$(git -C "${checkout}/${path}" rev-parse --absolute-git-dir 2>/dev/null)" \
            || { echo "freeze_code_tree: ${checkout}/${path} is not a cloned submodule (git submodule update --init)" >&2; return 2; }
        git -C "${tree}" config "submodule.${name}.url" "${source}" || return 2
    done < <(git -C "${tree}" config -f .gitmodules --get-regexp '^submodule\..*\.path$')
    git -C "${tree}" -c protocol.file.allow=always submodule update -q
}

# freeze_code_tree <checkout> <commit> -- detached worktree, submodules and own frozen uv venv under
# code_tree_root, built once under a lock; reuse refreshes its grace period.
freeze_code_tree() {
    local checkout="$1" sha root tree
    sha="$(git -C "${checkout}" rev-parse --verify --quiet "$2^{commit}")" \
        || { echo "freeze_code_tree: ${checkout} has no commit $2" >&2; return 2; }
    command -v uv >/dev/null || { echo "freeze_code_tree: no uv on PATH to build the frozen tree's venv" >&2; return 2; }
    root="$(code_tree_root)" tree="${root}/${sha}"
    mkdir -p -- "${root}" || return 2
    (
        flock -x 9
        if [[ ! -f "${tree}/${CODE_TREE_MARKER}" ]]; then
            git -C "${checkout}" worktree remove --force "${tree}" >/dev/null 2>&1 || rm -rf -- "${tree}"
            git -C "${checkout}" worktree prune
            echo "freezing ${sha} into ${tree}" >&2
            git -C "${checkout}" worktree add -q --detach "${tree}" "${sha}" >&2 || exit 2
            frozen_submodules "${checkout}" "${tree}" >&2 || exit 2
            # Ignore the caller's venv; copy instead of hardlinking (many hardlinks break capstor). uv caches in HOME by
            # default, which has a small quota: the site's cache root (cache_env.sh) goes first.
            cache="${UV_CACHE_DIR:-${HPCAGENT_BENCH_CACHE:+${HPCAGENT_BENCH_CACHE}/uv-cache}}"
            (cd -- "${tree}" && env -u VIRTUAL_ENV UV_PROJECT_ENVIRONMENT="${tree}/.venv" UV_LINK_MODE=copy \
                ${cache:+UV_CACHE_DIR="${cache}"} \
                uv sync --frozen --extra dace-extended -q) >&2 \
                || exit 2
        fi
        touch -- "${tree}/${CODE_TREE_MARKER}"
    ) 9>"${root}/${sha}.lock" || { echo "freeze_code_tree: could not freeze ${sha} into ${tree}" >&2; return 2; }
    printf '%s\n' "${tree}"
}

# gc_code_trees <checkout> -- remove trees past their grace period that no queued/running job of this
# user runs, under each tree's lock. An unreadable queue is never an empty one: skip GC and report why,
# so a submit stops before it can freeze another tree into a full scratch filesystem.
gc_code_trees() {
    local checkout="$1" root lines tree sha probe
    root="$(code_tree_root)"
    [[ -d "${root}" ]] || return 0
    # No squeue: GC is skipped (stale frozen trees are kept), said once on a Slurm host.
    command -v squeue >/dev/null 2>&1 || { warn_squeue_absent "${FUNCNAME[0]}"; return 0; }
    probe="$(squeue -u "${USER:-$(id -un)}" -h -t PENDING,RUNNING,CONFIGURING,COMPLETING,SUSPENDED -o '%o' 2>&1)" \
        || { echo "gc_code_trees: squeue failed: skipping GC (stale frozen trees are kept): ${probe}" >&2; return 2; }
    lines="${probe}"
    for tree in "${root}"/*/; do
        tree="${tree%/}" sha="${tree##*/}"
        [[ "${sha}" =~ ^[0-9a-f]{40}$ && "${lines}" != *"${tree}/"* ]] || continue
        (
            flock -n 9 || exit 0
            [[ -z "$(find "${tree}/${CODE_TREE_MARKER}" -mmin "-${CODE_TREE_GRACE_MINUTES}" 2>/dev/null)" ]] || exit 0
            echo "removing the frozen tree ${tree}: no queued job runs it" >&2
            git -C "${checkout}" worktree remove --force "${tree}" >/dev/null 2>&1 || rm -rf -- "${tree}"
        ) 9>"${root}/${sha}.lock"
        [[ -d "${tree}" ]] || rm -f -- "${root}/${sha}.lock"
    done
    git -C "${checkout}" worktree prune
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    set -euo pipefail
    case "${1:-}" in
        gc) . "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"; gc_code_trees "${2:?usage: code_tree.sh gc <checkout>}" ;;
        *) echo "usage: code_tree.sh gc <checkout>" >&2; exit 2 ;;
    esac
fi

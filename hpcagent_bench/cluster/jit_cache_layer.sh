#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Node-local write layer over a shared JIT cache (triton, inductor, vLLM):
#   jit_cache_layer.sh seed    <shared> <local>   copy existing shared entries locally
#   jit_cache_layer.sh publish <local> <shared>   add newly compiled entries to the shared cache
#
# Shared caches on NFS (SCRATCH) hit ESTALE when engines overwrite content-addressed files
# concurrently, so engines compile locally and publish while serving. Publish is add-only and
# atomic per entry via staged renames under STAGE_PREFIX (seed skips staging leftovers); existing
# entries are never overwritten. Copies keep mode/timestamps only (xattr/chown restore fails in
# containers or on Lustre).
set -uo pipefail

ulimit -S -c 0  # Slurm propagates the submitter's core limit; floor the soft limit only
STAGE_PREFIX=".jit-layer-staging"

# vLLM's compile cache records absolute inductor artifact paths; an entry compiled under a dead
# node-local root would crash the engine at startup (FileNotFoundError), so drop it after seeding.
scrub_dead_entries() {
    local root="$1" manifest dir path
    [[ -d "${root}" ]] || return 0
    while IFS= read -r -d '' manifest; do
        dir="$(dirname -- "${manifest}")"
        while IFS= read -r path; do
            [[ -e "${path}" ]] && continue
            rm -rf -- "${dir}"
            break
        done < <(grep -o "'/[^']*'" "${manifest}" 2>/dev/null | tr -d "'")
    done < <(find "${root}" -name vllm_compile_cache.py -print0 2>/dev/null)
    return 0
}

seed() {
    local shared="$1" local_dir="$2"
    mkdir -p "${local_dir}" || return 1
    [[ -d "${shared}" ]] || return 0
    # Drop stale top-level staging entries left by killed publishers (a day old; copies take minutes).
    find "${shared}" -maxdepth 1 -name "${STAGE_PREFIX}*" -mtime +0 -exec rm -rf -- {} + 2>/dev/null || true
    # Never replace an existing local entry mid-run; drop a partial copy whole.
    (cd "${shared}" && find . -mindepth 1 -maxdepth 1 ! -name "${STAGE_PREFIX}*" -print0) |
        while IFS= read -r -d '' entry; do
            [[ ! -e "${local_dir}/${entry#./}" ]] || continue
            cp -dR --preserve=mode,timestamps -- "${shared}/${entry#./}" "${local_dir}/" 2>/dev/null \
                || rm -rf -- "${local_dir:?}/${entry#./}"
        done
    scrub_dead_entries "${local_dir}"
    return 0
}

# stage_rename <src> <dst>: copy beside <dst> under a staging name, then rename if <dst> is absent.
stage_rename() {
    local src="$1" dst="$2" stage
    stage="$(dirname -- "${dst}")/${STAGE_PREFIX}.$(hostname -s).$$.$(basename -- "${dst}")"
    cp -dR --preserve=mode,timestamps -- "${src}" "${stage}" 2>/dev/null || { rm -rf -- "${stage}"; return 0; }
    if [[ -e "${dst}" ]]; then
        rm -rf -- "${stage}"
    else
        mv -nT -- "${stage}" "${dst}" 2>/dev/null
        rm -rf -- "${stage}" 2>/dev/null
    fi
    return 0
}

publish_dir() {  # publish_dir <local-dir> <shared-dir>, both existing
    local src="$1" dst="$2" entry name
    for entry in "${src}"/* "${src}"/.[!.]*; do
        [[ -e "${entry}" ]] || continue
        name="$(basename -- "${entry}")"
        [[ "${name}" == "${STAGE_PREFIX}"* ]] && continue
        if [[ -d "${entry}" && ! -L "${entry}" ]]; then
            if [[ -d "${dst}/${name}" ]]; then
                publish_dir "${entry}" "${dst}/${name}"
            elif [[ ! -e "${dst}/${name}" ]]; then
                stage_rename "${entry}" "${dst}/${name}"
            fi
        elif [[ ! -e "${dst}/${name}" ]]; then
            stage_rename "${entry}" "${dst}/${name}"
        fi
    done
}

publish() {
    local local_dir="$1" shared="$2"
    [[ -d "${local_dir}" ]] || return 0
    mkdir -p "${shared}" || return 1
    publish_dir "${local_dir}" "${shared}"
}

case "${1:-}" in
    seed) seed "${2:?shared}" "${3:?local}" ;;
    publish) publish "${2:?local}" "${3:?shared}" ;;
    *) echo "usage: $0 seed <shared> <local> | publish <local> <shared>" >&2; exit 2 ;;
esac

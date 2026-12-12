#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Move images between this machine and the registry, and make a verified candidate live.
#
#   registry.sh promote <role>... | --all     rename each role's verified candidate over its live name
#   registry.sh push --check <role>... | --all  preflight only: sizes, flavor, tag, CVE report (nothing published)
#   registry.sh push <role>... | --all        publish each role's live OCI archive as REGISTRY_REPO:<tag>
#   registry.sh pull <role> [sha256:<digest>] import the role's tag (or a pinned digest) as its squashfs
#   registry.sh scan <tag>... | --all          CVE report of each published tag, read from the registry
#   registry.sh prune [--days N] <role>... | --all  remove unverified candidates and base-image copies idle N days (7)
#
# Roles, tags and file names come from images.env; --all means every role of this host's platform
# (build_common.sh ce_platform) that has what the action needs. A push reads the OCI archive the build saved beside
# the squashfs (ce_export_image): a squashfs is flattened and cannot stand in for one, and a push that
# succeeded replaces the archive with a .pushed marker naming the tag and digest; a role whose marker names
# its target counts as done, with or without --check. Credentials come only from the environment
# (REGISTRY_USER, REGISTRY_TOKEN), never a file. Only the portable latest flavor is published: a native build
# or a tag not ending in -latest is refused. The preflight writes a CVE report beside the archive when trivy
# is on PATH (.scan.txt, its first line the digest); it informs and never refuses. `scan` reports on what users
# pull: each tag as the registry serves it now, into CE_IMAGES/cve/<tag>.scan.txt (first line ref@digest) beside the
# full trivy JSON; --all is every tag images.env names, the CPU roles for both architectures.
# install_trivy.sh puts the pinned trivy in $HOME/.local/bin. registry.sbatch runs this on a compute node.
set -Eeuo pipefail
ulimit -c 0
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=build_common.sh
source "${HERE}/build_common.sh"
MAX_LAYER_GB="${MAX_LAYER_GB:-10}"
MAX_IMAGE_GB="${MAX_IMAGE_GB:-100}"

usage() { sed -n '4,9p' "${BASH_SOURCE[0]}" >&2; exit 2; }

# roles_for <column> <args>: the roles named, or with --all every CE_PLATFORM role with that column. Call it as
# `roles="$(roles_for ...)" || exit 2`: in a `for ... in $(...)` its usage exit and an unknown role are lost.
roles_for() {
    local column="$1" role
    shift
    if [[ "${1:-}" == --all ]]; then
        for role in $(ce_roles "$(ce_platform)"); do
            ce_image "${role}" "${column}" >/dev/null 2>&1 && printf '%s\n' "${role}"
        done
    else
        [[ $# -gt 0 ]] || usage
        # A mistyped role must fail here: the actions below would read it as "nothing to do".
        for role in "$@"; do ce_image "${role}" role >/dev/null || return 2; done
        printf '%s\n' "$@"
    fi
}

gb() { awk -v b="$1" 'BEGIN { printf "%.1f", b / 1073741824 }'; }

# scan_archive <archive> <digest>: the preflight's CVE report, or a line saying why there is none.
scan_archive() {
    local report="${1%.oci.tar}.scan.txt"
    command -v trivy >/dev/null || { echo "  no CVE report: trivy is not on PATH"; return 0; }
    local layout ok=0
    printf '%s\n' "$2" > "${report}"
    # trivy reads an OCI image as a layout directory, not as the tar podman saves, so unpack it beside the archive.
    layout="$(mktemp -d "${1%.oci.tar}.layout.XXXXXX")"
    if tar -xf "$1" -C "${layout}" && trivy image --quiet --input "${layout}" \
            --cache-dir "${TRIVY_CACHE_DIR:-${SCRATCH:?}/trivy-cache}" --scanners vuln --severity HIGH,CRITICAL \
            >> "${report}"; then
        ok=1
    fi
    rm -rf -- "${layout}"
    if [ "${ok}" = 1 ]; then
        echo "  CVE report ${report}: $(grep -c 'CRITICAL' "${report}" || true) lines name a CRITICAL"
    else
        echo "  WARNING: trivy failed on ${1##*/}; no CVE report" >&2
        rm -f "${report}"
    fi
}

# scan_tag <tag>: the CVE report of REGISTRY_REPO:<tag> as the registry serves it (no local image needed; trivy
# pulls the layers itself, so this runs on a compute node).
scan_tag() {
    local ref="${REGISTRY_REPO}:$1" dir="${CE_IMAGES:?set SCRATCH or CE_IMAGES}/cve" json digest
    command -v trivy >/dev/null || { echo "no trivy on PATH: sh ${HERE}/install_trivy.sh" >&2; return 1; }
    mkdir -p "${dir}"
    json="${dir}/$1.scan.json"
    # The vulnerability DB and layer analyses go to scratch, not the home quota.
    if ! trivy image --quiet --image-src remote --cache-dir "${TRIVY_CACHE_DIR:-${SCRATCH:?}/trivy-cache}" \
            --scanners vuln --severity HIGH,CRITICAL --format json --output "${json}" "${ref}"; then
        echo "$1: WARNING: trivy failed; no CVE report" >&2
        rm -f -- "${json}"
        return 1
    fi
    digest="$(python3 -c 'import json, sys
meta = json.load(open(sys.argv[1])).get("Metadata", {})
print(next((d.split("@", 1)[1] for d in meta.get("RepoDigests") or [] if "@" in d), "sha256:unknown"))' "${json}")"
    { printf '%s@%s\n' "${ref}" "${digest}"
      trivy convert --quiet --format table "${json}"; } > "${dir}/$1.scan.txt"
    python3 -c 'import collections, json, sys
counts = collections.Counter(v["Severity"] for r in json.load(open(sys.argv[1])).get("Results") or []
                             for v in r.get("Vulnerabilities") or [])
print(sys.argv[2] + ": CRITICAL", counts["CRITICAL"], "HIGH", counts["HIGH"], "->", sys.argv[3])' \
        "${json}" "$1@${digest}" "${dir}/$1.scan.txt"
}

# published_tags: every tag images.env names; a CPU tag carries the build host's arch, so both are listed.
published_tags() {
    local role tag
    for role in $(ce_roles); do
        tag="$(ce_image "${role}" tag 2>/dev/null)" && [[ -n "${tag}" && "${tag}" != - ]] || continue
        if [[ "${tag}" == *"-cpu-${CE_ARCH}-"* ]]; then
            printf '%s\n' "${tag/-${CE_ARCH}-/-x86_64-}" "${tag/-${CE_ARCH}-/-aarch64-}"
        else
            printf '%s\n' "${tag}"
        fi
    done | sort -u
}

# push_one <role> <check 0|1>: load the role's archive into a private store, check it, push it. Every step checks
# its own status: a caller's `push_one || ...` turns set -e off in here.
push_one() {
    local role="$1" check="$2" tag archive marker root local_tag total biggest target digest
    : "${CE_IMAGES:?set SCRATCH or CE_IMAGES}"
    tag="$(ce_image "${role}" tag)" || { echo "${role}: images.env gives it no registry tag" >&2; return 1; }
    [[ "${tag}" == *-latest ]] || { echo "${role}: a published tag is <thing>-latest, got ${tag}" >&2; return 1; }
    archive="${CE_IMAGES}/$(ce_image "${role}" sqsh)" || return 1
    archive="${archive%.sqsh}.oci.tar"
    if [[ ! -f "${archive}" ]]; then
        marker="${archive%.oci.tar}.pushed"
        [[ "$(cut -d' ' -f1 "${marker}" 2>/dev/null)" == "${REGISTRY_REPO}:${tag}" ]] || {
            echo "${role}: no ${archive}; build and promote the role first" >&2
            return 1
        }
        echo "${role}: already pushed as $(<"${marker}")"
        return 0
    fi
    root="${CE_TMPFS}/registry-$$-${role}"
    # podman's events and pause state go under XDG_RUNTIME_DIR; the login node's /run/user/<uid> does not
    # exist on a compute node, and the first podman call there fails (0 GB, no digest) instead of pushing.
    export XDG_RUNTIME_DIR="${root}/xdg"
    mkdir -p "${root}/root" "${root}/run"
    mkdir -p -m 0700 "${XDG_RUNTIME_DIR}"
    local -a pm=(podman --root "${root}/root" --runroot "${root}/run" --storage-driver overlay
                 --storage-opt ignore_chown_errors=true)
    # Under sbatch the job inherits a session bus podman cannot reach (as ce_podman_env), and the job's first
    # podman load came back without an image ID while the next role's loaded: no bus, and a second attempt.
    unset DBUS_SESSION_BUS_ADDRESS
    local attempt
    for attempt in 1 2; do
        local_tag="$("${pm[@]}" pull "oci-archive:${archive}" | tail -1)" && [[ -n "${local_tag}" ]] && break
        echo "${role}: load attempt ${attempt} of ${archive##*/} gave no image ID" >&2
        local_tag=""
    done
    if [[ -z "${local_tag}" ]]; then
        echo "${role}: loading ${archive} into ${root} failed (a full tmpfs? run registry.sbatch)" >&2
        podman unshare rm -rf "${root}" 2>/dev/null || rm -rf "${root}"
        return 1
    fi
    local rc=0 cpu_target
    total="$("${pm[@]}" image inspect --format '{{.Size}}' "${local_tag}")" || total=""
    # The largest layer as the registry sees it: compressed, from the archive's own manifest.
    biggest="$(python3 - "${archive}" <<'PY'
import json, sys, tarfile
with tarfile.open(sys.argv[1]) as tar:
    index = json.load(tar.extractfile("index.json"))
    digest = index["manifests"][0]["digest"].split(":", 1)[1]
    manifest = json.load(tar.extractfile(f"blobs/sha256/{digest}"))
    print(max((layer["size"] for layer in manifest.get("layers", [])), default=0))
PY
)" || biggest=""
    digest="$("${pm[@]}" image inspect --format '{{.Digest}}' "${local_tag}")" || digest=""
    cpu_target="$("${pm[@]}" image inspect --format '{{ index .Labels "org.hpcagent-bench.cpu-target" }}' \
        "${local_tag}")" || cpu_target="<unread>"
    printf '%s -> %s:%s\n  image %s GB (limit %s), largest layer %s GB (limit %s), digest %s\n' "${role}" \
        "${REGISTRY_REPO}" "${tag}" "$(gb "${total}")" "${MAX_IMAGE_GB}" "$(gb "${biggest}")" "${MAX_LAYER_GB}" "${digest}"
    scan_archive "${archive}" "${digest}"
    # Empty values would pass every limit below.
    if [[ ! "${total}" =~ ^[0-9]+$ || ! "${biggest}" =~ ^[0-9]+$ || "${digest}" != sha256:* \
          || "${cpu_target}" == "<unread>" ]]; then
        echo "  refusing: could not read the image's size, largest layer, digest or cpu-target label" >&2; rc=1
    fi
    if awk -v b="${total}" -v m="${MAX_IMAGE_GB}" 'BEGIN { exit !(b > m * 1073741824) }'; then
        echo "  refusing: the image exceeds ${MAX_IMAGE_GB} GB" >&2; rc=1
    fi
    if awk -v b="${biggest}" -v m="${MAX_LAYER_GB}" 'BEGIN { exit !(b > m * 1073741824) }'; then
        echo "  refusing: a layer exceeds ${MAX_LAYER_GB} GB, which the registry rejects mid-upload" >&2; rc=1
    fi
    if [[ "${cpu_target}" == native ]]; then
        echo "  refusing: a native build; publish only the portable baseline" >&2; rc=1
    fi
    if [[ "${rc}" -eq 0 && "${check}" == 0 ]]; then
        target="${REGISTRY_REPO}:${tag}"
        if [[ -n "${REGISTRY_USER:-}" && -n "${REGISTRY_TOKEN:-}" ]]; then
            printf '%s' "${REGISTRY_TOKEN}" | "${pm[@]}" login --username "${REGISTRY_USER}" --password-stdin \
                "${REGISTRY_REPO%%/*}"
        fi
        # OCI manifests, forced: podman would otherwise keep the source's docker v2s2 type. The push compresses
        # the layers, so the registry's manifest digest differs from the local one: the marker records the
        # registry's, which `registry.sh pull <role> <digest>` pins.
        { "${pm[@]}" tag "${local_tag}" "${target}" \
            && "${pm[@]}" push --format oci --digestfile "${root}/pushed.digest" "${target}"; } || rc=1
        if [[ "${rc}" -eq 0 ]]; then
            digest="$(<"${root}/pushed.digest")"
            echo "  PUSHED ${target}@${digest}"
            printf '%s %s\n' "${target}" "${digest}" > "${archive%.oci.tar}.pushed"
            rm -f -- "${archive}"
        fi
    fi
    podman unshare rm -rf "${root}" 2>/dev/null || rm -rf "${root}"
    return "${rc}"
}

# pull_one <role> [digest]: podman-pull the role's registry image and squash it into its live squashfs (or OUT).
# Its sidecars follow the pulled image: its digest, and no archive, push marker, scan or pass of the old one.
pull_one() {
    local role="$1" ref out store rc=0
    [[ "${CE_IMAGE_FLAVOR}" == latest ]] || { echo "the registry has latest images only; build a native one" >&2; return 2; }
    : "${CE_IMAGES:?set SCRATCH or CE_IMAGES}"
    if [[ -n "${2:-}" ]]; then
        [[ "$2" =~ ^sha256:[0-9a-f]{64}$ ]] || { echo "pin a digest as sha256:<64 hex>, got '$2'" >&2; return 2; }
        ref="${REGISTRY_REPO}@$2"
    else
        ref="${REGISTRY_REPO}:$(ce_image "${role}" tag)" || { echo "${role} has no published tag" >&2; return 2; }
    fi
    out="${OUT:-${CE_IMAGES}/$(ce_image "${role}" sqsh)}" || return 2
    mkdir -p "${CE_IMAGES}"
    # Explicit: the caller's `pull_one || ...` turns set -e off, and a mounted sqsh is rewritten in place below.
    ce_refuse_mounted "${out}" || return 2
    store="${CE_TMPFS}/registry-$$-pull"
    ce_private_podman_store "${store}"
    export TMPDIR="${store}/tmp" XDG_RUNTIME_DIR="${store}/xdg"
    mkdir -p -m 0700 "${XDG_RUNTIME_DIR}"
    echo "pulling ${ref} -> ${out}"
    { podman pull "${ref}" >/dev/null \
        && rm -f -- "${out}.digest" "${out}.sha256" "${out}.verified" \
            "${out%.sqsh}.oci.tar" "${out%.sqsh}.pushed" "${out%.sqsh}.scan.txt" \
        && ce_squash_image "${ref}" "${out}" \
        && podman image inspect --format '{{.Digest}}' "${ref}" > "${out}.digest"; } || rc=1
    ce_remove_podman_store "${store}"
    [[ "${rc}" -eq 0 ]] || return 1
    sha256sum "${out}" | tee "${out}.sha256"
    echo "PULLED ${out}; verify it (verify_image.sbatch) before an experiment mounts it"
}
# promote_one <role>: rename a verified candidate (and its sidecars and archive) over the live name. A rename is
# atomic and a running job keeps the inode it mounted, so promoting over a mounted image is safe (ce_refuse_mounted
# guards only the in-place writes: build, export, pull).
promote_one() {
    local role="$1" cand live marker ext
    : "${CE_IMAGES:?set SCRATCH or CE_IMAGES}"
    cand="${CE_IMAGES}/$(ce_image "${role}" candidate)" || return 1
    live="${CE_IMAGES}/$(ce_image "${role}" sqsh)" || return 1
    [[ -f "${cand}" ]] || { echo "${role}: no candidate at ${cand}"; return 0; }
    marker="${cand}.verified"
    if [[ ! -f "${marker}" ]]; then
        echo "${role}: REFUSING, ${cand##*/} carries no .verified marker (build_and_verify.sbatch)" >&2
        return 1
    fi
    if [[ -f "${cand}.digest" && "$(grep -oE 'digest=[^[:space:]]+' "${marker}" | cut -d= -f2)" != "$(cat "${cand}.digest")" ]]; then
        echo "${role}: REFUSING, ${cand##*/} was rebuilt after it was verified; re-verify it" >&2
        return 1
    fi
    printf '%s: %s -> %s\n' "${role}" "${cand##*/}" "${live##*/}"
    for ext in "" .digest .sha256; do
        [[ ! -e "${cand}${ext}" ]] || mv -f -- "${cand}${ext}" "${live}${ext}"
    done
    # What the old image's push left says nothing about this one, and an old archive would publish the wrong image.
    rm -f -- "${live%.sqsh}.oci.tar" "${live%.sqsh}.pushed" "${live%.sqsh}.scan.txt"
    if [[ -e "${cand%.sqsh}.oci.tar" ]]; then
        mv -f -- "${cand%.sqsh}.oci.tar" "${live%.sqsh}.oci.tar"
    elif [[ "${CE_IMAGE_FLAVOR}" != native ]]; then
        echo "  WARNING: no OCI archive; this role cannot be pushed without a rebuild" >&2
    fi
    rm -f -- "${marker}"
    PROMOTED+=("${live##*/}")
}

# prune_candidate <role> <days>: a candidate no job verified and nobody touched for <days> is an abandoned build. A
# verified one waits for its promote, and a build in progress keeps its files fresh.
prune_candidate() {
    local cand
    : "${CE_IMAGES:?set SCRATCH or CE_IMAGES}"
    cand="${CE_IMAGES}/$(ce_image "$1" candidate)" || return 1
    [[ ! -e "${cand}.verified" ]] || return 0
    ce_refuse_mounted "${cand}" || return 1
    find "${CE_IMAGES}" -maxdepth 1 -type f -mtime +"$2" \( -name "${cand##*/}" -o -name "${cand##*/}.digest" \
        -o -name "${cand##*/}.sha256" -o -name "$(basename "${cand%.sqsh}").oci.tar" \) -print -delete
}

# prune_base_images <days>: drop the ce_cache_base_image copies no Dockerfile's `ARG BASE_IMAGE` names any more.
prune_base_images() {
    local keep="" dockerfile cache entry
    for dockerfile in "${HERE}"/*/Dockerfile; do
        keep+="$(ce_dockerfile_base "${dockerfile}" | tr '/:@' '___')"$'\n'
    done
    for cache in "${SCRATCH:?}"/base-images "${SCRATCH}"/base-images-*; do
        [[ -d "${cache}" ]] || continue
        while read -r entry; do
            grep -qxF "${entry##*/}" <<<"${keep}" || { echo "removing ${entry}"; rm -rf -- "${entry}"; }
        done < <(find "${cache}" -mindepth 1 -maxdepth 1 -type d -mtime +"$1")
    done
}

action="${1:-}"
[[ $# -gt 0 ]] && shift
failed=0
case "${action}" in
    promote)
        PROMOTED=()
        roles="$(roles_for candidate "$@")" || exit 2
        for role in ${roles}; do promote_one "${role}" || failed=$((failed + 1)); done
        # Re-render the EDFs of every row that mounts a promoted image (EDF-only views share its sqsh).
        edf_roles=()
        for role in $(ce_roles); do
            sqsh="$(ce_image "${role}" sqsh 2>/dev/null)" && ce_image "${role}" edf >/dev/null 2>&1 || continue
            [[ " ${PROMOTED[*]} " != *" ${sqsh} "* ]] || edf_roles+=("${role}")
        done
        if [[ ${#edf_roles[@]} -gt 0 ]]; then
            # The live names only: a release's EDFs keep the image they froze.
            CE_IMAGE_RELEASE="" ALLOW_REPOINT=1 "${HERE}/install_edfs.sh" "${edf_roles[@]}" || failed=$((failed + 1))
        fi
        ;;
    push)
        check=0
        [[ "${1:-}" != --check ]] || { check=1; shift; }
        roles="$(roles_for tag "$@")" || exit 2
        for role in ${roles}; do push_one "${role}" "${check}" || failed=$((failed + 1)); done
        ;;
    pull)
        pull_one "${1:?usage: registry.sh pull <role> [sha256:<digest>]}" "${2:-}" || failed=1
        ;;
    scan)
        [[ $# -gt 0 ]] || usage
        if [[ "$1" == --all ]]; then tags="$(published_tags)"; else tags="$*"; fi
        for tag in ${tags}; do scan_tag "${tag}" || failed=$((failed + 1)); done
        ;;
    prune)
        days=7
        [[ "${1:-}" != --days ]] || { days="$2"; shift 2; }
        roles="$(roles_for candidate "$@")" || exit 2
        for role in ${roles}; do prune_candidate "${role}" "${days}" || failed=$((failed + 1)); done
        prune_base_images "${days}"
        ;;
    *) usage ;;
esac
[[ "${failed}" -eq 0 ]] || { echo "${failed} failure(s)" >&2; exit 1; }

#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Install AMD AOCC into a user PREFIX without root. Usage: install-aocc.sh PREFIX [TARBALL]
# Env: VERSION (default 6.0.0), CHECKSUM=<algo>:<hex> (verified before unpack; AMD publishes no digest).
set -euo pipefail

# A core dump lands in the crashing process's CWD (the checkout) and Slurm propagates the
# SUBMITTER's core limit, so the floor has to be set here.
ulimit -c 0
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "usage: $0 PREFIX [TARBALL(.tar path or URL)]" >&2
    exit 2
fi
PREFIX=$1
VERSION=${VERSION:-6.0.0}
major_minor=$(echo "${VERSION}" | cut -d. -f1-2 | tr . -)
TARBALL=${2:-https://download.amd.com/developer/eula/aocc/aocc-${major_minor}/aocc-compiler-${VERSION}.tar}
[[ -n "${CHECKSUM:-}" ]] || { echo "AOCC ${VERSION}: set CHECKSUM=<algo>:<hex> (AMD publishes none)" >&2; exit 2; }
# shellcheck source=verify_checksum.sh
. "$(dirname -- "${BASH_SOURCE[0]}")/verify_checksum.sh"
work=$(mktemp -d)
trap 'rm -rf "${work}"' EXIT

if [[ -f ${TARBALL} ]]; then
    tarball=${TARBALL}
else
    tarball="${work}/aocc.tar"
    curl -fSL -o "${tarball}" "${TARBALL}"
fi
verify "${tarball}"
mkdir -p "${PREFIX}"
tar -xf "${tarball}" -C "${PREFIX}"
root=$(ls -d "${PREFIX}"/aocc-compiler-* | sort -V | tail -n 1)
# AOCC's install.sh only writes setenv_AOCC.sh beside the tree; it needs no root.
(cd "${root}" && ./install.sh)

[[ -x ${root}/bin/clang ]] || { echo "no clang under ${root}/bin" >&2; exit 1; }
"${root}/bin/clang" --version | head -n 1
echo "# Export these before running the cc_aocc column (AOCC's clang stays off PATH, so LLVM's clang is untouched):"
echo "export HPCAGENT_BENCH_AOCC_ROOT=${root}"
echo "export LD_LIBRARY_PATH=${root}/lib\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}"

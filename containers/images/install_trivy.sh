#!/bin/sh
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Install the pinned trivy into PREFIX/bin (default $HOME/.local, as uv), checked against its sha256 before it is
# unpacked. registry.sh writes a CVE report with it: beside an archive at `push --check`, and for a published tag
# at `scan`. Neither cluster ships trivy, and a user-local binary needs no container.
#
#   sh containers/images/install_trivy.sh [PREFIX]
set -eu
ulimit -c 0
prefix="${1:-${HOME}/.local}"
TRIVY_VERSION=0.77.0
case "$(uname -m)" in
    x86_64) arch=64bit sha=c9504e6ff8184b91e8e7266c84ad8538f76347f1e5488e07cb083855883cd9a6 ;;
    aarch64) arch=ARM64 sha=fd74c0251b136a68532f1cdbe38c3a52c2da1b4f11b0b81f643babfbc36ca595 ;;
    *) echo "no pinned trivy for $(uname -m)" >&2; exit 2 ;;
esac
tmp="$(mktemp -d)"
trap 'rm -rf "${tmp}"' EXIT
tar_name="trivy_${TRIVY_VERSION}_Linux-${arch}.tar.gz"
curl -fsSL --retry 5 --retry-all-errors --retry-delay 10 -o "${tmp}/${tar_name}" \
    "https://github.com/aquasecurity/trivy/releases/download/v${TRIVY_VERSION}/${tar_name}"
(cd "${tmp}" && printf '%s  %s\n' "${sha}" "${tar_name}" | sha256sum -c -)
tar -xzf "${tmp}/${tar_name}" -C "${tmp}" trivy
mkdir -p "${prefix}/bin"
install -m 0755 "${tmp}/trivy" "${prefix}/bin/trivy"
"${prefix}/bin/trivy" --version | head -1

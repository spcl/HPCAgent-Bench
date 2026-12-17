#!/bin/sh
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Unify every GNU libgomp copy in the image to a link to the compiler's (CC, else gcc) real file, then run
# openmp_gate.py to prove one runtime is mapped. Usage: one_openmp.sh [--link-only] <view prefix>
# ONE_OPENMP_ROOTS lists trees searched for copies (default /usr /lib /lib64 /opt /root /home plus the view).
# Run after the last layer that can install a runtime; libomp/libiomp5 and LLVM's libgomp shim are left alone.
set -eu
ulimit -c 0
gate=1
if [ "$1" = --link-only ]; then
    gate=0
    shift
fi
view="$1"
here="$(cd "$(dirname "$0")" && pwd)"
py="$(command -v python3)"
gomp="$(readlink -f "$("${CC:-gcc}" -print-file-name=libgomp.so.1)")"
test -f "${gomp}"

# Only regular libgomp copies/links to one: skip multilib and LLVM's shim; report copies defining a symbol
# version the compiler's libgomp lacks instead of replacing them.
roots=""
for dir in ${ONE_OPENMP_ROOTS:-/usr /lib /lib64 /opt /root /home} "${view}"; do
    [ -d "${dir}" ] && roots="${roots} ${dir}"
done
versions() { objdump -T "$1" | awk 'NF > 1 {print $(NF-1)}' | grep -E '^(GOMP|OMP)_' | sort -u; }
gomp_versions="$(mktemp)"
versions "${gomp}" > "${gomp_versions}"
# shellcheck disable=SC2086
find ${roots} -xdev \( -type f -o -type l \) \( -name 'libgomp.so.1*' -o -name 'libgomp-*.so*' \) \
        -not -path '*/lib32/*' -not -path '*/libx32/*' -not -path '*/32/*' -not -path '*/x32/*' \
        -print | sort -u | while read -r copy; do
    # A dangling link maps nothing (apt llvm's libgomp.so.1 shim without libomp: silent set -e exit).
    real="$(readlink -f "${copy}")" || continue
    case "$(basename "${real}")" in libgomp*) ;; *) continue ;; esac
    [ "${real}" = "${gomp}" ] && continue
    missing="$(versions "${real}" | comm -23 - "${gomp_versions}" | tr '\n' ' ')"
    if [ -n "${missing}" ]; then
        echo "one_openmp: ${copy} needs ${missing}which ${gomp} lacks" >&2
        exit 1
    fi
    ln -sf "${gomp}" "${copy}"
    echo "one_openmp: ${copy} -> ${gomp}"
done
rm -f "${gomp_versions}"
[ "${gate}" = 1 ] || exit 0

# The gate: `openmp_gate.py one` runs numba prange calling BLAS, a gcc -fopenmp library and a torch op
# in one process, imports every other wheel that may bundle a runtime, and asserts one is mapped.
NUMBA_THREADING_LAYER=omp "${py}" "${here}/openmp_gate.py" one

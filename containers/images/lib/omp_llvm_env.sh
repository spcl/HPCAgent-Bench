#!/bin/sh
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Build the llvm OpenMP context's library variants (hpcagent_bench/openmp/context.py) into OMP_LLVM_ENV_DIR.
#   omp_llvm_env.sh cpu|rocm|cuda
# Each package that links or reaches an OpenMP runtime is rebuilt with the image llvm (same versions, variants
# and sonames; shared_linking=runpath, not RPATH, so LD_LIBRARY_PATH picks the context's libomp); packages
# mapping no OpenMP runtime reuse the gnu build. cpu uses apt llvm (LLVM_MAJOR) and requires all compiled
# languages (%c,fortran=llvm); rocm/cuda use spack llvm (LLVM_VERSION) with ROCM_ARCH or CUDA_ARCHS.
# Environment: SPACK_ROOT, OMP_LLVM_ENV_DIR, SPACK_TARGET, LLVM_MAJOR or LLVM_VERSION, ROCM_ARCH, CUDA_ARCHS.
set -eux

# A core dump lands in the crashing process's CWD (the checkout) and Slurm propagates the
# SUBMITTER's core limit, so the floor has to be set here.
ulimit -c 0
variant="${1:?usage: omp_llvm_env.sh cpu|rocm|cuda}"
spack="${SPACK_ROOT}/bin/spack"
yaml="${OMP_LLVM_ENV_DIR}/spack.yaml"

case "${variant}" in
    cpu)
        llvm_prefix="/usr/lib/llvm-${LLVM_MAJOR}"
        openblas_require='["%c,cxx,fortran=llvm"]'
        other_require='["%c,fortran=llvm"]'
        ;;
    rocm | cuda)
        llvm_prefix="$("${spack}" location -i "llvm@${LLVM_VERSION}")"
        openblas_require='["%llvm"]'
        other_require='["%llvm"]'
        ;;
    *)
        echo "omp_llvm_env.sh: unknown variant ${variant}" >&2
        exit 2
        ;;
esac

"${spack}" compiler find --scope site "${llvm_prefix}"
mkdir -p "${OMP_LLVM_ENV_DIR}"

# Reuse the gnu env's sole MPICH external: rebuilding MPI under llvm picks incompatible launchers/Fortran.
mpich_hash="$("${spack}" find --format '{hash}' 'mpich@4 +fortran')"
[ "$(printf '%s\n' "${mpich_hash}" | grep -c .)" = 1 ] || {
    echo "omp_llvm_env.sh: expected exactly one installed mpich@4 +fortran, found: ${mpich_hash:-none}" >&2
    exit 1
}
mpich_version="$("${spack}" find --format '{version}' "/${mpich_hash}")"
mpich_prefix="$("${spack}" location -i "/${mpich_hash}")"

# Every package of the environment that is built with llvm, with its requirement.
requires() {
    for name in "$@"; do
        printf '%s\n' "    ${name}:" "      require: ${other_require}"
    done
}

{
    printf '%s\n' \
        'spack:' \
        '  concretizer:' \
        '    unify: true' \
        '  config:' \
        '    shared_linking:' \
        '      type: runpath' \
        '      bind: false' \
        '  packages:' \
        '    blas:' \
        '      require: [openblas]' \
        '    lapack:' \
        '      require: [openblas]' \
        '    mpi:' \
        '      require: [mpich]' \
        '    mpich:' \
        '      buildable: false' \
        '      externals:' \
        "      - spec: mpich@${mpich_version} +fortran" \
        "        prefix: ${mpich_prefix}" \
        '    openblas:' \
        '      variants: threads=openmp +fortran +dynamic_dispatch' \
        "      require: ${openblas_require}"
    if [ "${variant}" = cpu ]; then
        requires netlib-scalapack mumps
        printf '%s\n' \
            '  specs:' \
            '  - openblas@0.3.30' \
            '  - netlib-scalapack' \
            '  - mumps ~mpi +shared'
    else
        requires netlib-scalapack fftw suite-sparse superlu superlu-dist mumps strumpack butterflypack hypre \
            arpack-ng magma sundials petsc slepc
        if [ "${variant}" = rocm ]; then
            gpu="$(echo "${ROCM_ARCH}" | tr ";" ",")"
            superlu_dist="+rocm amdgpu_target=${gpu}"
            strumpack="~cuda +rocm amdgpu_target=${gpu}"
            magma="~cuda +rocm amdgpu_target=${gpu}"
            sundials="~cuda +rocm amdgpu_target=${gpu}"
            petsc="+rocm amdgpu_target=${gpu}"
        else
            superlu_dist="+cuda cuda_arch=${CUDA_ARCHS}"
            # ~slate, as the gnu env: gcc 16 emits assembly for slate that its assembler rejects on aarch64.
            strumpack="~rocm ~slate +cuda cuda_arch=${CUDA_ARCHS}"
            magma="~rocm +cuda cuda_arch=${CUDA_ARCHS}"
            sundials="~rocm +cuda cuda_arch=${CUDA_ARCHS}"
            petsc="+cuda cuda_arch=${CUDA_ARCHS}"
        fi
        printf '%s\n' \
            '  specs:' \
            '  - openblas@0.3.30' \
            '  - netlib-scalapack' \
            '  - fftw +mpi +openmp precision=float,double,long_double' \
            '  - suite-sparse +openmp' \
            '  - superlu' \
            "  - superlu-dist +openmp +parmetis ${superlu_dist}" \
            '  - mumps +mpi +metis +parmetis +scotch +ptscotch +openmp +shared' \
            "  - strumpack +mpi +openmp ~butterflypack +parmetis +scotch ${strumpack}" \
            '  - hypre +mpi +openmp' \
            '  - arpack-ng +mpi +shared' \
            "  - magma ${magma} +fortran" \
            "  - sundials +openmp ${sundials}" \
            "  - petsc +mpi +metis +hypre +mumps +superlu-dist +strumpack +suite-sparse +scalapack +hdf5 +fftw ${petsc} +shared" \
            '  - slepc +arpack'
    fi
    printf '%s\n' \
        '  view:' \
        '    default:' \
        '      root: /opt/omp/llvm/view' \
        '      link: roots' \
        '      link_type: symlink'
} >"${yaml}"

# clang miscompiles 0.3.30's DYNAMIC_ARCH kernels on aarch64 (level-2 routines and potrf fail its tests);
# 0.3.33 passes. x86_64 stays on 0.3.30.
if [ "$(uname -m)" = aarch64 ]; then
    sed -i 's/openblas@0\.3\.30/openblas@0.3.33/' "${yaml}"
fi
# A package's own `require` replaces `all: require`, so the portable target is named on each
# one: without it sundials is built for the build node's zen4.
if [ -n "${SPACK_TARGET}" ]; then
    sed -i "s/^\\( *require: \\[\\\"%.*\\)\\]\$/\\1, \\\"target=${SPACK_TARGET}\\\"]/" "${yaml}"
fi
"${spack}" -e "${OMP_LLVM_ENV_DIR}" concretize -f | tail -60
# The image's localcache mirror autopushes without an index, and install finds binaries only by index.
[ ! -d /spack-buildcache ] || "${spack}" buildcache update-index /spack-buildcache || true
"${spack}" -e "${OMP_LLVM_ENV_DIR}" install --fail-fast
if [ -d /spack-buildcache ]; then
    "${spack}" -e "${OMP_LLVM_ENV_DIR}" buildcache push --unsigned --update-index /spack-buildcache || true
fi
"${spack}" clean --stage
ls /opt/omp/llvm/view/lib/libopenblas.so
if [ "${variant}" = rocm ]; then
    ls /opt/omp/llvm/view/lib/libmagma.so
fi

#!/bin/sh
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Rebuild locked numpy and scipy against the image's OpenBLAS (threads=openmp), avoiding the PyPI wheels'
# bundled pthreads scipy-openblas (MAX_THREADS=64, second runtime). Usage:
#   numpy_on_openblas.sh <view prefix> <workspace> [uv sync flags]
# <workspace> holds pyproject.toml, uv.lock and agent/pyproject.toml; flags mirror the image's install.
set -eux
ulimit -c 0
view="$1"
workspace="$2"
shift 2
sync_flags="$*"
py="$(command -v python3)"
UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$("${py}" -c 'import sys; print(sys.prefix)')}"
export UV_PROJECT_ENVIRONMENT
PKG_CONFIG_PATH="${view}/lib/pkgconfig:${view}/lib64/pkgconfig${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}}"
export PKG_CONFIG_PATH
pkg-config --exists openblas
sync() {
    (cd "${workspace}" && uv sync --frozen --inexact --no-cache --python "${py}" \
        --only-group openblas-build ${sync_flags} "$@")
}
site="$("${py}" -c 'import sysconfig; print(sysconfig.get_paths()["platlib"])')"
# The wheels go first: on a build's overlay filesystem uv's own uninstall can leave files of them behind (numpy.libs).
rm -rf -- "${site:?}"/numpy "${site:?}"/numpy.libs "${site:?}"/numpy-*.dist-info \
    "${site:?}"/scipy "${site:?}"/scipy.libs "${site:?}"/scipy-*.dist-info
# numpy first: scipy's build imports the installed numpy, which one combined reinstall removes mid-build.
sync --no-install-package scipy --reinstall-package numpy --no-binary-package numpy \
    --config-settings-package numpy:setup-args=-Dblas=openblas --config-settings-package numpy:setup-args=-Dlapack=openblas
# scipy without isolation builds against the just-installed numpy; keep numpy skipped so later syncs do not
# restore wheels with bundled scipy-openblas.
sync --no-install-package numpy --reinstall-package scipy --no-binary-package scipy --no-build-isolation-package scipy \
    --config-settings-package scipy:setup-args=-Dblas=openblas --config-settings-package scipy:setup-args=-Dlapack=openblas

# Rewrite spack gcc's absolute DT_RPATH to DT_RUNPATH so LLVM OpenMP contexts can put their libs first.
patchelf="$(command -v patchelf || echo "$(dirname "${py}")/patchelf")"
find "${site}/numpy" "${site}/scipy" -name '*.so' | while read -r so; do
    if readelf -d "${so}" | grep -q '(RPATH)'; then
        rpath="$("${patchelf}" --print-rpath "${so}")"
        "${patchelf}" --remove-rpath "${so}"
        "${patchelf}" --set-rpath "${rpath}" "${so}"
    fi
done

VIEW="${view}" "${py}" - <<'PY'
import os
import pathlib
import numpy
import scipy

view = os.environ["VIEW"]
# pkg-config reports the spack install prefix the view links to, so compare resolved directories.
view_lib = pathlib.Path(view, "lib", "libopenblas.so").resolve().parent
for mod in (numpy, scipy):
    blas = mod.show_config(mode="dicts")["Build Dependencies"]["blas"]
    assert blas["name"] == "openblas", (mod.__name__, blas)
    assert pathlib.Path(str(blas.get("lib directory", ""))).resolve() == view_lib, (mod.__name__, blas, view_lib)
    bundled = list(pathlib.Path(mod.__file__).parent.parent.glob(f"{mod.__name__}*libs/*openblas*"))
    assert not bundled, (mod.__name__, "bundles its own BLAS", bundled)
# numpy/scipy resolve libopenblas.so.0 by soname across OpenMP contexts: reject absolute DT_RPATH entries
# (searched before LD_LIBRARY_PATH); DT_RUNPATH and $ORIGIN are fine.
import subprocess

for mod in (numpy, scipy):
    for so in sorted(pathlib.Path(mod.__file__).parent.rglob("*.so")):
        dynamic = subprocess.run(["readelf", "-d", str(so)], capture_output=True, text=True, check=True).stdout
        pinned = [ln.strip() for ln in dynamic.splitlines() if "(RPATH)" in ln and "[/" in ln]
        assert not pinned, (so, "carries an absolute RPATH, which beats LD_LIBRARY_PATH", pinned)
print("numpy", numpy.__version__, "scipy", scipy.__version__, "on", view)
PY

# Unify spack OpenBLAS's libgomp copy to the compiler's runtime to avoid two runtimes in one process.
here="$(cd "$(dirname "$0")" && pwd)"
sh "${here}/one_openmp.sh" --link-only "${view}"

# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""OpenMP contexts: one OpenMP runtime per process, chosen by the toolchain family that built the code.

Two runtimes in one process cannot see each other's parallel region (OpenBLAS inside a numba prange
thread opens a team per caller), and no single runtime serves every toolchain: clang cannot target
libgomp, gcc cannot target libomp's native ABI, NVHPC has its own. So an image carries one CONTEXT
per family under :func:`context_root` (default ``/opt/omp``), each a directory ``<root>/<context>/``:

``gnu``    (gcc, g++, gfortran; also the image default)  libgomp of the image's gcc, and the
           OpenMP-linking libraries built by it.
``llvm``   (clang, clang++, flang, hipcc, amdclang, Polly, OpenMP offload, numba, icx)  LLVM's
           libomp, and the same libraries rebuilt with clang. ``libgomp.so.1`` is a link to libomp INSIDE this
           directory only: numba's OpenMP pool and any other GOMP-ABI code resolve to libomp there, and
           nowhere else.
``nvhpc``  (nvc, nvc++, nvfortran ``-mp``)  libnvomp and NVHPC's own BLAS/LAPACK: on the CUDA image under
           the root; for a site NVHPC (the AMD judge) inside its install (:data:`SITE_CONTEXT`).

``lib/`` of a context holds everything a process of that family must load first; ``view/`` is the
prefix its OpenMP-linking catalog libraries are built into (pkg-config, headers, libraries).
:func:`context_env` is the environment of a grading child of that family: the loader finds the
context's ``lib/`` ahead of every other directory, so every soname the family's code needs
(``libopenblas.so.0`` for numpy and scipy, ``libgomp.so.1`` for numba) resolves inside the context.
The child is a fresh interpreter (the loader reads ``LD_LIBRARY_PATH`` at exec), which is why
:func:`hpcagent_bench.frameworks.forked.run_forked` spawns instead of forking when it is handed one.

Nothing here reads the image: a host without ``<root>/<context>/`` (a login node, CI) has no contexts,
:func:`context_env` is empty there and children run as before.
"""

import functools
import os
import pathlib
import subprocess
import sys
from collections.abc import Iterable, Mapping
from collections.abc import Set as AbstractSet
from typing import Protocol

import pydantic

from hpcagent_bench import config
from hpcagent_bench.cache_files import replacing
from hpcagent_bench.openmp import runtimes as openmp_runtimes

__all__ = [
    "CATALOG_ADAPTER",
    "CATALOG_ENV",
    "CATALOG_FILE",
    "CATALOG_KEY",
    "CONTEXTS",
    "CONTEXT_ENV",
    "DEFAULT_CONTEXT",
    "FAMILY_CONTEXT",
    "GNU",
    "LLVM",
    "LLVM_MODULES",
    "NEEDED_RUNTIME_CONTEXT",
    "NUMBA_LAYER",
    "NVHPC",
    "READELF_TIMEOUT_S",
    "ROOT_KEY",
    "RUNTIME_CONTEXT",
    "Catalog",
    "CatalogMissing",
    "HasFamily",
    "catalog_path",
    "catalog_record",
    "context_build_env",
    "context_dir",
    "context_env",
    "context_for_family",
    "context_for_library",
    "context_for_python_imports",
    "context_for_toolchain",
    "context_root",
    "context_runtime",
    "context_view",
    "declared_refusal",
    "image_contexts",
    "library_refusal",
    "numba_omp_pool_launched",
    "prepend_path",
    "read_catalog",
    "refusal_from",
    "spawn_needed",
    "write_catalog",
]

GNU = "gnu"
LLVM = "llvm"
NVHPC = "nvhpc"

#: Every context, the default first.
CONTEXTS: tuple[str, ...] = (GNU, LLVM, NVHPC)

#: What a process is when nothing names a context: the image's own environment IS the gnu context.
DEFAULT_CONTEXT = GNU

#: Toolchain family (:func:`hpcagent_bench.languages.pinnable_families`) -> context. The intel pin (icx) links LLVM's
#: libomp (``flags.CPU_BASELINE_ICX``), so it runs in the llvm context.
FAMILY_CONTEXT: Mapping[str, str] = {"gcc": GNU, "llvm": LLVM, "nvhpc": NVHPC, "intel": LLVM}

#: OpenMP runtime a library may declare it runs on alone (``openmp:`` in libraries.yaml) -> its context.
RUNTIME_CONTEXT: Mapping[str, str] = {"libgomp": GNU, "libomp": LLVM, "libnvomp": NVHPC}

#: numba's threading layer per context: ``omp`` binds ``libgomp.so.1`` (libomp in llvm), and NVHPC has no
#: GOMP interface to bind, so numba there runs its own ``workqueue`` pool.
NUMBA_LAYER: Mapping[str, str] = {GNU: "omp", LLVM: "omp", NVHPC: "workqueue"}

#: Config key naming the directory that holds the context directories.
ROOT_KEY = "runtime.omp_context_root"

#: A context a site compiler's install carries for an image built without it: context -> (the variable naming the
#: driver's root, :data:`hpcagent_bench.languages_compilers.COMPILER_ROOT_ENV`; the directory below it). NVHPC's is written by
#: ``containers/images/lib/nvhpc_context.sh``.
SITE_CONTEXT: Mapping[str, tuple[str, str]] = {NVHPC: ("HPCAGENT_BENCH_NVHPC_ROOT", "omp-context")}

#: Config key naming the catalog file (:data:`CATALOG_FILE` in the context root when empty).
CATALOG_KEY = "runtime.omp_catalog"

#: The environment variable of :data:`CATALOG_KEY`.
CATALOG_ENV = config.env_name(CATALOG_KEY)

#: Environment variable a child carries so its own gate and log lines name the context it runs in.
CONTEXT_ENV = "HPCAGENT_BENCH_OMP_CONTEXT"

#: Python modules whose presence puts a python delivery in the llvm context: numba compiles through
#: LLVM and its OpenMP pool is a GOMP-ABI client, served by libomp there.
LLVM_MODULES: frozenset[str] = frozenset({"numba"})


def context_for_family(family: str) -> str:
    """The context of toolchain ``family``; :class:`KeyError` for a family outside
    :data:`FAMILY_CONTEXT`, so a new family cannot silently run in the gnu context."""
    try:
        return FAMILY_CONTEXT[family]
    except KeyError:
        raise KeyError(
            f"toolchain family {family!r} has no OpenMP context; expected one of {sorted(FAMILY_CONTEXT)}"
        ) from None


class HasFamily(Protocol):
    """What :func:`context_for_toolchain` reads off :class:`hpcagent_bench.languages_build.Toolchain`."""

    @property
    def family(self) -> str:
        """The toolchain family."""
        ...


def context_for_toolchain(toolchain: HasFamily) -> str:
    """The context of the toolchain a submission builds with (:func:`hpcagent_bench.languages_build.submission_toolchain`,
    which already resolves the setup's pin, a request, and an offload leg's own driver): its family, or the
    gnu context for a driver outside every family (``nvcc`` compiles host code with gcc)."""
    return context_for_family(toolchain.family) if toolchain.family else DEFAULT_CONTEXT


def context_for_python_imports(imported: AbstractSet[str]) -> str:
    """The context of a python delivery importing the top-level modules ``imported``: llvm when it imports
    numba, else gnu (numpy on OpenBLAS, torch, dace, cupy and triton run on the image default)."""
    return LLVM if imported & LLVM_MODULES else DEFAULT_CONTEXT


#: The context of the runtime a shared library records in ``DT_NEEDED``, by soname stem: a soname counts
#: when it names a runtime file (:data:`hpcagent_bench.openmp.runtimes.RUNTIME_FILE`, so ``libomptarget``
#: and ``libompd`` do not), and Intel's ``libiomp5`` is LLVM's runtime.
NEEDED_RUNTIME_CONTEXT: Mapping[str, str] = {**RUNTIME_CONTEXT, "libiomp5": LLVM}

#: Seconds ``readelf`` gets to read one library's dynamic section.
READELF_TIMEOUT_S = 30


def context_for_library(path: pathlib.Path) -> str:
    """The context of a PREBUILT library: that of the OpenMP runtime its ``DT_NEEDED`` names (libgomp gnu,
    libomp or libiomp5 llvm, libnvomp nvhpc), the default when it names none or cannot be read."""
    try:
        dynamic = subprocess.run(
            ["readelf", "-d", str(path)], capture_output=True, text=True, check=False, timeout=READELF_TIMEOUT_S
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return DEFAULT_CONTEXT
    needed = [line.rpartition("[")[2].rstrip("]") for line in dynamic.splitlines() if "(NEEDED)" in line]
    for soname in needed:
        if openmp_runtimes.RUNTIME_FILE.fullmatch(soname):
            return NEEDED_RUNTIME_CONTEXT[soname.partition(".so")[0].partition("-")[0]]
    return DEFAULT_CONTEXT


def context_root() -> pathlib.Path:
    """The directory holding the context directories (``runtime.omp_context_root``)."""
    return pathlib.Path(config.current().runtime.omp_context_root)


def context_dir(context: str) -> pathlib.Path | None:
    """``<root>/<context>`` when this host has it, else the site install's (:func:`site_context_dir`), else
    ``None`` (no such context here). ``""`` is the default context, the image's own environment."""
    context = context or DEFAULT_CONTEXT
    if context not in CONTEXTS:
        raise KeyError(f"unknown OpenMP context {context!r}; expected one of {CONTEXTS}")
    path = context_root() / context
    return path if path.is_dir() else site_context_dir(context)


def image_contexts() -> tuple[str, ...]:
    """The contexts under :func:`context_root`: the image's own, which its build measures into the catalog. A site
    compiler's context (:func:`site_context_dir`) is none of them: it is mounted after the image was built, so the
    catalog has no record of it and a host carrying only that one has no catalog."""
    root = context_root()
    return tuple(context for context in CONTEXTS if (root / context).is_dir())


def site_context_dir(context: str) -> pathlib.Path | None:
    """The ``context`` a site compiler's install carries (:data:`SITE_CONTEXT`), or ``None``."""
    variable, below = SITE_CONTEXT.get(context, ("", ""))
    root = os.environ.get(variable, "") if variable else ""
    path = pathlib.Path(root, below) if root else None
    return path if path is not None and path.is_dir() else None


def context_view(context: str) -> pathlib.Path | None:
    """The prefix ``context``'s OpenMP-linking catalog libraries are installed under, or ``None``."""
    base = context_dir(context)
    return base / "view" if base is not None and (base / "view").is_dir() else None


def spawn_needed(context: str) -> bool:
    """Whether a child of ``context`` needs a fresh interpreter: the loader fixed the parent's runtime
    at exec, so a parent in the default context forks only default children, and a parent a plugin's
    context started (a tactics tuner, on libomp) forks none: a libgomp reference would join its libomp."""
    contexts = {context or DEFAULT_CONTEXT, os.environ.get(CONTEXT_ENV) or DEFAULT_CONTEXT}
    return contexts != {DEFAULT_CONTEXT} and context_dir(context) is not None


def numba_omp_pool_launched() -> bool:
    """Whether this process has launched numba's ``omp`` threading layer.

    A child forked from such a process terminates with SIGTERM ("fork() called from a process already
    using GNU OpenMP, this is unsafe") the moment it enters a numba parallel region, so a caller about to
    fork a numba child checks this first. numba is only looked up in ``sys.modules``: a process that never
    imported it has launched nothing."""
    numba = sys.modules.get("numba")
    if numba is None:
        return False
    try:
        return bool(numba.threading_layer() == "omp")
    except ValueError:  # numba raises until a parallel region has launched a layer
        return False


def prepend_path(entries: Iterable[str], current: str) -> str:
    """``entries`` ahead of the ``:``-separated ``current``, empty entries dropped and duplicates removed."""
    seen: list[str] = []
    for item in [*entries, *current.split(os.pathsep)]:
        if item and item not in seen:
            seen.append(item)
    return os.pathsep.join(seen)


def context_env(context: str, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment ENTRIES that put a child in ``context``: ``LD_LIBRARY_PATH`` with the context's
    ``lib/`` first and no other context's, numba's threading layer, and the context name. Empty when the host has no such
    context, so the caller's child is exactly what it was."""
    root = context_dir(context)
    if root is None:
        return {}
    env = base if base is not None else os.environ
    lib = root / "lib"
    context = context or DEFAULT_CONTEXT
    # A child of a plugin's context inherits that context's directory, whose libraries would come first.
    sites = [site_context_dir(other) for other in CONTEXTS if other != context]
    others = {str(context_root() / other / "lib") for other in CONTEXTS if other != context}
    others |= {str(site / "lib") for site in sites if site is not None}
    inherited = [item for item in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if item not in others]
    return {
        "LD_LIBRARY_PATH": prepend_path([str(lib)] if lib.is_dir() else [], os.pathsep.join(inherited)),
        "NUMBA_THREADING_LAYER": NUMBA_LAYER[context],
        CONTEXT_ENV: context,
    }


def context_build_env(context: str, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """The search paths a BUILD in ``context`` resolves libraries by: the context's ``view/`` ahead of the
    image's own, so pkg-config, the compiler and CMake find the family's OpenMP-linking variants first
    (an ``-L`` into the llvm view is what makes the llvm ``libopenblas.so.0`` the one NEEDED). Empty
    for a context without a view."""
    view = context_view(context)
    if view is None:
        return {}
    env = base if base is not None else os.environ
    root = str(view)
    return {
        "PKG_CONFIG_PATH": prepend_path(
            [f"{root}/lib/pkgconfig", f"{root}/lib64/pkgconfig", f"{root}/share/pkgconfig"],
            env.get("PKG_CONFIG_PATH", ""),
        ),
        "LIBRARY_PATH": prepend_path([f"{root}/lib", f"{root}/lib64"], env.get("LIBRARY_PATH", "")),
        "CPATH": prepend_path([f"{root}/include"], env.get("CPATH", "")),
        "CMAKE_PREFIX_PATH": prepend_path([root], env.get("CMAKE_PREFIX_PATH", "")),
    }


#: The per-image record of which OpenMP runtimes each catalog library's build maps in each context, written
#: by :mod:`hpcagent_bench.openmp.catalog` at image build: ``{context: {library: [runtime realpath, ...] | null}}``
#: (``null``: the context cannot link it at all).
CATALOG_FILE = "catalog.json"


def context_runtime(context: str) -> str | None:
    """The realpath of the runtime ``context``'s children map (``lib/libgomp.so.1`` there: libgomp in gnu,
    libomp in llvm), ``None`` for nvhpc (any one libnvomp) and for a context this host lacks."""
    root = context_dir(context)
    if root is None or (context or DEFAULT_CONTEXT) == NVHPC:
        return None
    link = root / "lib" / "libgomp.so.1"
    return os.path.realpath(link) if link.exists() else None


#: A catalog record: OpenMP context -> {library: runtime realpaths, or null}.
Catalog = dict[str, dict[str, list[str] | None]]

#: Validator of a catalog record.
CATALOG_ADAPTER: "pydantic.TypeAdapter[Catalog]" = pydantic.TypeAdapter(Catalog)


@functools.lru_cache(maxsize=8, typed=True)
def read_catalog(path: str, mtime_ns: int) -> Catalog:
    """The parsed catalog record at ``path`` (re-read when the file changes; ``pydantic.ValidationError`` when it
    is not a catalog)."""
    del mtime_ns  # the cache key only
    return CATALOG_ADAPTER.validate_json(pathlib.Path(path).read_bytes())


def write_catalog(record: Catalog, path: pathlib.Path) -> None:
    """Validate ``record`` and replace ``path`` with it atomically (a reader never sees a partial file)."""
    data = CATALOG_ADAPTER.dump_json(CATALOG_ADAPTER.validate_python(record), indent=1) + b"\n"
    with replacing(path) as staged:
        staged.write_bytes(data)


class CatalogMissing(RuntimeError):
    """A host with OpenMP contexts has no readable catalog: grading would silently refuse nothing."""


def catalog_path() -> pathlib.Path:
    """Where the catalog is read and written: ``runtime.omp_catalog``, else ``catalog.json`` in the context root."""
    named = config.current().runtime.omp_catalog
    return pathlib.Path(named) if named else context_root() / CATALOG_FILE


def catalog_record() -> Catalog | None:
    """The catalog record, or ``None`` on a host without the image's OpenMP contexts (:func:`image_contexts`: a login
    node, CI, also with a site compiler's context), which has nothing to refuse. A host with them and no readable
    catalog raises :class:`CatalogMissing`: the image build writes it (``python3 -m hpcagent_bench.openmp.catalog
    --write``), so a missing one is an image built without it."""
    if not image_contexts():
        return None
    path = catalog_path()
    try:
        return read_catalog(str(path), path.stat().st_mtime_ns)
    except (OSError, ValueError) as error:
        raise CatalogMissing(
            f"the OpenMP catalog {path} cannot be read ({error}). The image build writes it with "
            f"`python3 -m hpcagent_bench.openmp.catalog --write {path}` (containers/images/*/Dockerfile): rebuild "
            f"the image, or write one and point {CATALOG_ENV} at it"
        ) from error


def declared_refusal(name: str, runtime: str, context: str) -> str:
    """Why ``name``, declared to run on OpenMP ``runtime`` alone (``openmp:`` in libraries.yaml), may not be
    linked by a ``context`` build, or ``""``: it links in that runtime's context (:data:`RUNTIME_CONTEXT`) only."""
    home = RUNTIME_CONTEXT[runtime]
    context = context or DEFAULT_CONTEXT
    if context == home:
        return ""
    return (
        f"{name} runs on {runtime} alone, so it links in the {home} OpenMP context only, not the {context} one "
        "(the toolchain family this submission builds with); pick that family or another library"
    )


def library_refusal(name: str, context: str) -> str:
    """Why catalog library ``name`` may not be linked by a ``context`` build, or ``""``, by the catalog
    (:func:`refusal_from`); a host without OpenMP contexts refuses nothing."""
    return refusal_from(catalog_record(), name, context)


def refusal_from(record: Catalog | None, name: str, context: str) -> str:
    """Why ``name`` may not be linked by a ``context`` build according to ``record``, or ``""``.

    The record says which OpenMP runtimes the library's build maps when it is linked in that context.
    Anything but that context's own runtime would put a second one in every process that loads it, so it
    is refused up front, as a request fault, and never fails inside the grading child. No record, a
    context the record lacks, and a library it does not list refuse nothing."""
    context = context or DEFAULT_CONTEXT
    if record is None or context not in record or name not in record[context]:
        return ""
    runtimes = record[context][name]
    if runtimes is None:
        return f"{name} has no build the {context} OpenMP context can link"
    expected = context_runtime(context)
    if context == NVHPC:  # one libnvomp and nothing else
        nvhpc = [r for r in runtimes if openmp_runtimes.NVHPC_RUNTIME.fullmatch(pathlib.PurePath(r).name)]
        foreign = [r for r in runtimes if r not in nvhpc] + nvhpc[1:]
    else:
        foreign = [r for r in runtimes if r != expected]
    if not foreign:
        return ""
    names = ", ".join(sorted(pathlib.PurePath(r).name for r in runtimes))
    return (
        f"{name} maps {names} when linked in the {context} OpenMP context (the toolchain family this "
        f"submission builds with), which runs on {pathlib.PurePath(expected).name if expected else 'libnvomp'} alone; "
        "pick another family or another library"
    )

# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""OpenMP contexts: one runtime per process, chosen by toolchain family (``gnu``, ``llvm``, ``nvhpc``).

Each context directory under :func:`context_root` has ``lib/`` (loaded first via ``LD_LIBRARY_PATH``)
and ``view/`` (build prefix). Hosts without contexts have no :func:`context_env`.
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
    "child_env",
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

#: Every context, default first.
CONTEXTS: tuple[str, ...] = (GNU, LLVM, NVHPC)

#: Default context: the image's own environment is gnu.
DEFAULT_CONTEXT = GNU

#: Toolchain family -> context (icx links libomp, so llvm).
FAMILY_CONTEXT: Mapping[str, str] = {"gcc": GNU, "llvm": LLVM, "nvhpc": NVHPC, "intel": LLVM}

#: Declared OpenMP runtime -> context.
RUNTIME_CONTEXT: Mapping[str, str] = {"libgomp": GNU, "libomp": LLVM, "libnvomp": NVHPC}

#: numba threading layer per context (nvhpc has no GOMP interface).
NUMBA_LAYER: Mapping[str, str] = {GNU: "omp", LLVM: "omp", NVHPC: "workqueue"}

#: Config key for the context root directory.
ROOT_KEY = "runtime.omp_context_root"

#: Site-compiler context -> (driver root env var, subdirectory).
SITE_CONTEXT: Mapping[str, tuple[str, str]] = {NVHPC: ("HPCAGENT_BENCH_NVHPC_ROOT", "omp-context")}

#: Config key for the catalog file.
CATALOG_KEY = "runtime.omp_catalog"


#: Env var naming the child's context for gates and logs.
CONTEXT_ENV = "HPCAGENT_BENCH_OMP_CONTEXT"

#: Python modules forcing the llvm context (numba compiles through LLVM).
LLVM_MODULES: frozenset[str] = frozenset({"numba"})


def context_for_family(family: str) -> str:
    """Context of toolchain ``family``; raises ``KeyError`` if unknown."""
    try:
        return FAMILY_CONTEXT[family]
    except KeyError:
        raise KeyError(
            f"toolchain family {family!r} has no OpenMP context; expected one of {sorted(FAMILY_CONTEXT)}"
        ) from None


class HasFamily(Protocol):
    """What :func:`context_for_toolchain` reads off a toolchain."""

    @property
    def family(self) -> str:
        """The toolchain family."""
        ...


def context_for_toolchain(toolchain: HasFamily) -> str:
    """Context of a submission's toolchain family, defaulting to gnu for unknown drivers."""
    return context_for_family(toolchain.family) if toolchain.family else DEFAULT_CONTEXT


def context_for_python_imports(imported: AbstractSet[str]) -> str:
    """Context of a Python delivery: llvm if it imports numba, else gnu."""
    return LLVM if imported & LLVM_MODULES else DEFAULT_CONTEXT


#: Runtime soname stem -> context; only runtime files count.
NEEDED_RUNTIME_CONTEXT: Mapping[str, str] = {**RUNTIME_CONTEXT, "libiomp5": LLVM}

#: Seconds ``readelf`` may take on one library.
READELF_TIMEOUT_S = 30


def context_for_library(path: pathlib.Path) -> str:
    """Context of a prebuilt library from its OpenMP ``DT_NEEDED``, else default."""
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
    """Directory holding context directories."""
    return pathlib.Path(config.current().runtime.omp_context_root)


def context_dir(context: str) -> pathlib.Path | None:
    """Directory of ``context`` on this host, or ``None``; ``""`` is the default context."""
    context = context or DEFAULT_CONTEXT
    if context not in CONTEXTS:
        raise KeyError(f"unknown OpenMP context {context!r}; expected one of {CONTEXTS}")
    path = context_root() / context
    return path if path.is_dir() else site_context_dir(context)


def image_contexts() -> tuple[str, ...]:
    """Contexts under :func:`context_root` (image-built, catalogued)."""
    root = context_root()
    return tuple(context for context in CONTEXTS if (root / context).is_dir())


def site_context_dir(context: str) -> pathlib.Path | None:
    """Site compiler context directory, or ``None``."""
    variable, below = SITE_CONTEXT.get(context, ("", ""))
    root = os.environ.get(variable, "") if variable else ""
    path = pathlib.Path(root, below) if root else None
    return path if path is not None and path.is_dir() else None


def context_view(context: str) -> pathlib.Path | None:
    """Build prefix ``context``'s catalog libraries are installed under, or ``None``."""
    base = context_dir(context)
    return base / "view" if base is not None and (base / "view").is_dir() else None


def spawn_needed(context: str) -> bool:
    """Whether a child of ``context`` needs a fresh interpreter rather than fork."""
    contexts = {context or DEFAULT_CONTEXT, os.environ.get(CONTEXT_ENV) or DEFAULT_CONTEXT}
    return contexts != {DEFAULT_CONTEXT} and context_dir(context) is not None


def numba_omp_pool_launched() -> bool:
    """Whether this process launched numba's ``omp`` threading layer (fork would SIGTERM)."""
    numba = sys.modules.get("numba")
    if numba is None:
        return False
    try:
        return bool(numba.threading_layer() == "omp")
    except ValueError:  # numba raises until a parallel region has launched a layer.
        return False


def prepend_path(entries: Iterable[str], current: str) -> str:
    """Prepend ``entries`` to colon-separated ``current``, dropping empties and duplicates."""
    seen: list[str] = []
    for item in [*entries, *current.split(os.pathsep)]:
        if item and item not in seen:
            seen.append(item)
    return os.pathsep.join(seen)


def context_env(context: str, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Env entries placing a child in ``context``: loader path, numba layer, context name."""
    root = context_dir(context)
    if root is None:
        return {}
    env = base if base is not None else os.environ
    lib = root / "lib"
    context = context or DEFAULT_CONTEXT
    # Strip inherited context dirs so another context's libraries cannot come first.
    sites = [site_context_dir(other) for other in CONTEXTS if other != context]
    others = {str(context_root() / other / "lib") for other in CONTEXTS if other != context}
    others |= {str(site / "lib") for site in sites if site is not None}
    inherited = [item for item in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if item not in others]
    return {
        "LD_LIBRARY_PATH": prepend_path([str(lib)] if lib.is_dir() else [], os.pathsep.join(inherited)),
        "NUMBA_THREADING_LAYER": NUMBA_LAYER[context],
        CONTEXT_ENV: context,
    }


def child_env(context: str) -> dict[str, str]:
    """:func:`context_env` for a child that has to be spawned to run in ``context``, empty for one that may fork."""
    return context_env(context) if spawn_needed(context) else {}


def context_build_env(context: str, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build search paths for ``context`` (its ``view/`` ahead of the image's); empty without one."""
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


#: Catalog: ``{context: {library: [runtime realpath, ...] | null}}``.
CATALOG_FILE = "catalog.json"


def context_runtime(context: str) -> str | None:
    """Realpath of the runtime mapped in ``context``, or ``None``."""
    root = context_dir(context)
    if root is None or (context or DEFAULT_CONTEXT) == NVHPC:
        return None
    link = root / "lib" / "libgomp.so.1"
    return os.path.realpath(link) if link.exists() else None


#: Catalog record type.
Catalog = dict[str, dict[str, list[str] | None]]

#: Validator of a catalog record.
CATALOG_ADAPTER: "pydantic.TypeAdapter[Catalog]" = pydantic.TypeAdapter(Catalog)


@functools.lru_cache(maxsize=8, typed=True)
def read_catalog(path: str, mtime_ns: int) -> Catalog:
    """Parsed catalog at ``path``, re-read on change."""
    del mtime_ns  # Cache key only.
    return CATALOG_ADAPTER.validate_json(pathlib.Path(path).read_bytes())


def write_catalog(record: Catalog, path: pathlib.Path) -> None:
    """Validate ``record`` and replace ``path`` atomically."""
    data = CATALOG_ADAPTER.dump_json(CATALOG_ADAPTER.validate_python(record), indent=1) + b"\n"
    with replacing(path) as staged:
        staged.write_bytes(data)


class CatalogMissing(RuntimeError):
    """A host with OpenMP contexts has no readable catalog."""


def catalog_path() -> pathlib.Path:
    """Catalog path from config or context root."""
    named = config.current().runtime.omp_catalog
    return pathlib.Path(named) if named else context_root() / CATALOG_FILE


def catalog_record() -> Catalog | None:
    """Catalog record, or ``None`` without image contexts; raises :class:`CatalogMissing`."""
    if not image_contexts():
        return None
    path = catalog_path()
    try:
        return read_catalog(str(path), path.stat().st_mtime_ns)
    except (OSError, ValueError) as error:
        raise CatalogMissing(
            f"the OpenMP catalog {path} cannot be read ({error}). The image build writes it with "
            f"`python3 -m hpcagent_bench.openmp.catalog --write {path}` (containers/images/*/Dockerfile): rebuild "
            f"the image, or write one and point {CATALOG_KEY} at it"
        ) from error


def declared_refusal(name: str, runtime: str, context: str) -> str:
    """Why declared runtime ``runtime`` refuses ``context``, or ``""``."""
    home = RUNTIME_CONTEXT[runtime]
    context = context or DEFAULT_CONTEXT
    if context == home:
        return ""
    return (
        f"{name} runs on {runtime} alone, so it links in the {home} OpenMP context only, not the {context} one "
        "(the toolchain family this submission builds with); pick that family or another library"
    )


def library_refusal(name: str, context: str) -> str:
    """Why catalog library ``name`` refuses ``context``, or ``""``."""
    return refusal_from(catalog_record(), name, context)


def refusal_from(record: Catalog | None, name: str, context: str) -> str:
    """Why ``name`` refuses ``context`` per ``record``, or ``""`` (a second runtime would be loaded)."""
    context = context or DEFAULT_CONTEXT
    if record is None or context not in record or name not in record[context]:
        return ""
    runtimes = record[context][name]
    if runtimes is None:
        return f"{name} has no build the {context} OpenMP context can link"
    expected = context_runtime(context)
    if context == NVHPC:  # One libnvomp and nothing else.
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

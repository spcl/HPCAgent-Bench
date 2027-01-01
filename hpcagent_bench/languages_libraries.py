# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What a build links: stdpar, OpenMP, vector math, mimalloc and the libraries.yaml entries, and the compiler report flags."""

import functools
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import types
from collections.abc import Mapping, Sequence

import pydantic
from hpcagent_agent import yaml_file

from hpcagent_bench import config, flags, modules
from hpcagent_bench.categories import Language
from hpcagent_bench.config_codes import VectCostModel
from hpcagent_bench.flags import Mode
from hpcagent_bench.harness import discover_tools
from hpcagent_bench.languages import (
    COMPILER_FAMILIES,
    IR_SOURCE_LANG,
    LANG_EXT,
    LIBRARIES_YAML,
    PIN_ONLY_FAMILIES,
    CompilerBlock,
    flag_constant,
    load_compilers,
)
from hpcagent_bench.languages_compilers import (
    STDPAR_PROBE_TIMEOUT_S,
    compiler_for_lang,
    probe_succeeds,
    resolve_baseline,
    resolve_compiler,
    resolved_compiler_for,
)
from hpcagent_bench.languages_offload import offload_model, toolchain_env
from hpcagent_bench.openmp import context as omp_context

__all__ = [
    "DEFAULT_LOADER_DIRS",
    "DEVICE_DRIVER_FAMILY",
    "DRIVER_REPORT_REFS",
    "LIBRARIES_ADAPTER",
    "LIBRARY_COMPILE_PREFIXES",
    "LIBRARY_LINK_PREFIXES",
    "MPICH_MARKER",
    "OPENMP_BASELINE_FLAGS",
    "OPENMP_RUNTIME_SONAMES",
    "PIC_FLAG",
    "PIC_FLAG_CUDA",
    "PROBE_INPUT_LANG",
    "REPORT_REFS",
    "VECT_UNLIMITED_REFS",
    "LibraryEntry",
    "base_report_flags",
    "block_family",
    "block_omp_context",
    "context_view_lib",
    "driver_library_dir",
    "family_report_flags",
    "library_compiles",
    "library_links",
    "library_tokens",
    "linker_flags",
    "load_libraries",
    "mimalloc_link_flags",
    "mimalloc_link_for_block",
    "mimalloc_links",
    "mpi_wrapper_flags",
    "mpich_wrapper_flags",
    "new_dtags_flag",
    "openmp_link_for_block",
    "pkg_config_answer",
    "report_flags",
    "rpath_tokens",
    "stdpar_backend_is_tbb",
    "stdpar_link_flags",
    "stdpar_link_for_block",
    "toolset_link_tokens",
    "vect_cost_model",
]


@functools.lru_cache(maxsize=None, typed=True)
def stdpar_backend_is_tbb(cc: str) -> bool:
    """Does ``cc``'s ``<execution>`` backend use TBB (asked via ``__has_include``, a host property)?"""
    probe = "#if __has_include(<tbb/tbb.h>)\n__NPB_STDPAR_TBB__\n#endif\n"
    # Resolve first: an unresolved name would spawn-fail into False and drop -ltbb silently.
    exe = resolve_compiler(cc) or cc
    try:
        r = subprocess.run(
            [exe, "-x", "c++", "-E", "-"],
            input=probe,
            capture_output=True,
            text=True,
            timeout=STDPAR_PROBE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and "__NPB_STDPAR_TBB__" in r.stdout


def stdpar_link_for_block(block: CompilerBlock) -> tuple[str, ...]:
    """The ``<execution>``-policy link arguments for one compiler block; ``()`` when none apply."""
    ref = block.stdpar_link_ref
    if not ref:
        return ()
    if not modules.defines(flags, ref):
        raise KeyError(f"stdpar_link_ref {ref!r} is not a constant in hpcagent_bench.flags")
    resolved = tuple(shlex.split(flag_constant(ref)))
    # The probe gates only a TBB link: nvhpc routes <execution> through its own runtime (-stdpar is in its baseline).
    if "-ltbb" in resolved and not stdpar_backend_is_tbb(block.cc):
        return ()
    return resolved


#: OpenMP driver flags a compile baseline may carry; the link driver needs the SAME flag (``=<lib>`` spellings come
#: before the bare flag; an unlisted spelling links without OpenMP and dies at ``dlopen``).
OPENMP_BASELINE_FLAGS: tuple[str, ...] = ("-fopenmp=libomp", "-fopenmp=libgomp", "-fopenmp", "-qopenmp", "-mp")

#: The runtime each OpenMP flag spelling links (a bare flag: whichever the driver can place).
OPENMP_RUNTIME_SONAMES: dict[str, tuple[str, ...]] = {
    "-fopenmp=libomp": ("libomp.so",),
    "-fopenmp=libgomp": ("libgomp.so",),
}

#: Directories ``ld.so`` searches unprompted: a runtime there needs no rpath.
DEFAULT_LOADER_DIRS: tuple[str, ...] = ("/lib", "/lib64", "/usr/lib", "/usr/lib64", "/usr/lib/x86_64-linux-gnu")


@functools.lru_cache(maxsize=None, typed=True)
def driver_library_dir(cc: str, sonames: tuple[str, ...]) -> str:
    """Directory holding the first of ``sonames`` that ``cc`` can place when it is outside the loader's search
    path, else ``""``.

    LLVM >= 17 installs ``libomp.so`` under a target-triple libdir and writes no RUNPATH, so the .so dies at
    ``dlopen``. Asked of the driver first, then ``LIBRARY_PATH``; cached per driver."""
    exe = resolve_compiler(cc) or cc
    for soname in sonames:
        try:
            probe = subprocess.run(
                [exe, f"-print-file-name={soname}"],
                capture_output=True,
                text=True,
                timeout=STDPAR_PROBE_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return ""
        answer = probe.stdout.strip()
        # A driver that cannot place the name echoes it back bare, so only an absolute hit counts.
        if not answer or not pathlib.Path(answer).is_absolute() or not pathlib.Path(answer).exists():
            continue
        parent = str(pathlib.Path(answer).resolve().parent)
        return "" if parent in DEFAULT_LOADER_DIRS else parent
    # ``-print-file-name`` ignores ``LIBRARY_PATH`` (where a spack view lives), which toolchain_env is about to drop.
    for entry in os.environ.get("LIBRARY_PATH", "").split(os.pathsep):
        if not entry or entry in DEFAULT_LOADER_DIRS:
            continue
        for soname in sonames:
            if pathlib.Path(entry, soname).exists():
                return str(pathlib.Path(entry).resolve())
    return ""


def openmp_link_for_block(block: CompilerBlock, mode: Mode, cc: str | None = None) -> tuple[str, ...]:
    """The OpenMP flag (and rpath) this block's link driver needs, or ``()`` when its baseline carries none.

    Read off the resolved baseline (gfortran lowers ``do concurrent`` to GOMP calls with no directive); ``cc`` is the
    driver actually linking, e.g. an offload leg's ``amdclang``."""
    baseline = resolve_baseline(block, mode)
    tokens = shlex.split(baseline)
    for flag in OPENMP_BASELINE_FLAGS:
        if flag in tokens:
            runtime = driver_library_dir(cc or block.cc, OPENMP_RUNTIME_SONAMES.get(flag, ("libomp.so", "libgomp.so")))
            return (flag, f"-Wl,-rpath,{runtime}") if runtime else (flag,)
    return ()


@functools.lru_cache(maxsize=None, typed=True)
def mimalloc_links(cc: str, tokens: tuple[str, ...], offload: bool) -> bool:
    """Can ``cc`` resolve ``tokens`` in the BUILD's environment (``offload`` selects :func:`toolchain_env`)? Asked
    by linking: only the linker reports ``cannot find -lmimalloc``."""
    exe = resolve_compiler(cc) or cc
    argv = [exe, "-x", "c", "-", "-o", os.devnull, *tokens]
    return probe_succeeds(argv, "int main(void){return 0;}\n", toolchain_env() if offload else None)


def mimalloc_link_for_block(block: CompilerBlock, cc: str | None = None) -> tuple[str, ...]:
    """The allocator link arguments for one compiler block, or ``()``; an OFFLOAD build names the directory too
    (its environment drops ``LIBRARY_PATH``)."""
    ref = block.mimalloc_link_ref
    if not ref:
        return ()
    if not modules.defines(flags, ref):
        raise KeyError(f"mimalloc_link_ref {ref!r} is not a constant in hpcagent_bench.flags")
    driver = cc or block.cc
    tokens = tuple(shlex.split(flag_constant(ref)))
    # Named from THIS environment: the build is about to lose ``LIBRARY_PATH``.
    if offload_model():
        lib = driver_library_dir(driver, ("libmimalloc.so",))
        if lib:
            tokens = (f"-L{lib}", *tokens)
    # Probed LAST with the final tokens: an unresolvable link is dropped (mimalloc is preloaded anyway).
    return tokens if mimalloc_links(driver, tokens, bool(offload_model())) else ()


def mimalloc_link_flags(lang: Language) -> tuple[str, ...]:
    """Allocator LINK arguments for ``lang`` on this host, or ``()`` (probe-gated: an unresolvable ``-lmimalloc``
    would fail every build)."""
    block = compiler_for_lang(load_compilers(), lang).block
    return mimalloc_link_for_block(block)


def stdpar_link_flags(lang: Language) -> tuple[str, ...]:
    """Extra LINK arguments a source using ``<execution>`` policies needs on this host, appended to every C++ link.

    ``()`` unless the block's ``stdpar_link_ref`` backend really is this toolchain's; without the backend the
    policies degrade to serial, never a link error."""
    block = compiler_for_lang(load_compilers(), lang).block
    return stdpar_link_for_block(block)


#: Tokens kept from ``pkg-config --cflags``: include paths ONLY (openblas.pc emits ``-fopenmp``, and parallelism
#: is the matrix's decision).
LIBRARY_COMPILE_PREFIXES = ("-I",)
#: Tokens kept from ``pkg-config --libs``: a search path and a library name, nothing else.
LIBRARY_LINK_PREFIXES = ("-L", "-l")

#: What ``-x`` to hand the block's compiler when trial-linking a library (nvcc takes ``cu``, not ``c``).
PROBE_INPUT_LANG: dict[Language, str] = {Language.CPP: "c++", Language.HIP: "c++", Language.CUDA: "cu"}


#: Where the GPU math libraries are already described (soname + header): the discovery table.
@functools.lru_cache(maxsize=None, typed=True)
def toolset_link_tokens(dotted: str) -> tuple[str, ...]:
    """``-l`` tokens for a ``<section>.<name>`` entry of ``toolset.yaml`` from its soname (header-only: ``()``)."""
    section, unused_dot, name = dotted.partition(".")
    entry = discover_tools.toolset().get(section, {}).get(name)
    if entry is None:
        return ()
    return tuple(f"-l{re.sub(r'^lib|[.]so$', '', s)}" for s in entry.soname)


class LibraryEntry(pydantic.BaseModel):
    """One requestable library of ``libraries.yaml``: what the agent is told, the languages that may link it, and how
    it resolves (``pkg``: all modules; ``toolset``; ``link``; or ``header_only``), plus its MPI wrappers, extra
    includes and the OpenMP runtime it runs on alone."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    summary: str
    langs: tuple[Language, ...]
    headers: tuple[str, ...] = ()
    header_only: pydantic.StrictBool = False
    pkg: discover_tools.NameList = ()
    toolset: str = ""
    link: tuple[str, ...] = ()
    include: tuple[str, ...] = ()
    mpi_wrapper: tuple[str, ...] = ()
    openmp: str | dict[str, str] = ""


#: ``libraries.yaml``'s schema: library name -> its entry.
LIBRARIES_ADAPTER: pydantic.TypeAdapter[dict[str, LibraryEntry]] = pydantic.TypeAdapter(dict[str, LibraryEntry])


@functools.lru_cache(maxsize=None, typed=True)
def load_libraries() -> dict[str, LibraryEntry]:
    """Parse ``libraries.yaml`` into ``{library_name: entry}``. Memoized like the compiler table."""
    return yaml_file.load(LIBRARIES_YAML, LIBRARIES_ADAPTER)


@functools.lru_cache(maxsize=None, typed=True)
def library_tokens(name: str, lang: Language, context: str = "") -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(compile_tokens, link_tokens)`` for one requestable library, or ``((), ())`` when this host cannot build
    against it (then it is not on offer, never an agent build failure).

    ``context``'s view is searched first. pkg-config answers are filtered to include and link tokens, and an rpath is
    derived for each ``-L`` (never accepted from a submission: ``-Wl,`` would be an arbitrary linker channel)."""
    # Compiled deliveries only: python's own import system is its library mechanism.
    if lang not in LANG_EXT:
        return (), ()
    # An IR answer links what its source language links (its calls are C calls).
    lang = IR_SOURCE_LANG.get(lang, lang)
    entry = load_libraries().get(name)
    if entry is None or lang not in entry.langs:
        return (), ()
    if entry.header_only:
        # Header-only: just the -I (eigen's headers sit under /usr/include/eigen3); none on the default path.
        cflags = pkg_config_answer(entry.pkg, "--cflags", context)
        include = tuple(f"-I{d}" for d in entry.include)
        if cflags is None:
            return include, ()
        return tuple(t for t in cflags if t.startswith(LIBRARY_COMPILE_PREFIXES)) + include, ()
    wrapped = mpich_wrapper_flags(entry.mpi_wrapper)
    if wrapped[1]:
        # An MPI, asked the way CMake's FindMPI asks: interrogate the wrapper's ``-show`` line.
        compile_tokens, link_tokens = tuple(wrapped[0]), tuple(wrapped[1]) + rpath_tokens(wrapped[1])
    elif entry.toolset:
        # Toolkit-resident (CUDA, ROCm): its own compiler searches the toolkit, so a bare -l is the whole answer.
        compile_tokens = ()
        link_tokens = toolset_link_tokens(entry.toolset)
        if not link_tokens:
            return (), ()
    else:
        cflags = pkg_config_answer(entry.pkg, "--cflags", context)
        libs = pkg_config_answer(entry.pkg, "--libs", context)
        if libs is None or cflags is None:
            # No .pc file: a library in the image's own prefix is on the default search path; the trial link decides.
            if not entry.link:
                return (), ()
            compile_tokens, link_tokens = (), entry.link
            view_lib = context_view_lib(entry, context)
            if view_lib:  # the context's own variant: -L and rpath
                link_tokens = (f"-L{view_lib}", *link_tokens)
                link_tokens += rpath_tokens(link_tokens)
        else:
            compile_tokens = tuple(t for t in cflags if t.startswith(LIBRARY_COMPILE_PREFIXES))
            link_tokens = tuple(t for t in libs if t.startswith(LIBRARY_LINK_PREFIXES))
            if not link_tokens:
                return (), ()
            link_tokens += rpath_tokens(link_tokens)
    if not library_links(lang, link_tokens):
        return (), ()
    return compile_tokens, link_tokens


def rpath_tokens(link_tokens: Sequence[str]) -> tuple[str, ...]:
    """One ``-Wl,-rpath,<dir>`` per ``-L<dir>`` (none is on the loader path; a missing one fails only at run time)."""
    return tuple(f"-Wl,-rpath,{t[2:]}" for t in link_tokens if t.startswith("-L") and t[2:])


@functools.lru_cache(maxsize=None, typed=True)
def pkg_config_answer(pkgs: tuple[str, ...], what: str, context: str = "") -> tuple[str, ...] | None:
    """``pkg-config <what> <pkgs...>`` in ONE invocation (a missing module fails the whole answer), or None;
    ``context``'s view leads ``PKG_CONFIG_PATH``."""
    if not pkgs:
        return None
    env = None
    if context:
        # PKG_CONFIG_PATH alone: pkgconf would drop a -L/-I naming a LIBRARY_PATH/CPATH entry.
        env = dict(os.environ)
        env.pop("LIBRARY_PATH", None)
        env.pop("CPATH", None)
        search = omp_context.context_build_env(context).get("PKG_CONFIG_PATH")
        if search is not None:
            env["PKG_CONFIG_PATH"] = search
    try:
        r = subprocess.run(
            ["pkg-config", what, *pkgs],
            capture_output=True,
            text=True,
            timeout=STDPAR_PROBE_TIMEOUT_S,
            env=env,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return tuple(shlex.split(r.stdout))


@functools.lru_cache(maxsize=None, typed=True)
def library_links(lang: Language, link_tokens: tuple[str, ...]) -> bool:
    """Does ``lang``'s compiler actually resolve ``link_tokens`` here? Asked by LINKING (a ``.pc`` may outlive its
    ``.so``); unlike :func:`library_linkable`, it sees pkg-config prefixes."""
    block = compiler_for_lang(load_compilers(), lang).block
    exe = resolve_compiler(block.cc) or block.cc
    # Spelled as the build spells them: nvcc refuses the ``-Wl,-rpath`` a pkg-config library carries.
    argv = [exe, "-x", PROBE_INPUT_LANG.get(lang, "c"), "-", "-o", os.devnull, *linker_flags(block, link_tokens)]
    return probe_succeeds(argv, "int main(void){return 0;}\n")


@functools.lru_cache(maxsize=None, typed=True)
def library_compiles(lang: Language, compile_tokens: tuple[str, ...], header: str) -> bool:
    """Does ``header`` resolve for ``lang`` with these tokens? Asked by preprocessing (``-E``): the header-only
    counterpart of :func:`library_links`."""
    block = compiler_for_lang(load_compilers(), lang).block
    exe = resolve_compiler(block.cc) or block.cc
    try:
        r = subprocess.run(
            [exe, "-x", PROBE_INPUT_LANG.get(lang, "c"), "-E", "-", *compile_tokens],
            input=f"#include <{header}>\n",
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=STDPAR_PROBE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


def context_view_lib(entry: LibraryEntry, context: str) -> str:
    """The context view's library directory holding every ``-l`` library of a pkg-config-less ``entry``, or ``""``."""
    view = omp_context.context_view(context) if context else None
    if view is None:
        return ""
    wanted = [token[2:] for token in entry.link if token.startswith("-l")]
    for libdir in (view / "lib", view / "lib64"):
        if wanted and all(any(libdir.glob(f"lib{name}.so*")) for name in wanted):
            return str(libdir)
    return ""


#: Optimization-report flags per toolchain FAMILY (the ONE table); keyed by the DRIVER's family, not the block.
REPORT_REFS: Mapping[str, str] = types.MappingProxyType(
    {
        "gcc": "GCC_OPT_REPORT",
        "llvm": "CLANG_OPT_REPORT",
        "nvhpc": "NVHPC_OPT_REPORT",
    }
)

#: Device drivers outside :data:`COMPILER_FAMILIES`, by the family whose report flags they take (nvcc has none).
DEVICE_DRIVER_FAMILY: Mapping[str, str] = types.MappingProxyType({"hipcc": "llvm"})


def block_family(block: CompilerBlock) -> str:
    """The toolchain family of a ``compilers.yaml`` block, a pin-only one included, or ``""`` (nvcc, the MPI
    wrappers)."""
    spack = block.install.spack
    for family, name in (*COMPILER_FAMILIES.items(), *PIN_ONLY_FAMILIES.items()):
        if name == spack:
            return family
    return DEVICE_DRIVER_FAMILY.get(block.cc, "")


def block_omp_context(block: CompilerBlock) -> str:
    """The OpenMP context of a ``compilers.yaml`` block: its driver's family's, else the default."""
    family = block_family(block)
    return omp_context.context_for_family(family) if family else omp_context.DEFAULT_CONTEXT


#: Drivers whose report says more than their family's.
DRIVER_REPORT_REFS: Mapping[str, str] = types.MappingProxyType({"hipcc": "HIP_OPT_REPORT"})

#: Report family -> the flags that switch its vectorizer cost model off (``perf_reports.vect_cost_model``).
VECT_UNLIMITED_REFS: Mapping[str, str] = types.MappingProxyType(
    {"gcc": "GCC_VECT_UNLIMITED", "llvm": "CLANG_VECT_UNLIMITED"}
)


def vect_cost_model() -> VectCostModel:
    """``perf_reports.vect_cost_model``, read on every call."""
    return config.current().perf_reports.vect_cost_model


@functools.lru_cache(maxsize=None, typed=True)
def base_report_flags(family: str, driver: str = "") -> str:
    """The report flags of ``driver`` (:data:`DRIVER_REPORT_REFS`), else of its ``family`` (:data:`REPORT_REFS`), which
    only narrate the build; ``""`` for a family with no report channel."""
    ref = DRIVER_REPORT_REFS.get(driver) or REPORT_REFS.get(family)
    if ref is None:
        return ""
    if not modules.defines(flags, ref):
        raise KeyError(f"the report flags {ref!r} of {driver or family!r} are not a constant in hpcagent_bench.flags")
    return flag_constant(ref)


def family_report_flags(family: str, driver: str = "") -> str:
    """:func:`base_report_flags` for the ``--opt-reports`` compile: plus the family's cost-model switch under
    ``perf_reports.vect_cost_model`` ``unlimited`` (not cached: config may change per run)."""
    report = base_report_flags(family, driver)
    unlimited = VECT_UNLIMITED_REFS.get(family) if report and vect_cost_model() is VectCostModel.UNLIMITED else None
    return f"{report} {flag_constant(unlimited)}" if unlimited else report


def report_flags(lang: Language, *, compiler: str | None = None) -> str:
    """The optimization-report flags for ``lang`` (or a ``compiler`` block); ``""`` for a compiler with no report
    channel."""
    block = resolved_compiler_for(lang, compiler).block
    return family_report_flags(block_family(block), block.cc)


def mpi_wrapper_flags(wrapper_cc: str) -> tuple[list[str], list[str]]:
    """The ``([-I...], [-L.../-l...])`` flags an MPI wrapper injects, from its ``-show`` line, for a GPU compiler
    building the MPI driver; only search/library tokens are kept. ``([], [])`` when the wrapper is missing."""
    exe = shutil.which(wrapper_cc)
    if exe is None:
        return [], []
    try:
        proc = subprocess.run([exe, "-show"], capture_output=True, text=True, timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        return [], []
    if proc.returncode != 0:
        return [], []
    toks = shlex.split(proc.stdout)
    include = [t for t in toks if t.startswith("-I")]
    # Keep only -L/-l: the wrapper's hardening -Wl defaults are not MPI-specific and nvcc rejects a raw -Wl.
    link = [t for t in toks if t.startswith(("-L", "-l"))]
    return include, link


#: A library file only MPICH installs (tells it from Open MPI / Intel MPI).
MPICH_MARKER = "libmpich.so"


def mpich_wrapper_flags(wrappers: Sequence[str]) -> tuple[list[str], list[str]]:
    """:func:`mpi_wrapper_flags` of the first MPICH wrapper in ``wrappers``, its MPICH ``-L`` first; ``([], [])``."""
    for wrapper in wrappers:
        include, link = mpi_wrapper_flags(wrapper)
        mpich = [t for t in link if t.startswith("-L") and pathlib.Path(t[2:], MPICH_MARKER).exists()]
        if mpich:
            return include, mpich[:1] + [t for t in link if t != mpich[0]]
    return [], []


#: Position-independent code for the sharded kernel library; nvcc forwards host flags explicitly.
PIC_FLAG = "-fPIC"
PIC_FLAG_CUDA = "-Xcompiler=-fPIC"


def linker_flags(block: CompilerBlock, flags: Sequence[str]) -> list[str]:
    """``flags`` as ``block``'s link driver takes them: nvcc refuses ``-Wl,a,b`` as an unknown option and passes
    ``-Xlinker=a,b`` (split at the commas, as gcc splits ``-Wl``) to the host linker."""
    return [f"-Xlinker={flag[4:]}" if block.cuda and flag.startswith("-Wl,") else flag for flag in flags]


def new_dtags_flag(block: CompilerBlock) -> str:
    """The link flag writing every rpath as DT_RUNPATH: a DT_RPATH is searched BEFORE ``LD_LIBRARY_PATH``, so the
    build's OpenMP runtime would load beside the OpenMP context's (two runtimes, one pinned to a single core)."""
    return "-Xlinker=--enable-new-dtags" if block.cuda else "-Wl,--enable-new-dtags"

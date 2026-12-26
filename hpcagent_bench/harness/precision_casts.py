# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""The harness's own conversions for a single-node request (``cast`` and layout operations), before every call and
back after it, outside the score. The kernels are relayout's, run as OpenMP loops from a per-context host library,
through cupy on a device grade, and inlined by the MPI driver.
"""

import ctypes
import functools
import hashlib
import math
import os
import pathlib
import shutil
import subprocess
import tempfile
import types
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from relayout.convert import Conversion, Group, device_source, host_source
from relayout.layout import IndexMap

from hpcagent_bench import languages, languages_build, osinfo
from hpcagent_bench.cache_files import replacing
from hpcagent_bench.categories import Language
from hpcagent_bench.dtypes import is_storage_only
from hpcagent_bench.flags import Mode
from hpcagent_bench.harness import disk_cache
from hpcagent_bench.openmp import context as omp_context
from hpcagent_bench.precision import Precision, numpy_dtype

__all__ = [
    "CAST_DTYPES",
    "CastPlan",
    "HostCasts",
    "Regroup",
    "device_cast",
    "device_regroup",
    "device_relayout",
    "extent_names",
    "host_library",
    "layout_cells",
    "layout_conversion",
    "named_extents",
    "storage_view_dtype",
    "symbol",
]

#: Every element type a cast reads or writes: the :class:`~hpcagent_bench.precision.Precision` realizations.
CAST_DTYPES = tuple(np.dtype(numpy_dtype(precision)).name for precision in Precision)
#: OpenMP context -> the toolchain family whose C compiler builds the host casts in it (a requestable one: a pin-only
#: family shares its context with one).
CONTEXT_FAMILY = {omp_context.context_for_family(family): family for family in languages.COMPILER_FAMILIES}
#: A flat buffer of ``n`` elements: a cast changes no layout.
FLAT = IndexMap.identity(["n"])
#: Device launch shape: grid-stride loops, so the grid only bounds the parallelism.
DEVICE_BLOCK, DEVICE_GRID_LIMIT = 256, 4096
#: Wall-clock cap on one host-cast compiler invocation.
BUILD_TIMEOUT_S = 900


class DeviceArray(Protocol):
    """A C-contiguous device buffer (a cupy array) as a kernel argument."""

    @property
    def size(self) -> int: ...


@dataclass(frozen=True, slots=True)
class CastPlan:
    """The conversions one grade's calls run: per-array target dtypes, per-array layouts over the logical extents,
    the host library (empty on a device grade), and the arrays a device grade hands over on the host (``place``)."""

    targets: tuple[tuple[str, str], ...]
    host_library: str = ""
    layouts: tuple[tuple[str, IndexMap], ...] = ()
    regroups: tuple["Regroup", ...] = ()
    host_arrays: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class Regroup:
    """One single-node ``zip`` or ``unzip`` around a C-ABI call; ``zipped`` means the kernel takes the whole."""

    group: Group
    zipped: bool
    whole_dtype: np.dtype
    part_dtypes: tuple[str, ...]

    @property
    def parts(self) -> tuple[str, ...]:
        return tuple(member.name for member in self.group.parts)

    @property
    def problem(self) -> tuple[str, ...]:
        """The arrays the problem holds: the parts of a zip, the whole of an unzip."""
        return self.parts if self.zipped else (self.group.name,)

    @property
    def kernel(self) -> tuple[str, ...]:
        """The pointers the kernel takes in their place, in order."""
        return (self.group.name,) if self.zipped else self.parts

    @property
    def kernel_dtypes(self) -> tuple[np.dtype, ...]:
        """The element types of :attr:`kernel`'s pointers, in order."""
        return (self.whole_dtype,) if self.zipped else tuple(np.dtype(dtype) for dtype in self.part_dtypes)

    @property
    def struct(self) -> str:
        """The C struct a zip's pointer names; "" for a builtin element type (a complex whole is one)."""
        return self.group.struct if self.zipped and self.whole_dtype.fields is not None else ""

    def part_shape(self, problem_shape: tuple[int, ...]) -> tuple[int, ...]:
        """The parts' logical shape from a problem array's (a part's for a zip, the whole's for an unzip)."""
        if self.zipped or self.group.dim is None:
            return problem_shape
        return problem_shape[: self.group.dim] + problem_shape[self.group.dim + 1 :]


def extent_names(ndim: int) -> list[str]:
    """The names a layout's logical extents take, its kernels' ``int64_t`` arguments: ``d0``, ``d1``, ..."""
    return [f"d{k}" for k in range(ndim)]


def named_extents(shape: Sequence[int]) -> dict[str, int]:
    """The extents of a logical ``shape`` by the names its layouts and kernels read (:func:`extent_names`)."""
    return dict(zip(extent_names(len(shape)), shape, strict=True))


def layout_cells(layout: IndexMap, shape: Sequence[int]) -> int:
    """The cells of the buffer ``layout`` packs an array of logical ``shape`` into."""
    return layout.size(named_extents(shape))


def layout_conversion(name: str, layout: IndexMap, logical: str, stored: str) -> Conversion:
    """The kernel pair moving array ``name`` between its logical buffer and its ``layout``-laid-out one."""
    return Conversion(f"array_{name}_{logical}_{stored}", layout, logical, stored)


def conversion(src: str, dst: str) -> Conversion:
    """The conversion kernel pair serving both ``src`` -> ``dst`` and back: named by the ordered pair."""
    low, high = sorted((src, dst))
    return Conversion(f"{low}_{high}", FLAT, low, high)


def symbol(src: str, dst: str) -> str:
    """The C symbol of the ``src`` -> ``dst`` cast, ``(const void *src, void *dst, int64_t n)``."""
    return f"relayout_{'in' if src < dst else 'out'}_{conversion(src, dst).name}"


def pairs(dtypes: Iterable[str]) -> list[Conversion]:
    """The conversion of every unordered pair of ``dtypes``."""
    ordered = sorted(set(dtypes))
    return [conversion(a, b) for k, a in enumerate(ordered) for b in ordered[k + 1 :]]


@functools.lru_cache(maxsize=16, typed=True)
def built_library(context: str, layouts: tuple[Conversion, ...] = (), groups: tuple[Group, ...] = ()) -> pathlib.Path:
    """The host library of OpenMP ``context`` with one request's kernels; built once per source, context and CPU
    model (``-march=native``: the store is shared by nodes of different CPUs)."""
    source = host_source([*pairs(CAST_DTYPES), *layouts], groups=groups)
    digest = hashlib.sha256(f"{context}\0{osinfo.cpu_model()}\0{source}".encode()).hexdigest()[:16]
    cached = disk_cache.root() / "precision_casts" / f"hb_casts_{context or 'default'}_{digest}.so"
    if cached.is_file():
        return cached
    family = CONTEXT_FAMILY.get(context or omp_context.DEFAULT_CONTEXT, "gcc")
    compiler = languages.compiler_for_family(Language.C, family)
    cached.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hb_casts_") as work:
        src = pathlib.Path(work, "hb_casts.c")
        src.write_text(source, encoding="utf-8")
        out = pathlib.Path(work, cached.name)
        env = {**os.environ, **omp_context.context_build_env(context)}
        for argv in languages_build.build_shared_lib_commands(
            Language.C, src, out, mode=Mode.MULTI_CORE, compiler=compiler
        ):
            done = subprocess.run(argv, capture_output=True, env=env, cwd=work, timeout=BUILD_TIMEOUT_S, check=False)
            if done.returncode != 0:
                tail = done.stderr.decode("utf-8", "replace")[-2000:]
                raise RuntimeError(f"building {out.name} failed ({done.returncode}): {' '.join(argv)}\n{tail}")
        publish(out, cached)
    return cached


def publish(source: pathlib.Path, target: pathlib.Path) -> None:
    """Copy ``source`` to ``target`` through a staged file and a rename (atomic for concurrent loaders)."""
    with replacing(target) as tmp:
        shutil.copy2(source, tmp)


def host_library(
    context: str, beside: pathlib.Path, layouts: tuple[Conversion, ...] = (), groups: tuple[Group, ...] = ()
) -> pathlib.Path:
    """The host library of ``context``, copied next to ``beside`` so the sealed child can load it."""
    built = built_library(context, layouts, groups)
    target = beside.parent / built.name
    if not target.is_file():
        publish(built, target)
    return target


class HostCasts:
    """The host cast library loaded in the grading child; :meth:`convert` converts one array."""

    __slots__ = ("lib",)

    def __init__(self, library: str) -> None:
        self.lib = ctypes.CDLL(library)

    def convert(self, src: np.ndarray, dst: np.ndarray, src_dtype: str, dst_dtype: str) -> None:
        """``dst[...] = src`` converted; the loop walks raw pointers, so both must be C-contiguous and of one size."""
        if not (src.flags.c_contiguous and dst.flags.c_contiguous) or src.size != dst.size:
            raise ValueError(f"a {src_dtype} -> {dst_dtype} cast needs two C-contiguous buffers of one size")
        fn = self.lib[symbol(src_dtype, dst_dtype)]
        fn.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)
        fn.restype = None
        fn(src.ctypes.data, dst.ctypes.data, src.size)

    def regroup(
        self, regroup: Regroup, whole: np.ndarray, parts: list[np.ndarray], to_whole: bool, shape: tuple[int, ...]
    ) -> None:
        """Fill ``whole`` from ``parts`` (``to_whole``) or the reverse; ``shape`` is the parts' logical shape."""
        if not all(buffer.flags.c_contiguous for buffer in (whole, *parts)):
            raise ValueError(f"{regroup.group.name}: a zip / unzip needs C-contiguous buffers")
        pointers = [part.ctypes.data for part in parts]
        pointers = [*pointers, whole.ctypes.data] if to_whole else [whole.ctypes.data, *pointers]
        extents = named_extents(shape)
        fn = self.lib[f"relayout_{'zip' if to_whole else 'unzip'}_{regroup.group.name}"]
        symbols = regroup.group.symbols()
        fn.argtypes = (*(ctypes.c_void_p,) * len(pointers), *(ctypes.c_int64,) * len(symbols))
        fn.restype = None
        fn(*pointers, *(extents[symbol] for symbol in symbols))

    def relayout(
        self, src: np.ndarray, dst: np.ndarray, conversion: Conversion, inward: bool, shape: tuple[int, ...]
    ) -> None:
        """``dst`` = ``src`` through ``conversion`` (into the layout when ``inward``)."""
        logical, stored = (src, dst) if inward else (dst, src)
        if (
            not (src.flags.c_contiguous and dst.flags.c_contiguous)
            or logical.size != math.prod(shape)
            or stored.size != layout_cells(conversion.layout, shape)
        ):
            raise ValueError(
                f"{conversion.name}: a layout conversion needs C-contiguous buffers of the logical and laid-out sizes"
            )
        extents, symbols = named_extents(shape), conversion.symbols()
        fn = self.lib[f"relayout_{'in' if inward else 'out'}_{conversion.name}"]
        fn.argtypes = (ctypes.c_void_p, ctypes.c_void_p, *(ctypes.c_int64,) * len(symbols))
        fn.restype = None
        fn(src.ctypes.data, dst.ctypes.data, *(extents[symbol] for symbol in symbols))


def storage_view_dtype(dtype: str) -> np.dtype:
    """The dtype a device buffer of ``dtype`` is held in (cupy has no bf16/fp8: their bits as unsigned ints)."""
    if is_storage_only(dtype):
        return np.dtype(f"uint{8 * np.dtype(dtype).itemsize}")
    return np.dtype(dtype)


@functools.lru_cache(maxsize=64, typed=True)
def device_functions(cp: types.ModuleType, entry: Conversion | Group) -> Callable[[str], Callable[..., None]]:
    """The kernel lookup of ``entry``'s device module, compiled once per process for both directions."""
    source = device_source([entry]) if isinstance(entry, Conversion) else device_source([], groups=[entry])
    return cp.RawModule(code=source).get_function


def device_launch(
    kernel: Callable[..., None], cells: int, buffers: Sequence[DeviceArray], extents: Iterable[int]
) -> None:
    """Launch ``kernel`` over ``cells`` grid-stride iterations."""
    grid = max(1, min(DEVICE_GRID_LIMIT, -(-cells // DEVICE_BLOCK)))
    kernel((grid,), (DEVICE_BLOCK,), (*buffers, *(np.int64(extent) for extent in extents)))


def device_relayout(
    cp: types.ModuleType,
    src: DeviceArray,
    dst: DeviceArray,
    conversion: Conversion,
    inward: bool,
    shape: tuple[int, ...],
) -> None:
    """``dst`` = ``src`` through ``conversion`` (into the layout when ``inward``)."""
    extents = named_extents(shape)
    kernel = device_functions(cp, conversion)(f"relayout_{'in' if inward else 'out'}_{conversion.name}")
    cells = layout_cells(conversion.layout, shape)
    device_launch(kernel, cells, (src, dst), (extents[symbol] for symbol in conversion.symbols()))


def device_regroup(
    cp: types.ModuleType,
    regroup: Regroup,
    whole: DeviceArray,
    parts: list[DeviceArray],
    to_whole: bool,
    shape: tuple[int, ...],
) -> None:
    """Fill ``whole`` from ``parts`` (``to_whole``) or the reverse; ``shape`` is the parts' logical shape."""
    group, extents = regroup.group, named_extents(shape)
    kernel = device_functions(cp, group)(f"relayout_{'zip' if to_whole else 'unzip'}_{group.name}")
    buffers = (*parts, whole) if to_whole else (whole, *parts)
    device_launch(kernel, math.prod(shape), buffers, (extents[symbol] for symbol in group.symbols()))


def device_cast(cp: types.ModuleType, src: DeviceArray, dst: DeviceArray, src_dtype: str, dst_dtype: str) -> None:
    """``dst[...] = src`` converted on the device (logical dtypes; both buffers C-contiguous cupy arrays)."""
    kernel = device_functions(cp, conversion(src_dtype, dst_dtype))(symbol(src_dtype, dst_dtype))
    device_launch(kernel, int(src.size), (src, dst), (int(src.size),))

# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared TVM build/tune plumbing (target construction, the tune_tir/compile_tir/tvm.compile autotuning
pipeline, a shape-keyed compile cache, output allocation) so a per-kernel file is just TIR + entry point."""

import os
import pathlib
import tempfile
from collections.abc import Callable

import numpy as np
import tvm
from tvm.s_tir import SBlock, Schedule
from tvm.s_tir.meta_schedule import tune_tir
from tvm.s_tir.meta_schedule.tir_integration import compile_tir

from hpcagent_bench import phase_clock
from hpcagent_bench.frameworks.tvm_framework import metaschedule_trials, tvm_device

__all__ = [
    "DEFAULT_MAX_THREADS",
    "REGISTERS_PER_BLOCK",
    "TvmKernel",
    "active_kernel",
    "active_target_device",
    "cpu_target",
    "default_compile",
    "default_gpu_schedule",
    "empty",
    "gpu_target",
    "tune_compile",
    "tvm_backend",
]

# Active TVM backend ("cpu"/"gpu"), set by the running framework; a unified <kernel>_tvm.py
# builds both a CPU and GPU TvmKernel and picks the matching one via active_kernel().
tvm_backend: str = "cpu"

#: Threads per block :func:`default_gpu_schedule` splits off when the caller gives none.
DEFAULT_MAX_THREADS: int = 256

#: Registers per block a cuda target is told it may use (the architecture-wide ceiling the tuner needs stated).
REGISTERS_PER_BLOCK: int = 65536


def active_kernel(cpu_kernel: "TvmKernel", gpu_kernel: "TvmKernel") -> "TvmKernel":
    """Return the :class:`TvmKernel` matching the active :data:`tvm_backend` (GPU build is lazy)."""
    return gpu_kernel if tvm_backend == "gpu" else cpu_kernel


def active_target_device() -> tuple[Callable[[], "tvm.target.Target"], "tvm.runtime.Device"]:
    """Return ``(target_fn, device)`` for the active backend, for kernels that pass a target/device
    into a host driver instead of holding a module-level :class:`TvmKernel`."""
    return (gpu_target, tvm_device(True)) if tvm_backend == "gpu" else (cpu_target, tvm_device(False))


def cpu_target() -> "tvm.target.Target":
    """llvm target sized to the physical core count."""
    import psutil

    return tvm.target.Target({"kind": "llvm", "num-cores": psutil.cpu_count(logical=False) or 1})


def gpu_target() -> "tvm.target.Target":
    """cuda target with the device attrs meta_schedule's tuning rules require (queries the live
    device for warp size/shared-mem/registers); raises if no GPU is present."""
    dev = tvm_device(True)
    return tvm.target.Target(
        {
            "kind": "cuda",
            "max_threads_per_block": dev.max_threads_per_block,
            "thread_warp_size": dev.warp_size,
            "max_shared_memory_per_block": dev.max_shared_memory_per_block,
            "registers_per_block": REGISTERS_PER_BLOCK,
        }
    )


def tune_compile(
    prim_func: "tvm.tirx.PrimFunc", target: "tvm.target.Target", name: str, key: str
) -> "tvm.runtime.Executable":
    """Autotune ``prim_func`` under meta_schedule and return an Executable (``key`` discriminates
    presets into separate work dirs). ``HPCAGENT_BENCH_TVM_NOTUNE`` skips tuning for a fast, numerically
    identical default-schedule compile -- the right mode for correctness verification."""
    if os.environ.get("HPCAGENT_BENCH_TVM_NOTUNE"):
        return default_compile(prim_func, target)
    work_root = os.environ.get(
        "HPCAGENT_BENCH_TVM_WORK_DIR", str(pathlib.Path(tempfile.gettempdir(), "hpcagent_bench_tvm_ms"))
    )
    work_dir = str(pathlib.Path(work_root, f"{name}_{key}"))
    pathlib.Path(work_dir).mkdir(parents=True, exist_ok=True)
    with phase_clock.phase(phase_clock.Phase.TUNE):  # the search, its trial compiles included
        db = tune_tir(prim_func, target=target, work_dir=work_dir, max_trials_global=metaschedule_trials())
        sch = compile_tir(db, prim_func, target)
    if sch is None:
        raise RuntimeError(
            f"{name}_{key}: meta_schedule found no schedule in {work_dir} (set HPCAGENT_BENCH_TVM_NOTUNE to compile the default schedule)"
        )
    with phase_clock.phase(phase_clock.Phase.COMPILE):
        return tvm.compile(sch.mod, target=target)


def default_gpu_schedule(prim_func: "tvm.tirx.PrimFunc", max_threads: int = DEFAULT_MAX_THREADS) -> Schedule:
    """A minimal generic GPU schedule: fuse each block's spatial loops, split off ``max_threads``,
    and bind to blockIdx.x/threadIdx.x (reductions stay sequential); enough thread environment for
    tvm.compile when meta_schedule is unavailable or declines to schedule it."""
    sch = Schedule(prim_func)
    try:
        blocks = sch.get_child_blocks(sch.get_sblock("root"))
    except Exception as e:
        # No standard "root" block (e.g. a hand-written sequential TVMScript kernel): nothing to auto-bind.
        raise NotImplementedError(
            "default_gpu_schedule: kernel has no auto-bindable spatial "
            "structure (sequential/non-te kernel); unsupported on GPU"
        ) from e
    for blk in blocks:
        block = sch.get(blk)
        if not isinstance(block, SBlock):
            raise TypeError(f"schedule block {blk} resolved to {type(block).__name__}, not an SBlock")
        ivs = block.iter_vars
        loops = sch.get_loops(blk)
        spatial = [lp for lp, iv in zip(loops, ivs, strict=False) if int(iv.iter_type) == 0]
        if not spatial:
            continue
        fused = sch.fuse(*spatial) if len(spatial) > 1 else spatial[0]  # pyright: ignore[reportArgumentType]  # tvm stubs type each variadic loop as a list
        outer, inner = sch.split(fused, factors=[None, max_threads])
        sch.bind(outer, "blockIdx.x")
        sch.bind(inner, "threadIdx.x")
    return sch


def default_compile(prim_func: "tvm.tirx.PrimFunc", target: "tvm.target.Target") -> "tvm.runtime.Executable":
    """Plain default-schedule compile, no meta_schedule; ``cuda`` gets the minimal
    :func:`default_gpu_schedule` thread binding. Schedule-independent numerics, so this always verifies."""
    if "cuda" in str(target.kind):
        try:
            return tvm.compile(default_gpu_schedule(prim_func).mod, target=target)
        except Exception:  # noqa: BLE001 -- no spatial structure to bind; compile as-is
            # Can't auto-bind (no spatial structure); may already carry its own binding -- compile
            # as-is, and let a genuinely missing thread environment raise honestly.
            return tvm.compile(prim_func, target=target)
    return tvm.compile(prim_func, target=target)


def empty(shape: tuple[int, ...], dtype: np.dtype | str, device: "tvm.runtime.Device") -> "tvm.runtime.Tensor":
    """Allocate an uninitialised output ``tvm.runtime.Tensor`` on ``device``."""
    return tvm.runtime.tensor(np.empty(shape, dtype=str(dtype)), device=device)


class TvmKernel:
    """Shape-keyed compile cache around one TIR builder: ``build(*key)`` runs whenever the shape
    changes and the result is tuned + compiled once and reused. Instantiated at module scope by every
    ``*_tvm*.py`` file; the GPU file reuses the same ``build`` as the CPU file for identical numerics."""

    __slots__ = ("_exe", "_key", "build", "device_fn", "name", "target_fn")

    def __init__(
        self,
        name: str,
        build: Callable[..., "tvm.tirx.PrimFunc"],
        target_fn: Callable[[], "tvm.target.Target"],
        device_fn: Callable[[], "tvm.runtime.Device"],
    ) -> None:
        self.name = name
        self.build = build
        self.target_fn = target_fn
        self.device_fn = device_fn
        self._exe: tvm.runtime.Executable | None = None
        self._key: tuple[int | float | str, ...] | None = None

    def get(self, key: tuple[int | float | str, ...]) -> "tvm.runtime.Executable":
        """Return the compiled Executable for cache key ``key`` (a tuple)."""
        if self._key == key and self._exe is not None:
            return self._exe
        prim_func = self.build(*key)
        key_str = "_".join(str(k) for k in key)
        self._exe = tune_compile(prim_func, self.target_fn(), self.name, key_str)
        self._key = key
        return self._exe

    def out(self, shape: tuple[int, ...], dtype: np.dtype | str) -> "tvm.runtime.Tensor":
        """Allocate a fresh output tensor on this kernel's device."""
        return empty(shape, dtype, self.device_fn())

    @property
    def device(self) -> "tvm.runtime.Device":
        """The kernel's TVM device."""
        return self.device_fn()

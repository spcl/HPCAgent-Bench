# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""The Triton framework: a kernel's Triton implementation on torch CUDA tensors."""

import time
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from hpcagent_bench import phase_clock
from hpcagent_bench.frameworks import Benchmark, Framework
from hpcagent_bench.frameworks.framework import (
    AnyArray,
    KernelResult,
    OutputValue,
    SparseArray,
    TorchCudaEventTiming,
)
from hpcagent_bench.harness.kernelbench_adapter import from_torch, to_declared, to_torch

if TYPE_CHECKING:
    import torch
    import triton.language as tl

__all__ = [
    "AUTOTUNE_SUBSET_APPLIED",
    "TritonFramework",
    "dense_to_device",
    "tl_float",
]

tl_float: "tl.dtype | None" = None

AUTOTUNE_SUBSET_APPLIED = False


#: Seconds of every autotune sweep since :meth:`TritonFramework.tuning_seconds` last drained it.
AUTOTUNE_SECONDS: list[float] = []


def dense_to_device(torch_mod: ModuleType, arr: AnyArray, device: str) -> "torch.Tensor":
    """A dense input as a tensor on ``device`` (torch.from_numpy rejects ml_dtypes arrays)."""
    return to_torch(torch_mod, np.asarray(arr)).to(device)


def apply_autotune_subset_once() -> None:
    """Cap Triton autotune sweeps to OptimizeBudget, time them (:data:`AUTOTUNE_SECONDS`) and
    monkey-patch Autotuner before any kernel import."""
    global AUTOTUNE_SUBSET_APPLIED
    if AUTOTUNE_SUBSET_APPLIED:
        return
    from hpcagent_bench.optimize import SCALES, OptimizeBudget

    cap = OptimizeBudget.from_env().triton_config_cap()
    from triton.runtime.autotuner import Autotuner

    original_init = Autotuner.__init__
    original_run = Autotuner.run

    def patched(self: Autotuner, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401 -- forwarded to triton's untyped Autotuner.__init__
        if kwargs.get("configs"):
            kwargs["configs"] = list(kwargs["configs"])[:cap]
        elif len(args) >= 3 and args[2]:
            args = (*args[:2], list(args[2])[:cap], *args[3:])
        original_init(self, *args, **kwargs)

    def timed_run(self: Autotuner, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 -- forwarded to triton's untyped Autotuner.run
        # A call that adds a cache entry ran the sweep (its compiles included); a cached key costs nothing.
        known = len(self.cache)
        started = time.perf_counter()
        result = original_run(self, *args, **kwargs)
        if len(self.cache) > known:
            AUTOTUNE_SECONDS.append(time.perf_counter() - started)
        return result

    if cap < SCALES["full"][1]:  # 'full' budget -> run the whole sweep
        Autotuner.__init__ = patched
    Autotuner.run = timed_run
    AUTOTUNE_SUBSET_APPLIED = True


class TritonFramework(TorchCudaEventTiming, Framework):
    """Optimizing framework: the capped ``@triton.autotune`` sweep is the search."""

    __slots__ = ()

    is_optimizer = True
    build_phases = frozenset({*Framework.build_phases, phase_clock.Phase.TUNE})

    def implementations(self, bench: Benchmark) -> Sequence[tuple[Callable, str]]:
        """Cap the autotune sweep before the first ``*_triton.py`` import, then load as the base class."""
        apply_autotune_subset_once()
        return super().implementations(bench)

    def imports(self) -> dict[str, ModuleType]:
        """The modules the implementation is run with."""
        return {"torch": __import__("torch")}

    def tuning_seconds(self) -> float:
        """The autotune sweeps since the last ask (:data:`AUTOTUNE_SECONDS`), drained."""
        seconds = sum(AUTOTUNE_SECONDS)
        AUTOTUNE_SECONDS.clear()
        return seconds

    def copy_func(self) -> Callable:
        """The input copy: dense arrays to CUDA tensors (a sparse matrix goes through :meth:`sparse_input`)."""
        import torch

        torch.set_default_device("cuda")

        def inner(arr: AnyArray) -> "torch.Tensor":
            return dense_to_device(torch, arr, "cuda")

        return inner

    def sparse_input(self, matrix: SparseArray) -> AnyArray:
        """A sparse matrix as a CUDA ``torch.sparse_csr_tensor`` of its canonical CSR."""
        import scipy.sparse as sp
        import torch

        csr = sp.csr_matrix(matrix)
        # A torch tensor is the argument a Triton kernel takes for a sparse A: AnyArray names no torch type.
        return cast(
            "AnyArray",
            torch.sparse_csr_tensor(
                dense_to_device(torch, csr.indptr, "cuda"),
                dense_to_device(torch, csr.indices, "cuda"),
                dense_to_device(torch, csr.data, "cuda"),
                size=csr.shape,
            ),
        )

    def copy_back_output(self, value: OutputValue, declared: object = None) -> OutputValue:
        """A tensor output as host numpy in the oracle's element type (ml_dtypes float or rounded fp8)."""
        import torch

        if not isinstance(value, torch.Tensor):
            return super().copy_back_output(value, declared)
        if isinstance(declared, np.ndarray):
            return to_declared(torch, value, declared.dtype)
        return from_torch(torch, value)

    def post_call(self, result: KernelResult) -> KernelResult:
        """Sync the CUDA stream so the timed bracket captures the async kernel launch."""
        import torch

        torch.cuda.synchronize()
        return result

    # Native GPU timing (torch CUDA events) comes from the TorchCudaEventTiming mixin.

    def set_datatype(self, datatype: str | None) -> None:
        """Bind the Triton float type of ``datatype``'s precision."""
        super().set_datatype(datatype)
        global tl_float
        import triton.language as tl

        from hpcagent_bench.precision import Precision, precision_from_datatype

        prec = precision_from_datatype(datatype)
        tl_float = {
            Precision.FP64: tl.float64,
            Precision.FP32: tl.float32,
            Precision.FP16: tl.float16,
            Precision.BF16: tl.bfloat16,
            # dense_to_device hands an fp8 array over as a float32 tensor.
            Precision.FP8_E4M3: tl.float32,
            Precision.FP8_E5M2: tl.float32,
        }[prec]

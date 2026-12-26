# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What one emit is asked for (:class:`EmitRequest`) and the naming and precision steps every backend shares."""

import dataclasses
import pathlib

from hpcagent_bench.translators.numpyto_common.ir import COMPLEX_DTYPES, KernelIR, apply_precision
from hpcagent_bench.translators.numpyto_common.naming import entry_symbol, native_base, short_for

__all__ = ["EmitRequest", "native_names", "with_precision"]


@dataclasses.dataclass(frozen=True, slots=True)
class EmitRequest:
    """One kernel to emit: its ``<short>_numpy.py``, the output directory and the variant."""

    kernel: pathlib.Path
    out: pathlib.Path
    #: bench_info JSON of the kernel; the native targets need it, numba emits verbatim without it.
    bench_info: pathlib.Path | None = None
    #: Sparse configuration key; tags the emitted name. Dense kernels leave it None.
    config: str | None = None
    #: Floating precision override (``float32``, ...): remaps float/complex only; "" keeps the declared dtypes.
    precision: str = ""
    #: The OpenMP variant (``<base>_omp.*``) of a native target.
    parallel: bool = False
    #: numba only: ``@njit(fastmath=True)``.
    fastmath: bool = False
    #: C family only: also write the Pluto/PPCG scop inputs (a second parse and lowering without library calls).
    scop: bool = True


def with_precision(kir: KernelIR, precision: str) -> KernelIR:
    """``kir`` at ``precision`` (applied on the IR, so the emitted source is precision-monomorphic); without one, at
    the precision its signature declares (:func:`narrow_complex_locals`)."""
    return apply_precision(kir, precision) if precision else narrow_complex_locals(kir)


def narrow_complex_locals(kir: KernelIR) -> KernelIR:
    """``kir`` with complex64 temporaries when every complex array it is handed is complex64. The lowering types a
    complex temporary complex128, and numpy keeps complex64 through arithmetic, ``fft`` and ``linalg``: a library call
    would read one buffer of each width."""
    handed = {array.dtype for array in kir.arrays if array.dtype in COMPLEX_DTYPES}
    if handed == {"complex64"}:
        for name, dtype in kir.local_dtypes.items():
            if dtype == "complex128":
                kir.local_dtypes[name] = "complex64"
    return kir


def native_names(request: EmitRequest) -> tuple[str, str, str]:
    """``(short, base, symbol)`` of a native emit: ``<short>[_<sparse>]_<fptype>`` names the file and its lowercased
    form is the exported symbol, since Fortran folds case."""
    short = short_for(request.kernel)
    base = native_base(short, precision=request.precision, sparse=request.config)
    return short, base, entry_symbol(base)

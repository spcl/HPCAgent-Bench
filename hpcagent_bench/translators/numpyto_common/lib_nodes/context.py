# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What every registered expander is handed besides its target, call arguments and shape table."""

import ast
import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

__all__ = ["ExpandContext", "Expander"]


@dataclasses.dataclass(frozen=True, slots=True)
class ExpandContext:
    """The per-call state and library choices :meth:`LibNodeRewriter.expand` hands an expander.

    The tables are the rewriter's own dict objects, not copies: an expander registers its internal working
    buffers (shape and dtype) in ``local_dtypes`` and ``fresh_local_allocs`` so the emit declares them.

    ``keywords`` are the call's keyword arguments. ``library`` is the same "prefer a real library over a loop nest"
    signal :data:`BLAS_GEMM_MARKER` uses for matmul (``expand_fft``/``expand_ifft`` and ``library_nd`` for
    ``expand_fftn``/``expand_ifftn``, see FFT_LIBRARY_MARKER). ``blas_float`` is the float of the gemm a BLAS target
    renders (None: no BLAS), ``blas_complex`` whether that gemm also takes complex operands, ``extent_values`` the
    compile-time integer behind a shape token (a pinned knob), ``element_dtypes`` every array's element dtype (a scan
    picks its carry from its target's), ``opmath`` the kernel's arithmetic on narrow floats
    (:attr:`KernelIR.opmath`), ``sort_library`` whether the target renders SORT_LIBRARY_MARKER and
    ``lapack_library`` whether it renders the LAPACK solve marker.
    """

    keywords: list[ast.keyword]
    local_dtypes: dict[str, str]
    fresh_local_allocs: dict[str, tuple[str, ...]]
    dim_aliases: dict[str, str]
    library: bool
    library_nd: bool
    blas_float: str | None
    extent_values: dict[str, int]
    blas_complex: bool
    element_dtypes: dict[str, str]
    opmath: bool
    sort_library: bool
    lapack_library: bool
    #: Scratch-name counters of this translation unit, shared by every expander call of one rewriter (see
    #: :meth:`next_index`).
    counters: dict[str, int]

    def next_index(self, key: str) -> int:
        """The next number of the scratch-name family ``key`` (0, 1, ...). A fixed name would alias two buffers of
        different sizes; the counter lives on the rewriter, so the names do not depend on earlier translations."""
        index = self.counters.get(key, 0)
        self.counters[key] = index + 1
        return index


#: ``(target, call_args, shape_table, ctx) -> statements``. The target is a Name, or a Name or Subscript for the
#: expanders in ``SLICE_TARGET_EXPANDERS``.
type Expander = Callable[[Any, Sequence[ast.expr], dict[str, tuple[str, ...]], ExpandContext], list[ast.stmt]]

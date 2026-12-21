# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Python source + bench_info JSON -> :class:`KernelIR`; entry point :func:`parse_kernel`."""

import contextlib
import contextvars
import pathlib
from collections.abc import Callable, Iterator

from hpcagent_bench.translators.numpyto_common.frontend.axes import AxisReshapeToIndexing, FoldConstantSymbols
from hpcagent_bench.translators.numpyto_common.frontend.body_rewrites import (
    FoldSliceLocals,
    SubstituteParamAliases,
    bare_index_list,
    strip_framework_dtype_rebinding,
)
from hpcagent_bench.translators.numpyto_common.frontend.helper_params import widen_counting_scalar_params
from hpcagent_bench.translators.numpyto_common.frontend.initialize import (
    dtype_from_constructor,
    shape_from_constructor,
)
from hpcagent_bench.translators.numpyto_common.frontend.inlining import (
    INLINABLE_STMTS,
    collect_inlinable_helpers,
    fuse_guarded_returns,
    is_static_flag_test,
)
from hpcagent_bench.translators.numpyto_common.frontend.int_usage import names_used_as_int
from hpcagent_bench.translators.numpyto_common.frontend.kernel_ir import build_kernel_ir
from hpcagent_bench.translators.numpyto_common.frontend.manifest import (
    PinnedValue,
    collect_bool_preset_names,
    declared_dtypes,
    declared_shapes,
    field_nodes,
    parse_shape_expression,
    symbol_sign_from_bindings,
)
from hpcagent_bench.translators.numpyto_common.frontend.module_constants import (
    fold_default_args,
    inline_module_constants,
)
from hpcagent_bench.translators.numpyto_common.frontend.shape_arith import (
    collect_inlined_scalar_defs,
    fold_shape_expr,
    resolve_shape_attr_tokens,
    substitute_inlined_scalar_defs,
)
from hpcagent_bench.translators.numpyto_common.frontend.shapes import (
    apply_subscript_axes,
    local_array_def,
    resolve_shape_reads,
    shape_from_reduction,
)
from hpcagent_bench.translators.numpyto_common.frontend.sparse import PruneSparseDispatch
from hpcagent_bench.translators.numpyto_common.frontend.tuple_helpers import (
    folded_straight_line,
    return_expression,
    tuple_leaves,
)
from hpcagent_bench.translators.numpyto_common.ir import ArrayDesc, KernelIR

__all__ = [
    "HELPERS_KEPT_DISABLED",
    "INLINABLE_STMTS",
    "ArrayDesc",
    "AxisReshapeToIndexing",
    "FoldConstantSymbols",
    "FoldSliceLocals",
    "PinnedValue",
    "PruneSparseDispatch",
    "SubstituteParamAliases",
    "apply_subscript_axes",
    "bare_index_list",
    "collect_bool_preset_names",
    "collect_inlinable_helpers",
    "collect_inlined_scalar_defs",
    "declared_dtypes",
    "declared_shapes",
    "dtype_from_constructor",
    "emit_with_inline_fallback",
    "field_nodes",
    "fold_default_args",
    "fold_shape_expr",
    "folded_straight_line",
    "fuse_guarded_returns",
    "inline_module_constants",
    "is_static_flag_test",
    "local_array_def",
    "names_used_as_int",
    "parse_kernel",
    "parse_shape_expression",
    "resolve_shape_attr_tokens",
    "resolve_shape_reads",
    "return_expression",
    "shape_from_constructor",
    "shape_from_reduction",
    "strip_framework_dtype_rebinding",
    "substitute_inlined_scalar_defs",
    "symbol_sign_from_bindings",
    "tuple_leaves",
    "widen_counting_scalar_params",
    "without_kept_helpers",
]


#: Set while a driver retries with helpers inlined (:func:`without_kept_helpers`). A context variable, not a module
#: global: two emits on two threads each see their own setting.
HELPERS_KEPT_DISABLED: contextvars.ContextVar[bool] = contextvars.ContextVar("helpers_kept_disabled", default=False)


def parse_kernel(
    numpy_py: pathlib.Path,
    bench_info: pathlib.Path,
    config: str | None = None,
    precision: str | None = None,
    open_mesh_grids: bool = True,
    library_eigh: bool = False,
    lapack_eigh: bool = False,
    keep_helpers: bool = True,
) -> KernelIR:
    """Build a :class:`KernelIR` from ``numpy_py`` + ``bench_info``.

    Helpers are kept as their own functions; a kernel whose kept-helper form refuses is rebuilt
    with helpers inlined (other errors propagate). ``keep_helpers=False`` builds the inlined form
    directly (dace always takes it).
    """
    args = (numpy_py, bench_info, config, precision)
    if not keep_helpers:
        with without_kept_helpers():
            return build_kernel_ir(*args, False, open_mesh_grids, library_eigh, lapack_eigh)
    if not HELPERS_KEPT_DISABLED.get():
        try:
            return build_kernel_ir(*args, True, open_mesh_grids, library_eigh, lapack_eigh)
        except NotImplementedError:
            pass
    return build_kernel_ir(*args, False, open_mesh_grids, library_eigh, lapack_eigh)


@contextlib.contextmanager
def without_kept_helpers() -> Iterator[None]:
    """Force the inlined form for the duration of the block. A kept helper can also fail later, in
    an emitter, where :func:`parse_kernel` cannot retry; drivers wrap the whole run in this."""
    token = HELPERS_KEPT_DISABLED.set(True)
    try:
        yield
    finally:
        HELPERS_KEPT_DISABLED.reset(token)


def emit_with_inline_fallback[Emitted](run: Callable[[], Emitted]) -> Emitted:
    """Call ``run()``; when the kept-helper form is refused (:class:`NotImplementedError`) repeat it once with
    helpers inlined. The second refusal is the kernel's real one and propagates, and so does any other error: a bug
    in the first attempt must not be hidden by a second one that happens to succeed."""
    try:
        return run()
    except NotImplementedError:
        if HELPERS_KEPT_DISABLED.get():
            raise
        with without_kept_helpers():
            return run()

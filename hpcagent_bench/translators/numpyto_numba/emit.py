# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Emit a Numba-compiled version of a numpy kernel."""

import ast
import re

from hpcagent_bench.translators.numpyto_common import operators
from hpcagent_bench.translators.numpyto_common.ast_build import set_field
from hpcagent_bench.translators.numpyto_common.emit_io import assemble_python_module
from hpcagent_bench.translators.numpyto_common.frontend import PruneSparseDispatch
from hpcagent_bench.translators.numpyto_common.ir import FLOAT_DTYPES, KernelIR, descs
from hpcagent_bench.translators.numpyto_numba.lstsq import rewrite_lstsq_rcond
from hpcagent_bench.translators.numpyto_numba.objmode_fft import rewrite_fft_to_objmode
from hpcagent_bench.translators.numpyto_numba.parfor import (
    has_unmaterializable_overlap,
    has_unroutable_unsafe_call,
    materialize_overlapping_stores,
    route_parfor_unsafe_calls,
    spell_out_overlapping_augassigns,
    spell_out_reshape_augassigns,
)
from hpcagent_bench.translators.numpyto_numba.prange import parallelize_range_loops
from hpcagent_bench.translators.numpyto_numba.sparse import rewrite_sparse_matmuls

__all__ = [
    "NarrowFloatLiterals",
    "declares_float32",
    "emit_numba",
    "emits_parallel",
    "narrow_float_literals",
    "njit_decorator",
    "without_memo_decorators",
    "without_sparse_dispatch",
]


def without_sparse_dispatch(source: str) -> str:
    """``source`` with its sparse dispatch branch dropped (:class:`PruneSparseDispatch`)."""
    tree = ast.parse(source)
    before = ast.dump(tree)
    PruneSparseDispatch().visit(tree)
    return source if ast.dump(tree) == before else ast.unparse(ast.fix_missing_locations(tree))


#: The memoizing decorators of ``functools``.
MEMO_DECORATORS = frozenset({"lru_cache", "cache"})


def is_memo_decorator(dec: ast.expr, modules: set[str], names: set[str]) -> bool:
    """Whether a decorator is a memoizing ``functools`` cache given the imported module and decorator names."""
    target = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(target, ast.Attribute):
        return target.attr in MEMO_DECORATORS and isinstance(target.value, ast.Name) and target.value.id in modules
    return isinstance(target, ast.Name) and target.id in names


def without_memo_decorators(source: str) -> str:
    """``source`` with every ``functools`` memoizing decorator of a top-level ``def`` deleted, comments kept."""
    tree = ast.parse(source)
    modules = {
        a.asname or a.name for n in tree.body if isinstance(n, ast.Import) for a in n.names if a.name == "functools"
    }
    names = {
        a.asname or a.name
        for n in tree.body
        if isinstance(n, ast.ImportFrom) and n.module == "functools"
        for a in n.names
        if a.name in MEMO_DECORATORS
    }
    drop = {
        line
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        for dec in node.decorator_list
        if is_memo_decorator(dec, modules, names)
        for line in range(dec.lineno, (dec.end_lineno or dec.lineno) + 1)
    }
    if not drop:
        return source
    return "".join(text for i, text in enumerate(source.splitlines(keepends=True), 1) if i not in drop)


def emits_parallel(source: str) -> bool:
    """Whether the build of ``source`` (overlapping augmented stores already spelled out) keeps ``parallel=True``."""
    return not (has_unroutable_unsafe_call(source) or has_unmaterializable_overlap(source))


def njit_decorator(parallel: bool, fastmath: bool) -> str:
    """The ``@nb.njit(...)`` line of one function."""
    opts = ["parallel=True"] if parallel else []
    if fastmath:
        opts.append("fastmath=True")
    opts.append("cache=True")
    return f"@nb.njit({', '.join(opts)})"


class NarrowFloatLiterals(ast.NodeTransformer):
    """``0.1`` -> ``np.float32(0.1)``: numba has no weak scalars, so a float64 literal promotes a float32 operation."""

    __slots__ = ()

    def visit_Compare(self, node: ast.Compare) -> ast.expr:
        """Narrow the float literals of a comparison's non-literal operands only."""
        kept = [
            v if operators.folded_float_constant(v) is not None else self.visit(v)
            for v in (node.left, *node.comparators)
        ]
        set_field(node, "left", kept[0])
        set_field(node, "comparators", kept[1:])
        return node

    def visit(self, node: ast.AST) -> ast.AST:
        """Wrap a float literal in ``np.float32``."""
        if (
            isinstance(node, ast.expr)
            and not isinstance(node, ast.Compare)
            and operators.folded_float_constant(node) is not None
        ):
            return ast.parse(f"np.float32({ast.unparse(node)})", mode="eval").body
        return super().visit(node)


def narrow_float_literals(source: str) -> str:
    """``source`` with every literal in a function body narrowed (:class:`NarrowFloatLiterals`)."""
    tree = ast.parse(source)
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef):
            for stmt in fn.body:
                NarrowFloatLiterals().visit(stmt)
    return ast.unparse(tree)


def declares_float32(kir: KernelIR) -> bool:
    """Whether the manifest declares every float of the kernel's signature float32."""
    return {d.dtype for d in descs(kir.arrays, kir.scalars)} & FLOAT_DTYPES == {"float32"}


def emit_numba(numpy_source: str, fastmath: bool = False, kir: KernelIR | None = None) -> str:
    """Translate one numpy kernel source into its Numba sibling."""
    sparse = False
    numpy_source = without_memo_decorators(without_sparse_dispatch(numpy_source))
    if kir is not None:
        from hpcagent_bench.translators.numpyto_common.numpy_desugar import desugar_for_python_backend

        numpy_source = desugar_for_python_backend(numpy_source, kir, backend="numba")
        unpacked = rewrite_sparse_matmuls(numpy_source, kir)
        if unpacked is not None:
            numpy_source, sparse = unpacked, True
        if declares_float32(kir):
            numpy_source = narrow_float_literals(numpy_source)
    numpy_source = rewrite_lstsq_rcond(numpy_source)
    ranks = {} if kir is None else {array.name: len(array.shape) for array in kir.arrays}
    complex_type = "complex64" if kir is not None and declares_float32(kir) else "complex128"
    numpy_source, uses_objmode = rewrite_fft_to_objmode(numpy_source, ranks, complex_type)
    numpy_source = spell_out_overlapping_augassigns(numpy_source)
    parallel = emits_parallel(numpy_source)
    copier = None
    routed: frozenset[str] = frozenset()
    if parallel:
        numpy_source, copier = materialize_overlapping_stores(numpy_source)
        numpy_source, routed = route_parfor_unsafe_calls(numpy_source)
        numpy_source = spell_out_reshape_augassigns(numpy_source)

    out = numpy_source
    preamble = ""
    if "import numba" not in out:
        preamble = (
            "import warnings\n"
            "import numba as nb\n"
            "from numba.core.errors import NumbaPerformanceWarning\n"
            "warnings.filterwarnings('ignore', category=NumbaPerformanceWarning)\n"
        )
    if uses_objmode:
        preamble = "from numba import objmode\n" + preamble
    # The sparse rewrite allocates with np.zeros and the copier calls np.copy; spmm imports nothing.
    if (sparse and "import numpy" not in out) or (copier is not None and "import numpy as np" not in out):
        preamble = "import numpy as np\n" + preamble

    serial = routed | ({copier} if copier is not None else set())
    if parallel:
        out, nested = parallelize_range_loops(out, frozenset(serial), None if kir is None else {kir.kernel_name: ranks})
        serial |= nested
    out = re.sub(
        r"(?m)^def\s+(\w+)\(", lambda m: f"{njit_decorator(parallel and m[1] not in serial, fastmath)}\n{m[0]}", out
    )

    body = "sparse operands lowered onto the unpacked buffer ABI" if sparse else "body preserved verbatim"
    header = (
        f'"""Auto-generated by NumpyToNumba (njit{" parallel=True" if parallel else ""}). Decorator added; {body}."""\n'
    )
    return assemble_python_module(header, preamble, out)

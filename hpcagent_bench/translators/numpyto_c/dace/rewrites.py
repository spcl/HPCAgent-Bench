# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""AST rewrites that respell numpy constructs the DaCe frontend rejects: tuple and symbol assignments, zero allocations, dtypes, floor division, ternaries, method receivers, chained compares."""

import ast
import copy
import functools
import math
import re
from collections.abc import Iterable, Sequence

from hpcagent_bench.translators.numpyto_common import dtypes
from hpcagent_bench.translators.numpyto_common.ast_build import (
    const_float,
    const_int,
    expr_of,
    name_,
    store_,
    walk_nodes,
)
from hpcagent_bench.translators.numpyto_common.emit_helpers.numpy_names import is_numpy_module
from hpcagent_bench.translators.numpyto_common.emit_helpers.tokens import IDENT_RE
from hpcagent_bench.translators.numpyto_common.ir import ArrayDesc
from hpcagent_bench.translators.numpyto_common.lib_nodes import sympify_shape
from hpcagent_bench.translators.numpyto_common.numpy_desugar import (
    dtype_kind,
    expr_rank,
    promote_kind,
)
from hpcagent_bench.translators.numpyto_common.statement_desugar import (
    Spelled,
    SplitTupleUnpack,
)

__all__ = [
    "ASARRAY_IDENTITY",
    "BUILTIN_DTYPE",
    "COMPUTE_TO_PRECISION",
    "DTYPE_TO_DACE",
    "EXPLICIT_HELPER_DTYPES",
    "EXTENT_CACHE_SIZE",
    "FLOAT_LITERAL_RE",
    "FRAMEWORK_DTYPE_TO_DACE",
    "KIND_DACE_DTYPE",
    "LITERAL_MATH",
    "REALLOC_FILL",
    "AnnotateEmptyDtype",
    "BindMethodReceiver",
    "DesugarChainedCompare",
    "DesugarTernary",
    "DropIdentityAsarray",
    "DropSymbolAssign",
    "FillOutputParamRealloc",
    "FloorDivToPyFloor",
    "FoldLiteralMath",
    "MethodReceiverHoister",
    "PrecisionAllocations",
    "ResolveZeros",
    "RewriteBuiltinDtype",
    "RewriteFrameworkDtype",
    "ShapeToSymbol",
    "SplitTupleAssign",
    "TernaryValueHoister",
    "alloc_shape_tokens",
    "array_annotation",
    "dace_dtype",
    "declare_unallocated_zeros_locals",
    "declared_extent",
    "extent_without_dead_symbols",
    "indent_block",
    "is_shape_subscript",
    "is_symbol_expr",
]

#: A decimal point or an exponent -- what makes a shape token a float rather than an extent.
FLOAT_LITERAL_RE = re.compile(r"\d*\.\d|\d[eE][-+]?\d")


class ShapeToSymbol(ast.NodeTransformer):
    """Replace each <array>.shape[<const k>] with the array's k-th declared symbolic shape token."""

    __slots__ = ("arr_shapes",)

    def __init__(self, arr_shapes: dict[str, list[str]]) -> None:
        self.arr_shapes = arr_shapes

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        """Replace a constant-index ``.shape`` read of a known array with its symbolic extent."""
        self.generic_visit(node)
        v = node.value
        if (
            isinstance(v, ast.Attribute)
            and v.attr == "shape"
            and isinstance(v.value, ast.Name)
            and v.value.id in self.arr_shapes
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, int)
        ):
            toks = self.arr_shapes[v.value.id]
            if 0 <= node.slice.value < len(toks):
                return ast.copy_location(ast.parse(toks[node.slice.value], mode="eval").body, node)
        return node


class SplitTupleAssign(SplitTupleUnpack):
    """Lower a tuple assignment into one statement per name.

    ``n, c, h, w = x.shape`` is what the helper inliner emits, and it is the single biggest reason a
    generated program is refused: each unpacked name reaches the frontend as an ordinary local, so
    it mints a fresh opaque symbol per use and the buffer sized from them cannot be written from
    ``x`` -- ``[batch_size, 3, 224, 224]`` against ``[__sym___inl6_n_0, ...]``. Split into
    ``n = x.shape[0]`` etc., the existing shape passes resolve each one: declared arrays through
    :class:`ShapeToSymbol`, transients through :func:`inline_transient_shape_scalars`.

    A SWAP (``a, b = b, a``) goes through ``__hpcagent_bench_tuple<k>`` temporaries: emitting the
    statements in order would overwrite ``a`` before ``b`` reads it, which is a silent wrong answer
    rather than a refusal.
    """

    __slots__ = ()

    def values(self, targets: Sequence[ast.expr], value: ast.expr) -> Spelled | None:
        """Spell a ``.shape`` unpacking as one ``.shape[k]`` read per name; other values as the base class does."""
        if not (isinstance(value, ast.Attribute) and value.attr == "shape"):
            return super().values(targets, value)
        # Re-reading ``.shape`` per name is free: it is resolved to declared extents below, and
        # never survives as a runtime read.
        base = value.value
        prelude: list[ast.stmt] = []
        if not isinstance(base, ast.Name):
            # ``n, c, h, w = np.maximum(t, 0.0).shape``: name the operand first, or each of the
            # four reads would carry its own copy of the call. The temporary is elementwise, so
            # the shape resolver can follow it to the operand's own extents.
            temporary = f"__hpcagent_bench_shaped{self.temps}"
            self.temps += 1
            prelude.append(ast.Assign(targets=[store_(temporary)], value=base))
            base = name_(temporary)
        reads: list[ast.expr] = [
            ast.Subscript(
                value=ast.Attribute(value=copy.deepcopy(base), attr="shape", ctx=ast.Load()),
                slice=ast.Constant(value=index),
                ctx=ast.Load(),
            )
            for index in range(len(targets))
        ]
        return prelude, reads

    def temp_name(self, position: int) -> str:
        """The name of the current tuple temporary."""
        return f"__hpcagent_bench_tuple{self.temps}"


class DropSymbolAssign(ast.NodeTransformer):
    """Drop <sym> = ... where <sym> is a declared size symbol (dace symbols are immutable)."""

    __slots__ = ("symbols",)

    def __init__(self, symbols: Iterable[str]) -> None:
        self.symbols = set(symbols)

    def visit_Assign(self, node: ast.Assign) -> ast.stmt | None:
        """Drop an assignment to a declared size symbol."""
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in self.symbols:
            return None
        return node


class ResolveZeros(ast.NodeTransformer):
    """Resolve a lowered kir's __hpcagent_bench_zeros__() allocation marker to an explicit np.zeros/np.ones() call."""

    __slots__ = ("allocated", "default_dtype", "local_dtypes", "zeros_fills", "zeros_locals")

    def __init__(
        self,
        zeros_locals: dict[str, tuple[str, ...]],
        zeros_fills: dict[str, str],
        local_dtypes: dict[str, str],
        default_dtype: str,
    ) -> None:
        self.zeros_locals = zeros_locals
        self.zeros_fills = zeros_fills
        self.local_dtypes = local_dtypes
        self.default_dtype = default_dtype
        self.allocated: dict[str, tuple[str, ...]] = {}  # name -> last-allocated shape

    def visit_Assign(self, node: ast.Assign) -> ast.stmt | None:
        """Resolve a zeros-marker allocation to its explicit NumPy call."""
        if not (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "__hpcagent_bench_zeros__"
        ):
            return node
        name = node.targets[0].id
        if name not in self.zeros_locals:
            return None  # a reassigned param (spmm's output C): update in place, never allocate
        # Detect the self-referential sentinel the same way the C/Fortran emitters do.
        is_reassign = any(isinstance(a, ast.Constant) and a.value == "__reassign__" for a in node.value.args)
        shape = self.zeros_locals[name] or ("1",)
        prev_shape = self.allocated.get(name)
        # An in-place reuse whose loop reads OLD values -> drop the re-zero; a shape change still allocates.
        if is_reassign and prev_shape == shape:
            return None
        self.allocated[name] = shape
        ctor = "np.ones" if self.zeros_fills.get(name) in ("ones", "ones_like") else "np.zeros"
        dtype = dace_dtype(self.local_dtypes.get(name) or self.default_dtype)
        elts = ", ".join(str(s) for s in shape) + ("," if len(shape) == 1 else "")
        return ast.copy_location(ast.parse(f"{name} = {ctor}(({elts}), dtype={dtype})").body[0], node)


def declare_unallocated_zeros_locals(
    fn: ast.FunctionDef,
    zeros_locals: dict[str, tuple[str, ...]],
    allocated: dict[str, tuple[str, ...]],
    zeros_fills: dict[str, str],
    local_dtypes: dict[str, str],
    default_dtype: str,
    params: set[str],
) -> None:
    """Allocate a lowered local that carries no ``__hpcagent_bench_zeros__`` marker.

    :class:`ResolveZeros` rewrites markers, but not every expander leaves one: ``np.stack``
    writes its temp straight into a per-operand copy nest and leaves the allocation to the
    emitter's locals table. C and Fortran declare EVERY ``zeros_locals`` entry from that table, so
    both were correct; dace only ever saw the marker rewrite, so the program reached the frontend
    reading a name nothing defines. That is a PARSE-time "Use of undefined variable", raised long
    after emit reported success -- the emit is what has to change.

    Declared at the top of the body, which is where the C and Fortran locals are declared too, so a
    shape expressed in the kernel's symbols is in scope wherever the first write happens.
    """
    used = {n.id for n in walk_nodes(fn) if isinstance(n, ast.Name)}
    missing = [nm for nm in zeros_locals if nm in used and nm not in allocated and nm not in params]
    if not missing:
        return
    decls: list[ast.stmt] = []
    for nm in missing:
        shape = zeros_locals[nm] or ("1",)
        ctor = "np.ones" if zeros_fills.get(nm) in ("ones", "ones_like") else "np.zeros"
        dtype = dace_dtype(local_dtypes.get(nm) or default_dtype)
        elts = ", ".join(str(s) for s in shape) + ("," if len(shape) == 1 else "")
        decls.append(ast.parse(f"{nm} = {ctor}(({elts}), dtype={dtype})").body[0])
    fn.body[:0] = decls
    ast.fix_missing_locations(fn)


class AnnotateEmptyDtype(ast.NodeTransformer):
    """Give a bare ``np.empty(shape)`` the dtype dace's replacement requires but never defaults.

    ``array_creation_dace.py``'s ``_numpy_empty(pv, sdfg, state, shape, dtype)`` has no default,
    unlike its ``zeros``/``ones``/``full`` siblings (which fall back to float64, matching real
    numpy) -- an asymmetry in dace, not something this generator should keep relying on. A source
    call with no dtype IS real numpy's own float64 default, so filling in the kernel's
    precision-driven float global reproduces that default rather than guessing one.
    """

    __slots__ = ("dtype_expr",)

    def __init__(self, dtype_expr: str) -> None:
        self.dtype_expr = dtype_expr

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """Add the default dtype to a bare ``np.empty(shape)``."""
        self.generic_visit(node)
        if not (
            isinstance(node.func, ast.Attribute) and node.func.attr == "empty" and is_numpy_module(node.func.value)
        ):
            return node
        if len(node.args) != 1 or any(kw.arg == "dtype" for kw in node.keywords):
            return node  # dtype already positional/keyword, or not a plain empty(shape) call
        node.keywords.append(ast.keyword(arg="dtype", value=ast.parse(self.dtype_expr, mode="eval").body))
        return node


#: Value each numpy allocator fills with, for a re-allocation that has to become an in-place fill.
#: ``full`` carries its own; ``empty`` has none, so its statement is dropped rather than rewritten.
REALLOC_FILL = {"zeros": "0", "ones": "1", "empty": None, "full": None}


def alloc_shape_tokens(call: ast.Call) -> list[str] | None:
    """The shape a numpy allocator call names, whitespace-normalized; ``None`` if it names none."""
    if not call.args:
        return None
    first = call.args[0]
    elts = first.elts if isinstance(first, (ast.Tuple, ast.List)) else [first]
    return [ast.unparse(e).replace(" ", "") for e in elts]


class FillOutputParamRealloc(ast.NodeTransformer):
    """Rewrite a re-allocation of an OUTPUT PARAMETER into an in-place fill of it.

    A numpy reference RETURNS what it allocates -- nbody's ``KE = np.zeros(Nt + 1)`` ends in
    ``return KE, PE`` -- but the emitted program takes the same names as parameters, because that
    is how the native backends hand a promoted return back. The allocation then rebinds the name
    to a fresh transient and the caller's array is never written: dace answered
    ``Missing program argument "KE"`` and, once passed, would have graded untouched zeros.

    Only a SHAPE-MATCHING allocation is rewritten. A local that merely shares the name and has a
    different extent is a different container, and filling the parameter with it would be a
    miscompile rather than the missed write it replaces.
    """

    __slots__ = ("shapes",)

    def __init__(self, shapes: dict[str, list[str]]) -> None:
        self.shapes = shapes

    def visit_Assign(self, node: ast.Assign) -> ast.stmt | None:
        """Rewrite a re-allocation of an output parameter into a fill of it."""
        self.generic_visit(node)
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            return node
        want = self.shapes.get(node.targets[0].id)
        if want is None or not isinstance(node.value, ast.Call):
            return node
        func = node.value.func
        if not (isinstance(func, ast.Attribute) and func.attr in REALLOC_FILL and is_numpy_module(func.value)):
            return node
        if alloc_shape_tokens(node.value) != want:
            return node
        fill = REALLOC_FILL[func.attr]
        if func.attr == "full":
            if len(node.value.args) < 2:
                return node
            fill = ast.unparse(node.value.args[1])
        if fill is None:
            return None  # np.empty promises nothing: the parameter the caller passed already is it
        return ast.parse(f"{node.targets[0].id}[:] = {fill}").body[0]


#: numpy dtype tag -> dace type expression (floats route through the precision-driven globals).
DTYPE_TO_DACE = {
    "float64": "dc_float",
    "float32": "dc_float",
    "complex128": "dc_complex_float",
    "complex64": "dc_complex_float",
    "int64": "dc.int64",
    "int32": "dc.int32",
    "int16": "dc.int16",
    "int8": "dc.int8",
    "uint64": "dc.uint64",
    "uint32": "dc.uint32",
    "uint16": "dc.uint16",
    "uint8": "dc.uint8",
    "int": "dc.int64",
    "bool": "dc.bool",
}


def dace_dtype(tag: str) -> str:
    """Map a numpy dtype tag to its dace spelling, FAILING LOUDLY on an unknown integer tag
    rather than silently declaring a float. A declared-int array typed as ``dc_float`` reaches
    the frontend as a double, and the first bitwise op on it dies inside dace with an operand-type
    error that names nothing in this file (``BitAnd: 'double' and 'int64_t'``). Sub-byte dtypes route through their STORAGE dtype: an int4 array IS an int8 buffer."""
    mapped = DTYPE_TO_DACE.get(tag) or DTYPE_TO_DACE.get(dtypes.storage_dtype(tag))
    if mapped is not None:
        return mapped
    # float16/float128, bfloat16 and the fp8 pair have no dace spelling of their own here: like float64 and
    # float32 they compute through the precision-driven float global.
    if tag.startswith("complex"):
        return "dc_complex_float"
    if tag.startswith(("float", "bfloat")):
        return "dc_float"
    raise ValueError(
        f"dace emit: cannot map dtype {tag!r} (not in _DTYPE_TO_DACE and not a float "
        f"family tag); refusing to default to a float declaration"
    )


class FloorDivToPyFloor(ast.NodeTransformer):
    """``a // b`` -> ``dc.symbolic.py_floor(a, b)``, recursively: Python's floor, the quotient dace's frontend reads
    ``//`` in a program body as (``int_floor`` is C's truncating ``/`` and differs on a negative dividend)."""

    __slots__ = ()

    def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
        """Rewrite ``a // b`` as ``dc.symbolic.py_floor(a, b)``."""
        self.generic_visit(node)
        if not isinstance(node.op, ast.FloorDiv):
            return node
        if isinstance(node.right, ast.Constant) and node.right.value == 1:
            return node.left  # ``x // 1`` is ``x``: left as a floor it is an equation dace cannot solve a symbol from
        symbolic = ast.Attribute(value=name_("dc"), attr="symbolic", ctx=ast.Load())
        call = ast.Call(
            func=ast.Attribute(value=symbolic, attr="py_floor", ctx=ast.Load()),
            args=[node.left, node.right],
            keywords=[],
        )
        return ast.copy_location(call, node)


#: Distinct extent strings :func:`extent_without_dead_symbols` memoises.
EXTENT_CACHE_SIZE: int = 4096


@functools.lru_cache(maxsize=EXTENT_CACHE_SIZE, typed=True)
def extent_without_dead_symbols(text: str) -> str:
    """``text`` with any symbol that CANCELS out of it gone, or ``text`` unchanged.

    A slice extent arrives as ``hi - lo``: ``x[ci * 4:(ci + 1) * 4]`` declares
    ``(ci + 1) * 4 - ci * 4``, which is 4 whatever ``ci`` is. dace reads the declaration literally,
    cannot solve a symbol the shape does not really contain, and asks the caller for it --
    "Argument number mismatch ... Missing arguments: {'ci'}".

    Only a strictly SMALLER symbol set is taken, and only when the folded form needs no
    floor/ceiling: an extent this cannot simplify keeps the exact spelling the rest of the emitter
    matches on, and ``//`` never round-trips through sympy's ``floor``.
    """
    named = set(IDENT_RE.findall(text))
    if not named:
        return text
    folded = sympify_shape(text)
    if folded is None or len(folded.free_symbols) >= len(named):
        return text
    rendered = str(folded)
    if any(head in rendered for head in ("floor", "ceiling", "Piecewise")):
        return text
    return rendered


def declared_extent(dim: str) -> str:
    """One declared extent, with ``//`` spelled the way the frontend spells it inside the body.

    A signature annotation is evaluated by PYTHON, where ``//`` on a dace symbol is sympy's
    ``floor(x/2 + 1/2)``; the SAME text inside the program is parsed by dace, which maps
    ``ast.FloorDiv`` to ``py_floor(x, 2)``. One extent then reaches the write under two spellings
    and the frontend, unable to prove them equal, refuses the broadcast -- stride-2 dilated conv
    was the first corpus case where the divisor is not 1 and the two stop folding together.
    """
    text = extent_without_dead_symbols(str(dim))
    if "//" not in text:
        return text
    tree = FloorDivToPyFloor().visit(ast.parse(text, mode="eval"))
    return ast.unparse(ast.fix_missing_locations(tree))


#: Element types a helper keeps as written: a kernel's own floats follow the precision global, but a helper handed
#: an array the reference made single-precision on purpose (mixed_precision_ir's fp32 LU factors) must not be
#: declared at the run's precision -- dace would bind the float32 buffer to a float64 parameter.
EXPLICIT_HELPER_DTYPES = {"float32": "dc.float32", "complex64": "dc.complex64"}


def array_annotation(arr: ArrayDesc, helper: bool = False) -> str:
    """``a`` of shape ``(LEN_1D,)`` float64 -> ``dc_float[LEN_1D]``; a 0-d array -> a dace scalar.

    A shapeless manifest entry is a SCALAR the harness happens to file under ``arrays``. Declaring
    it ``[1]`` gave the program a rank the initializer does not build and the other backends do not
    pass -- the same declared-rank-vs-initialize disagreement that runs and still lies. A ``helper``
    parameter keeps an explicit single-precision type (:data:`EXPLICIT_HELPER_DTYPES`).
    """
    dtype = (EXPLICIT_HELPER_DTYPES.get(arr.dtype) if helper else None) or dace_dtype(arr.dtype)
    if not arr.shape:
        return dtype
    return f"{dtype}[{', '.join(declared_extent(s) for s in arr.shape)}]"


#: Map framework precision globals (np_float/np_complex) to the dace globals the module imports.
FRAMEWORK_DTYPE_TO_DACE = {"np_float": "dc_float", "np_complex": "dc_complex_float"}

#: A float allocation dtype, as the precision global an opmath dace program declares it in.
COMPUTE_TO_PRECISION = {
    "float32": "np_float",
    "float64": "np_float",
    "complex64": "np_complex",
    "complex128": "np_complex",
}


class PrecisionAllocations(ast.NodeTransformer):
    """In an opmath kernel, allocate float buffers in the run precision.

    The frontend gives a bf16 / fp8 kernel's helper temporaries the compute dtype (``float32``), which is what the C
    emitters declare them as, and numpy's natural ``float64`` to a value whose dtype it does not track (a mean over a
    reduction temporary). The dace program computes in the precision global throughout, and its helpers are declared
    in it too, so neither buffer binds them (dist_mlp_tp's ``logsumexp_rows``, gemm_max_subtract_gelu's ``_gelu``).
    No machine_learning reference asks for a float width on purpose."""

    __slots__ = ()

    def visit_Call(self, node: ast.Call) -> ast.Call:
        """Give a float allocation the run precision's dtype."""
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("empty", "zeros", "ones", "full"):
            # ``np.full`` takes the dtype third, the others second; the reduction lowering passes it positionally.
            position = 2 if node.func.attr == "full" else 1
            if len(node.args) > position:
                node.args[position] = self.precision(node.args[position])
            for keyword in node.keywords:
                if keyword.arg == "dtype":
                    keyword.value = self.precision(keyword.value)
        return node

    @staticmethod
    def precision(dtype: ast.expr) -> ast.expr:
        """``np.float32`` / ``np.float64`` (complex alike) -> the precision global; any other dtype as it is."""
        if isinstance(dtype, ast.Attribute) and dtype.attr in COMPUTE_TO_PRECISION:
            return ast.copy_location(ast.Name(id=COMPUTE_TO_PRECISION[dtype.attr], ctx=ast.Load()), dtype)
        return dtype


#: numpy math on a literal -> the ``math`` function giving the same double.
LITERAL_MATH = {"sqrt": math.sqrt, "exp": math.exp, "log": math.log}


class FoldLiteralMath(ast.NodeTransformer):
    """In an opmath kernel, fold ``np.sqrt(2.0)`` (``exp``, ``log``) on a number literal into the Python float it is.

    numpy returns a strong ``float64`` scalar there, so ``x / np.sqrt(2.0)`` is float64 even for a float32 ``x``
    (NEP 50) and the dace program computes the rest of the expression wide; a helper declared in the precision
    global then refuses the result (conv2d_gelu_gap's ``_adaptive_avg_pool2d``). PyTorch, which the
    machine_learning track is graded against, takes the constant as a Python float: a weak operand."""

    __slots__ = ()

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """Fold a NumPy math call on a number literal into its float value."""
        self.generic_visit(node)
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr in LITERAL_MATH
            and is_numpy_module(func.value)
            and len(node.args) == 1
            and not node.keywords
        ):
            literal = const_float(node.args[0])
            literal = const_int(node.args[0]) if literal is None else literal
            if literal is not None and (func.attr == "exp" or literal > 0):
                return ast.copy_location(ast.Constant(value=LITERAL_MATH[func.attr](literal)), node)
        return node


class RewriteFrameworkDtype(ast.NodeTransformer):
    """Rewrite leaked np_float/np_complex tokens to the dace precision global; tracks complex usage for the import."""

    __slots__ = ("used_complex",)

    def __init__(self) -> None:
        self.used_complex = False

    def visit_Name(self, node: ast.Name) -> ast.expr:
        """Map a framework dtype token to its DaCe global, noting complex use."""
        mapped = FRAMEWORK_DTYPE_TO_DACE.get(node.id)
        if mapped is None:
            return node
        if mapped == "dc_complex_float":
            self.used_complex = True
        return ast.copy_location(ast.Name(id=mapped, ctx=node.ctx), node)

    def visit_Assign(self, node: ast.Assign) -> ast.AST | None:
        """Drop a reference's call-time rebinding of the precision globals.

        A reference reads them off the framework module (``np_float = framework.np_float``) rather
        than importing the names, because a ``from ... import np_float`` snapshots the value at
        first import and a process that runs two precisions keeps the first one. Renaming that
        statement's target would emit ``dc_float = framework.np_float`` into a module that has no
        ``framework`` and already imports ``dc_float`` -- so the whole assignment goes."""
        targets: list[ast.expr] = []
        for t in node.targets:
            targets.extend(t.elts if isinstance(t, ast.Tuple) else [t])
        named = [t for t in targets if isinstance(t, ast.Name)]
        if len(named) != len(targets) or not named or not all(t.id in FRAMEWORK_DTYPE_TO_DACE for t in named):
            return self.generic_visit(node)
        values = node.value.elts if isinstance(node.value, ast.Tuple) else [node.value]
        if not all(isinstance(v, ast.Attribute) and v.attr in FRAMEWORK_DTYPE_TO_DACE for v in values):
            return self.generic_visit(node)
        if any(FRAMEWORK_DTYPE_TO_DACE[t.id] == "dc_complex_float" for t in named):
            self.used_complex = True
        return None


#: Python builtin used as a numpy dtype -> the spelling dace accepts. numpy reads the builtin as its
#: default of that kind, so these are the same dtype written a way dace's property setter takes.
BUILTIN_DTYPE = {"bool": "np.bool_", "int": "np.int64"}


class RewriteBuiltinDtype(ast.NodeTransformer):
    """Spell a ``dtype=bool`` / ``dtype=int`` / ``dtype=float`` argument the way dace accepts.

    numpy takes the builtin as its default dtype of that kind. dace hands it to the descriptor's
    dtype property as a plain ``str`` and the property rejects it -- ``Received str for property
    dtype of type dace.dtypes.typeclass``, from inside ``data.Array.__init__``, naming no allocation
    and no kernel. ``float`` routes through the precision-driven global, like every other float the
    emitter declares, so the fp32 leg does not allocate an fp64 workspace.
    """

    __slots__ = ("float_dtype",)

    def __init__(self, float_dtype: str) -> None:
        self.float_dtype = float_dtype

    def visit_keyword(self, node: ast.keyword) -> ast.keyword:
        """Respell a builtin ``dtype=`` argument the way DaCe accepts it."""
        self.generic_visit(node)
        if node.arg != "dtype" or not isinstance(node.value, ast.Name):
            return node
        spelled = BUILTIN_DTYPE.get(node.value.id) or (self.float_dtype if node.value.id == "float" else None)
        if spelled is None:
            return node
        node.value = ast.copy_location(ast.parse(spelled, mode="eval").body, node.value)
        return node


class TernaryValueHoister(ast.NodeTransformer):
    """Hoist each ternary-used-as-value to a scalar temp assigned by a guarding if/else appended to prelude."""

    __slots__ = ("owner", "prelude")

    def __init__(self, owner: "DesugarTernary", prelude: list[ast.stmt]) -> None:
        self.owner = owner
        self.prelude = prelude

    def visit_IfExp(self, node: ast.IfExp) -> ast.expr:
        """Hoist a ternary to a temporary assigned by an if/else in the prelude."""
        self.generic_visit(node)  # hoist any nested ternary first
        tmp = f"__hpcagent_bench_ternary{self.owner.ctr}"
        self.owner.ctr += 1
        body, orelse = self.owner.joined(node.body, node.orelse)
        self.prelude.append(
            ast.If(
                test=node.test,
                body=[ast.Assign(targets=[store_(tmp)], value=body)],
                orelse=[ast.Assign(targets=[store_(tmp)], value=orelse)],
            )
        )
        return ast.copy_location(name_(tmp), node)


#: A dtype kind -> the dace dtype an array of that kind is declared with.
KIND_DACE_DTYPE = {"bool": "np.bool_", "int": "np.int64", "float": "dc_float", "complex": "dc_complex_float"}


class DesugarTernary(ast.NodeTransformer):
    """Lower a ternary (assignment RHS or nested value) to the if/else statement dace's frontend accepts."""

    __slots__ = ("ctr", "dtypes", "ranks")

    def __init__(self, dtypes: dict[str, str] | None = None, ranks: dict[str, int] | None = None) -> None:
        self.ctr = 0
        self.dtypes = dtypes or {}
        self.ranks = ranks or {}

    def joined(self, body: ast.expr, orelse: ast.expr) -> tuple[ast.expr, ast.expr]:
        """Both branch values at numpy's join dtype, when they are arrays of different known kinds.

        The if/else binds one name on both branches, and dace refuses to rebind an array to another
        dtype, while numpy lets each branch keep its own. vexx_k's ``d.real if gamma_only else d``
        is float on one side and complex on the other; the join holds every value either produces.
        The cast names the wider branch's own ``.dtype`` when that branch is a bare name, so an fp32
        leg joins to the width it declared.
        """
        kinds = (dtype_kind(body, self.dtypes), dtype_kind(orelse, self.dtypes))
        join = promote_kind(kinds[0], kinds[1])
        ranks = (expr_rank(body, self.ranks), expr_rank(orelse, self.ranks))
        if join is None or kinds[0] == kinds[1] or 0 in ranks or not any(ranks):
            return body, orelse
        wide = body if kinds[0] == join else orelse
        dtype = f"{wide.id}.dtype" if isinstance(wide, ast.Name) else KIND_DACE_DTYPE[join]
        cast = [
            value
            if kind == join
            else ast.Call(
                func=ast.Attribute(value=value, attr="astype", ctx=ast.Load()), args=[expr_of(dtype)], keywords=[]
            )
            for value, kind in zip((body, orelse), kinds, strict=False)
        ]
        return cast[0], cast[1]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.stmt:
        """Desugar the ternaries of the function body."""
        node.body = self.process_body_(node.body)
        return node

    def visit_For(self, node: ast.For | ast.While | ast.If) -> ast.stmt:
        """Desugar the ternaries of the loop or branch bodies."""
        node.body = self.process_body_(node.body)
        node.orelse = self.process_body_(node.orelse)
        return node

    visit_While = visit_For
    visit_If = visit_For

    def process_body_(self, stmts: Sequence[ast.stmt]) -> list[ast.stmt]:
        """Desugar the ternaries of one statement list."""
        out: list[ast.stmt] = []
        for stmt in stmts:
            if isinstance(stmt, (ast.For, ast.While, ast.If)):
                out.append(self.visit(stmt))  # recurse: ternaries in nested bodies hoist there
                continue
            if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.IfExp) and len(stmt.targets) == 1:
                tgt = stmt.targets[0]
                body, orelse = self.joined(stmt.value.body, stmt.value.orelse)
                new_if = ast.If(
                    test=stmt.value.test,
                    body=self.process_body_([ast.Assign(targets=[copy.deepcopy(tgt)], value=body)]),
                    orelse=self.process_body_([ast.Assign(targets=[copy.deepcopy(tgt)], value=orelse)]),
                )
                out.append(ast.copy_location(new_if, stmt))
                continue
            prelude: list[ast.stmt] = []
            new_stmt = TernaryValueHoister(self, prelude).visit(stmt)
            out.extend(prelude)
            out.append(new_stmt)
        return out


class MethodReceiverHoister(ast.NodeTransformer):
    """Bind a method call's non-Name receiver to a temp, appended to ``prelude``."""

    __slots__ = ("owner", "prelude")

    def __init__(self, owner: "BindMethodReceiver", prelude: list[ast.stmt]) -> None:
        self.owner = owner
        self.prelude = prelude

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """Bind a method call's non-name receiver to a temporary in the prelude."""
        self.generic_visit(node)  # innermost receiver first, so a chain unwinds bottom-up
        if not isinstance(node.func, ast.Attribute):
            return node
        base = node.func.value
        while isinstance(base, ast.Attribute):
            base = base.value
        if isinstance(base, ast.Name):
            return node
        tmp = f"__hpcagent_bench_recv{self.owner.ctr}"
        self.owner.ctr += 1
        self.prelude.append(ast.copy_location(ast.Assign(targets=[store_(tmp)], value=node.func.value), node))
        node.func.value = ast.copy_location(name_(tmp), node)
        return node


class BindMethodReceiver(ast.NodeTransformer):
    """Give every method call a receiver dace can NAME.

    ``dace.frontend.python.astutils.rname`` resolves a method call by walking the attribute chain
    down to a Name; anything else (a call, a subscript) raises "Unsupported AST <node> nested inside
    AST call node" before the frontend looks at what the call means. ``np.asarray(npw).reshape(-1)``
    is refused for the receiver, not the reshape, so binding the receiver to a temporary is the
    desugaring -- the value computed is identical.

    A ``while`` test is left alone: its receiver is re-evaluated per iteration, and hoisting it
    before the loop would freeze the first value. That construct stays refused, which is honest.
    """

    __slots__ = ("ctr",)

    def __init__(self) -> None:
        self.ctr = 0

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.stmt:
        """Bind the method receivers of the function body."""
        node.body = self.process_body(node.body)
        return node

    def visit_For(self, node: ast.For | ast.While | ast.If) -> ast.stmt:
        """Bind the method receivers of the loop or branch bodies."""
        node.body = self.process_body(node.body)
        node.orelse = self.process_body(node.orelse)
        return node

    visit_While = visit_For
    visit_If = visit_For

    def process_body(self, stmts: Sequence[ast.stmt]) -> list[ast.stmt]:
        """Bind the method receivers of one statement list, each prelude before its statement."""
        out: list[ast.stmt] = []
        for stmt in stmts:
            prelude: list[ast.stmt] = []
            if isinstance(stmt, ast.For):
                stmt.iter = MethodReceiverHoister(self, prelude).visit(stmt.iter)
                out.extend(prelude)  # the iterable is evaluated once, at loop entry
                out.append(self.visit(stmt))
                continue
            if isinstance(stmt, ast.If):
                stmt.test = MethodReceiverHoister(self, prelude).visit(stmt.test)
                out.extend(prelude)
                out.append(self.visit(stmt))
                continue
            if isinstance(stmt, ast.While):
                out.append(self.visit(stmt))
                continue
            out.append(MethodReceiverHoister(self, prelude).visit(stmt))
            out[-1:] = prelude + out[-1:]
        return out


#: numpy constructors that are the IDENTITY on an argument that is already an ndarray.
ASARRAY_IDENTITY = ("asarray", "ascontiguousarray", "asanyarray")


class DropIdentityAsarray(ast.NodeTransformer):
    """Drop ``np.asarray(x)`` when ``x`` is already an array.

    dace registers no ``asarray`` replacement at all, so the call survives into the frontend as an
    opaque object and the next method on it reports a type nobody wrote (``Method "reshape" is not
    registered for object type "Scalar"``). On an ndarray the call is numpy's own identity, so
    dropping it emits the same numbers with a receiver dace can trace. An argument of unknown rank
    keeps its call: there the constructor is doing real work.
    """

    __slots__ = ("ranks",)

    def __init__(self, ranks: dict[str, int]) -> None:
        self.ranks = ranks

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """Drop an identity ``np.asarray`` of an array."""
        self.generic_visit(node)
        if not (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in ASARRAY_IDENTITY
            and is_numpy_module(node.func.value)
        ):
            return node
        if len(node.args) != 1 or node.keywords:
            return node  # a dtype/order argument makes it a CONVERSION, not an identity
        arg = node.args[0]
        if isinstance(arg, ast.Name) and (self.ranks.get(arg.id) or 0) >= 1:
            return ast.copy_location(arg, node)
        return node


class DesugarChainedCompare(ast.NodeTransformer):
    """Split ``a < b < c`` into ``a < b and b < c`` -- dace's frontend takes one comparator only.

    Python evaluates the middle operand once; the split evaluates it twice, so this rewrites only
    when every repeated operand is a Name or a Constant. Anything else (a call, a subscript) keeps
    its chain and is refused by dace, which is the honest outcome: a duplicated side effect would
    be a miscompile, and a duplicated array read would be a second memlet.
    """

    __slots__ = ()

    def visit_Compare(self, node: ast.Compare) -> ast.expr:
        """Split a chained comparison into a conjunction of single comparisons."""
        self.generic_visit(node)
        if len(node.ops) < 2:
            return node
        operands = [node.left, *node.comparators]
        if not all(isinstance(x, (ast.Name, ast.Constant)) for x in operands[1:-1]):
            return node
        links: list[ast.expr] = [
            ast.Compare(left=copy.deepcopy(left), ops=[op], comparators=[copy.deepcopy(right)])
            for left, op, right in zip(operands, node.ops, operands[1:], strict=False)
        ]
        return ast.copy_location(ast.BoolOp(op=ast.And(), values=links), node)


def is_symbol_expr(node: ast.expr, allowed: set[str]) -> bool:
    """True iff node is a shape expression dace can evaluate as a symbol (names, int consts, + - * // %, min/max).

    A ``.shape[k]`` read is included whatever its receiver: dace's own array descriptor already
    carries a symbolic shape, so reading one axis of it is exactly as "symbol" as a name already in
    ``allowed``. In ``nblocks = -(-length // w)`` feeding a reshape, ``length`` is one array's
    ``shape[0]`` plus two symbols; excluding the read would make the whole chain look
    data-dependent and leave ``nblocks`` a plain scalar the reshape then auto-promotes and collides
    with.
    """
    if is_shape_subscript(node):
        return True
    if isinstance(node, ast.Name):
        return node.id in allowed
    if isinstance(node, ast.Constant):
        return isinstance(node.value, int)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)):
        return is_symbol_expr(node.left, allowed) and is_symbol_expr(node.right, allowed)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return is_symbol_expr(node.operand, allowed)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("min", "max"):
        return bool(node.args) and all(is_symbol_expr(a, allowed) for a in node.args)
    return False


def indent_block(text: str) -> str:
    """Indent every line of a generated body by one level."""
    return "\n".join("    " + line for line in text.splitlines())


def is_shape_subscript(node: ast.expr) -> bool:
    """True iff node is <expr>.shape[k] -- a residual .shape read of a body-local transient's dimension."""
    return isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "shape"

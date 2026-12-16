# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Array shape resolution: constructor, reduction, transpose and subscript extents, ``.shape`` reads."""

import ast
import contextlib
import copy
from collections.abc import Callable, Iterator

from hpcagent_bench.support.ordered import OrderedSet
from hpcagent_bench.translators.numpyto_common.ast_build import (
    const_int,
    map_statement_lists,
    walk_nodes,
)
from hpcagent_bench.translators.numpyto_common.emit_helpers.numpy_names import is_numpy_module
from hpcagent_bench.translators.numpyto_common.emit_helpers.tokens import IDENT_RE
from hpcagent_bench.translators.numpyto_common.frontend.body_rewrites import FoldTupleLocals
from hpcagent_bench.translators.numpyto_common.frontend.initialize import (
    SHAPE_FIRST_ARG,
    call_name,
    dtype_from_constructor,
    dtype_from_dtype_arg,
)
from hpcagent_bench.translators.numpyto_common.frontend.manifest import parse_shape_expression
from hpcagent_bench.translators.numpyto_common.frontend.shape_arith import literal_axis
from hpcagent_bench.translators.numpyto_common.ir import ArrayDesc
from hpcagent_bench.translators.numpyto_common.lib_nodes import iter_extent_of, read_axis_keepdims
from hpcagent_bench.translators.numpyto_common.limits import FIXPOINT_ROUNDS
from hpcagent_bench.translators.numpyto_common.numpy_desugar import extent_tokens, name_value_pairs, shape_table
from hpcagent_bench.translators.numpyto_common.subscripts import is_newaxis

__all__ = [
    "RETURN_REDUCTIONS",
    "alloc_call_shape",
    "apply_subscript_axes",
    "assigns_to",
    "base_shape_tokens",
    "bindings",
    "bound_token",
    "conflicting_rebind_shapes",
    "ctor_dtype_tag",
    "expr_array_dtype",
    "fold_dtype_aliases",
    "fold_extent_locals",
    "indexed_assignments",
    "is_predicate_array",
    "local_array_def",
    "resolve_array_ref",
    "resolve_extent_of",
    "resolve_shape_reads",
    "shape_from_dot_shape",
    "shape_from_expression",
    "shape_from_iter_extent",
    "shape_from_linspace_or_arange",
    "shape_from_reduction",
    "shape_from_transpose",
    "shape_tuple_string",
    "sliced_extent",
    "store_count",
    "transpose_operands",
]


def shape_from_iter_extent(node: ast.expr, known: dict[str, str], route_calls: bool = False) -> str | None:
    """Fall back to ``iter_extent_of`` to derive a shape for an array-valued BinOp/Subscript.
    With ``route_calls`` also resolves array-valued Calls; off by default because that can
    promote a return that otherwise falls back to bench_info.
    """
    accepted = (
        (ast.BinOp, ast.Subscript, ast.UnaryOp, ast.Call, ast.Compare)
        if route_calls
        else (ast.BinOp, ast.Subscript, ast.UnaryOp)
    )
    if not isinstance(node, accepted):
        return None
    # Build a shape_table compatible with iter_extent_of (Tuple of
    # tokens -- they get unparsed via const_or_name).
    table: dict[str, tuple[str, ...]] = {}
    for name, sstr in known.items():
        toks = parse_shape_expression(sstr)
        if toks:
            table[name] = toks
    ext = iter_extent_of(node, table)
    if ext is None:
        return None
    parts = [ast.unparse(e) for e in ext]
    return "(" + ", ".join(parts) + ",)" if len(parts) == 1 else "(" + ", ".join(parts) + ")"


#: Reductions whose RETURN shape is the operand's shape with the reduced
#: axis removed (or size 1 if keepdims). A full reduction (axis=None) yields a
#: scalar -- not an array output -- so it stays unpromoted.
RETURN_REDUCTIONS = {
    "sum",
    "mean",
    "prod",
    "min",
    "max",
    "var",
    "std",
    "argmin",
    "argmax",
    "any",
    "all",
    "count_nonzero",
    "median",
}


def shape_from_reduction(node: ast.expr, known: dict[str, str]) -> str | None:
    """``np.<reduction>(operand, axis=k[, keepdims=True])`` -> operand broadcast shape with axis ``k``
    removed (size 1 if keepdims); unresolvable or axis=None returns ``None``.
    """
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in RETURN_REDUCTIONS
        and is_numpy_module(node.func.value)
        and node.args
    ):
        return None
    axes, keepdims = read_axis_keepdims(node.args, node.keywords)
    if axes is None:
        return None  # full reduction -> scalar
    table: dict[str, tuple[str, ...]] = {}
    for name, sstr in known.items():
        toks = parse_shape_expression(sstr)
        if toks:
            table[name] = toks
    ext = iter_extent_of(node.args[0], table)
    if ext is None:
        return None
    n = len(ext)
    norm = {a % n for a in axes}
    if keepdims:
        new = [ast.Constant(value=1) if i in norm else ext[i] for i in range(n)]
    else:
        new = [ext[i] for i in range(n) if i not in norm]
    if not new:
        return None
    parts = [ast.unparse(e) for e in new]
    return "(" + ", ".join(parts) + ",)" if len(parts) == 1 else "(" + ", ".join(parts) + ")"


def shape_from_linspace_or_arange(node: ast.expr) -> str | None:
    """``np.linspace(start, stop, n)`` -> ``(n,)``;
    ``np.arange(stop)`` -> ``(stop,)`` -- frontend-level shape
    harvest for return-style kernel outputs that depend on a
    linspace / arange result."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
        return None
    attr = node.func.attr
    if attr == "linspace" and len(node.args) >= 3:
        return f"({ast.unparse(node.args[2])},)"
    if attr == "arange" and len(node.args) == 1:
        return f"({ast.unparse(node.args[0])},)"
    return None


def transpose_operands(node: ast.expr) -> tuple[ast.expr | None, ast.expr | None]:
    """``(base, axes)`` of ``x.T`` / ``np.transpose(x[, axes])`` / ``x.transpose([axes])``; ``base`` is
    ``None`` for anything else and ``axes`` is ``None`` when the axes are reversed."""
    if isinstance(node, ast.Attribute) and node.attr == "T":
        return node.value, None
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "transpose"):
        return None, None
    f = node.func
    if is_numpy_module(f.value) and node.args:
        return node.args[0], node.args[1] if len(node.args) > 1 else None
    if len(node.args) == 1 and isinstance(node.args[0], (ast.Tuple, ast.List)):
        return f.value, node.args[0]
    return f.value, ast.Tuple(elts=list(node.args), ctx=ast.Load()) if node.args else None


def base_shape_tokens(base: ast.expr, known: dict[str, str]) -> list[str] | None:
    """The base array's extents as strings: from ``known`` for a Name, else :func:`iter_extent_of`."""
    if isinstance(base, ast.Name):
        sstr = known.get(base.id)
        return [str(t) for t in parse_shape_expression(sstr)] if sstr else None
    table: dict[str, tuple[str, ...]] = {}
    for name, sstr in known.items():
        tk = parse_shape_expression(sstr)
        if tk:
            table[name] = tk
    ext = iter_extent_of(base, table)
    return [ast.unparse(e) for e in ext] if ext else None


def shape_from_transpose(node: ast.expr, known: dict[str, str]) -> str | None:
    """The shape of a transposed view (materialised into a fresh buffer when returned): the base
    shape reversed, or permuted by explicit literal axes."""
    base, axes_node = transpose_operands(node)
    if base is None:
        return None
    toks = base_shape_tokens(base, known)
    if not toks:
        return None
    if axes_node is None:
        new = list(reversed(toks))
    else:
        if not isinstance(axes_node, (ast.Tuple, ast.List)):
            return None
        perm = [e.value for e in axes_node.elts if isinstance(e, ast.Constant) and isinstance(e.value, int)]
        if len(perm) != len(toks) or sorted(perm) != list(range(len(toks))):
            return None
        new = [toks[p] for p in perm]
    return "(" + ", ".join(new) + ",)" if len(new) == 1 else "(" + ", ".join(new) + ")"


def shape_from_dot_shape(node: ast.expr, known: dict[str, str]) -> str | None:
    """Resolve constructor calls of the form ``np.zeros(C.shape, ...)``
    by looking ``C`` up in the so-far shape table."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in SHAPE_FIRST_ARG):
        return None
    if not node.args:
        return None
    first = node.args[0]
    if isinstance(first, ast.Attribute) and first.attr == "shape" and isinstance(first.value, ast.Name):
        return known.get(first.value.id)
    return None


def index_array_names(sub_slice: ast.expr, shape_of: Callable[[ast.Name], tuple | None]) -> set[str]:
    """The bare names indexing ``sub_slice`` that ``shape_of`` sizes as arrays, not scalars."""
    axes = sub_slice.elts if isinstance(sub_slice, ast.Tuple) else [sub_slice]
    return {ax.id for ax in axes if isinstance(ax, ast.Name) and shape_of(ax)}


def apply_subscript_axes(dims: list[str], sub_slice: ast.expr, index_arrays: set[str]) -> list[str]:
    """Result shape of subscripting a ``dims``-shaped array with ``sub_slice``: Slice keeps the
    dimension, integer index drops it, trailing axes are kept, ``...`` expands to the remaining
    whole axes. Returns ``[]`` for an axis indexed by a mask or a name in ``index_arrays``.
    """
    axes: list[ast.expr] = list(sub_slice.elts) if isinstance(sub_slice, ast.Tuple) else [sub_slice]
    ell = [i for i, ax in enumerate(axes) if isinstance(ax, ast.Constant) and ax.value is Ellipsis]
    if ell:
        # Counted over the axes that CONSUME a source dimension: a newaxis consumes none, so
        # including one here makes the ellipsis stand for one axis too few.
        consuming = sum(1 for ax in axes if not is_newaxis(ax)) - 1
        axes = axes[: ell[0]] + [ast.Slice()] * max(0, len(dims) - consuming) + axes[ell[0] + 1 :]
    kept: list[str] = []
    source = 0
    for ax in axes:
        # ``None``/``np.newaxis`` inserts a size-1 axis and consumes no source dim; positional
        #: walk against ``dims`` otherwise dropped a dimension.
        if is_newaxis(ax):
            kept.append("1")
            continue
        if source >= len(dims):
            break
        dim = dims[source]
        source += 1
        if not isinstance(ax, ast.Slice):
            if isinstance(ax, ast.Compare) or (isinstance(ax, ast.Name) and ax.id in index_arrays):
                return []
            continue
        extent = sliced_extent(dim, ax)
        # A slice that cannot be sized is an unresolvable shape; returning the SOURCE dim is a
        # wrong resolved extent (allocates wrong sizes).
        if extent is None:
            return []
        kept.append(extent)
    kept.extend(dims[source:])
    return kept


def bound_token(node: ast.expr, dim: str) -> str:
    """A slice bound as an extent token, resolving a negative literal against ``dim``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and node.value < 0:
        return f"({dim}) - {-node.value}"
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
    ):
        return f"({dim}) - {node.operand.value}"
    return ast.unparse(node)


def sliced_extent(dim: str, sl: ast.Slice) -> str | None:
    """Extent of a ``dim``-long axis under ``sl``, or ``None`` when unresolvable. Whole-axis slice
    keeps dim; bounded/strided is ``ceil((stop - start) / step)``; negative or non-literal step
    is refused.
    """
    if sl.lower is None and sl.upper is None and sl.step is None:
        return dim
    step = 1
    if sl.step is not None:
        literal_step = const_int(sl.step)
        if literal_step is None or literal_step < 1:
            return None
        step = literal_step
    start = "0" if sl.lower is None else bound_token(sl.lower, dim)
    stop = f"{dim}" if sl.upper is None else bound_token(sl.upper, dim)
    span = stop if start == "0" else f"({stop}) - ({start})"
    return span if step == 1 else f"(({span}) + {step - 1}) // {step}"


def ctor_dtype_tag(fn: ast.FunctionDef, node: ast.expr, arr_by: dict[str, ArrayDesc], seen: set[str] | None) -> str:
    """The dtype tag a constructor's ``dtype=<node>`` kwarg names, following ``x.dtype`` through
    the alias chain. Refuses unknown forms rather than storing a bogus tag.
    """
    tag = dtype_from_dtype_arg(node)
    if tag is not None:
        return tag
    if isinstance(node, ast.Attribute) and node.attr == "dtype":
        res = resolve_array_ref(fn, node.value, arr_by, seen)
        if res is not None:
            return res[1]
    raise NotImplementedError(
        f"np.zeros/empty/ones(..., dtype={ast.unparse(node)}): the dtype expression "
        f"does not resolve to a known dtype, so the buffer's width is unknown"
    )


#: A statement that binds a name: an assignment, an augmented assignment, or a ``for`` loop.
Binding = ast.Assign | ast.AugAssign | ast.For

#: The function :func:`indexed_assignments` has indexed, with its bindings and store counts by name.
ASSIGNMENT_INDEX: list[tuple[ast.FunctionDef, dict[str, list[Binding]], dict[str, int]]] = []


def indexed_frame(fn: ast.FunctionDef) -> tuple[ast.FunctionDef, dict[str, list[Binding]], dict[str, int]] | None:
    """The open :func:`indexed_assignments` frame of ``fn``, or ``None`` when no sweep indexed it."""
    return next((frame for frame in reversed(ASSIGNMENT_INDEX) if frame[0] is fn), None)


def bound_names(node: ast.AST) -> OrderedSet[str]:
    """The names ``node`` binds when it is a :data:`Binding`: every name stored in its targets (an unpacked one
    included), none for any other node."""
    if isinstance(node, ast.Assign):
        targets: list[ast.expr] = list(node.targets)
    elif isinstance(node, (ast.AugAssign, ast.For)):
        targets = [node.target]
    else:
        return OrderedSet()
    return OrderedSet(
        n.id for t in targets for n in walk_nodes(t) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    )


@contextlib.contextmanager
def indexed_assignments(fn: ast.FunctionDef) -> Iterator[None]:
    """Answer :func:`bindings` and :func:`assigns_to` for ``fn`` from one cached walk (a per-query sweep over a kernel's helpers was a third of parse time)."""
    if indexed_frame(fn) is not None:
        yield
        return
    index: dict[str, list[Binding]] = {}
    stores: dict[str, int] = {}
    for node in walk_nodes(fn):
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.For)):
            for name in bound_names(node):
                index.setdefault(name, []).append(node)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            stores[node.id] = stores.get(node.id, 0) + 1
    ASSIGNMENT_INDEX.append((fn, index, stores))
    try:
        yield
    finally:
        ASSIGNMENT_INDEX.pop()


def store_count(fn: ast.FunctionDef, name: str) -> int:
    """How many times ``name`` is stored to anywhere in ``fn`` (an assignment target, an unpacked or loop target, a walrus)."""
    frame = indexed_frame(fn)
    if frame is not None:
        return frame[2].get(name, 0)
    return sum(1 for n in walk_nodes(fn) if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store))


def bindings(fn: ast.FunctionDef, name: str) -> list[Binding]:
    """Every statement of ``fn`` that binds ``name`` (:func:`bound_names`), in walk order. A walrus, a ``with`` or an
    ``except`` binds it too and is not listed: compare with :func:`store_count` for whether these are all."""
    frame = indexed_frame(fn)
    if frame is not None:
        return list(frame[1].get(name, ()))
    return [
        node
        for node in walk_nodes(fn)
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.For)) and name in bound_names(node)
    ]


def assigns_to(fn: ast.FunctionDef, name: str) -> list[ast.Assign]:
    """Every ``name = <value>`` in ``fn``, in walk order, a chained ``name = other = <value>`` included.

    Collected ONCE per name: :func:`resolve_array_ref` needs it for the allocation and for the
    alias chase, and recurses down the alias chain.
    """
    return [
        node
        for node in bindings(fn, name)
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
    ]


def local_array_def(
    fn: ast.FunctionDef,
    name: str,
    arr_by: dict[str, ArrayDesc],
    seen: set[str] | None = None,
    assigns: list[ast.Assign] | None = None,
) -> tuple[list[ast.expr], str] | None:
    """Shape AST list and dtype of a local from its ``np.zeros/empty/ones`` definition, or ``None``;
    used to size out-param temps for helper writes into a local slice.
    """
    for node in assigns_to(fn, name) if assigns is None else assigns:
        if not isinstance(node.value, ast.Call):
            continue
        f = node.value.func
        fname = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
        if fname in ("zeros", "empty", "ones") and node.value.args:
            shp = node.value.args[0]
            dims = list(shp.elts) if isinstance(shp, ast.Tuple) else [shp]
            dtype = "float64"
            for kw in node.value.keywords:
                if kw.arg == "dtype":
                    dtype = ctor_dtype_tag(fn, kw.value, arr_by, seen)
            return dims, dtype
    return None


def alloc_call_shape(call: ast.Call) -> tuple[str, ...] | None:
    """Shape of a direct ``np.zeros/empty/ones(<shape>, ...)`` call, or ``None`` for anything else."""
    f = call.func
    fname = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
    if fname not in ("zeros", "empty", "ones") or not call.args:
        return None
    shp = call.args[0]
    dims = list(shp.elts) if isinstance(shp, ast.Tuple) else [shp]
    return tuple(ast.unparse(d) for d in dims)


def shape_tuple_string(tokens: tuple[str, ...]) -> str:
    """Shape tokens as the parenthesised string the harvest's helpers read (1-D keeps its comma)."""
    inner = ", ".join(str(t) for t in tokens)
    return f"({inner},)" if len(tokens) == 1 else f"({inner})"


def expr_array_dtype(node: ast.expr, arr_by: dict[str, ArrayDesc]) -> str | None:
    """Dtype of an array expression: the first declared array it reads or an explicit cast's dtype;
    ``None`` otherwise (no guessing, since width decides the buffer).
    """
    cast = dtype_from_constructor(node)
    if cast is not None:
        return cast
    # The condition of ``np.where(cond, a, b)`` selects, it does not type the result: ``eta = np.where(cold, f(t), 0.0)``
    # is a float array, not the bool its mask is (icon_graupel_rates).
    conditions = {
        id(sub.args[0])
        for sub in walk_nodes(node)
        if isinstance(sub, ast.Call) and call_name(sub) == "where" and len(sub.args) == 3
    }
    skipped = {id(inner) for sub in walk_nodes(node) if id(sub) in conditions for inner in walk_nodes(sub)}
    for sub in walk_nodes(node):
        if isinstance(sub, ast.Name) and sub.id in arr_by and id(sub) not in skipped:
            return arr_by[sub.id].dtype
    return None


#: numpy calls whose result is a list of selected positions, so its length is data.
SELECTION_CALLS = frozenset({"nonzero", "flatnonzero", "argwhere", "where"})


def refuse_selected_rows(fn: ast.FunctionDef, node: ast.expr) -> None:
    """Raise when ``node`` indexes an array with positions selected by data (``x[rows]``,
    ``rows = np.nonzero(m)[0]``): the extent is not nameable, so the broadcast join would size
    wrongly; the helper must be inlined.
    """
    for sub in walk_nodes(node):
        if not isinstance(sub, ast.Subscript):
            continue
        for index in walk_nodes(sub.slice):
            if not (isinstance(index, ast.Name) and isinstance(index.ctx, ast.Load)):
                continue
            for assign in assigns_to(fn, index.id):
                for call in walk_nodes(assign.value):
                    if isinstance(call, ast.Call) and call_name(call) in SELECTION_CALLS:
                        raise NotImplementedError(
                            f"the extent of {ast.unparse(node)!r} is the number of rows {index.id!r} selects, which "
                            f"no symbol names; the helper taking it must be inlined into its caller"
                        )


def is_predicate_array(node: ast.expr) -> bool:
    """Whether ``node`` is a mask by construction (comparison or &/|/^/~/not of masks); dtype is bool whatever the first array is."""
    if isinstance(node, ast.Compare):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
        return is_predicate_array(node.left) and is_predicate_array(node.right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Invert, ast.Not)):
        return is_predicate_array(node.operand)
    return False


def shape_from_expression(
    fn: ast.FunctionDef, node: ast.expr, arr_by: dict[str, ArrayDesc], seen: set[str] | None = None
) -> tuple[tuple[str, ...], str] | None:
    """``(shape, dtype)`` of an array-valued expression (e.g. local bound from ``np.transpose(...)``),
    or ``None`` when unresolvable.
    """
    if not isinstance(node, (ast.Call, ast.BinOp, ast.UnaryOp, ast.Compare)):
        return None
    refuse_selected_rows(fn, node)
    # Declared arrays only. The body-wide shape harvest resolves more, but it reaches this
    # resolver back through the constructor dtype path, and a table built per unresolved
    # expression re-sweeps the whole body -- neither is worth what it adds here.
    declared = {n: shape_tuple_string(tuple(str(s) for s in a.shape)) for n, a in arr_by.items()}
    # A kernel local operand carries a shape too: the broadcast join silently drops axes of
    # an unresolvable name, mis-sizing helper temps. Resolved through the same chase as the
    # caller (``seen`` guards recursion); dtype reads the locals too.
    known = dict(arr_by)
    for operand in walk_nodes(node):
        if isinstance(operand, ast.Name) and operand.id not in declared:
            local = resolve_array_ref(fn, operand, arr_by, seen)
            if local is not None:
                declared[operand.id] = shape_tuple_string(tuple(str(s) for s in local[0]))
                known[operand.id] = ArrayDesc(name=operand.id, dtype=local[1], shape=tuple(str(s) for s in local[0]))
    # A comparison is a mask whatever it compares: ``safe_div(a, b, b > 0.0, 1.0)`` hands the helper a bool array.
    dtype = "bool" if is_predicate_array(node) else expr_array_dtype(node, known)
    if dtype is None:
        return None
    shape_str = shape_from_iter_extent(node, declared, route_calls=True)
    if shape_str is None:
        return None
    toks = parse_shape_expression(shape_str)
    return (toks, dtype) if toks else None


def resolve_array_ref(
    fn: ast.FunctionDef, node: ast.expr, arr_by: dict[str, ArrayDesc], seen: set[str] | None = None
) -> tuple[tuple[str, ...], str] | None:
    """``(shape, dtype)`` of an array-valued expression, or ``None``. Handles a declared param, a
    local allocation, a bare alias (chased through the whole chain), and a slice of those.
    """
    if isinstance(node, ast.Subscript) and isinstance(node.value, (ast.Name, ast.Subscript)):
        # A chain of subscripts (``psi_frag[f][..., 0]``) is array-valued too; otherwise its
        # extents stay spelled ``local.shape[k]``.
        base = resolve_array_ref(fn, node.value, arr_by, seen)
        if base is None:
            return None
        shape, dtype = base
        indices = index_array_names(node.slice, lambda n: (resolve_array_ref(fn, n, arr_by, seen) or ((),))[0])
        kept = apply_subscript_axes(list(shape), node.slice, indices)
        return (tuple(kept), dtype) if kept else None
    if not isinstance(node, ast.Name):
        return shape_from_expression(fn, node, arr_by, seen)
    name = node.id
    if name in arr_by:
        a = arr_by[name]
        return a.shape, a.dtype
    seen = set(seen) if seen else set()
    if name in seen:
        return None  # alias cycle -- cannot happen from real source, just a guard
    seen.add(name)
    assigns = assigns_to(fn, name)  # one walk; the allocation and the alias chase both read it
    loc = local_array_def(fn, name, arr_by, seen, assigns)  # a kernel-local array (np.zeros(...))
    if loc is not None:
        dims, dtype = loc
        return tuple(ast.unparse(d) for d in dims), dtype
    if assigns:  # a bare alias (``__rb_x = __inl1_out``) -- chase its FIRST definition
        return resolve_array_ref(fn, assigns[0].value, arr_by, seen)
    return None


def fold_dtype_aliases(fn: ast.FunctionDef) -> None:
    """Fold ``d = x.dtype`` into every read of ``d``, then drop the binding; ``.dtype`` has no
    native spelling and consumers match the ``x.dtype`` attribute directly. Only a name bound
    exactly once to a bare ``.dtype`` read is folded.
    """
    stores = binding_counts(fn)

    def bind_of(stmt: ast.stmt) -> tuple[str, ast.Attribute] | None:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)):
            return None
        value = stmt.value
        if not (isinstance(value, ast.Attribute) and value.attr == "dtype"):
            return None
        name = stmt.targets[0].id
        return (name, value) if stores.get(name) == 1 else None

    aliases = dict(b for b in (bind_of(s) for s in walk_nodes(fn) if isinstance(s, ast.stmt)) if b is not None)
    if not aliases:
        return

    class Fold(ast.NodeTransformer):
        __slots__ = ()

        def visit_Name(self, node: ast.Name) -> ast.AST:
            value = aliases.get(node.id) if isinstance(node.ctx, ast.Load) else None
            return ast.copy_location(copy.deepcopy(value), node) if value is not None else node

    map_statement_lists(fn, lambda block: [s for s in block if bind_of(s) is None])
    Fold().visit(fn)
    ast.fix_missing_locations(fn)


def binding_counts(fn: ast.FunctionDef) -> dict[str, int]:
    """How many times each name is stored or deleted in ``fn``, whatever the binding form."""
    counts: dict[str, int] = {}
    for node in walk_nodes(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            counts[node.id] = counts.get(node.id, 0) + 1
    return counts


def resolve_shape_reads(fn: ast.FunctionDef, arr_by: dict[str, ArrayDesc]) -> list[str]:
    """Rewrite every ``x.shape[k]`` in ``fn`` to the manifest-declared extent.

    Emitters have no buffer descriptor, so a shape read must be gone; :func:`resolve_array_ref`
    carries the declared shape through allocations, aliases and slices. Left in place, the read
    forks the spelling of one extent and makes lowering's rebind check refuse the kernel. Runs
    to a fixpoint and returns reads that did not resolve; nothing is guessed.
    """

    seed = {n: tuple(str(s) for s in a.shape) for n, a in arr_by.items()}
    # Store context, not "an Assign whose target is a Name": the CheFSI swap
    # ``X, Y, sigma = Y, Ynew, sigma_new`` rebinds all three through a TUPLE target, and counting
    # only Name targets reported every one of them as bound exactly once.
    rebound = frozenset(n for n, c in binding_counts(fn).items() if c > 1)
    tuple_locals = frozenset(n for n, v in name_value_pairs(fn) if isinstance(v, (ast.Tuple, ast.List)))

    class Rewriter(ast.NodeTransformer):
        __slots__ = ("changed", "shapes", "unresolved")

        def __init__(self, shapes: dict[str, tuple[str, ...]]) -> None:
            self.shapes = shapes
            self.changed = False
            self.unresolved: list[str] = []

        def extent(self, node: ast.expr) -> tuple[str, ...] | None:
            try:
                return resolve_extent_of(fn, node, arr_by, self.shapes, rebound, tuple_locals)
            except NotImplementedError:
                # The resolver refuses constructions it cannot type; this pass only needs the shape half
                # and must leave the refusal to the site that owns it.
                return None

        def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
            base = node.value
            if not (isinstance(base, ast.Attribute) and base.attr == "shape"):
                self.generic_visit(node)
                return node
            # Resolve ``.shape`` BEFORE descending and leave unresolved ones whole: expanding to a
            # tuple literal under a non-literal index would leave a runtime tuple.
            axis = literal_axis(node.slice)
            shape = self.extent(base.value) if axis is not None else None
            if axis is None or shape is None or axis >= len(shape) or axis < -len(shape):
                self.unresolved.append(ast.unparse(node))
                return node
            self.changed = True
            return ast.copy_location(ast.parse(str(shape[axis]), mode="eval").body, node)

        def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
            """A whole ``x.shape`` becomes the tuple of its declared extents; a bare shape local otherwise
            reads as one dimension and yields wrong ranks.
            """
            self.generic_visit(node)
            if node.attr != "shape":
                return node
            shape = self.extent(node.value)
            # An empty extent is missing evidence, not rank 0; folding it yields ``()[k]``.
            if not shape:
                self.unresolved.append(ast.unparse(node))
                return node
            self.changed = True
            elts = [ast.parse(str(tok), mode="eval").body for tok in shape]
            return ast.copy_location(ast.Tuple(elts=elts, ctx=ast.Load()), node)

    # The table and the rewrite are one fixpoint: a local's extent may be spelled through a
    # shape read. Each round rebuilds the table from a body one level more resolved. The tuple
    # fold belongs inside the loop so ``reshape(shp)`` sees a tuple, not one dimension.
    params = {a.arg for a in fn.args.args}
    unresolved: list[str] = []
    for unused in range(FIXPOINT_ROUNDS):
        rw = Rewriter(shape_table(fn, seed))
        rw.visit(fn)
        ast.fix_missing_locations(fn)
        folder = FoldTupleLocals(params)
        folder.collect(fn)
        folder.visit(fn)
        ast.fix_missing_locations(fn)
        fold_extent_locals(fn, arr_by)
        unresolved = rw.unresolved
        if not rw.changed:
            break
    return unresolved


def resolve_extent_of(
    fn: ast.FunctionDef,
    node: ast.expr,
    arr_by: dict[str, ArrayDesc],
    shapes: dict[str, tuple[str, ...]],
    rebound: frozenset[str] = frozenset(),
    tuple_locals: frozenset[str] = frozenset(),
) -> tuple[str, ...] | None:
    """Shape tokens of an array-valued expression, forward table first, or ``None``.

    Shape only (no placeholder dtype). A Name is answered by the table or nobody: the fallback
    walks backward to the first definition, which is wrong for a name bound several times.
    """

    def usable(shape: tuple[str, ...] | None) -> tuple[str, ...] | None:
        # Same two rejects as the table's own: a token still spelled as a shape read is the extent
        # under another name, and a token naming a tuple-valued local is a whole rank collapsed
        # into one dimension.
        if shape is None:
            return None
        toks = tuple(str(t) for t in shape)
        return None if any(".shape" in t or t in tuple_locals for t in toks) else toks

    if isinstance(node, ast.Name):
        if node.id in arr_by:
            return tuple(str(s) for s in arr_by[node.id].shape)
        got = shapes.get(node.id)
        return tuple(got) if got is not None else None
    if isinstance(node, ast.Subscript) and isinstance(node.value, (ast.Name, ast.Subscript)):
        base = resolve_extent_of(fn, node.value, arr_by, shapes, rebound, tuple_locals)
        if base is not None:
            indices = index_array_names(
                node.slice, lambda n: resolve_extent_of(fn, n, arr_by, shapes, rebound, tuple_locals)
            )
            kept = apply_subscript_axes(list(base), node.slice, indices)
            if kept:
                return tuple(kept)
    else:
        ext = extent_tokens(node, shapes, tuple_locals)
        if ext is not None:
            return ext
    res = resolve_array_ref(fn, node, arr_by)
    return usable(None if res is None else res[0])


def fold_extent_locals(fn: ast.FunctionDef, arr_by: dict[str, ArrayDesc]) -> None:
    """Substitute away a scalar local bound once to a declared extent symbol/expression built from
    declared symbols. Eliminates duplicate spellings of one ABI extent before rebind checks.
    """
    symbols = {ident for a in arr_by.values() for tok in a.shape for ident in IDENT_RE.findall(str(tok))}
    if not symbols:
        return
    # Store context, not "a name somewhere in a target": ``row[i % nb0] += w`` writes ``row`` and
    # only READS ``nb0``, so counting the whole target subtree makes an index look rebound.
    bound = binding_counts(fn)
    params = {a.arg for a in fn.args.args}
    defs: dict[str, ast.expr] = {}
    for node in walk_nodes(fn):
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
            continue
        name = node.targets[0].id
        if name in params or name in arr_by or bound.get(name, 0) != 1:
            continue
        # Alias folding is only for a single declared SYMBOL (a second name for one extent),
        # not expressions like ``H_out = H - K + 1``.
        if isinstance(node.value, ast.Name) and node.value.id in symbols:
            defs[name] = node.value
    if not defs:
        return

    class Folder(ast.NodeTransformer):
        __slots__ = ()

        def visit_Assign(self, node: ast.Assign) -> ast.AST:
            # The defining store itself keeps its name; a dead scalar store costs nothing and
            # removing it here would race the passes that still read the definition.
            node.value = self.visit(node.value)
            return node

        def visit_Name(self, node: ast.Name) -> ast.AST:
            src = defs.get(node.id)
            if src is None or not isinstance(node.ctx, ast.Load):
                return node
            return ast.copy_location(ast.parse(ast.unparse(src), mode="eval").body, node)

    Folder().visit(fn)
    ast.fix_missing_locations(fn)


def conflicting_rebind_shapes(
    fn: ast.FunctionDef, node: ast.expr, arr_by: dict[str, ArrayDesc], ignore: ast.Assign | None = None
) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """Two disagreeing shapes for ``node``, or ``None`` when it resolves to one.

    :func:`resolve_array_ref` follows only the first binding, which is wrong for a local rebound
    to differently shaped arrays. Only bare local Names are checked.
    """
    if not isinstance(node, ast.Name) or node.id in arr_by:
        return None
    shapes: list[tuple[str, ...] | None] = []
    with indexed_assignments(fn):
        for stmt in assigns_to(fn, node.id):
            # ``ignore`` is the site under construction. ``X = h(X, ...)`` always rebinds X, and its own result
            # is exactly what is not resolvable yet -- counting it would make every in-place call
            # look like a disagreement with itself.
            if stmt is ignore or len(stmt.targets) != 1:
                continue
            res = resolve_array_ref(fn, stmt.value, arr_by, {node.id})
            if res is None and isinstance(stmt.value, ast.Call):
                # Spell out a direct ``np.zeros`` binding's shape here: otherwise a local allocated and
                # rebound from a call has two unresolvable bindings collapsing to one unknown.
                alloc = alloc_call_shape(stmt.value)
                res = (alloc, "") if alloc is not None else None
            shape = res[0] if res is not None else None
            if shape not in shapes:
                shapes.append(shape)
    if len(shapes) < 2:
        return None
    # An UNRESOLVABLE rebind (``h = _maxpool2d(h, 2, 2)``, whose shape only exists once the call
    # is lowered) is a disagreement too: nothing here proves it kept the shape the first binding
    # gave, and assuming it did is what emitted a pooling body sized for its input.
    pair = [s if s is not None else ("<unresolved>",) for s in shapes[:2]]
    return (pair[0], pair[1])

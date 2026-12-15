# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Kept helpers that return a tuple: one out-parameter per element, bound by every ``a, b = h(...)`` call site.

A C or Fortran function has one result, so a tuple has no return slot. Each element gets an out-parameter
sized like a callee-sized array return (:class:`TupleElement`), a scalar element a one-element buffer, and the
call site binds the buffers to its targets. A call whose result is discarded needs none of this: the returns
are dropped, which is the whole effect of a helper that updates its arguments in place and returns them.
"""

import ast
import dataclasses
from collections.abc import Sequence

from hpcagent_bench.translators.numpyto_common.ast_build import name_, store_, walk_nodes
from hpcagent_bench.translators.numpyto_common.frontend.callsite import alloc_dtype
from hpcagent_bench.translators.numpyto_common.frontend.helper_params import (
    boolean_valued_argument,
    infer_helper_params,
    integer_valued_argument,
)
from hpcagent_bench.translators.numpyto_common.frontend.helper_shapes import (
    extent_operands_resolved,
    extent_table,
    rank_folded_copy,
    scalar_value_names,
)
from hpcagent_bench.translators.numpyto_common.frontend.shapes import resolve_array_ref
from hpcagent_bench.translators.numpyto_common.ir import ArrayDesc, ScalarDesc, SymbolDesc, descs
from hpcagent_bench.translators.numpyto_common.lib_nodes import iter_extent_of

__all__ = [
    "TupleElement",
    "build_tuple_callsite_stmts",
    "drop_tuple_returns",
    "expand_forwarded_tuples",
    "rewrite_tuple_returns_to_outparams",
    "tuple_arity",
    "tuple_elements",
]

#: The extent of the one-element buffer that carries a scalar element.
SCALAR_BUFFER = "1"


@dataclasses.dataclass(frozen=True, slots=True)
class TupleElement:
    """One element of a returned tuple: the out-parameter's extent and dtype. ``scalar`` marks a one-element buffer."""

    shape: tuple[str, ...]
    dtype: str
    scalar: bool


def tuple_returns(hfn: ast.FunctionDef) -> list[ast.Tuple]:
    """Every returned tuple of ``hfn``, in source order."""
    return [n.value for n in walk_nodes(hfn) if isinstance(n, ast.Return) and isinstance(n.value, ast.Tuple)]


def returned_arity(hfn: ast.FunctionDef) -> int | None:
    """The element count of the first tuple ``hfn`` returns, ``None`` when it returns none."""
    tuples = tuple_returns(hfn)
    return len(tuples[0].elts) if tuples else None


def expand_forwarded_tuples(helper_defs: Sequence[ast.FunctionDef]) -> None:
    """``return g(...)`` where ``g`` returns a tuple -> ``t0, t1 = g(...)`` and ``return t0, t1``.

    A helper that hands on its callee's tuple has the callee's elements to give, and the out-parameters it
    needs are one per element, so the elements are named where the call is made. Repeated until no
    forwarding is left, since a helper can forward to a helper that itself forwards."""
    arity = {h.name: n for h in helper_defs if (n := returned_arity(h)) is not None}
    forwarded = 0
    changed = True
    while changed:
        changed = False
        for hdef in helper_defs:

            class Forward(ast.NodeTransformer):
                __slots__ = ()

                def visit_Return(self, node: ast.Return) -> ast.stmt | list[ast.stmt]:
                    """Name the elements of a returned tuple-returning call, and return them."""
                    nonlocal forwarded
                    call = node.value
                    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in arity):
                        return node
                    forwarded += 1
                    names = [f"__fwd{forwarded}_{k}" for k in range(arity[call.func.id])]
                    bind = ast.Assign(targets=[ast.Tuple(elts=[store_(n) for n in names], ctx=ast.Store())], value=call)
                    ret = ast.Return(value=ast.Tuple(elts=[name_(n) for n in names], ctx=ast.Load()))
                    return [ast.copy_location(bind, node), ast.copy_location(ret, node)]

            before = forwarded
            Forward().visit(hdef)
            if forwarded != before:
                ast.fix_missing_locations(hdef)
                arity.setdefault(hdef.name, returned_arity(hdef) or 0)
                changed = True


def tuple_arity(hfn: ast.FunctionDef) -> int | None:
    """The element count of the tuple ``hfn`` returns, ``None`` when it returns none.

    Every value-returning ``return`` has to be a tuple of that count: a helper that returns a tuple on one path
    and something else on another has no one set of out-parameters."""
    values = [n.value for n in walk_nodes(hfn) if isinstance(n, ast.Return) and n.value is not None]
    tuples = tuple_returns(hfn)
    if not tuples:
        return None
    arities = {len(t.elts) for t in tuples}
    if len(tuples) != len(values) or len(arities) != 1:
        raise NotImplementedError(
            f"helper {hfn.name!r} returns tuples of different lengths or a tuple on one path and a "
            f"single value on another; its out-parameters have no one layout"
        )
    return arities.pop()


def drop_tuple_returns(hfn: ast.FunctionDef) -> None:
    """``return a, b`` -> ``return``, for a helper whose every caller discards the result."""

    class Drop(ast.NodeTransformer):
        __slots__ = ()

        def visit_Return(self, node: ast.Return) -> ast.stmt:
            """Return nothing where a tuple was returned."""
            if isinstance(node.value, ast.Tuple):
                return ast.copy_location(ast.Return(value=None), node)
            return node

    Drop().visit(hfn)
    ast.fix_missing_locations(hfn)


def rewrite_tuple_returns_to_outparams(hfn: ast.FunctionDef, outs: Sequence[str]) -> None:
    """``return a, b`` -> ``out0[:] = a``, ``out1[:] = b``, ``return``: each element is written into its buffer."""

    class Write(ast.NodeTransformer):
        __slots__ = ()

        def visit_Return(self, node: ast.Return) -> ast.stmt | list[ast.stmt]:
            """Store each element of a returned tuple, then return nothing."""
            if not isinstance(node.value, ast.Tuple):
                return node
            stores: list[ast.stmt] = [
                ast.Assign(
                    targets=[
                        ast.Subscript(
                            value=name_(out), slice=ast.Slice(lower=None, upper=None, step=None), ctx=ast.Store()
                        )
                    ],
                    value=element,
                )
                for out, element in zip(outs, node.value.elts, strict=True)
            ]
            stores.append(ast.Return(value=None))
            for stmt in stores:
                ast.copy_location(stmt, node)
            return stores

    Write().visit(hfn)
    ast.fix_missing_locations(hfn)


def scalar_dtype(
    value: ast.expr, hfn: ast.FunctionDef, sca_by: dict[str, ScalarDesc], sym_by: dict[str, SymbolDesc]
) -> str:
    """The dtype of a scalar element: ``bool`` for a predicate, ``int64`` for integer arithmetic, else ``float64``."""
    if boolean_valued_argument(value, hfn, sca_by):
        return "bool"
    return "int64" if integer_valued_argument(value, hfn, sca_by, sym_by) else "float64"


def tuple_elements(
    hfn: ast.FunctionDef,
    pnames: list[str],
    args: Sequence[ast.expr],
    arr_by: dict[str, ArrayDesc],
    sca_by: dict[str, ScalarDesc],
    sym_by: dict[str, SymbolDesc],
    fn: ast.FunctionDef,
    helper_defs: Sequence[ast.FunctionDef],
) -> list[TupleElement]:
    """The out-parameter layout of ``hfn``'s returned tuple, sized from its body against this call's arguments.

    An element is an array when its extent resolves (a local allocation, or the extent calculus over the
    parameters' shapes) and a scalar when its operands all resolve and it has none. One that does neither is
    refused: its out-parameter would be a guess. Every return has to agree on each element's layout."""
    arrays, scalars, symbols = infer_helper_params(pnames, args, arr_by, sca_by, sym_by, fn)
    folded = rank_folded_copy(hfn, arrays, scalars, symbols, helper_defs)
    returned = tuple_returns(folded)
    table = extent_table(folded, arrays, scalars, symbols, helper_defs)
    scalar_names = scalar_value_names(folded, {d.name for d in descs(scalars, symbols)})
    harr_by = {a.name: a for a in arrays}
    sca_by = {s.name: s for s in scalars}
    sym_by = {s.name: s for s in symbols}
    default_dtype = arrays[0].dtype if arrays else "float64"
    layouts: list[TupleElement] = []
    for k in range(len(returned[0].elts)):
        seen: set[TupleElement] = set()
        for ret in returned:
            value = ret.elts[k]
            ref = resolve_array_ref(folded, value, harr_by)
            if ref is not None:
                seen.add(TupleElement(tuple(ref[0]), ref[1], scalar=False))
                continue
            if not extent_operands_resolved(value, table, scalar_names):
                raise NotImplementedError(
                    f"helper {hfn.name!r} returns {ast.unparse(value)!r} as element {k} of a tuple, "
                    f"and its extent does not resolve, so no out-parameter can be sized for it"
                )
            extent = iter_extent_of(value, table)
            if extent is None:
                seen.add(TupleElement((SCALAR_BUFFER,), scalar_dtype(value, folded, sca_by, sym_by), scalar=True))
            else:
                seen.add(TupleElement(tuple(ast.unparse(d) for d in extent), default_dtype, scalar=False))
        if len(seen) != 1:
            raise NotImplementedError(
                f"helper {hfn.name!r} returns element {k} of its tuple with more than one extent or dtype; "
                f"one out-parameter cannot carry both"
            )
        layouts.append(seen.pop())
    return layouts


def build_tuple_callsite_stmts(
    targets: Sequence[ast.expr | None],
    call: ast.Call,
    elements: Sequence[TupleElement],
    shapes: Sequence[Sequence[str]],
    hidx: str,
    live_buffers: frozenset[str],
    reads: frozenset[str],
) -> list[ast.stmt]:
    """The statements of one ``a, b = h(...)`` call: allocate a buffer per element, call, bind the targets.

    ``targets`` holds the unpacked target of each element (``None`` for a discarded one, ``_`` included);
    ``shapes`` the element extents in the caller's vocabulary. A bare array name the call does not read is
    filled in place (and allocated, when it is no declared array of the caller); everything else goes
    through a temporary and a copy, as a slice target of an array return does. The buffers follow the arguments
    of ``call``."""
    pre: list[str] = []
    post: list[str] = []
    outs: list[str] = []
    for k, (target, element, shape) in enumerate(zip(targets, elements, shapes, strict=True)):
        alloc = f"np.empty(({', '.join(shape)},), dtype={alloc_dtype(element.dtype)})"
        direct = isinstance(target, ast.Name) and not element.scalar and target.id not in reads and target.id != "_"
        if direct:
            assert isinstance(target, ast.Name)
            if target.id not in live_buffers:
                pre.append(f"{target.id} = {alloc}")
            outs.append(target.id)
            continue
        tmp = f"__hret_tmp_{hidx}_{k}"
        pre.append(f"{tmp} = {alloc}")
        outs.append(tmp)
        if target is not None and not (isinstance(target, ast.Name) and target.id == "_"):
            post.append(f"{ast.unparse(target)} = {tmp}{'[0]' if element.scalar else ''}")
    # A new call: the original stays in the tree, spelling the helper's source signature, until every helper
    # is built (a later helper's extent chase reads it).
    bound = ast.Call(func=call.func, args=[*call.args, *(name_(out) for out in outs)], keywords=[])
    return [*ast.parse("\n".join(pre)).body, ast.Expr(value=bound), *ast.parse("\n".join(post)).body]

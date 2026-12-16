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

from hpcagent_bench.translators.numpyto_common import dtypes
from hpcagent_bench.translators.numpyto_common.ast_build import map_returns, name_, store_, walk_nodes
from hpcagent_bench.translators.numpyto_common.frontend.callsite import alloc_dtype, fold_caller_shape_reads
from hpcagent_bench.translators.numpyto_common.frontend.helper_params import (
    ScalarTyper,
    boolean_valued_argument,
    infer_helper_params,
    once_bound_value,
    tuple_returns,
)
from hpcagent_bench.translators.numpyto_common.frontend.helper_shapes import (
    extent_operands_resolved,
    extent_table,
    helper_call_local_arrays,
    rank_folded_copy,
    scalar_value_names,
)
from hpcagent_bench.translators.numpyto_common.frontend.shapes import (
    expr_array_dtype,
    resolve_array_ref,
)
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
    count = 0

    def forward(node: ast.Return) -> list[ast.stmt] | None:
        nonlocal count
        call = node.value
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in arity):
            return None
        count += 1
        names = [f"__fwd{count}_{k}" for k in range(arity[call.func.id])]
        return [
            ast.Assign(targets=[ast.Tuple(elts=[store_(n) for n in names], ctx=ast.Store())], value=call),
            ast.Return(value=ast.Tuple(elts=[name_(n) for n in names], ctx=ast.Load())),
        ]

    changed = True
    while changed:
        changed = False
        for hdef in helper_defs:
            before = count
            map_returns(hdef, forward)
            if count != before:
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
    map_returns(hfn, lambda node: [ast.Return(value=None)] if isinstance(node.value, ast.Tuple) else None)


def rewrite_tuple_returns_to_outparams(hfn: ast.FunctionDef, outs: Sequence[str]) -> None:
    """``return a, b`` -> ``out0[:] = a``, ``out1[:] = b``, ``return``: each element is written into its buffer."""

    def write(node: ast.Return) -> list[ast.stmt] | None:
        if not isinstance(node.value, ast.Tuple):
            return None
        stores: list[ast.stmt] = [
            ast.Assign(
                targets=[
                    ast.Subscript(value=name_(out), slice=ast.Slice(lower=None, upper=None, step=None), ctx=ast.Store())
                ],
                value=element,
            )
            for out, element in zip(outs, node.value.elts, strict=True)
        ]
        return [*stores, ast.Return(value=None)]

    map_returns(hfn, write)


def scalar_dtype(
    value: ast.expr,
    hfn: ast.FunctionDef,
    sca_by: dict[str, ScalarDesc],
    sym_by: dict[str, SymbolDesc],
    helpers: dict[str, ast.FunctionDef],
) -> str:
    """The dtype of a scalar element: ``bool`` for a predicate, ``int64`` when every binding is integer arithmetic, the
    compute float for what is provably real, and a refusal for anything else (its out-parameter would be a guess)."""
    if boolean_valued_argument(value, hfn, sca_by):
        return "bool"
    typer = ScalarTyper(hfn, sca_by, sym_by, helpers)
    if typer.integer(value, hfn):
        return "int64"
    if typer.real(value, hfn):
        return dtypes.compute_dtype("float64")
    raise NotImplementedError(
        f"helper {hfn.name!r} returns the scalar {ast.unparse(value)!r} in a tuple, and nothing in its expression "
        f"says whether it is real or integer, so its out-parameter has no type"
    )


def array_dtype(
    value: ast.expr, hfn: ast.FunctionDef, arr_by: dict[str, ArrayDesc], seen: frozenset[str] = frozenset()
) -> str | None:
    """The dtype of an array-valued expression, from the arrays it reads (parameters, resolvable locals, and a local
    bound once to an array expression, typed by that expression), or ``None`` when an operand does not resolve."""
    known = dict(arr_by)
    for n in walk_nodes(value):
        if not isinstance(n, ast.Name) or n.id in known or n.id in seen:
            continue
        ref = resolve_array_ref(hfn, n, arr_by)
        if ref is not None:
            known[n.id] = ArrayDesc(name=n.id, dtype=ref[1], shape=tuple(str(d) for d in ref[0]))
            continue
        bound = once_bound_value(hfn, n.id)
        dtype = array_dtype(bound, hfn, arr_by, seen | {n.id}) if bound is not None else None
        if dtype is not None:
            known[n.id] = ArrayDesc(name=n.id, dtype=dtype, shape=())
    return expr_array_dtype(value, known)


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
    if not returned:
        raise NotImplementedError(f"helper {hfn.name!r} returns no tuple once this call's arguments are folded in")
    table = extent_table(folded, arrays, scalars, symbols, helper_defs)
    scalar_names = scalar_value_names(folded, {d.name for d in descs(scalars, symbols)})
    harr_by = {a.name: a for a in arrays}
    sca_by = {s.name: s for s in scalars}
    sym_by = {s.name: s for s in symbols}
    # A name unpacked from another helper's tuple has that element's shape and dtype.
    unpacked = helper_call_local_arrays(folded, list(helper_defs), harr_by, sca_by, sym_by)
    layouts: list[TupleElement] = []
    if len({len(r.elts) for r in returned}) != 1:
        raise NotImplementedError(f"helper {hfn.name!r} returns tuples of different lengths")
    for k in range(len(returned[0].elts)):
        seen: set[TupleElement] = set()
        for ret in returned:
            value = ret.elts[k]
            ref = resolve_array_ref(folded, value, harr_by)
            if ref is None and isinstance(value, ast.Name) and value.id in unpacked:
                ref = (unpacked[value.id].shape, unpacked[value.id].dtype)
            if ref is not None:
                # ``np.zeros(v.shape[0])`` names its extent by a read of ``v``, which only the helper can spell.
                shape = tuple(fold_caller_shape_reads(str(t), harr_by) for t in ref[0])
                seen.add(TupleElement(shape, dtypes.compute_dtype(ref[1]), scalar=False))
                continue
            if not extent_operands_resolved(value, table, scalar_names):
                raise NotImplementedError(
                    f"helper {hfn.name!r} returns {ast.unparse(value)!r} as element {k} of a tuple, "
                    f"and its extent does not resolve, so no out-parameter can be sized for it"
                )
            extent = iter_extent_of(value, table)
            if extent is not None:
                # An array computed in the return (or bound to a local the body computes it into) is sized by the
                # extent calculus and typed by the arrays it reads.
                dtype = array_dtype(value, folded, harr_by)
                if dtype is None:
                    raise NotImplementedError(
                        f"helper {hfn.name!r} returns {ast.unparse(value)!r} as element {k} of a tuple, an array "
                        f"whose dtype its expression does not give, so its out-parameter has no type"
                    )
                shape = tuple(fold_caller_shape_reads(ast.unparse(d), harr_by) for d in extent)
                seen.add(TupleElement(shape, dtypes.compute_dtype(dtype), scalar=False))
                continue
            seen.add(
                TupleElement(
                    (SCALAR_BUFFER,),
                    scalar_dtype(value, folded, sca_by, sym_by, {h.name: h for h in helper_defs}),
                    scalar=True,
                )
            )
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
        # Filled in place only when the target is a fresh local array of this call: a declared array of the caller
        # (an input included) keeps its own extent and dtype, and the call reads what it holds.
        direct = (
            isinstance(target, ast.Name)
            and not element.scalar
            and target.id not in reads
            and target.id not in live_buffers
            and target.id != "_"
        )
        if direct:
            assert isinstance(target, ast.Name)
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

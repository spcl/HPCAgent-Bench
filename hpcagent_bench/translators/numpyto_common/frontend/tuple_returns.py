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
from hpcagent_bench.translators.numpyto_common.ast_build import name_, store_, walk_nodes
from hpcagent_bench.translators.numpyto_common.frontend.callsite import alloc_dtype, fold_caller_shape_reads
from hpcagent_bench.translators.numpyto_common.frontend.helper_params import (
    boolean_valued_argument,
    infer_helper_params,
)
from hpcagent_bench.translators.numpyto_common.frontend.helper_shapes import (
    extent_operands_resolved,
    extent_table,
    helper_call_local_arrays,
    rank_folded_copy,
    scalar_value_names,
)
from hpcagent_bench.translators.numpyto_common.frontend.shapes import expr_array_dtype, resolve_array_ref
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
    forward = ForwardTupleCalls({h.name: n for h in helper_defs if (n := returned_arity(h)) is not None})
    changed = True
    while changed:
        changed = False
        for hdef in helper_defs:
            before = forward.count
            forward.visit(hdef)
            if forward.count != before:
                ast.fix_missing_locations(hdef)
                forward.arity.setdefault(hdef.name, returned_arity(hdef) or 0)
                changed = True


class ForwardTupleCalls(ast.NodeTransformer):
    """``return g(...)`` for a tuple-returning ``g`` -> unpack into fresh names and return them."""

    __slots__ = ("arity", "count")

    def __init__(self, arity: dict[str, int]) -> None:
        self.arity = arity
        self.count = 0

    def visit_Return(self, node: ast.Return) -> ast.stmt | list[ast.stmt]:
        """Name the elements of a returned tuple-returning call, and return them."""
        call = node.value
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in self.arity):
            return node
        self.count += 1
        names = [f"__fwd{self.count}_{k}" for k in range(self.arity[call.func.id])]
        bind = ast.Assign(targets=[ast.Tuple(elts=[store_(n) for n in names], ctx=ast.Store())], value=call)
        ret = ast.Return(value=ast.Tuple(elts=[name_(n) for n in names], ctx=ast.Load()))
        return [ast.copy_location(bind, node), ast.copy_location(ret, node)]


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


#: Math functions whose result is a real number whatever their arguments.
REAL_FUNCTIONS = frozenset(
    {"sqrt", "exp", "expm1", "log", "log1p", "log2", "log10", "sin", "cos", "tan", "arcsin", "arccos", "arctan",
     "asin", "acos", "atan", "arctan2", "atan2", "sinh", "cosh", "tanh", "erf", "float", "fabs", "hypot", "mean",
     "std", "var", "float64", "float32"}
)  # fmt: skip
#: Functions whose result has the type of the arguments they select among or combine (integer when all are).
SELECTING_FUNCTIONS = frozenset(
    {"min", "max", "abs", "minimum", "maximum", "sum", "clip", "square", "power", "pow"}
)  # fmt: skip
#: Casts whose result is an integer.
INTEGER_CASTS = frozenset({"int", "len", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"})


@dataclasses.dataclass(slots=True)
class ScalarTyper:
    """Decides whether a scalar expression of a helper is integer or real, from every way its names are bound.

    ``fn`` is the helper being typed, whose parameters are typed by ``scalars`` and ``symbols``; the other helpers
    (``helpers``) reached through a call or an unpacked tuple have parameters of unknown type, so a name that
    is one of those is neither integer nor real."""

    fn: ast.FunctionDef
    scalars: dict[str, ScalarDesc]
    symbols: dict[str, SymbolDesc]
    helpers: dict[str, ast.FunctionDef]

    def maps(self, owner: ast.FunctionDef) -> tuple[dict[str, ScalarDesc], dict[str, SymbolDesc]]:
        """The parameter types known inside ``owner``: the typed helper's own, nothing for any other."""
        return (self.scalars, self.symbols) if owner is self.fn else ({}, {})

    def bindings(self, name: str, owner: ast.FunctionDef) -> tuple[list[tuple[ast.expr, ast.FunctionDef]], bool]:
        """Every expression ``name`` takes its value from in ``owner``, each with the function it reads names in, and
        whether those are ALL the bindings (a loop over an array, a walrus or a ``with`` binds it too).

        An augmented assignment binds ``name <op> value``, a ``range`` loop target an integer, and a name unpacked from
        a tuple-returning helper the matching element of that helper's returns."""
        bound: list[tuple[ast.expr, ast.FunctionDef]] = []
        for n in walk_nodes(owner):
            if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name) and n.target.id == name:
                bound.append((ast.BinOp(left=n.target, op=n.op, right=n.value), owner))
            elif isinstance(n, ast.For):
                if (
                    isinstance(n.target, ast.Name)
                    and n.target.id == name
                    and isinstance(n.iter, ast.Call)
                    and isinstance(n.iter.func, ast.Name)
                    and n.iter.func.id == "range"
                ):
                    bound.append((ast.Constant(value=0), owner))
            elif isinstance(n, ast.Assign):
                bound.extend(self.assigned(name, n, owner))
        stores = sum(
            1 for n in walk_nodes(owner) if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store)
        )
        return bound, stores == len(bound)

    def assigned(self, name: str, node: ast.Assign, owner: ast.FunctionDef) -> list[tuple[ast.expr, ast.FunctionDef]]:
        """The values one assignment gives ``name``: its own, an element of a tuple value, or of a helper's returns."""
        found: list[tuple[ast.expr, ast.FunctionDef]] = []
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == name:
                found.append((node.value, owner))
            elif isinstance(target, ast.Tuple):
                k = next((i for i, t in enumerate(target.elts) if isinstance(t, ast.Name) and t.id == name), None)
                if k is None:
                    continue
                value = node.value
                if isinstance(value, ast.Tuple) and len(value.elts) == len(target.elts):
                    found.append((value.elts[k], owner))
                elif isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id in self.helpers:
                    callee = self.helpers[value.func.id]
                    found.extend((r.elts[k], callee) for r in tuple_returns(callee) if k < len(r.elts))
        return found

    def callee_returns(self, call: ast.Call) -> list[tuple[ast.expr, ast.FunctionDef]]:
        """The return expressions of the kept helper ``call`` calls, each with the helper it reads names in."""
        callee = self.helpers.get(call.func.id) if isinstance(call.func, ast.Name) else None
        if callee is None:
            return []
        return [(n.value, callee) for n in walk_nodes(callee) if isinstance(n, ast.Return) and n.value is not None]

    def integer(self, value: ast.expr, owner: ast.FunctionDef, seen: frozenset[tuple[str, str]] = frozenset()) -> bool:
        """Whether ``value`` is integer arithmetic, or a name ALL of whose bindings are (``n = 0`` and ``n += 1``)."""
        if isinstance(value, ast.Constant):
            return isinstance(value.value, int) and not isinstance(value.value, bool)
        if isinstance(value, ast.BinOp):
            return isinstance(value.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)) and all(
                self.integer(v, owner, seen) for v in (value.left, value.right)
            )
        if isinstance(value, ast.UnaryOp):
            return isinstance(value.op, (ast.UAdd, ast.USub)) and self.integer(value.operand, owner, seen)
        if isinstance(value, ast.IfExp):
            return self.integer(value.body, owner, seen) and self.integer(value.orelse, owner, seen)
        if isinstance(value, ast.Call):
            name = call_name(value)
            if name in INTEGER_CASTS:
                return True
            if name in SELECTING_FUNCTIONS and name != "sum":
                return bool(value.args) and all(self.integer(a, owner, seen) for a in value.args)
            returns = self.callee_returns(value)
            mark = ("call", call_name(value) or "")
            if not returns or mark in seen:
                return bool(returns)
            return all(self.integer(e, h, seen | {mark}) for e, h in returns)
        if isinstance(value, ast.Name):
            scalars, symbols = self.maps(owner)
            if value.id in symbols:
                return True
            if value.id in scalars:
                return dtypes.is_integer(scalars[value.id].dtype)
            if (owner.name, value.id) in seen:
                return True  # an accumulator is decided by its other bindings
            bound, complete = self.bindings(value.id, owner)
            marked = seen | {(owner.name, value.id)}
            return complete and bool(bound) and all(self.integer(e, h, marked) for e, h in bound)
        return False

    def real(self, value: ast.expr, owner: ast.FunctionDef, seen: frozenset[tuple[str, str]] = frozenset()) -> bool:
        """Whether ``value`` is provably a real number: a float literal, a division, a math function, a real
        parameter, a kept helper that returns one, or a name one of whose bindings is real (an integer mixed with
        a real is real). A call that is none of these is not provable."""
        if isinstance(value, ast.Constant):
            return isinstance(value.value, float)
        if isinstance(value, ast.Call):
            name = call_name(value)
            if name in REAL_FUNCTIONS:
                return True
            if name in SELECTING_FUNCTIONS:
                return any(self.real(a, owner, seen) for a in value.args)
            mark = ("call", name or "")
            return mark not in seen and any(self.real(e, h, seen | {mark}) for e, h in self.callee_returns(value))
        if isinstance(value, ast.BinOp):
            return (
                isinstance(value.op, ast.Div)
                or self.real(value.left, owner, seen)
                or self.real(value.right, owner, seen)
            )
        if isinstance(value, ast.UnaryOp):
            return self.real(value.operand, owner, seen)
        if isinstance(value, ast.IfExp):
            return self.real(value.body, owner, seen) or self.real(value.orelse, owner, seen)
        if isinstance(value, ast.Name) and (owner.name, value.id) not in seen:
            scalars, symbols = self.maps(owner)
            if value.id in scalars:
                return scalars[value.id].dtype.startswith(("float", "bfloat"))
            if value.id in symbols:
                return False
            marked = seen | {(owner.name, value.id)}
            return any(self.real(e, h, marked) for e, h in self.bindings(value.id, owner)[0])
        return False


def call_name(call: ast.Call) -> str | None:
    """The bare name of the function ``call`` calls (``sqrt`` for ``np.sqrt`` and ``math.sqrt``)."""
    if isinstance(call.func, ast.Name):
        return call.func.id
    return call.func.attr if isinstance(call.func, ast.Attribute) else None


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


def array_dtype(value: ast.expr, hfn: ast.FunctionDef, arr_by: dict[str, ArrayDesc]) -> str | None:
    """The dtype of an array-valued expression, from the arrays it reads (parameters and resolvable locals), or
    ``None`` when an operand does not resolve."""
    known = dict(arr_by)
    for n in walk_nodes(value):
        if isinstance(n, ast.Name) and n.id not in known:
            ref = resolve_array_ref(hfn, n, arr_by)
            if ref is not None:
                known[n.id] = ArrayDesc(name=n.id, dtype=ref[1], shape=tuple(str(d) for d in ref[0]))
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
            if iter_extent_of(value, table) is not None:
                raise NotImplementedError(
                    f"helper {hfn.name!r} returns {ast.unparse(value)!r} as element {k} of a tuple, an array "
                    f"whose dtype its expression does not give, so its out-parameter has no type"
                )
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

# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Kept helpers: return shapes and the caller locals a helper call binds."""

import ast
import copy
from collections.abc import Iterator, Mapping, Sequence

from hpcagent_bench.translators.numpyto_common.ast_build import map_returns, name_, store_, walk_nodes
from hpcagent_bench.translators.numpyto_common.frontend.callsite import (
    caller_side_shape,
    held_before_table,
    shape_symbols,
    value_names,
)
from hpcagent_bench.translators.numpyto_common.frontend.helper_params import (
    DescEntry,
    DescKey,
    infer_helper_params,
    rename_shadowing_bindings,
)
from hpcagent_bench.translators.numpyto_common.frontend.helper_specialize import bind_call_constants, literal_call_arg
from hpcagent_bench.translators.numpyto_common.frontend.shapes import (
    assigns_to,
    expr_array_dtype,
    indexed_assignments,
    is_predicate_array,
    local_array_def,
    resolve_array_ref,
)
from hpcagent_bench.translators.numpyto_common.frontend.tuple_helpers import desugar_helper_tuples
from hpcagent_bench.translators.numpyto_common.ir import ArrayDesc, ScalarDesc, SymbolDesc, descs
from hpcagent_bench.translators.numpyto_common.lib_nodes import iter_extent_of

__all__ = [
    "ReturnArray",
    "assigns_in_run_order",
    "call_specialized_body",
    "desc_key",
    "extent_operands_resolved",
    "extent_table",
    "helper_call_local",
    "helper_call_local_arrays",
    "helper_return_array_shape",
    "helper_return_shape_from_body",
    "helper_returns_rank0",
    "name_assign",
    "plain_local_array",
    "propagate_local_extents",
    "rank_folded_copy",
    "reads_no_array",
    "scalar_value_names",
    "select_tuple_element",
    "statements_in_order",
    "structure_key",
    "target_shape_is_the_call_itself",
]


#: ``(shape_strings, dtype)`` of an array a helper returns.
type ReturnArray = tuple[list[str], str]


def helper_return_array_shape(
    lhs: ast.expr | None, arr_by: dict[str, ArrayDesc], fn: ast.FunctionDef
) -> ReturnArray | None:
    """When a captured helper's result is stored into an array target, return the returned array's
    ``(shape_strings, dtype)`` for an out-param; ``None`` for a scalar/non-array target.
    Delegates to :func:`resolve_array_ref` (whole alias chain).
    """
    if not isinstance(lhs, (ast.Name, ast.Subscript)):
        return None
    res = resolve_array_ref(fn, lhs, arr_by)
    return (list(res[0]), res[1]) if res is not None else None


def unpacks_helper_call(stmt: ast.stmt, helper_names: frozenset[str]) -> bool:
    """Whether ``stmt`` is ``a, b = h(...)`` for a user helper ``h``."""
    return (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Tuple)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Name)
        and stmt.value.func.id in helper_names
    )


def name_assign(stmt: ast.stmt) -> bool:
    """Whether ``stmt`` binds exactly one bare Name."""
    return isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)


def statements_in_order(body: Sequence[ast.stmt], nested: bool = False) -> Iterator[tuple[ast.stmt, bool]]:
    """Each statement in SOURCE order, nested blocks included, paired with whether it is nested.

    ``ast.walk`` is breadth-first, which is the wrong order for a forward extent sweep.
    """
    for stmt in body:
        yield stmt, nested
        if isinstance(stmt, (ast.If, ast.For, ast.While)):
            yield from statements_in_order(stmt.body, True)
            yield from statements_in_order(stmt.orelse, True)
        elif isinstance(stmt, ast.With):
            yield from statements_in_order(stmt.body, True)


def propagate_local_extents(
    hfn: ast.FunctionDef,
    table: dict[str, tuple[str, ...]],
    callee_locals: Mapping[str, ArrayDesc] | None = None,
    helper_names: frozenset[str] = frozenset(),
) -> None:
    """Extend ``table`` with each local of ``hfn`` that :func:`iter_extent_of` can size.

    One forward sweep resolves chains; a local that stops resolving is dropped (no stale
    extent). A local bound once inside a branch counts too.
    """
    named: list[tuple[ast.Assign, ast.Name, bool]] = []
    for st, nested in statements_in_order(hfn.body):
        if name_assign(st):
            assert isinstance(st, ast.Assign) and isinstance(st.targets[0], ast.Name)
            named.append((st, st.targets[0], nested))
        elif unpacks_helper_call(st, helper_names):
            assert isinstance(st, ast.Assign) and isinstance(st.targets[0], ast.Tuple)
            named.extend((st, t, nested) for t in st.targets[0].elts if isinstance(t, ast.Name))
    bindings: dict[str, int] = {}
    for unused, target, nested_ in named:
        bindings[target.id] = bindings.get(target.id, 0) + 1
    # Only the nested locals a RETURN actually depends on, closed transitively over the nested
    # assignments. Sizing every statement in every loop body instead put resnet101's emit an order
    # of magnitude slower for extents no derivation reads.
    needed: set[str] = set()
    for node in walk_nodes(hfn):
        if isinstance(node, ast.Return) and node.value is not None:
            needed |= {n.id for n in walk_nodes(node.value) if isinstance(n, ast.Name)}
    for stmt, target, nested in reversed(named):
        if nested and target.id in needed:
            needed |= {n.id for n in walk_nodes(stmt.value) if isinstance(n, ast.Name)}
    for stmt, target, nested in named:
        name = target.id
        if nested and (bindings.get(name, 0) != 1 or name not in needed):
            continue
        if (
            isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Name)
            and stmt.value.func.id in helper_names
        ):
            resolved = None if callee_locals is None else callee_locals.get(name)
            if resolved is None:
                table.pop(name, None)
            else:
                table[name] = tuple(str(d) for d in resolved.shape)
            continue
        ext = iter_extent_of(stmt.value, table)
        if ext is None:
            table.pop(name, None)
        else:
            table[name] = tuple(ast.unparse(d) for d in ext)


def scalar_value_names(hfn: ast.FunctionDef, seed: set[str]) -> set[str]:
    """Names bound to a scalar in ``hfn``, seeded with scalar and symbol parameters. Distinguishes
    scalars from un-sizable arrays so a divisor local does not make a return shape unresolvable.
    Decided in source order.
    """
    known = set(seed)
    for stmt, unused in statements_in_order(hfn.body):
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        target = stmt.targets[0]
        targets = target.elts if isinstance(target, ast.Tuple) else [target]
        names = [t for t in targets if isinstance(t, ast.Name)]
        if len(names) != len(targets):
            continue
        values = stmt.value.elts if isinstance(stmt.value, ast.Tuple) else [stmt.value] * len(targets)
        if len(values) != len(targets):
            continue
        for name_node, value in zip(names, values, strict=False):
            if all(n.id in known for n in walk_nodes(value) if isinstance(n, ast.Name)):
                known.add(name_node.id)
    return known


def extent_operands_resolved(value: ast.expr, table: dict[str, tuple[str, ...]], scalars: set[str]) -> bool:
    """Whether every name used as an array (arithmetic operand or subscript base) has an extent in
    ``table``. ``scalars`` names value-carrying names even in operand position.
    """
    operands: list[ast.expr] = []
    for node in walk_nodes(value):
        if isinstance(node, ast.BinOp) and not isinstance(node.op, ast.MatMult):
            operands.extend([node.left, node.right])
        elif isinstance(node, ast.Subscript):
            operands.append(node.value)
    return not any(isinstance(op, ast.Name) and op.id not in table and op.id not in scalars for op in operands)


def target_shape_is_the_call_itself(
    fn: ast.FunctionDef, lhs: ast.expr | None, arr_by: dict[str, ArrayDesc], name: str
) -> bool:
    """Whether ``lhs``'s only definition is the very call whose result shape is being asked for.

    Then the callee's return extent is authoritative rather than a broadcast join over the call
    arguments, which is wrong for shape-changing helpers (e.g. ``hstack``).
    """
    if not isinstance(lhs, ast.Name) or lhs.id in arr_by:
        return False
    if local_array_def(fn, lhs.id, arr_by) is not None:
        return False
    assigns = assigns_to(fn, lhs.id)
    return (
        bool(assigns)
        and isinstance(assigns[0].value, ast.Call)
        and isinstance(assigns[0].value.func, ast.Name)
        and assigns[0].value.func.id == name
    )


def call_specialized_body(hfn: ast.FunctionDef, pnames: list[str], args: Sequence[ast.expr]) -> ast.FunctionDef:
    """A copy of ``hfn`` with this call site's literal arguments bound and the guards they decide
    folded, so return classification sees the call-site body (one surviving return extent). A
    copy because the real body is specialised further down the same pass.
    """
    probe = copy.deepcopy(hfn)
    bind_call_constants(probe, {pn: a for pn, a in zip(pnames, args, strict=False) if literal_call_arg(a)})
    return probe


def rank_folded_copy(
    hfn: ast.FunctionDef,
    arrays: list[ArrayDesc],
    scalars: list[ScalarDesc],
    symbols: list[SymbolDesc],
    helper_defs: Sequence[ast.FunctionDef],
) -> ast.FunctionDef:
    """A copy of ``hfn`` with parameter-rank-decided folds applied (``x.ndim``, tuples built from
    it), so return sizing reads literal axes; ``return other_helper(...)`` is lifted to a local
    first.
    """
    folded = copy.deepcopy(hfn)
    desugar_helper_tuples(folded, arrays, scalars, symbols)
    lift_helper_returns(folded, frozenset(h.name for h in helper_defs))
    return folded


def lift_helper_returns(hfn: ast.FunctionDef, helper_names: frozenset[str]) -> None:
    """``return h(...)`` -> ``__hreturn<k> = h(...); return __hreturn<k>`` so extent sweeps can size the helper return."""
    lifted = 0

    def lift(node: ast.Return) -> list[ast.stmt] | None:
        nonlocal lifted
        value = node.value
        if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id in helper_names):
            return None
        name = f"__hreturn{lifted}"
        lifted += 1
        return [ast.Assign(targets=[store_(name)], value=value), ast.Return(value=name_(name))]

    map_returns(hfn, lift)


def extent_table(
    hfn: ast.FunctionDef,
    arrays: list[ArrayDesc],
    scalars: list[ScalarDesc],
    symbols: list[SymbolDesc],
    helper_defs: Sequence[ast.FunctionDef],
) -> dict[str, tuple[str, ...]]:
    """Extents of ``hfn``'s array params and every sizable local in helper names; ``helper_defs`` supplies callee return extents."""
    table = {a.name: tuple(str(s) for s in a.shape) for a in arrays}
    names = frozenset(h.name for h in helper_defs)
    called = names & {n.func.id for n in walk_nodes(hfn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    callee_locals: dict[str, ArrayDesc] = {}
    if called:
        callee_locals = helper_call_local_arrays(
            hfn,
            [h for h in helper_defs if h.name in called],
            {a.name: a for a in arrays},
            {s.name: s for s in scalars},
            {s.name: s for s in symbols},
        )
    propagate_local_extents(hfn, table, callee_locals, names)
    return table


def helper_returns_rank0(
    hfn: ast.FunctionDef,
    pnames: list[str],
    args: Sequence[ast.expr],
    arr_by: dict[str, ArrayDesc],
    sca_by: dict[str, ScalarDesc],
    sym_by: dict[str, SymbolDesc],
    fn: ast.FunctionDef | None = None,
    helper_defs: Sequence[ast.FunctionDef] = (),
) -> bool:
    """Whether every return of ``hfn`` is provably rank 0 (all parameters sized, return operands
    resolved, no axes in the extent). Distinguishes scalar returns from unsizable bodies.
    """
    returns = [n.value for n in walk_nodes(hfn) if isinstance(n, ast.Return) and n.value is not None]
    if not returns:
        return False
    arrays, scalars, symbols = infer_helper_params(pnames, args, arr_by, sca_by, sym_by, fn)
    if not arrays:
        return False
    hfn = rank_folded_copy(hfn, arrays, scalars, symbols, helper_defs)
    returns = [n.value for n in walk_nodes(hfn) if isinstance(n, ast.Return) and n.value is not None]
    scalar_names = scalar_value_names(hfn, {d.name for d in descs(scalars, symbols)})
    table = extent_table(hfn, arrays, scalars, symbols, helper_defs)
    if any(not extent_operands_resolved(value, table, scalar_names) for value in returns):
        return False
    return all(iter_extent_of(value, table) is None for value in returns)


def helper_return_shape_from_body(
    hfn: ast.FunctionDef,
    pnames: list[str],
    args: Sequence[ast.expr],
    arr_by: dict[str, ArrayDesc],
    sca_by: dict[str, ScalarDesc],
    sym_by: dict[str, SymbolDesc],
    fn: ast.FunctionDef | None = None,
    helper_defs: Sequence[ast.FunctionDef] = (),
) -> ReturnArray | None:
    """``(shape_strings, dtype)`` for a helper whose return expression is array-valued, sized from
    its parameters (shapes from the call site). ``None`` when rank 0 (scalar return).
    """
    returns = [n.value for n in walk_nodes(hfn) if isinstance(n, ast.Return) and n.value is not None]
    if not returns:
        return None
    arrays, scalars, symbols = infer_helper_params(pnames, args, arr_by, sca_by, sym_by, fn)
    if not arrays:
        return None
    hfn = rank_folded_copy(hfn, arrays, scalars, symbols, helper_defs)
    returns = [n.value for n in walk_nodes(hfn) if isinstance(n, ast.Return) and n.value is not None]
    scalar_names = scalar_value_names(hfn, {d.name for d in descs(scalars, symbols)})
    # A return expression is built from the helper's own locals (mamba2's
    # ``return seg + np.triu(__full1, 1)``), not from its parameters directly, so sizing it needs
    # those locals too -- propagated forward, since each is sized against the ones before it.
    table = extent_table(hfn, arrays, scalars, symbols, helper_defs)
    if any(not extent_operands_resolved(value, table, scalar_names) for value in returns):
        # ``iter_extent_of`` answers a BinOp with whichever operand it could size: a hint, not an
        # allocation extents (would size out-params short).
        return None
    extents = [iter_extent_of(value, table) for value in returns]
    resolved = [ext for ext in extents if ext is not None]
    if not extents or len(resolved) != len(extents):
        return None
    shapes = {tuple(ast.unparse(dim) for dim in ext) for ext in resolved}
    if len(shapes) != 1:
        # Two returns of different extents need two out-params; one pointer cannot carry both.
        return None
    shape = list(shapes.pop())
    # The result takes the dtype of the array operand it is computed from -- the same rule
    # ``helper_return_array_shape`` gets for free from the target it writes into.
    return shape, arrays[0].dtype


def structure_key(node: ast.AST) -> str:
    """Value fingerprint of a tree, positions included -- these are rewritten mid-sweep, so an
    ``id()`` key would answer for a tree that has moved on, and sites are ordered on position."""
    return ast.dump(node, include_attributes=True)


def desc_key(table: Mapping[str, DescEntry]) -> DescKey:
    """Value fingerprint of a descriptor table; the descriptors are flat dataclasses."""
    return tuple(sorted((name, repr(desc)) for name, desc in table.items()))


def helper_call_local_arrays(
    owner_fn: ast.FunctionDef,
    helper_defs: list[ast.FunctionDef],
    arr_by: dict[str, ArrayDesc],
    sca_by: dict[str, ScalarDesc],
    sym_by: dict[str, SymbolDesc],
) -> dict[str, ArrayDesc]:
    """``{local: ArrayDesc}`` for ``owner_fn`` locals bound to a user-helper call or to plain array
    expressions chained between them, with callee return extents respelled in caller names.
    Otherwise a call's shape falls back to the argument broadcast join, which is wrong when they
    differ. Bindings resolve in source order, each joining the table the next resolves against.
    A local bound more than once, an arity mismatch, or extents that do not respell are left out
    rather than guessed; only statements whose reads are all known arrays or scalars are read.
    """
    hdefs = {h.name: h for h in helper_defs}
    if not hdefs:
        return {}
    bindings: dict[str, int] = {}
    for node in walk_nodes(owner_fn):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                for bound in target.elts if isinstance(target, ast.Tuple) else [target]:
                    if isinstance(bound, ast.Name):
                        bindings[bound.id] = bindings.get(bound.id, 0) + 1
    held = (
        {s.name for s in sym_by.values()}
        | {a.name for a in arr_by.values()}
        | {s.name for s in sca_by.values()}
        | set(shape_symbols(arr_by.values()))
        | {a.arg for a in owner_fn.args.args}
    )
    sites = assigns_in_run_order(owner_fn)
    before = held_before_table(owner_fn)
    # Names known not to carry an extent: caller scalars/symbols and loop induction variables.
    # A statement is read only when all operands are known, so no half-resolved guess is sized.
    base_scalars = (
        {s.name for s in sca_by.values()}
        | {s.name for s in sym_by.values()}
        | set(shape_symbols(arr_by.values()))
        | {
            t.id
            for n in walk_nodes(owner_fn)
            if isinstance(n, ast.For)
            for t in walk_nodes(n.target)
            if isinstance(t, ast.Name)
        }
    )

    def sweep(rebound_ok: bool) -> tuple[dict[str, ArrayDesc], bool]:
        """One forward pass; ``rebound_ok`` keeps the first resolved shape of a multiply-bound name and the returned flag reports whether all its bindings agreed."""
        known = dict(arr_by)
        found: dict[str, ArrayDesc] = {}
        scalar_names = set(base_scalars)
        per_binding: dict[str, list[tuple[str, ...]]] = {}
        for site in sites:
            if len(site.targets) != 1:
                continue
            call = site.value
            calls_helper = (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id in hdefs
                and not call.keywords
            )
            unpacked = isinstance(site.targets[0], ast.Tuple)
            if unpacked and not calls_helper:
                continue
            # ``a, b = h(...)`` binds each name to one element of the helper's returned tuple.
            first = site.targets[0]
            for element, target in enumerate(first.elts if isinstance(first, ast.Tuple) else [first]):
                if not isinstance(target, ast.Name):
                    continue
                name = target.id
                count = bindings.get(name, 0)
                if name in arr_by or count == 0 or (count > 1 and not rebound_ok):
                    continue
                site_held = held | before.get(id(site), before[None])
                desc: ArrayDesc | None = None
                if calls_helper:
                    assert isinstance(call, ast.Call)
                    desc = helper_call_local(
                        call, hdefs, known, sca_by, sym_by, owner_fn, site_held, name, element if unpacked else None
                    )
                else:
                    desc = plain_local_array(site, known, scalar_names, site_held)
                    if desc is None and reads_no_array(call, known):
                        scalar_names.add(name)
                if desc is None:
                    continue
                per_binding.setdefault(name, []).append(tuple(str(s) for s in desc.shape))
                if name not in found:
                    known[name] = desc
                    found[name] = desc
        settled = all(
            len(shapes) == bindings[name] and len(set(shapes)) == 1
            for name, shapes in per_binding.items()
            if bindings[name] > 1
        )
        return found, settled

    with indexed_assignments(owner_fn):
        found, settled = sweep(True)
        # A rebound local whose bindings do NOT agree makes every extent read off the first one
        # suspect, so nothing from that pass is kept -- the strict pass, which never looked at a
        # rebound name, is the answer instead.
        return found if settled else sweep(False)[0]


def select_tuple_element(hfn: ast.FunctionDef, element: int) -> None:
    """``return a, b, c`` -> ``return b`` (``element`` 1), in every return that is a tuple of that many."""
    map_returns(
        hfn,
        lambda node: (
            [ast.Return(value=node.value.elts[element])]
            if isinstance(node.value, ast.Tuple) and element < len(node.value.elts)
            else None
        ),
    )


def helper_call_local(
    call: ast.Call,
    hdefs: dict[str, ast.FunctionDef],
    known: dict[str, ArrayDesc],
    sca_by: dict[str, ScalarDesc],
    sym_by: dict[str, SymbolDesc],
    owner_fn: ast.FunctionDef,
    site_held: set[str],
    name: str,
    element: int | None = None,
) -> ArrayDesc | None:
    """The descriptor a caller local gets from the user-helper call binding it, or ``None``.
    ``element`` selects a tuple-return position. Literal arguments are bound into a copy of the
    helper body first (the same specialisation :func:`build_helper_kirs` does).
    """
    callee = call.func
    if not isinstance(callee, ast.Name):
        return None
    hfn = hdefs[callee.id]
    pnames = [a.arg for a in hfn.args.args]
    # A call to a helper that is already built carries the shape symbols appended to it after its own arguments.
    if len(call.args) < len(pnames):
        return None
    args = call.args[: len(pnames)]
    consts = {pn: a for pn, a in zip(pnames, args, strict=False) if literal_call_arg(a)}
    hfn = copy.deepcopy(hfn)
    if element is not None:
        select_tuple_element(hfn, element)
    if consts:
        bind_call_constants(hfn, consts)
    # The helper's names, renamed off the caller's as build_helper_kirs renames them: the return
    # extent keeps every caller-held name, so an unrenamed helper local (a pool's ``od = d // k``
    # beside the caller's ``od``) respelled the pooled extent as the caller's unpooled one.
    rename_shadowing_bindings(hfn, args, owner_fn, known, site_held)
    pnames = [a.arg for a in hfn.args.args]
    others = [h for h in hdefs.values() if h.name != callee.id]
    returned = helper_return_shape_from_body(hfn, pnames, args, known, sca_by, sym_by, owner_fn, others)
    if returned is None:
        return None
    shape, dtype = returned
    try:
        tokens = caller_side_shape(shape, site_held, pnames, args, hfn, callee.id, known)
    except NotImplementedError:
        return None  # the callee sizes itself through more of its own locals than the chase follows
    free: set[str] = set()
    for token in tokens:
        free |= value_names(ast.parse(str(token), mode="eval"))
    if not free <= site_held:
        return None  # an extent the caller cannot name is not a shape the caller can be told
    return ArrayDesc(name=name, dtype=dtype, shape=tuple(tokens), is_output=False)


def assigns_in_run_order(fn: ast.FunctionDef) -> list[ast.Assign]:
    """Every ``name = ...`` in ``fn`` in the order statements run (not source line: inlined helper
    statements keep callee line numbers).
    """
    out: list[ast.Assign] = []

    def walk(body: Sequence[ast.stmt]) -> None:
        for stmt in body:
            if isinstance(stmt, ast.Assign):
                out.append(stmt)
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.If)):
                walk(stmt.body)
                walk(stmt.orelse)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                walk(stmt.body)

    walk(fn.body)
    return out


def reads_no_array(value: ast.expr, known: dict[str, ArrayDesc]) -> bool:
    """Whether the RHS reads nothing that carries an extent -- so its target is a scalar rather
    than an array this pass merely failed to size (``head_dim = embed_dim // num_heads``)."""
    return not (value_names(value) & set(known))


def plain_local_array(
    site: ast.Assign, known: dict[str, ArrayDesc], scalar_names: set[str], site_held: set[str]
) -> ArrayDesc | None:
    """The descriptor for ``name = <numpy expression>`` when every name read is already known
    (array or scalar) and an operand supplies a dtype; declines otherwise.
    """
    value = site.value
    target = site.targets[0]
    if not isinstance(target, ast.Name):
        return None
    reads = value_names(value)
    if not reads or not reads <= (set(known) | scalar_names):
        return None
    table = {n: tuple(str(s) for s in a.shape) for n, a in known.items()}
    ext = iter_extent_of(value, table)
    if not ext:
        return None
    tokens = [ast.unparse(dim) for dim in ext]
    free: set[str] = set()
    for token in tokens:
        free |= value_names(ast.parse(token, mode="eval"))
    if not free <= site_held:
        return None  # an extent the caller cannot name is not a shape the caller can be told
    # AST order, not set order: the descriptor has to come out the same on every run.
    dtype = "bool" if is_predicate_array(value) else expr_array_dtype(value, known)
    if dtype is None:
        return None
    return ArrayDesc(name=target.id, dtype=dtype, shape=tuple(tokens), is_output=False)

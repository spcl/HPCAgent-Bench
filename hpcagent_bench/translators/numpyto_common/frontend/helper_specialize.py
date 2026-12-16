# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Kept helpers: per-call-signature specialisation and compile-time argument binding."""

import ast
import collections
import copy
from collections.abc import Collection, Sequence
from typing import overload

from hpcagent_bench.translators.numpyto_common.ast_build import (
    StripIntegerCasts,
    SubstituteLoads,
    map_blocks,
    map_returns,
    name_,
    positional_defaults,
    store_,
    walk_nodes,
)
from hpcagent_bench.translators.numpyto_common.frontend.helper_params import ConstArg
from hpcagent_bench.translators.numpyto_common.frontend.initialize import NP_DTYPE_NAMES
from hpcagent_bench.translators.numpyto_common.frontend.inlining import collect_assigned_names, fold_constant_branches
from hpcagent_bench.translators.numpyto_common.frontend.none_folding import FoldStaticNoneBranches
from hpcagent_bench.translators.numpyto_common.frontend.shapes import indexed_assignments, resolve_array_ref
from hpcagent_bench.translators.numpyto_common.ir import ArrayDesc
from hpcagent_bench.translators.numpyto_common.tuple_desugar import desugar_tuples

__all__ = [
    "bind_array_dtype_arguments",
    "bind_call_constants",
    "call_arg_key",
    "drop_parameters",
    "drop_unreachable_after_return",
    "literal_call_arg",
    "literal_key",
    "positional_helper_calls",
    "rewrite_returns_to_outparam",
    "specialise_helper_by_call_signature",
    "strip_integer_casts",
    "substitute_names",
]


def positional_helper_calls(trees: Sequence[ast.AST], helpers: Sequence[ast.FunctionDef]) -> None:
    """Spell every kept-helper call positionally: keywords move to their slots, skipped params take
    defaults. Keyword-only or ``**kwargs`` keywords are left alone.
    """
    params = {h.name: h for h in helpers}
    for tree in trees:
        for node in walk_nodes(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in params):
                continue
            if any(kw.arg is None for kw in node.keywords):
                raise NotImplementedError(
                    f"call of {node.func.id!r} passes parameters through a ** splat, which no keyword names, "
                    f"so the call cannot be put in positional order"
                )
            hargs = params[node.func.id].args
            pnames = [a.arg for a in hargs.args]
            defaults = positional_defaults(hargs)
            given = {
                kw.arg: kw.value for kw in node.keywords if kw.arg in pnames and kw.arg not in pnames[: len(node.args)]
            }
            if not given:
                continue
            last = max(pnames.index(name) for name in given)
            slots = [given.get(pn, defaults.get(pn)) for pn in pnames[len(node.args) : last + 1]]
            skipped = [pn for pn, slot in zip(pnames[len(node.args) : last + 1], slots, strict=True) if slot is None]
            if skipped:
                raise NotImplementedError(
                    f"call of {node.func.id!r} gives {sorted(given)} by keyword but skips {skipped}, "
                    f"which have no default; the keyword call cannot be put in positional order"
                )
            node.args.extend(copy.deepcopy(slot) for slot in slots if slot is not None)
            node.keywords = [kw for kw in node.keywords if kw.arg not in given]


def drop_overwritten_seeds(hfn: ast.FunctionDef, seeded: Sequence[str]) -> None:
    """Remove a ``param = <const>`` seed the body overwrites before reading; a second binding blocks
    later tuple folding (``stride[0]`` reading ``None[0]``).
    """
    for name in seeded:
        body = hfn.body
        seed = next(
            (
                i
                for i, st in enumerate(body)
                if isinstance(st, ast.Assign)
                and isinstance(st.value, ast.Constant)
                and [t.id for t in st.targets if isinstance(t, ast.Name)] == [name]
            ),
            None,
        )
        if seed is None:
            continue
        for later in body[seed + 1 :]:
            if not any(isinstance(n, ast.Name) and n.id == name for n in walk_nodes(later)):
                continue
            overwrites = (
                isinstance(later, ast.Assign)
                and [t.id for t in later.targets if isinstance(t, ast.Name)] == [name]
                and not any(isinstance(n, ast.Name) and n.id == name for n in walk_nodes(later.value))
            )
            if overwrites:
                del body[seed]
            break


def drop_parameters(hfn: ast.FunctionDef, dropped: Collection[str]) -> None:
    """Remove the parameters ``dropped`` from ``hfn``, keeping the defaults of those that stay.

    ``ast.arguments.defaults`` holds the defaults of the TRAILING parameters only, so it is rebuilt from
    the parameter each default belongs to rather than cleared."""
    defaults = positional_defaults(hfn.args)
    hfn.args.args = [a for a in hfn.args.args if a.arg not in dropped]
    hfn.args.defaults = [defaults[a.arg] for a in hfn.args.args if a.arg in defaults]


def strip_integer_casts(owner: ast.FunctionDef, helper_names: frozenset[str], integers: frozenset[str]) -> None:
    """Remove ``int(...)`` around integer names in arguments of kept-helper calls (otherwise ``int``
    is read as a shape symbol).
    """
    cast = StripIntegerCasts(lambda arg: isinstance(arg, ast.Name) and arg.id in integers)
    for node in walk_nodes(owner):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in helper_names:
            node.args = [cast.visit(arg) for arg in node.args]
            for kw in node.keywords:
                kw.value = cast.visit(kw.value)


def bind_array_dtype_arguments(
    owner: ast.FunctionDef, helper_names: Collection[str], arrays: Sequence[ArrayDesc]
) -> None:
    """``h(.., x.dtype)`` -> ``h(.., "float64")`` where ``x`` still holds its first binding.

    The dtype is the caller's to know: inside the helper ``x`` is out of scope, so a ``np.zeros(.., dtype=dtype)``
    there had no dtype to resolve (chebyshev_filter_subspace's ``_laplacian_1d(N, X.dtype)``). As a string literal it
    folds into the body like any other, and its slot leaves the signature as a string's does. ``x`` resolves through
    its first binding as :func:`resolve_array_ref` reads it, so a call in a statement that binds ``x`` again, or
    after one, keeps ``x.dtype``."""
    arr_by = {a.name: a for a in arrays}
    bound: collections.Counter[str] = collections.Counter()
    for stmt in owner.body:
        rebinds = collect_assigned_names([stmt])
        for node in walk_nodes(stmt):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in helper_names):
                continue
            for k, arg in enumerate(node.args):
                if not (isinstance(arg, ast.Attribute) and arg.attr == "dtype" and isinstance(arg.value, ast.Name)):
                    continue
                # A declared array holds its first binding until bound, a local while bound exactly once.
                first = 0 if arg.value.id in arr_by else 1
                if arg.value.id in rebinds or bound[arg.value.id] != first:
                    continue
                ref = resolve_array_ref(owner, arg.value, arr_by)
                if ref is not None and ref[1] in NP_DTYPE_NAMES:
                    node.args[k] = ast.Constant(ref[1])
        bound.update(rebinds)


def call_arg_key(arg: ast.expr, kernel_fn: ast.FunctionDef, arr_by: dict[str, ArrayDesc]) -> ConstArg | tuple[str, ...]:
    """What a call argument contributes to a helper's specialisation key: constants, array extents
    and array dtypes (not the argument's name).
    """
    if isinstance(arg, ast.Constant):
        return arg.value
    resolved = resolve_array_ref(kernel_fn, arg, arr_by)
    # The element dtype is part of the key as well: a C function has one pointer type per parameter and a dace program
    # one declared dtype, so a bool mask at one site and a float64 mask at another need two helpers (cloudsc_monolith's
    # ``add_where``: ``Argument "mask" is declared bool but "mask" holds float64``).
    return (*resolved[0], f"<{resolved[1]}>") if resolved is not None else ast.unparse(arg)


def specialise_helper_by_call_signature(
    tree: ast.Module,
    hdef: ast.FunctionDef,
    owners: list[tuple[ast.FunctionDef, dict[str, ArrayDesc]]],
) -> list[ast.FunctionDef]:
    """Give each distinct set of constant call arguments to ``hdef`` its own copy of the helper.

    A kept helper folds its call site's literal arguments into its body, so all later call
    sites with different constants need separate specialised copies. Keyed on constant
    arguments, the declared shape of any array argument the owner names, and the parameter the
    result is written back into. A local rebound to several shapes across the body refuses.
    Returns the clones in order.
    """
    pnames = [a.arg for a in hdef.args.args]
    defaults = positional_defaults(hdef.args)
    by_key: dict[tuple[tuple[str, ConstArg | tuple[str, ...]], ...], list[ast.Call]] = {}
    for owner_fn, arr_by in owners:
        calls = [
            node
            for node in walk_nodes(owner_fn)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == hdef.name
        ]
        # ``X = h(X, ...)`` writes its result back into the argument (see HelperKirBuilder.inout_param_), so it takes
        # another ABI than ``Y = h(Z, ...)``: efficientnet_b0's ``b1 = batch_norm(b1, ...)`` and ``b2_p2 =
        # batch_norm(b2_p1, ...)`` agree on every argument and still need two helpers.
        target_of = {
            id(node.value): node.targets[0].id
            for node in walk_nodes(owner_fn)
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
        }
        # Keying reads the owner's assignments once per argument; the owner is not rewritten until every key is read.
        with indexed_assignments(owner_fn):
            for node in calls:
                # A call leaving trailing parameters to their defaults passes those literals too (``_hermitianize(hc,
                # sc, n)`` is ``nb1=1``): read as such, it is told apart from a call passing ``nb1=nb1 + 1``.
                args = [*node.args, *(defaults[pn] for pn in pnames[len(node.args) :] if pn in defaults)]
                if len(args) != len(pnames) or node.keywords:
                    return []  # an arity/keyword mismatch is a different failure; leave it be
                inout = tuple(
                    pn
                    for pn, a in zip(pnames, args, strict=False)
                    if isinstance(a, ast.Name) and a.id == target_of.get(id(node))
                )
                key = (
                    *((pn, call_arg_key(a, owner_fn, arr_by)) for pn, a in zip(pnames, args, strict=False)),
                    ("<inout>", inout[:1]),
                )
                by_key.setdefault(key, []).append(node)
    existing = {node.name for node in walk_nodes(tree) if isinstance(node, ast.FunctionDef)}
    clones: list[ast.FunctionDef] = []
    # The first key keeps the original name, so a helper called one way is untouched.
    for first, key in enumerate(list(by_key)[1:], start=2):
        index = first
        name = f"{hdef.name}__s{index}"
        while name in existing:
            index += 1
            name = f"{hdef.name}__s{index}"
        existing.add(name)
        clone = copy.deepcopy(hdef)
        clone.name = name
        tree.body.append(clone)
        clones.append(clone)
        for site in by_key[key]:
            if isinstance(site.func, ast.Name):
                site.func.id = name
    if clones:
        ast.fix_missing_locations(tree)
    return clones


@overload
def substitute_names(node: ast.expr, consts: dict[str, ast.expr]) -> ast.expr: ...
@overload
def substitute_names(node: ast.Expression, consts: dict[str, ast.expr]) -> ast.Expression: ...
@overload
def substitute_names(node: ast.stmt, consts: dict[str, ast.expr]) -> ast.stmt: ...
def substitute_names(node: ast.AST, consts: dict[str, ast.expr]) -> ast.AST:
    """Replace each ``Load`` use of a name in ``consts`` with its constant expr.

    Returns the (possibly replaced) root so a bare-Name ``node`` is not lost."""

    return SubstituteLoads(consts).visit(node)


def drop_unreachable_after_return(stmts: Sequence[ast.stmt]) -> list[ast.stmt]:
    """Truncate each statement list right after its first unconditional ``return``, recursing into
    nested blocks; removes dead siblings left after a folded static guard (which may contain
    unlowerable calls on substituted ``None``).
    """
    out: list[ast.stmt] = []
    for stmt in stmts:
        map_blocks(stmt, drop_unreachable_after_return)
        out.append(stmt)
        if isinstance(stmt, ast.Return):
            break
    return out


def rewrite_returns_to_outparam(hfn: ast.FunctionDef, hret: str) -> None:
    """Rewrite every ``return <expr>`` into ``<hret>[:] = <expr>`` + a bare
    ``return`` -- so the whole-array return lowers like any slice assignment and
    the helper emits as a ``void`` out-param function."""

    def write(node: ast.Return) -> list[ast.stmt] | None:
        if node.value is None:
            return None
        store = ast.Assign(
            targets=[
                ast.Subscript(value=name_(hret), slice=ast.Slice(lower=None, upper=None, step=None), ctx=ast.Store())
            ],
            value=node.value,
        )
        return [store, ast.Return(value=None)]

    map_returns(hfn, write)


def literal_call_arg(arg: ast.expr) -> bool:
    """Whether a call argument is compile-time in the callee's body: a scalar literal or a literal
    tuple (including one of caller names, whose names enter as shape symbols).
    """
    if isinstance(arg, ast.Constant):
        return True
    return isinstance(arg, (ast.Tuple, ast.List)) and all(isinstance(e, (ast.Constant, ast.Name)) for e in arg.elts)


def literal_key(arg: ast.expr) -> ConstArg:
    """What two call sites must agree on for one specialised body: scalar literals by value (1 and True equal), literal tuples by text."""
    return arg.value if isinstance(arg, ast.Constant) else ast.unparse(arg)


def bind_call_constants(hfn: ast.FunctionDef, consts: dict[str, ast.expr]) -> None:
    """Bind compile-time call arguments into the helper body, then prune what that makes dead.
    A parameter the body reassigns is seeded with a leading ``param = <const>`` instead of
    substituted, so its rebinding is preserved.
    """
    reassigned = collect_assigned_names(hfn.body)
    direct = {name: value for name, value in consts.items() if name not in reassigned}
    seeded = [name for name in consts if name in reassigned]
    if direct:
        substitute_names(hfn, direct)
    for name in reversed(seeded):
        hfn.body.insert(0, ast.Assign(targets=[store_(name)], value=copy.deepcopy(consts[name])))
    if seeded:
        # Seed assignments only decide guards after the tuple fold carries them; an undecided
        # pair leaves two return extents and the seeded tuple parameter unemittable.
        desugar_tuples(hfn)
    if consts:
        FoldStaticNoneBranches().visit(hfn)
        # Same pruning one step wider: the substitution decides ordinary guards too, and
        # ``_conv2d``'s ``if kh == 1 and kw == 1 and stride == 1 and padding == 0`` is the shape
        # it leaves behind. An undecided guard is left exactly as it is.
        fold_constant_branches(hfn)
        hfn.body = drop_unreachable_after_return(hfn.body)
        drop_overwritten_seeds(hfn, seeded)
        ast.fix_missing_locations(hfn)

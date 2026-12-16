# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""One :class:`KernelIR` per helper that survives inlining."""

import ast
import collections
import copy
import dataclasses
import itertools
from collections.abc import Sequence

from hpcagent_bench.support.ordered import OrderedSet
from hpcagent_bench.translators.numpyto_common import dtypes
from hpcagent_bench.translators.numpyto_common.ast_build import name_, walk_nodes
from hpcagent_bench.translators.numpyto_common.emit_helpers.tokens import IDENT_RE
from hpcagent_bench.translators.numpyto_common.frontend.axes import reject_symbolic_axis, reject_unsupported_slices
from hpcagent_bench.translators.numpyto_common.frontend.body_rewrites import FoldSliceLocals, native_desugar
from hpcagent_bench.translators.numpyto_common.frontend.callsite import (
    ReplaceStmts,
    build_callsite_stmts,
    caller_side_shape,
    caller_side_symbol,
    held_before_table,
    materialise_argument,
    names_held_at,
    reorder_helper_call_args,
    shape_symbols,
    slices_array_argument,
)
from hpcagent_bench.translators.numpyto_common.frontend.helper_params import (
    DescKey,
    infer_helper_params,
    integer_valued_argument,
    mark_written_outputs,
    reject_subscripted_scalar_params,
    rename_shadowing_bindings,
    widen_counting_scalar_params,
)
from hpcagent_bench.translators.numpyto_common.frontend.helper_shapes import (
    ReturnArray,
    call_specialized_body,
    desc_key,
    helper_call_local_arrays,
    helper_return_array_shape,
    helper_return_shape_from_body,
    helper_returns_rank0,
    structure_key,
    target_shape_is_the_call_itself,
)
from hpcagent_bench.translators.numpyto_common.frontend.helper_specialize import (
    bind_array_dtype_arguments,
    bind_call_constants,
    drop_parameters,
    literal_call_arg,
    literal_key,
    rewrite_returns_to_outparam,
    specialise_helper_by_call_signature,
    strip_integer_casts,
)
from hpcagent_bench.translators.numpyto_common.frontend.inlining import (
    HoistMultiStmtHelpers,
    computes,
    unroll_const_list_loops,
)
from hpcagent_bench.translators.numpyto_common.frontend.module_constants import (
    fold_default_args,
    inline_module_constants,
    materialize_const_arrays,
)
from hpcagent_bench.translators.numpyto_common.frontend.shapes import (
    conflicting_rebind_shapes,
    indexed_assignments,
    local_array_def,
)
from hpcagent_bench.translators.numpyto_common.frontend.tuple_helpers import (
    InlineTupleHelperCalls,
    desugar_helper_tuples,
    fold_call_arg_constant,
    rewrite_helper_axes,
    tuple_template_for_call,
)
from hpcagent_bench.translators.numpyto_common.frontend.tuple_returns import (
    TupleElement,
    build_tuple_callsite_stmts,
    drop_tuple_returns,
    expand_forwarded_tuples,
    rewrite_tuple_returns_to_outparams,
    tuple_arity,
    tuple_elements,
)
from hpcagent_bench.translators.numpyto_common.ir import ArrayDesc, KernelIR, ScalarDesc, SymbolDesc

__all__ = [
    "ArraySpec",
    "HelperKirBuilder",
    "Scope",
    "Site",
    "build_helper_kirs",
    "collect_called_helper_defs",
    "has_no_native_value",
    "helper_call_sites",
    "helpers_callers_first",
]


def collect_called_helper_defs(tree: ast.Module, kernel_fn: ast.FunctionDef) -> list[ast.FunctionDef]:
    """Top-level helper ``FunctionDef``s still CALLED after inlining -- the ones
    inlining could not absorb (an early ``return`` / recursion). Collected
    transitively: a captured helper may call another non-inlinable helper, which
    must be emitted too. Returned in definition order (a callee defined above its
    caller emits first, so no forward declaration is needed)."""
    defs_by_name: dict[str, ast.FunctionDef] = {
        n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n is not kernel_fn
    }
    captured: dict[str, ast.FunctionDef] = {}
    frontier: list[ast.AST] = [kernel_fn]
    while frontier:
        node = frontier.pop()
        for sub in walk_nodes(node):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id in defs_by_name
                and sub.func.id not in captured
            ):
                d = defs_by_name[sub.func.id]
                captured[sub.func.id] = d
                frontier.append(d)
    # Definition order (as they appear in the module), so a helper that calls
    # another emits after its callee.
    return [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in captured]


def helper_call_sites(
    fn: ast.FunctionDef,
) -> tuple[dict[str, ast.Call], dict[str, ast.Assign], dict[str, list[ast.Assign]]]:
    """Helper call sites inside ONE scope: the first call of each name, its enclosing assignment
    (``X = h(...)`` / ``X[:, j] = h(...)`` -- the LHS classifies the return, array out-param vs
    by-value scalar, and sizes it), and EVERY ``X = h(...)`` site.

    Rewriting only the first left the others spelling the helper's ORIGINAL signature while the
    definition had moved to the out-param ABI; the arity happened to still match, so the reorder
    permuted unrelated slots and emitted a call that does not compile (vgg16's
    ``_maxpool2d(2, h[...], 2)``)."""
    call_of: dict[str, ast.Call] = {}
    assign_of: dict[str, ast.Assign] = {}
    assigns_of: dict[str, list[ast.Assign]] = {}
    for node in walk_nodes(fn):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
        ):
            assigns_of.setdefault(node.value.func.id, []).append(node)
            if node.value.func.id not in call_of:
                call_of[node.value.func.id] = node.value
                assign_of[node.value.func.id] = node
    for node in walk_nodes(fn):  # plain-call fallback (scalar helper in an expression)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id not in call_of:
            call_of[node.func.id] = node
    return call_of, assign_of, assigns_of


def helpers_callers_first(helper_defs: list[ast.FunctionDef], kernel_fn: ast.FunctionDef) -> list[ast.FunctionDef]:
    """``helper_defs`` reordered so a helper is visited before every helper it calls (a cycle excepted).

    A helper's parameters are inferred from a call site, and when the only site sits in a SIBLING
    that sibling's descriptor tables are the resolution scope -- which exist only once the sibling
    itself has been built. Independent helpers keep definition order. The emission order the C
    backend needs (callee defined above its caller, so no forward declaration) is a property of
    ``out``, restored by sorting it back at the end of :func:`build_helper_kirs`."""
    names = {h.name: h for h in helper_defs}
    calls = {
        h.name: sorted(
            {
                n.func.id
                for n in walk_nodes(h)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id in names
                and n.func.id != h.name
            }
        )
        for h in helper_defs
    }
    ordered: list[ast.FunctionDef] = []
    placed: OrderedSet[str] = OrderedSet()

    def visit(h: ast.FunctionDef) -> None:
        if h.name in placed:
            return
        placed.add(h.name)
        ordered.append(h)
        for callee in calls[h.name]:
            visit(names[callee])

    # Seeded from what the KERNEL calls, not from definition order: helpers are conventionally
    # written callee-above-caller, so walking definition order visits a sibling-only callee before
    # the caller whose tables resolve it, and it is skipped for having no reachable call site --
    # which is the very refusal this ordering exists to remove.
    for node in walk_nodes(kernel_fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names:
            visit(names[node.func.id])
    for h in helper_defs:
        visit(h)
    # The walk above puts a helper right after its FIRST caller; a second caller can still come later.
    callers = {h.name: {c for c in calls if h.name in calls[c]} for h in helper_defs}
    remaining = list(ordered)
    result: list[ast.FunctionDef] = []
    done: set[str] = set()
    while remaining:
        ready = next((h for h in remaining if callers[h.name] <= done), remaining[0])
        remaining.remove(ready)
        result.append(ready)
        done.add(ready.name)
    return result


def has_no_native_value(arg: ast.expr) -> bool:
    """Whether ``arg`` is ``None`` or a string literal: no C or Fortran parameter table has a type for either, so
    a call site that pins one has resolved it, and the helper takes no parameter for it."""
    return isinstance(arg, ast.Constant) and (arg.value is None or isinstance(arg.value, str))


#: A scope a helper call can live in, with the descriptors its arguments resolve against.
Scope = tuple[ast.FunctionDef, list[ArrayDesc], list[ScalarDesc], list[SymbolDesc]]


@dataclasses.dataclass(slots=True, kw_only=True)
class Site:
    """One helper being built: its first call site, the owning scope, and its working copy."""

    hdef: ast.FunctionDef
    hidx: int
    owner_fn: ast.FunctionDef
    oarrays: list[ArrayDesc]
    oscalars: list[ScalarDesc]
    osymbols: list[SymbolDesc]
    #: Owner descriptors by name; arrays include the locals bound from other helpers' calls.
    oarr_by: dict[str, ArrayDesc]
    osca_by: dict[str, ScalarDesc]
    osym_by: dict[str, SymbolDesc]
    call: ast.Call
    assign: ast.Assign | None
    assigns: list[ast.Assign]
    lhs: ast.expr | None
    hfn: ast.FunctionDef
    pnames: list[str]
    hconsts: set[str]


@dataclasses.dataclass(slots=True, kw_only=True)
class ArraySpec:
    """What every call site of one array-returning helper is checked against and rewritten with."""

    decl_pnames: list[str]
    pnames: list[str]
    kept_args: list[ast.expr]
    call_consts: dict[str, ast.expr]
    param_info: dict[str, tuple[tuple[str, ...], str]]
    extra_syms: list[str]
    hret_shape: list[str]
    hret_dtype: str
    inout: bool


class HelperKirBuilder:
    """Builds one :class:`KernelIR` per helper that survives inlining, rewriting its call sites.

    Helpers are visited callers-first, so a helper called only from a sibling resolves its arguments
    against that sibling's descriptors (registered in ``scopes`` once the sibling is built).
    """

    __slots__ = (
        "callsite_rewrites",
        "generation",
        "temporaries",
        "helper_defs",
        "held_tables",
        "hidx_of",
        "keep_helpers",
        "kernel_fn",
        "local_arrays",
        "out",
        "parent",
        "scopes",
        "tree",
    )

    def __init__(
        self,
        tree: ast.Module,
        kernel_fn: ast.FunctionDef,
        helper_defs: list[ast.FunctionDef],
        parent: KernelIR,
        keep_helpers: bool,
    ) -> None:
        self.tree = tree
        self.kernel_fn = kernel_fn
        self.parent = parent
        self.keep_helpers = keep_helpers
        #: The helpers the kernel still reaches (:func:`collect_called_helper_defs`), in definition order.
        self.helper_defs = list(helper_defs)
        #: Index of each helper in definition order, which names its out-param; a clone takes the next.
        self.hidx_of: dict[int, int] = {}
        self.out: list[KernelIR] = []
        #: {id(owner tree): {id(Assign): replacement stmts}}; call sites are not all in the kernel body.
        self.callsite_rewrites: dict[int, dict[int, list[ast.stmt]]] = {}
        self.scopes: list[Scope] = [(kernel_fn, parent.arrays, parent.scalars, parent.symbols)]
        #: Memo of :func:`helper_call_local_arrays`; ``generation`` retires entries whose trees changed.
        self.local_arrays: dict[tuple[str, int, DescKey, DescKey, DescKey], dict[str, ArrayDesc]] = {}
        self.generation = 0
        #: ``id(owner) -> (generation, held_before_table(owner))``: the locals bound before each statement of an owner.
        self.held_tables: dict[int, tuple[int, dict[int | None, set[str]]]] = {}
        #: Numbers the temporaries of call-site rewrites, so two rewrites of one statement never share a name.
        self.temporaries = itertools.count()

    def build(self) -> list[KernelIR]:
        """Build the kernel IR of each helper that survives inlining."""
        if not self.helper_defs:
            return []
        integers = frozenset(
            {s.name for s in self.parent.scalars if dtypes.is_integer(s.dtype)} | {s.name for s in self.parent.symbols}
        )
        kept_names = frozenset(h.name for h in self.helper_defs)
        for hdef in self.helper_defs:
            args = hdef.args
            if args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg:
                raise NotImplementedError(
                    f"helper {hdef.name!r} has positional-only, keyword-only, *args or **kwargs parameters, "
                    f"which its kept signature cannot spell"
                )
        strip_integer_casts(self.kernel_fn, kept_names, integers)
        bind_array_dtype_arguments(self.kernel_fn, kept_names, self.parent.arrays)
        for hdef in self.helper_defs:
            with indexed_assignments(hdef):
                local_integers = frozenset(
                    name
                    for name in OrderedSet(n.id for n in walk_nodes(hdef) if isinstance(n, ast.Name))
                    if integer_valued_argument(name_(name), hdef, {}, {})
                )
            strip_integer_casts(hdef, kept_names, local_integers)
        expand_forwarded_tuples(self.helper_defs)
        # Lift helper calls nested in expressions into assignments: the assignment target is what
        # classifies the return as an array.
        hoist = HoistMultiStmtHelpers({h.name: h for h in self.helper_defs}, every_form=True)
        for owner in (self.kernel_fn, *self.helper_defs):
            hoist.visit(owner)
            ast.fix_missing_locations(owner)
        self.hidx_of = {id(h): i for i, h in enumerate(self.helper_defs)}
        pending = collections.deque(helpers_callers_first(self.helper_defs, self.kernel_fn))
        while pending:
            hdef = pending.popleft()
            # Split off the clones first: a clone is built next, as a second helper with its own literals.
            pending.extendleft(reversed(self.split_by_call_signature(hdef)))
            site = self.first_site(hdef, self.hidx_of[id(hdef)])
            if site is not None:
                self.build_helper(site)
        for owner_fn, unused_arrays, unused_scalars, unused_symbols in self.scopes:
            rewrites = self.callsite_rewrites.get(id(owner_fn))
            if rewrites:
                ReplaceStmts(rewrites).visit(owner_fn)
                ast.fix_missing_locations(owner_fn)
        self.refuse_unemitted_callees()
        # Last, once every helper's param_order() is final and the call sites are rewritten.
        trees: list[ast.AST] = [self.kernel_fn, *(h.tree for h in self.out)]
        reorder_helper_call_args(trees, self.out)
        # Built callers-first, emitted callee-first so a C caller sees a definition.
        defn_order = {h.name: i for i, h in enumerate(self.helper_defs)}
        self.out.sort(key=lambda ir: defn_order[ir.kernel_name])
        return self.out

    def split_by_call_signature(self, hdef: ast.FunctionDef) -> list[ast.FunctionDef]:
        """One clone of ``hdef`` per further set of constant arguments its calls pass, among the kernel and the
        helpers built so far (its callers, all built before it); the clones follow it in ``helper_defs``."""
        owners = []
        for fn, arrays, scalars, symbols in self.scopes:
            arr_by = {a.name: a for a in arrays}
            # A local bound from another helper's call has that helper's return extent, which no resolver
            # reads off its arguments: keyed by a guess, two sites of different shapes shared one body.
            arr_by.update(self.chased_locals(fn, arr_by, {s.name: s for s in scalars}, {s.name: s for s in symbols}))
            owners.append((fn, arr_by))
        clones = specialise_helper_by_call_signature(self.tree, hdef, owners)
        at = self.helper_defs.index(hdef)
        for offset, clone in enumerate(clones, start=1):
            self.helper_defs.insert(at + offset, clone)
            self.hidx_of[id(clone)] = len(self.hidx_of)
        return clones

    def splice(self, owner: ast.FunctionDef, stmt: ast.stmt, replacement: Sequence[ast.stmt]) -> None:
        """Replace ``stmt`` of ``owner`` by ``replacement`` once every helper is built, keeping what an earlier
        rewrite of the same statement put around it."""
        rewrites = self.callsite_rewrites.setdefault(id(owner), {})
        existing = rewrites.get(id(stmt), [stmt])
        at = existing.index(stmt)
        rewrites[id(stmt)] = [*existing[:at], *replacement, *existing[at + 1 :]]

    def rewrote(self, owner: ast.FunctionDef) -> None:
        """``owner``'s tree changed: renumber it and retire the memo."""
        self.generation += 1
        ast.fix_missing_locations(owner)

    def first_site(self, hdef: ast.FunctionDef, hidx: int) -> Site | None:
        """The first call of ``hdef`` in the first scope that calls it, or ``None`` when none does."""
        for owner_fn, oarrays, oscalars, osymbols in self.scopes:
            call_of, assign_of, assigns_of = helper_call_sites(owner_fn)
            if hdef.name in call_of:
                break
        else:
            return None
        with indexed_assignments(owner_fn):
            return self.site_of(hdef, hidx, owner_fn, (oarrays, oscalars, osymbols), (call_of, assign_of, assigns_of))

    def site_of(
        self,
        hdef: ast.FunctionDef,
        hidx: int,
        owner_fn: ast.FunctionDef,
        scope: tuple[list[ArrayDesc], list[ScalarDesc], list[SymbolDesc]],
        sites: tuple[dict[str, ast.Call], dict[str, ast.Assign], dict[str, list[ast.Assign]]],
    ) -> Site:
        """The :class:`Site` of ``hdef``'s first call in ``owner_fn``, read against ``owner_fn`` as it stands (the
        assignments of the tree are indexed once by the caller: nothing here rewrites it)."""
        oarrays, oscalars, osymbols = scope
        call_of, assign_of, assigns_of = sites
        oarr_by = {a.name: a for a in oarrays}
        osca_by = {s.name: s for s in oscalars}
        osym_by = {s.name: s for s in osymbols}
        # Locals bound from another helper's call carry a shape only the callee's return gives.
        # Resolution only: they never join ``oarrays`` (the emitted ABI).
        oarr_by.update(copy.deepcopy(self.chased_locals(owner_fn, oarr_by, osca_by, osym_by)))
        assign = assign_of.get(hdef.name)
        call = call_of[hdef.name]
        hfn = copy.deepcopy(hdef)
        # A call that stops short of the helper's positional parameters leaves the rest DEFAULTED,
        # and a defaulted parameter no call passes is a compile-time constant, exactly as a kernel's
        # own defaulted params are (:func:`fold_default_args`). Left in the signature the parameter
        # keeps an ABI slot the call never fills -- the call reads one register off from there on --
        # and the body reads a name no descriptor covers ("unknown parameter 'k'").
        fold_default_args(
            hfn, [a.arg for a in hfn.args.args[: len(call.args)]] + [kw.arg for kw in call.keywords if kw.arg]
        )
        rename_shadowing_bindings(hfn, call.args, owner_fn, oarr_by)
        pnames = [a.arg for a in hfn.args.args]
        return Site(
            hdef=hdef,
            hidx=hidx,
            owner_fn=owner_fn,
            oarrays=oarrays,
            oscalars=oscalars,
            osymbols=osymbols,
            oarr_by=oarr_by,
            osca_by=osca_by,
            osym_by=osym_by,
            call=call,
            assign=assign,
            assigns=assigns_of.get(hdef.name, [assign] if assign is not None else []),
            lhs=assign.targets[0] if assign is not None else None,
            hfn=hfn,
            pnames=pnames,
            hconsts=set(),
        )

    def chased_locals(
        self,
        owner_fn: ast.FunctionDef,
        oarr_by: dict[str, ArrayDesc],
        osca_by: dict[str, ScalarDesc],
        osym_by: dict[str, SymbolDesc],
    ) -> dict[str, ArrayDesc]:
        """The local arrays of the helper calls in ``owner_fn``, cached per owner structure and scope."""
        key = (structure_key(owner_fn), self.generation, desc_key(oarr_by), desc_key(osca_by), desc_key(osym_by))
        chased = self.local_arrays.get(key)
        if chased is None:
            chased = helper_call_local_arrays(owner_fn, self.helper_defs, oarr_by, osca_by, osym_by)
            self.local_arrays[key] = chased
        return chased

    def build_helper(self, site: Site) -> None:
        """Build the kernel IR of the helper called at ``site``, its shapes taken from that call."""
        returned = helper_return_array_shape(site.lhs, site.oarr_by, site.owner_fn)
        # Every extent comes off the first call site, so an argument rebound to another shape
        # elsewhere makes the inference unsound.
        for node in ([site.lhs] if site.lhs is not None else []) + list(site.call.args):
            clash = conflicting_rebind_shapes(site.owner_fn, node, site.oarr_by, ignore=site.assign)
            if clash is not None:
                raise NotImplementedError(
                    f"helper {site.hdef.name!r} is called on {ast.unparse(node)!r}, which is rebound to both {clash[0]} and "
                    f"{clash[1]}; the helper's extents are emitted as constants and cannot serve both"
                )
        # The parent's folded names carry over: array params reuse the parent's folded shapes.
        site.hconsts = set(self.parent.inlined_consts) | set(inline_module_constants(self.tree, site.hfn, site.pnames))
        # A lookup table the body reads is a local of the helper, as of the kernel; a free name would be a parameter.
        materialize_const_arrays(self.tree, site.hfn, site.pnames)
        # The kernel body's desugars and const-list unroll; before mark_written_outputs so a
        # ufunc-out / roll rewrite counts as a write.
        native_desugar(site.hfn)
        unroll_const_list_loops(site.hfn)
        if returned is None or target_shape_is_the_call_itself(site.owner_fn, site.lhs, site.oarr_by, site.hdef.name):
            returned = self.return_shape_from_body(site, returned, self.helper_defs)
        if returned is None:
            self.build_by_value(site)
        else:
            self.build_array_return(site, *returned)

    @staticmethod
    def return_shape_from_body(
        site: Site, returned: ReturnArray | None, helper_defs: Sequence[ast.FunctionDef]
    ) -> ReturnArray | None:
        """The helper body's own answer when the call-site target says nothing: it wins when it sizes
        the return, when the target gave nothing, or when every return is provably rank 0 (a
        reduction must stay by-value even though the target guess broadcast it)."""
        probe = call_specialized_body(site.hfn, site.pnames, site.call.args)
        others = [h for h in helper_defs if h is not site.hdef]
        from_body = helper_return_shape_from_body(
            probe, site.pnames, site.call.args, site.oarr_by, site.osca_by, site.osym_by, site.owner_fn, others
        )
        if (
            from_body is not None
            or returned is None
            or helper_returns_rank0(
                probe, site.pnames, site.call.args, site.oarr_by, site.osca_by, site.osym_by, site.owner_fn, others
            )
        ):
            return from_body
        return returned

    def build_by_value(self, site: Site) -> None:
        """A scalar (by-value) or void helper. Compile-time call arguments are bound into the body. A ``None`` or
        string argument has no C or Fortran parameter type, so its slot leaves the signature and every call."""
        hfn, pnames = site.hfn, site.pnames
        call_consts: dict[str, ast.expr] = {}
        for pn, a in zip(pnames, site.call.args, strict=False):
            if literal_call_arg(a):
                call_consts[pn] = a
                continue
            folded = fold_call_arg_constant(a, site.oarrays, site.oscalars, site.osymbols)
            if folded is not None:
                call_consts[pn] = folded
        bind_call_constants(hfn, call_consts)
        arrays, scalars, symbols = infer_helper_params(
            pnames, site.call.args, site.oarr_by, site.osca_by, site.osym_by, site.owner_fn
        )
        # The helper's own compile-time tuples, against its param ranks, before the axis guards.
        rewrite_helper_axes(hfn, arrays, scalars)
        bind_array_dtype_arguments(hfn, frozenset(h.name for h in self.helper_defs), arrays)
        self.splice_tuple_callees(hfn, arrays, scalars, symbols)
        desugar_helper_tuples(hfn, arrays, scalars, symbols)
        calls = self.calls_of(site.hdef)
        if self.splice_tuple_returns(site, calls):
            return
        self.drop_native_less_slots(site, calls, scalars, symbols)
        elements = self.tuple_layout(site, calls)
        self.refuse_by_value_forms(site, arrays, returns_tuple=tuple_arity(hfn) is not None)
        # A kept helper is lowered as its own kernel, so it needs the kernel body's guards.
        reject_symbolic_axis(hfn)
        reject_unsupported_slices(hfn)
        reject_subscripted_scalar_params(hfn, scalars, site.hdef.name)
        widen_counting_scalar_params(hfn, scalars)
        mark_written_outputs(hfn, arrays)
        outs = [f"__hret_{site.hidx}_{k}" for k in range(len(elements))]
        arrays.extend(
            ArrayDesc(name=out, dtype=el.dtype, shape=el.shape, is_output=True)
            for out, el in zip(outs, elements, strict=True)
        )
        extra_syms = sorted(s for s in shape_symbols(arrays) if s not in set(pnames))
        if extra_syms:
            self.thread_extra_symbols(site, calls, extra_syms)
            symbols.extend(SymbolDesc(name=s) for s in extra_syms)
        self.materialise_array_arguments(site, calls, arrays)
        if outs:
            rewrite_tuple_returns_to_outparams(hfn, outs)
        returns_value = any(isinstance(n, ast.Return) and n.value is not None for n in walk_nodes(hfn))
        self.out.append(
            KernelIR(
                tree=hfn,
                kernel_name=site.hdef.name,
                short_name=site.hdef.name,
                input_args=list(pnames) + extra_syms + outs,
                symbols=symbols,
                arrays=arrays,
                scalars=scalars,
                source_path=self.parent.source_path,
                inlined_consts=site.hconsts,
                # Void when nothing is returned: a "scalar" helper gets a result slot in C/Fortran. A tuple's
                # out-parameters are written like an array return's.
                return_kind=outs[0] if outs else "scalar" if returns_value else None,
            )
        )
        self.scopes.append((hfn, arrays, scalars, symbols))
        if elements:
            self.bind_tuple_calls(site, calls, elements)

    def tuple_layout(self, site: Site, calls: list[tuple[ast.FunctionDef, ast.Call]]) -> list[TupleElement]:
        """The out-parameters of the tuple the helper returns: none when it returns no tuple, and none when
        every call discards the result (its returns are then dropped, as a helper that updates its arguments
        in place and returns them has no other effect)."""
        hfn = site.hfn
        if tuple_arity(hfn) is None:
            return []
        statements = self.call_statements(calls)
        if all(isinstance(statements.get(id(call)), ast.Expr) for unused, call in calls):
            drop_tuple_returns(hfn)
            return []
        return tuple_elements(
            hfn,
            site.pnames,
            site.call.args,
            site.oarr_by,
            site.osca_by,
            site.osym_by,
            site.owner_fn,
            [h for h in self.helper_defs if h is not site.hdef],
        )

    @staticmethod
    def call_statements(calls: list[tuple[ast.FunctionDef, ast.Call]]) -> dict[int, ast.Assign | ast.Expr]:
        """``{id(call): the statement of its owner whose value is exactly that call}``, an assignment or a bare call
        statement, from one walk per owner. A call inside a larger expression has no entry."""
        owners = {id(owner): owner for owner, unused in calls}
        return {
            id(n.value): n
            for owner in owners.values()
            for n in walk_nodes(owner)
            if isinstance(n, (ast.Assign, ast.Expr)) and isinstance(n.value, ast.Call)
        }

    def caller_names(self, owner: ast.FunctionDef, stmt: ast.AST | None) -> set[str]:
        """What ``owner`` can name where ``stmt`` runs: its descriptors, parameters and the locals bound before
        (only its descriptors and parameters when ``stmt`` is ``None``, see :func:`names_held_at`)."""
        bound: set[str] = set()
        if stmt is not None:
            cached = self.held_tables.get(id(owner))
            if cached is None or cached[0] != self.generation:
                cached = (self.generation, held_before_table(owner))
                self.held_tables[id(owner)] = cached
            bound = cached[1].get(id(stmt), cached[1][None])
        return names_held_at(owner, *self.scope_of(owner), bound)

    def bind_tuple_calls(
        self, site: Site, calls: list[tuple[ast.FunctionDef, ast.Call]], elements: list[TupleElement]
    ) -> None:
        """Rewrite every ``a, b = h(...)`` call into the buffers' allocation, the call and the targets' binding."""
        name = site.hdef.name
        statements = self.call_statements(calls)
        for owner, call in calls:
            stmt = statements.get(id(call))
            if stmt is None or (isinstance(stmt, ast.Assign) and not isinstance(stmt.targets[0], ast.Tuple)):
                raise NotImplementedError(
                    f"helper {name!r} returns a tuple that its call {ast.unparse(call)!r} does not unpack "
                    f"into names, so its out-parameters have no targets"
                )
            targets: list[ast.expr | None] = [None] * len(elements)
            if isinstance(stmt, ast.Assign):
                unpacked = stmt.targets[0]
                assert isinstance(unpacked, ast.Tuple)
                if len(unpacked.elts) != len(elements) or any(isinstance(t, ast.Starred) for t in unpacked.elts):
                    raise NotImplementedError(
                        f"helper {name!r} returns {len(elements)} values but {ast.unparse(stmt)!r} unpacks another count"
                    )
                targets = list(unpacked.elts)
            oa = self.scope_of(owner)[0]
            arr_by = {a.name: a for a in oa}
            held = self.caller_names(owner, stmt)
            shapes = [
                list(el.shape)
                if el.scalar
                else caller_side_shape([str(t) for t in el.shape], held, site.pnames, call.args, site.hfn, name, arr_by)
                for el in elements
            ]
            reads = frozenset(ident for arg in call.args for ident in IDENT_RE.findall(ast.unparse(arg)))
            bound = build_tuple_callsite_stmts(
                targets,
                call,
                elements,
                shapes,
                f"{site.hidx}_{next(self.temporaries)}",
                frozenset(a.name for a in oa),
                reads,
            )
            self.splice(owner, stmt, bound)
            self.rewrote(owner)

    @staticmethod
    def drop_native_less_slots(
        site: Site, calls: list[tuple[ast.FunctionDef, ast.Call]], scalars: list[ScalarDesc], symbols: list[SymbolDesc]
    ) -> None:
        """Remove the parameters the first call binds to ``None`` or a string from the helper and from every call.

        The literal is already folded into the body, so every call has to pass that same literal: the one
        specialised body serves no other."""
        name, pnames = site.hdef.name, site.pnames
        dropped = {pn for pn, a in zip(pnames, site.call.args, strict=False) if has_no_native_value(a)}
        if not dropped:
            return
        slots = [k for k, pn in enumerate(pnames) if pn in dropped]
        for unused, call in calls:
            passed = [call.args[k] for k in slots] if len(call.args) == len(pnames) else None
            if passed is None or any(
                not has_no_native_value(a) or literal_key(a) != literal_key(site.call.args[k])
                for k, a in zip(slots, passed, strict=True)
            ):
                raise NotImplementedError(
                    f"helper {name!r} is specialized on {sorted(dropped)} but another call site passes other "
                    f"arguments there; give the two calls their own helper"
                )
        for unused, call in calls:
            call.args = [a for k, a in enumerate(call.args) if k not in slots]
        drop_parameters(site.hfn, dropped)
        pnames[:] = [pn for pn in pnames if pn not in dropped]
        scalars[:] = [sc for sc in scalars if sc.name not in dropped]
        symbols[:] = [sy for sy in symbols if sy.name not in dropped]

    def materialise_array_arguments(
        self, site: Site, calls: list[tuple[ast.FunctionDef, ast.Call]], arrays: list[ArrayDesc]
    ) -> None:
        """Bind every array-expression argument of a by-value helper call to a temporary before the statement.

        The helper's array parameter is a pointer, so ``_reduce(x * 2.0, n)`` cannot be passed as written;
        the call site fills a contiguous temporary of the parameter's extent instead, as an array-returning
        helper's call site does (:func:`build_callsite_stmts`)."""
        by_name = {a.name: a for a in arrays}
        statements: dict[int, ast.Assign | ast.Expr] | None = None
        for owner, call in calls:
            wanted = [
                (k, by_name[pn])
                for k, (pn, arg) in enumerate(zip(site.pnames, call.args, strict=False))
                if pn in by_name and (computes(arg) or slices_array_argument(arg))
            ]
            if not wanted:
                continue
            if statements is None:
                statements = self.call_statements(calls)
            stmt = statements.get(id(call))
            if stmt is None:
                raise NotImplementedError(
                    f"helper {site.hdef.name!r} is called with the array expression "
                    f"{ast.unparse(call.args[wanted[0][0]])!r} inside a larger expression, where no temporary "
                    f"can be bound before the call"
                )
            arr_by = {a.name: a for a in self.scope_of(owner)[0]}
            held = self.caller_names(owner, stmt)
            pre: list[str] = []
            post: list[str] = []
            for k, desc in wanted:
                arg = call.args[k]
                shape = caller_side_shape(
                    [str(t) for t in desc.shape], held, site.pnames, call.args, site.hfn, site.hdef.name, arr_by
                )
                tag = f"{site.hidx}_{next(self.temporaries)}_{k}"
                tmp = f"__harg_{tag}"
                if desc.is_output:
                    window = self.written_window(site, call, k, tag, pre)
                    pre.extend(materialise_argument(tmp, shape, desc.dtype, window))
                    # The helper writes through the window: the copy goes back to the elements it was read from.
                    post.append(f"{ast.unparse(window)} = {tmp}")
                else:
                    pre.extend(materialise_argument(tmp, shape, desc.dtype, arg))
                call.args[k] = name_(tmp)
            self.splice(owner, stmt, [*ast.parse("\n".join(pre)).body, stmt, *ast.parse("\n".join(post)).body])
            self.rewrote(owner)

    @staticmethod
    def written_window(site: Site, call: ast.Call, k: int, tag: str, pre: list[str]) -> ast.Subscript:
        """The window argument ``k`` of ``call`` that its helper writes, with every bound and index frozen.

        The copy back runs after the call, so a bound the call site rebinds (``n = h(x[n:n + 4])``) must
        keep its value from before: each one is bound to a temporary first (appended to ``pre``) and the
        window is respelled in them. A computed argument has no elements to copy back into, and a window
        that shares its array with another argument may be written through the other, so both are refused."""
        arg = call.args[k]
        name = site.hdef.name
        if not (isinstance(arg, ast.Subscript) and isinstance(arg.value, ast.Name)):
            raise NotImplementedError(
                f"helper {name!r} writes its argument {ast.unparse(arg)!r}, which is not a named array or a window "
                f"of one, so there is nothing to copy the result back into"
            )
        base = arg.value.id
        for j, other in enumerate(call.args):
            if j != k and aliases_array(other, base):
                raise NotImplementedError(
                    f"helper {name!r} writes the window {ast.unparse(arg)!r}, and {ast.unparse(other)!r} is "
                    f"another argument that reads the same array"
                )
        frozen = 0

        def freeze(expr: ast.expr | None) -> ast.expr | None:
            nonlocal frozen
            if expr is None or isinstance(expr, ast.Constant):
                return expr
            temp = f"__hwin_{tag}_{frozen}"
            frozen += 1
            pre.append(f"{temp} = {ast.unparse(expr)}")
            return name_(temp)

        elts = arg.slice.elts if isinstance(arg.slice, ast.Tuple) else [arg.slice]
        frozen_elts: list[ast.expr] = [
            ast.Slice(lower=freeze(e.lower), upper=freeze(e.upper), step=freeze(e.step))
            if isinstance(e, ast.Slice)
            else freeze(e) or e
            for e in elts
        ]
        index = frozen_elts[0] if len(frozen_elts) == 1 else ast.Tuple(elts=frozen_elts, ctx=ast.Load())
        return ast.Subscript(value=name_(base), slice=index, ctx=ast.Load())

    def calls_of(self, hdef: ast.FunctionDef) -> list[tuple[ast.FunctionDef, ast.Call]]:
        """Every call of ``hdef`` with its owning tree. An already-built sibling is represented by its
        built copy, since splicing into the original lands in a tree nothing emits."""
        built = {ir.kernel_name: ir.tree for ir in self.out}
        owners = [self.kernel_fn] + [built.get(h.name, h) for h in self.helper_defs if h is not hdef]
        return [
            (owner, n)
            for owner in owners
            for n in walk_nodes(owner)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == hdef.name
        ]

    def scope_of(self, owner: ast.FunctionDef) -> tuple[list[ArrayDesc], list[ScalarDesc], list[SymbolDesc]]:
        """The arrays, scalars and symbols in scope of ``owner``."""
        for fn, a, sc, sy in self.scopes:
            if fn is owner:
                return a, sc, sy
        return self.parent.arrays, self.parent.scalars, self.parent.symbols

    def splice_tuple_returns(self, site: Site, calls: list[tuple[ast.FunctionDef, ast.Call]]) -> bool:
        """Splice a helper whose folded body only returns a tuple into every call site (a tuple has no
        C/Fortran return), then fold the spliced tuples in each owner. ``False`` when some call site
        does not fit the template, in which case the helper must stay a function."""
        pnames = site.pnames
        templates: dict[int, ast.expr] = {}
        if calls and all(not c.keywords and len(c.args) == len(pnames) for unused, c in calls):
            for owner, call in calls:
                oa, osc, osy = self.scope_of(owner)
                template = tuple_template_for_call(
                    site.hdef,
                    call,
                    self.tree,
                    self.parent,
                    {a.name: a for a in oa},
                    {s.name: s for s in osc},
                    {s.name: s for s in osy},
                    owner,
                )
                if template is None:
                    templates.clear()
                    break
                templates[id(call)] = template
        if not templates:
            return False
        for owner in {id(o): o for o, unused in calls}.values():
            InlineTupleHelperCalls(pnames, templates).visit(owner)
            # A built owner never passes through the loop again, so its spliced tuples fold here.
            oa, osc, osy = self.scope_of(owner)
            desugar_helper_tuples(owner, oa, osc, osy)
            # The spliced ``src, dst = (slice(..), slice(..))`` binds windows only once split.
            FoldSliceLocals().apply(owner)
            reject_symbolic_axis(owner)
            reject_unsupported_slices(owner)
            self.rewrote(owner)
        return True

    def splice_tuple_callees(
        self, hfn: ast.FunctionDef, arrays: list[ArrayDesc], scalars: list[ScalarDesc], symbols: list[SymbolDesc]
    ) -> None:
        """Splice into ``hfn`` each call of a tuple-returning helper whose result this call's arguments decide.

        ``hfn`` knows the kinds of its own parameters, so ``kernel_size = _as_tuple(kernel_size, 2)`` on a scalar
        ``kernel_size`` is ``(kernel_size, kernel_size)`` here. Left as a call until the callee is built (after
        ``hfn``, callers first), the extents ``hfn``'s call site is sized by still read ``kernel_size[0]``, which
        the caller respells as an index of the scalar it passes (conv2d_avgpool_sigmoid_sum's ``_avgpool2d``)."""
        callees = {h.name: h for h in self.helper_defs if h.name != hfn.name}
        arr_by = {a.name: a for a in arrays}
        sca_by = {s.name: s for s in scalars}
        sym_by = {s.name: s for s in symbols}
        templates: dict[str, dict[int, ast.expr]] = {}
        for call in walk_nodes(hfn):
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in callees):
                continue
            callee = callees[call.func.id]
            if call.keywords or len(call.args) != len(callee.args.args):
                continue
            template = tuple_template_for_call(callee, call, self.tree, self.parent, arr_by, sca_by, sym_by, hfn)
            if template is not None:
                templates.setdefault(callee.name, {})[id(call)] = template
        for name, by_call in templates.items():
            InlineTupleHelperCalls([a.arg for a in callees[name].args.args], by_call).visit(hfn)
        if templates:
            ast.fix_missing_locations(hfn)

    @staticmethod
    def refuse_by_value_forms(site: Site, arrays: list[ArrayDesc], returns_tuple: bool) -> None:
        """Refuse what a by-value helper cannot emit: a single value unpacked into several names (one C return
        slot), or a return of its own allocation (the value belongs in an out-param the call site does not have)."""
        hfn, name = site.hfn, site.hdef.name
        if isinstance(site.lhs, ast.Tuple) and not returns_tuple:
            raise NotImplementedError(
                f"helper {name!r} is unpacked into several names but returns one value; "
                f"it has no standalone ABI and must be inlined into its caller"
            )
        # The helper's own params are the scope its local allocations resolve against.
        harr_by = {a.name: a for a in arrays}
        for n in walk_nodes(hfn):
            if (
                isinstance(n, ast.Return)
                and isinstance(n.value, ast.Name)
                and local_array_def(hfn, n.value.id, harr_by) is not None
            ):
                raise NotImplementedError(
                    f"helper {name!r} returns its own array {n.value.id!r} by value; the call site's "
                    f"target did not resolve to an array, so there is no out-param to write it into"
                )

    def thread_extra_symbols(
        self, site: Site, calls: list[tuple[ast.FunctionDef, ast.Call]], extra_syms: list[str]
    ) -> None:
        """Shape symbols the helper's array params name but the call does not pass become parameters,
        appended to every call. A caller can only pass a symbol it holds (its own shapes included)."""
        for owner, call in calls:
            absent = [sy for sy in extra_syms if sy not in self.caller_names(owner, call)]
            if absent:
                raise NotImplementedError(
                    f"helper {site.hdef.name!r} needs shape symbols {absent}, which its caller does not hold; "
                    f"it must be inlined into its caller"
                )
        for owner, call in calls:
            call.args.extend(name_(s) for s in extra_syms)
            self.rewrote(owner)

    def build_array_return(self, site: Site, hret_shape: list[str], hret_dtype: str) -> None:
        """An array-returning helper: specialised on the first site's literal arguments, unused params
        dropped, the return written into an out-param (or into the argument it already updates).

        A fresh out-param is a TEMPORARY, and temporaries live in the compute dtype: a helper returning
        into a bf16 / fp8 target returns float, and the caller demotes on its copy into the target."""
        hfn, hdef = site.hfn, site.hdef
        hret_dtype = dtypes.compute_dtype(hret_dtype)
        call_consts = {pn: a for pn, a in zip(site.pnames, site.call.args, strict=False) if literal_call_arg(a)}
        # Also prunes what the substitution makes dead, so ``used`` below sees no dead reads.
        bind_call_constants(hfn, call_consts)
        used = {n.id for n in walk_nodes(hfn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        # A literal ``None`` or string has no native spelling: the parameter it binds leaves the signature and the call,
        # whatever the body still names (``stride = kernel_size`` rebinding it is a local from there on).
        no_native = {pn for pn, a in zip(site.pnames, site.call.args, strict=False) if has_no_native_value(a)}
        keep = [
            (pn, a) for pn, a in zip(site.pnames, site.call.args, strict=False) if pn in used and pn not in no_native
        ]
        decl_pnames = list(site.pnames)
        pnames = [pn for pn, unused in keep]
        kept_args = [a for unused, a in keep]
        drop_parameters(hfn, {a.arg for a in hfn.args.args if a.arg not in used or a.arg in no_native})
        arrays, scalars, symbols = infer_helper_params(
            pnames, kept_args, site.oarr_by, site.osca_by, site.osym_by, site.owner_fn
        )
        # Before ``hret`` joins ``arrays``: fold the helper's tuples, then the kernel-body guards.
        rewrite_helper_axes(hfn, arrays, scalars)
        bind_array_dtype_arguments(hfn, frozenset(h.name for h in self.helper_defs), arrays)
        self.splice_tuple_callees(hfn, arrays, scalars, symbols)
        desugar_helper_tuples(hfn, arrays, scalars, symbols)
        reject_symbolic_axis(hfn)
        reject_unsupported_slices(hfn)
        reject_subscripted_scalar_params(hfn, scalars, hdef.name)
        widen_counting_scalar_params(hfn, scalars)
        mark_written_outputs(hfn, arrays)
        inout_param = self.inout_param_(site, pnames, kept_args, arrays, hret_shape)
        if inout_param is not None:
            hret = inout_param
        else:
            hret = f"__hret_{site.hidx}"
            arrays.append(ArrayDesc(name=hret, dtype=hret_dtype, shape=tuple(hret_shape), is_output=True))
        # Shape symbols the array params name that no argument passes; a sibling caller must hold them.
        extra_syms = sorted(s for s in shape_symbols(arrays) if s not in set(pnames))
        if extra_syms and site.owner_fn is not self.kernel_fn:
            held = self.caller_names(site.owner_fn, site.assign)
            absent = [sy for sy in extra_syms if sy not in held]
            if absent:
                raise NotImplementedError(
                    f"helper {hdef.name!r} needs shape symbols {absent}, which its calling "
                    f"helper does not hold; it must be inlined into its caller"
                )
        symbols.extend(SymbolDesc(name=s) for s in extra_syms)
        rewrite_returns_to_outparam(hfn, hret)
        self.out.append(
            KernelIR(
                tree=hfn,
                kernel_name=hdef.name,
                short_name=hdef.name,
                input_args=list(pnames) + extra_syms + ([] if inout_param is not None else [hret]),
                symbols=symbols,
                arrays=arrays,
                scalars=scalars,
                source_path=self.parent.source_path,
                inlined_consts=site.hconsts,
                return_kind=hret,
            )
        )
        self.scopes.append((hfn, arrays, scalars, symbols))
        if site.assign is not None:
            spec = ArraySpec(
                decl_pnames=decl_pnames,
                pnames=pnames,
                kept_args=kept_args,
                call_consts=call_consts,
                param_info={a.name: (a.shape, a.dtype) for a in arrays if a.name != hret},
                extra_syms=extra_syms,
                hret_shape=hret_shape,
                hret_dtype=hret_dtype,
                inout=inout_param is not None,
            )
            sidx = 0
            for caller in self.callers_of(site):
                for assign in caller.assigns:
                    if isinstance(assign.value, ast.Call):
                        self.rewrite_array_call_site(caller, spec, sidx, assign)
                        sidx += 1

    @staticmethod
    def inout_param_(
        site: Site, pnames: list[str], kept_args: Sequence[ast.expr], arrays: list[ArrayDesc], hret_shape: list[str]
    ) -> str | None:
        """``X = h(X, ...)``: the parameter the result is written back into, which then takes the one
        ABI slot (a second out-param would alias it under ``restrict``). Both extents must agree."""
        if not isinstance(site.lhs, ast.Name):
            return None
        lhs_id = site.lhs.id
        inout_param = next(
            (pn for pn, a in zip(pnames, kept_args, strict=False) if isinstance(a, ast.Name) and a.id == lhs_id), None
        )
        if inout_param is None:
            return None
        desc = next((a for a in arrays if a.name == inout_param), None)
        if desc is None or tuple(str(s) for s in desc.shape) != tuple(str(s) for s in hret_shape):
            got = tuple(desc.shape) if desc is not None else None
            raise NotImplementedError(
                f"helper {site.hdef.name!r} returns into its own argument {inout_param!r}, but the argument is "
                f"{got} and the result is {tuple(hret_shape)}; one in-out pointer cannot carry both extents "
                f"while a helper's dimensions are emitted as constants"
            )
        desc.is_output = True
        return inout_param

    def callers_of(self, site: Site) -> list[Site]:
        """``site`` and the same helper's call sites in every OTHER scope, each as a :class:`Site` of its own owner.

        The body is built once, from the first site, but every scope that calls it (the kernel, a sibling
        helper, a clone of the sibling) has its own call statements to respell into the array-return ABI,
        against its own descriptors."""
        callers = [site]
        for owner_fn, oarrays, oscalars, osymbols in self.scopes:
            if owner_fn is site.owner_fn:
                continue
            unused_call, unused_assign, assigns_of = helper_call_sites(owner_fn)
            assigns = assigns_of.get(site.hdef.name, [])
            if not assigns:
                continue
            oarr_by = {a.name: a for a in oarrays}
            osca_by = {sc.name: sc for sc in oscalars}
            osym_by = {sy.name: sy for sy in osymbols}
            oarr_by.update(copy.deepcopy(self.chased_locals(owner_fn, oarr_by, osca_by, osym_by)))
            callers.append(
                dataclasses.replace(
                    site,
                    owner_fn=owner_fn,
                    oarrays=oarrays,
                    oscalars=oscalars,
                    osymbols=osymbols,
                    oarr_by=oarr_by,
                    osca_by=osca_by,
                    osym_by=osym_by,
                    assign=assigns[0],
                    assigns=assigns,
                    lhs=assigns[0].targets[0],
                )
            )
        return callers

    def rewrite_array_call_site(self, site: Site, spec: ArraySpec, sidx: int, assign: ast.Assign) -> None:
        """Queue the caller-side statements for one ``X = h(...)`` site. The body is specialised on the
        first site's literal arguments and shapes, so a site disagreeing on either is refused."""
        name = site.hdef.name
        assert isinstance(assign.value, ast.Call)
        site_args = assign.value.args
        if len(site_args) != len(spec.decl_pnames):
            raise NotImplementedError(
                f"helper {name!r} is called with {len(site_args)} args at one "
                f"site and declares {len(spec.decl_pnames)}; the call sites disagree"
            )
        site_consts = {
            pn: literal_key(a) for pn, a in zip(spec.decl_pnames, site_args, strict=False) if literal_call_arg(a)
        }
        first_consts = {pn: literal_key(a) for pn, a in spec.call_consts.items() if literal_call_arg(a)}
        if site_consts != first_consts:
            raise NotImplementedError(
                f"helper {name!r} is specialized on {first_consts} but another "
                f"call site passes {site_consts}; give the two calls their own helper"
            )
        site_kept = [a for pn, a in zip(spec.decl_pnames, site_args, strict=False) if pn in spec.pnames]
        for first_a, site_a in zip(spec.kept_args, site_kept, strict=False):
            if not (isinstance(first_a, ast.Name) and isinstance(site_a, ast.Name)):
                continue
            first_d, site_d = site.oarr_by.get(first_a.id), site.oarr_by.get(site_a.id)
            if first_d is not None and site_d is not None and tuple(first_d.shape) != tuple(site_d.shape):
                raise NotImplementedError(
                    f"helper {name!r} is specialized on {first_a.id}{tuple(first_d.shape)} but another "
                    f"call site passes {site_a.id}{tuple(site_d.shape)}; a helper cannot serve two shapes "
                    f"while its dimensions are emitted as constants"
                )
        # What the caller can name at this site (see caller_side_symbol); resolved per site.
        owner_held = self.caller_names(site.owner_fn, assign)

        def respell(shape: Sequence[str]) -> list[str]:
            return caller_side_shape(shape, owner_held, spec.decl_pnames, site_args, site.hfn, name, site.oarr_by)

        extra_srcs = [
            caller_side_symbol(sy, owner_held, spec.decl_pnames, site_args, site.hfn, name, 0, site.oarr_by)
            for sy in spec.extra_syms
        ]
        site_param_info = {pn: (respell(shp), dt) for pn, (shp, dt) in spec.param_info.items()}
        self.splice(
            site.owner_fn,
            assign,
            build_callsite_stmts(
                assign.targets[0],
                name,
                spec.pnames,
                site_kept,
                extra_srcs,
                site_param_info,
                respell(spec.hret_shape),
                spec.hret_dtype,
                f"{site.hidx}_{sidx}" if sidx else str(site.hidx),
                inout=spec.inout,
                live_buffers=frozenset(a.name for a in site.oarrays),
            ),
        )

    def refuse_unemitted_callees(self) -> None:
        """A kept helper calling a sibling that got no KernelIR would call a function nothing emits."""
        emitted = {h.kernel_name for h in self.out}
        known = {h.name for h in self.helper_defs}
        for h in self.out:
            missing = sorted(
                {
                    n.func.id
                    for n in walk_nodes(h.tree)
                    if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name)
                    and n.func.id in known
                    and n.func.id not in emitted
                }
            )
            if missing:
                raise NotImplementedError(
                    f"helper {h.kernel_name!r} calls {missing}, which are reached only from "
                    f"another helper and are not emitted as functions of their own"
                )


#: Attributes of an array that read its geometry and give no view of it.
GEOMETRY_ATTRIBUTES = frozenset({"shape", "ndim", "size", "dtype"})


def aliases_array(arg: ast.expr, base: str) -> bool:
    """Whether ``arg`` may give access to the elements of the array ``base``: any mention of it (a view ``x.T``, ``np.ravel(x)``,
    ``x.reshape(..)``, a window, the array itself) except a read of its geometry (``len(x)``, ``x.shape``)."""
    geometry = {
        id(n.value)
        for n in walk_nodes(arg)
        if isinstance(n, ast.Attribute) and n.attr in GEOMETRY_ATTRIBUTES and isinstance(n.value, ast.Name)
    } | {
        id(a)
        for n in walk_nodes(arg)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "len"
        for a in n.args
    }
    return any(isinstance(n, ast.Name) and n.id == base and id(n) not in geometry for n in walk_nodes(arg))


def build_helper_kirs(
    tree: ast.Module,
    kernel_fn: ast.FunctionDef,
    helper_defs: list[ast.FunctionDef],
    parent: KernelIR,
    keep_helpers: bool,
) -> list[KernelIR]:
    """One :class:`KernelIR` per helper still called after inlining (``helper_defs``, from
    :func:`collect_called_helper_defs`; see :class:`HelperKirBuilder`)."""
    return HelperKirBuilder(tree, kernel_fn, helper_defs, parent, keep_helpers).build()

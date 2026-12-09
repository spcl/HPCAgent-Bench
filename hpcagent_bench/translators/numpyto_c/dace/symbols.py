# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Symbol aliasing, size promotion, sympy-reserved names and strided helper arguments."""

import ast
import copy
import functools
import itertools
from collections.abc import Iterable, Sequence

from hpcagent_bench.translators.numpyto_c.dace.extents import (
    constant_int_locals,
    fold_expr,
    mintable_int_locals,
    once_bound_locals,
    scan_size_assigns,
    shape_argument,
    shape_base_ids,
    shape_ident_candidates,
)
from hpcagent_bench.translators.numpyto_c.dace.rewrites import is_shape_subscript, is_symbol_expr
from hpcagent_bench.translators.numpyto_c.dace.views import DropAliasAssign, inserts_axis
from hpcagent_bench.translators.numpyto_common.ast_build import (
    SubstituteLoads,
    const_int,
    name_,
    reads_any,
    set_field,
    statement_lists,
    walk_nodes,
)
from hpcagent_bench.translators.numpyto_common.emit_helpers.tokens import IDENT_RE
from hpcagent_bench.translators.numpyto_common.frontend import field_nodes
from hpcagent_bench.translators.numpyto_common.ir import KernelIR
from hpcagent_bench.translators.numpyto_common.lib_nodes import shape_exprs_equal
from hpcagent_bench.translators.numpyto_common.lib_nodes.call_args import np_call_attr
from hpcagent_bench.translators.numpyto_common.numpy_desugar import (
    axis_list,
)
from hpcagent_bench.translators.numpyto_common.numpy_desugar.reductions import DACE_NATIVE_REDUCE_FNS, reduce_call_parts
from hpcagent_bench.translators.numpyto_common.ordered import OrderedSet

__all__ = [
    "NameExtentExpression",
    "SplitReassignedSize",
    "bind_site",
    "body_allocated_shape",
    "bound_names",
    "called_helpers",
    "contiguous_subscript",
    "inline_slice_only_extents",
    "inline_symbol_aliases",
    "inline_transient_shape_scalars",
    "materialize_strided_helper_args",
    "name_loaded",
    "names_a_clamp",
    "names_logical_sparse",
    "names_rebound",
    "plan_size_promotion",
    "rebind_boundary",
    "slice_bound",
    "slice_bound_only_locals",
    "slice_extent",
    "sliced_extents",
    "spell_aranges_with_named_lengths",
    "splice_before_rebind",
    "sympy_reserved",
    "with_named_floor_extents",
]


def names_a_clamp(node: ast.expr) -> bool:
    """Whether ``node`` contains a ``min``/``max`` -- an expression dace does not fold.

    Inlining one is what CREATES the second spelling this pass exists to remove. banded_mmt's
    reference already names its bounds (``a_start = max(i - a_lbound, 0)``), and inlining them put
    the clamp in two slices, where dace minted ``__sym_A_dense_slice`` and
    ``__sym_A_dense_slice_0`` -- two opaque symbols for one bound, which it then cannot prove equal
    to the ``__sym_expr_minus_expr`` it minted for the same difference on the other side. A name
    left standing becomes ONE minted symbol every occurrence shares. Plain arithmetic is different:
    dace evaluates it, so an inlined ``+``/``-``/``*`` chain folds to the same expression wherever
    it lands.
    """
    return any(
        isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in ("min", "max")
        for sub in walk_nodes(node)
    )


def spell_aranges_with_named_lengths(fn_ast: ast.FunctionDef, known: set[str]) -> None:
    """``np.arange(lo, hi)`` -> ``np.arange(<n>) + lo`` where a local already NAMES ``hi - lo``.

    dace hoists each data-dependent slice/arange bound into its own opaque symbol, one per
    EXPRESSION: cp2k_grid_integrate's ``rel = np.arange(-span, span + 1)`` became
    ``__sym_span_plus_1 - __sym_neg_span`` while the buffer it feeds, ``np.empty((lp + 1, nrel))``
    with ``nrel = 2 * span + 1``, became ``__sym_nrel``. Both are the same length and dace has no
    way to know it. Spelling the arange with the name the kernel already computed leaves ONE
    symbol, and the write it feeds matches without anything having to be proved.

    Only where the name is bound EARLIER IN THE SAME BLOCK: a binding in another branch does not
    reach this arange, and one after it is not yet the length.
    """
    # One scan for every candidate, not one per candidate: scan_size_assigns walks the whole
    # function, and densenet121 ran it 879 times for 62 s of a 134 s emit. A target set only
    # filters which assigns get recorded, so the answer per name is the same either way.
    once = once_bound_locals(fn_ast, known)
    first_rhs = scan_size_assigns(fn_ast, once)[0]
    lengths: dict[str, ast.expr] = {}
    for name in once:
        rhs = first_rhs.get(name)
        if rhs is not None and is_symbol_expr(rhs, {n.id for n in walk_nodes(rhs) if isinstance(n, ast.Name)}):
            lengths[name] = rhs
    if not lengths:
        return
    for block in statement_lists(fn_ast):
        seen: dict[str, ast.expr] = {}
        for stmt in block:
            for node in walk_nodes(stmt):
                assign = node if isinstance(node, ast.Assign) else None
                call = assign.value if assign is not None else None
                if assign is None or not (
                    isinstance(call, ast.Call)
                    and np_call_attr(call.func) == "arange"
                    and len(call.args) == 2
                    and not call.keywords
                ):
                    continue
                extent = f"({ast.unparse(call.args[1])}) - ({ast.unparse(call.args[0])})"
                match = next((nm for nm, rhs in seen.items() if shape_exprs_equal(extent, ast.unparse(rhs))), None)
                if match is None:
                    continue
                lo = call.args[0]
                call.args = [name_(match)]
                # ``arange(n) - span``, not ``arange(n) + -span``: the negation is one more node for
                # every consumer to carry, and dace spells the offset into every memlet that reads it.
                if isinstance(lo, ast.UnaryOp) and isinstance(lo.op, ast.USub):
                    assign.value = ast.BinOp(left=call, op=ast.Sub(), right=lo.operand)
                else:
                    assign.value = ast.BinOp(left=call, op=ast.Add(), right=lo)
            bound = stmt.targets[0] if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 else None
            if isinstance(bound, ast.Name) and bound.id in lengths:
                seen[bound.id] = lengths[bound.id]
    ast.fix_missing_locations(fn_ast)


def names_rebound(fn_ast: ast.FunctionDef) -> set[str]:
    """Names stored more than once in the function (an augmented target is a store too): their value depends
    on the path taken, so an alias reading one is only good up to that store, not past it."""
    counts: dict[str, int] = {}
    for node in walk_nodes(fn_ast):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            counts[node.id] = counts.get(node.id, 0) + 1
    return {name for name, count in counts.items() if count > 1}


def bind_site(fn_ast: ast.FunctionDef, nm: str, rhs: ast.expr) -> tuple[list[ast.stmt], int] | None:
    """The statement list holding ``nm``'s one ``nm = rhs`` binding, and its index there."""
    for block in statement_lists(fn_ast):
        for idx, stmt in enumerate(block):
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id == nm
                and stmt.value is rhs
            ):
                return block, idx
    return None


def rebind_boundary(block: Sequence[ast.stmt], start: int, sources: set[str]) -> int:
    """Index of the first statement at ``start`` or later whose subtree stores a name in ``sources``,
    else ``len(block)``: a nested store counts, same as a store at this list's own level."""
    for idx in range(start, len(block)):
        if any(
            isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in sources
            for node in walk_nodes(block[idx])
        ):
            return idx
    return len(block)


def splice_before_rebind(block: list[ast.stmt], start: int, nm: str, rhs: ast.expr, sources: set[str]) -> None:
    """Splice ``rhs`` into ``nm``'s uses from ``start`` up to the first later store of a name it
    reads: those uses run before that store, so they still read the value ``nm`` was bound to. A
    use before ``start``, at the boundary statement, or past it keeps reading ``nm`` itself -- inside
    a loop that use is either this iteration's own post-store read or a wrap-around from the one
    before, and either way the store has already run."""
    boundary = rebind_boundary(block, start, sources)
    for idx in range(start, boundary):
        block[idx] = SubstituteLoads({nm: rhs}).visit(block[idx])
        ast.fix_missing_locations(block[idx])


def name_loaded(fn_ast: ast.AST, nm: str) -> bool:
    """True iff some read of ``nm`` is still standing in the tree."""
    return any(
        isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id == nm for node in walk_nodes(fn_ast)
    )


def inline_symbol_aliases(fn_ast: ast.FunctionDef, symbols: set[str], known: set[str]) -> ast.FunctionDef:
    """Inline a scalar that is a pure symbolic expression over existing dc.symbols rather than
    promoting it: a minted second name for one quantity is one dace cannot prove equal.

    An alias whose expression reads a name rebound later (cegterg's ``nb1 = nbase`` ahead of
    ``nbase = nend``) is spliced flow-sensitively: only the uses that run before that later store
    get the expression, and ``nm``'s own binding survives for the uses that run after it.
    """
    shape_idents = (
        shape_ident_candidates(fn_ast, known)
        | mintable_int_locals(fn_ast, symbols, known)
        | constant_int_locals(fn_ast, known)
    )
    if not shape_idents:
        return fn_ast
    first_rhs, order, reassigned = scan_size_assigns(fn_ast, shape_idents)
    rebound = names_rebound(fn_ast)
    alias: dict[str, ast.expr] = {}
    flow_spliced: list[str] = []
    for nm in order:
        if nm in reassigned or names_a_clamp(first_rhs[nm]):
            continue
        if not is_symbol_expr(first_rhs[nm], symbols | set(alias)):
            continue
        # Folded at every splice, or a deep net nests one layer's extent inside the next until the
        # expression is hundreds of terms and dace's sympy stops finishing the parse.
        rhs = fold_expr(SubstituteLoads(alias).visit(copy.deepcopy(first_rhs[nm])))
        sources = {sub.id for sub in walk_nodes(first_rhs[nm]) if isinstance(sub, ast.Name) and sub.id in rebound}
        if not sources:
            alias[nm] = rhs
            continue
        site = bind_site(fn_ast, nm, first_rhs[nm])
        if site is not None:
            block, idx = site
            splice_before_rebind(block, idx + 1, nm, rhs, sources)
            flow_spliced.append(nm)
    if alias:
        fn_ast = SubstituteLoads(alias).visit(fn_ast)
        fn_ast = DropAliasAssign(alias).visit(fn_ast)
    fully_spliced = {nm for nm in flow_spliced if not name_loaded(fn_ast, nm)}
    if fully_spliced:
        fn_ast = DropAliasAssign(fully_spliced).visit(fn_ast)
    if alias or fully_spliced:
        ast.fix_missing_locations(fn_ast)
    return fn_ast


def slice_bound_only_locals(fn_ast: ast.FunctionDef) -> set[str]:
    """Names every one of whose READS sits in a slice bound -- never in a shape, reshape or axis.

    Inlining one cannot change any array's rank or extent, only where a view starts and stops, so
    the wider atom set below is safe here in a way it is not for a name a shape reads.
    """
    inside: set[str] = set()
    outside: set[str] = set()

    def visit(node: ast.AST, in_slice: bool) -> None:
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                (inside if in_slice else outside).add(node.id)
            return
        for field, value in ast.iter_fields(node):
            here = in_slice or (isinstance(node, ast.Slice) and field in ("lower", "upper", "step"))
            if isinstance(value, ast.AST):
                visit(value, here)
                continue
            for child in field_nodes(value):
                if isinstance(child, ast.AST):
                    visit(child, here)

    visit(fn_ast, False)
    return inside - outside


def body_allocated_shape(body: Sequence[ast.stmt], hret: str, values: set[str]) -> list[str] | None:
    """The shape the BODY allocates for what it writes into ``hret``, or ``None``.

    A kept helper's out-param is declared in the CALLER's vocabulary, because the caller is what
    allocates the buffer and the C and Fortran legs emit those extents as constants. Its body
    reaches the same extent through its OWN promoted symbols -- ``out = np.zeros((n, c, oh, ow))``
    against a declaration reading ``int_floor(227 - 10*dilation, stride) + 1`` -- and dace has no
    way to prove one equals the other, so the closing ``hret[:] = out`` is refused. Declaring the
    parameter with the body's spelling makes the two sides the same expression, and dace then
    SOLVES ``oh`` from the shape the caller passes, which is the caller-vocabulary form.
    """
    stores = [
        st
        for st in body
        if isinstance(st, ast.Assign)
        and len(st.targets) == 1
        and isinstance(st.targets[0], ast.Subscript)
        and isinstance(st.targets[0].value, ast.Name)
        and st.targets[0].value.id == hret
        and isinstance(st.targets[0].slice, ast.Slice)
        and st.targets[0].slice.lower is None
        and st.targets[0].slice.upper is None
    ]
    if len(stores) != 1:
        return None  # two writers spell two extents; neither is THE shape
    # A kept axis reduction (lenet's ``np.max(split, axis=(2, 4))``) writes its operand's shape
    # with the reduced axes dropped, so the operand's allocation sizes the store.
    value = stores[0].value
    reduced: ast.expr | None = None
    if isinstance(value, ast.Call) and not any(k.arg == "keepdims" for k in value.keywords):
        parts = reduce_call_parts(value, {k.arg: k.value for k in value.keywords})
        if parts is not None and parts[0] in DACE_NATIVE_REDUCE_FNS and isinstance(parts[1], ast.Name):
            if parts[2] is None:
                return None  # a scalar result has no extent to declare
            value, reduced = parts[1], parts[2]
    # ``acc / kernel_size`` is ``acc``'s shape: ``values`` names what carries a VALUE rather than
    # an extent, so peeling those leaves the one array the store is shaped by. Two of them left is
    # a broadcast this cannot size, and it declines rather than pick one.
    written = list({n.id for n in walk_nodes(value) if isinstance(n, ast.Name) and n.id not in values})
    if len(written) != 1:
        return None
    allocations = [
        shape_argument(st.value)
        for st in body
        if isinstance(st, ast.Assign)
        and len(st.targets) == 1
        and isinstance(st.targets[0], ast.Name)
        and st.targets[0].id == written[0]
        and shape_argument(st.value) is not None
    ]
    if len(allocations) != 1 or not isinstance(allocations[0], (ast.Tuple, ast.List)):
        return None
    dims = allocations[0].elts
    if reduced is not None:
        axes = axis_list(reduced, len(dims))
        if axes is None:
            return None
        dims = [dim for i, dim in enumerate(dims) if i not in axes]
    return [ast.unparse(dim) for dim in dims]


class NameExtentExpression(ast.NodeTransformer):
    """Replace every expression spelled like one of ``minted``'s keys with that key's symbol name."""

    __slots__ = ("minted",)

    def __init__(self, minted: dict[str, str]) -> None:
        self.minted = minted

    def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
        """Replace a minted extent expression with its symbol name."""
        self.generic_visit(node)
        name = self.minted.get(ast.unparse(node))
        if name is None:
            return node
        return ast.copy_location(name_(name), node)


def with_named_floor_extents(
    owner: str,
    allocated: list[str],
    body: list[ast.stmt],
    symbol_names: list[str],
    taken: set[str],
) -> tuple[list[str], list[ast.stmt], list[str]]:
    """A kept helper's out-param extents, with every FLOOR-DIVIDED one carrying a symbol of its own.

    dace binds a nested ``@dc.program`` by handing sympy one equation per declared extent and
    solving for the callee's symbols. ``//`` reaches that solver as ``int_floor(a, b)``, a two-
    argument ``Function`` head sympy cannot invert, and it does not decline: matched against the
    caller's own ``int_floor`` it raises ``NotImplementedError: equal function with more than 1
    argument`` and the whole parse dies. conv_standard_1d_dilated_strided declares
    ``int_floor(length - 2 * k + 1, 2) + 1`` and conv_transpose2d_max_pool_hardtanh_mean_tanh's
    pooling helper ``int_floor(oh_ct - maxpool_kernel_size, maxpool_stride) + 1``; both died there.

    Such an equation is REDUNDANT in the first place -- ``length``, ``k`` and ``oh_ct`` are each
    already determined by an input parameter's own extent -- so naming the whole pooled extent
    costs no information and leaves the system linear. The name has to reach the BODY as well as
    the declaration: the body allocates the buffer this parameter is written from and slices the
    taps it pools, and the two sides must stay one expression or dace refuses the closing write.
    """
    minted: dict[str, str] = {}
    dims: list[str] = []
    for dim in allocated:
        if "//" not in dim:
            dims.append(dim)
            continue
        sym = minted.get(dim)
        if sym is None:
            sym = f"{owner}_extent{len(minted)}"
            while sym in taken:
                sym = f"{sym}_"
            minted[dim] = sym
            taken.add(sym)
        dims.append(sym)
    if not minted:
        return allocated, body, symbol_names
    named = NameExtentExpression(minted)
    body = [ast.fix_missing_locations(named.visit(stmt)) for stmt in body]
    return dims, body, [*symbol_names, *minted.values()]


def inline_slice_only_extents(fn_ast: ast.FunctionDef, symbols: set[str], known: set[str]) -> ast.FunctionDef:
    """Splice a slice bound's definition into the slice, so two spans that ARE one quantity share
    a spelling.

    dace hoists every data-dependent slice bound into an opaque symbol of its own, one per NAME. A
    tap loop names three of them for one span -- ``lo``, ``hi`` and the ``dyv = hi - lo`` it writes
    with -- and dace then has no way to see that ``ceiling(dyv * stride / stride)`` is the extent of
    the gather spelled ``hi - lo``. Splicing ``dyv`` back in leaves ``lo`` and ``hi`` as the only
    minted symbols, and both sides fold to the same difference.

    Deliberately narrower than :func:`inline_symbol_aliases`: only names read NOWHERE but in a
    slice bound, so a spliced expression can never reach an allocation or a contraction axis.
    """
    cand = slice_bound_only_locals(fn_ast) & once_bound_locals(fn_ast, known)
    if not cand:
        return fn_ast
    first_rhs, order, reassigned = scan_size_assigns(fn_ast, cand)
    atoms = symbols | mintable_int_locals(fn_ast, symbols, known)
    alias: dict[str, ast.expr] = {}
    for nm in order:
        if nm in reassigned or names_a_clamp(first_rhs[nm]):
            continue
        if is_symbol_expr(first_rhs[nm], atoms | set(alias)):
            alias[nm] = fold_expr(SubstituteLoads(alias).visit(copy.deepcopy(first_rhs[nm])))
    if not alias:
        return fn_ast
    fn_ast = SubstituteLoads(alias).visit(fn_ast)
    fn_ast = DropAliasAssign(alias).visit(fn_ast)
    ast.fix_missing_locations(fn_ast)
    return fn_ast


def inline_transient_shape_scalars(fn_ast: ast.FunctionDef, known: set[str]) -> ast.FunctionDef:
    """Inline a transient's own .shape[k] dimension read into its uses -- dace forbids a name being both data and symbol."""
    cand = shape_ident_candidates(fn_ast, known)
    if not cand:
        return fn_ast
    first_rhs, order, reassigned = scan_size_assigns(fn_ast, cand)
    alias: dict[str, ast.expr] = {}
    for nm in order:
        if nm not in reassigned and is_shape_subscript(first_rhs[nm]):
            alias[nm] = copy.deepcopy(first_rhs[nm])
    if not alias:
        return fn_ast
    fn_ast = SubstituteLoads(alias).visit(fn_ast)
    fn_ast = DropAliasAssign(alias).visit(fn_ast)
    ast.fix_missing_locations(fn_ast)
    return fn_ast


def plan_size_promotion(
    fn_ast: ast.FunctionDef, known: set[str], symbols: set[str] | None = None
) -> tuple[list[str], list[tuple[str, str]], OrderedSet[str]]:
    """Plan promotion of body-computed size scalars to dace symbols; returns (order, symbol_defs, reassigned)."""
    cand = shape_ident_candidates(fn_ast, known) | mintable_int_locals(fn_ast, symbols or set(), known)
    if not cand:
        return [], [], OrderedSet()
    body_assigned = {
        a.targets[0].id
        for a in walk_nodes(fn_ast)
        if isinstance(a, ast.Assign) and len(a.targets) == 1 and isinstance(a.targets[0], ast.Name)
    }
    # Transitive closure: a promoted def's operands must be symbols too (m = min(max_iter, n) drags in n).
    first_rhs, order, reassigned = scan_size_assigns(fn_ast, cand)
    changed = True
    while changed:
        changed = False
        for nm in list(order):
            # ``h__ssa3.shape[2]`` reads a DIMENSION: dragging h__ssa3 in makes an array alias
            # (``h = x``) look like a symbol expression, since ``x`` is a known name.
            bases = shape_base_ids(first_rhs[nm])
            for sub in walk_nodes(first_rhs[nm]):
                if not isinstance(sub, ast.Name) or id(sub) in bases:
                    continue
                if sub.id not in known and sub.id not in cand and sub.id in body_assigned:
                    cand.add(sub.id)
                    changed = True
        if changed:
            first_rhs, order, reassigned = scan_size_assigns(fn_ast, cand)
    # Drop the names whose size is not symbolic -- and, transitively, whatever depended on them --
    # rather than abandoning promotion for the WHOLE kernel. The closure above follows every name in
    # a candidate's right-hand side, including positions that are not sizes at all (np.full's dtype
    # argument ``np.maximum(__hcall4, 0.0).dtype``). A dropped name keeps its data-dependent shape.
    while True:
        allowed = known | cand
        unpromotable = {nm for nm in order if not is_symbol_expr(first_rhs[nm], allowed)}
        unpromotable |= cand - set(order)  # a candidate with no definition has nothing to bind
        if not unpromotable:
            break
        cand -= unpromotable
        if not cand:
            return [], [], OrderedSet()
        first_rhs, order, reassigned = scan_size_assigns(fn_ast, cand)
    symbol_defs = [(nm, ast.unparse(first_rhs[nm])) for nm in order]
    return order, symbol_defs, reassigned


class SplitReassignedSize(ast.NodeTransformer):
    """Split a size symbol the body also reassigns: every use, allocation shapes included, reads <name>_iter.

    numpy sizes an allocation by the CURRENT value, and dace promotes a scalar extent per version.
    """

    __slots__ = ("_droppable", "defined_", "names")

    def __init__(self, names: Iterable[str]) -> None:
        self.names = set(names)
        self.defined_: set[str] = set()  # first assignment per name = the (dropped) def
        self._droppable: set[int] = set()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.stmt:
        """Record which assignments are droppable BEFORE rewriting anything.

        Only a statement of the function body itself is the symbol's definition. One inside an
        ``if``/``for`` is a CONDITIONAL binding -- one of several -- and dropping it does two wrong
        things: it loses the value on that path, and when it is the branch's only statement it
        leaves an empty block, which is not valid Python. The emitter's own ``ast.parse`` self-check
        then fails and the kernel gets no program at all, so the ratchet never even sees it
        (conv_transpose2d_add_min_gelu_multiply, conv_transpose3d_max_max_sum -- both a
        ``(0 if k - pad >= 0 else ...)`` ternary desugared into a two-branch assignment).

        A conditional binding renames to ``<name>_iter`` like any reassignment instead; the prologue
        seeds ``<name>_iter = <name>`` from the caller-bound symbol, so an unassigned path still
        reads the value it read before.
        """
        self._droppable = {
            id(stmt)
            for stmt in node.body
            if isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id in self.names
        }
        self.generic_visit(node)
        return node

    def visit_Assign(self, node: ast.Assign) -> ast.stmt | None:
        """Drop a reassigned size symbol's defining assignment; rename it in a reassignment."""
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in self.names:
            nm = node.targets[0].id
            if nm not in self.defined_ and id(node) in self._droppable:
                self.defined_.add(nm)
                return None  # drop the defining assignment; the symbol value is caller-bound
        self.generic_visit(node)  # a reassignment: target + rhs uses rename to <name>_iter
        return node

    def visit_Name(self, node: ast.Name) -> ast.expr:
        """Rename a reassigned size symbol to ``<name>_iter``."""
        if node.id in self.names:
            node.id = f"{node.id}_iter"
        return node


@functools.lru_cache(maxsize=None, typed=True)
def sympy_reserved(name: str) -> bool:
    """True when dace's parser resolves ``name`` to a sympy CALLABLE instead of a free symbol.

    ``poly``, ``symbols``, ``trace``, ``im``, ``sign`` and friends are sympy functions, so a kernel
    argument spelled that way is not a variable to dace: the moment the name reaches a symbolic
    context (a memlet subset, a shape, a promoted scalar) sympify gets the function object back and
    the parse dies as ``SympifyError: cannot sympify object of type <class 'function'>``, nowhere
    near the argument that caused it. ``sympy.abc._clash`` only shields one-letter and greek names.

    The probe has to be a COMPOUND expression: ``pystr_to_symbolic`` short-circuits a bare name
    straight to ``symbol()`` and would call every name safe.
    """
    from dace.symbolic import pystr_to_symbolic  # deferred: only the dace emitter needs dace

    try:
        expr = pystr_to_symbolic(f"{name} + 1")
    except Exception:  # noqa: BLE001 -- any sympify failure means the name is unusable as a symbol
        return True
    return not any(str(s) == name for s in expr.free_symbols)


def bound_names(body: Sequence[ast.stmt]) -> OrderedSet[str]:
    """The names the body BINDS -- the only ones a rename may touch.

    A reserved name that is merely CALLED (``sqrt(x)``, ``exp(x)``, ``log(x)``) is resolved by
    dace's own replacement table and renaming it would break the call.
    """
    names: OrderedSet[str] = OrderedSet()
    for stmt in body:
        for node in walk_nodes(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                names.add(node.id)
    return names


def names_logical_sparse(kir: KernelIR) -> bool:
    """True when the body still spells a LOGICAL sparse matrix (``A @ x``), i.e. the kir is raw.

    The frontend expands ``A`` into its physical CSR buffers in the SIGNATURE, but only
    :func:`numpyto_common.lowering.lower` rewrites the BODY onto those buffers; a raw kir therefore
    reaches dace with a signature and a body that disagree, and dace answers ``Use of undefined
    variable "A"``.
    """
    if not kir.sparse:
        return False
    logical = set(kir.sparse)
    return reads_any(kir.tree, logical)


def called_helpers(body: Sequence[ast.stmt], helpers: list[KernelIR]) -> OrderedSet[str]:
    """Kept-helper names ``body`` still calls. A specialised helper is spelled ``<name>__s<N>``,
    so the match is the name or that prefix -- never a substring, which would claim ``relu_scale``."""
    names = OrderedSet(h.kernel_name for h in helpers)
    called: OrderedSet[str] = OrderedSet()
    for stmt in body:
        for node in walk_nodes(stmt):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                fid = node.func.id
                if any(fid == n or fid.startswith(f"{n}__") for n in names):
                    called.add(fid)
    return called


def contiguous_subscript(node: ast.Subscript) -> bool:
    """Whether ``node`` selects a CONTIGUOUS block, so its strides are the ones a plain parameter
    of that shape declares.

    C order: leading integer indices, then at most one bounded slice, then whole axes.
    ``Q[k, :, :]`` walks a plane with strides ``(N, 1)``; ``Q[:, :, k]`` walks the same shape with
    strides ``(N * m, m)``, and a step or an inserted axis is neither.
    """
    elements = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
    spanning = False
    for element in elements:
        if inserts_axis(element):
            return False
        if isinstance(element, ast.Slice):
            if element.step is not None:
                return False
            if spanning and not (element.lower is None and element.upper is None):
                return False
            spanning = True
        elif spanning:
            return False  # an index BEHIND a kept axis strides over it
    return True


def slice_bound(extent: str, bound: ast.expr) -> str | None:
    """``bound`` as an offset from the start of an axis of ``extent``; None for a negated symbol, which counts
    from the end only when the symbol is positive."""
    literal = const_int(bound)
    if literal is not None and literal < 0:
        return f"{extent} - {-literal}"
    return None if isinstance(bound, ast.UnaryOp) and literal is None else ast.unparse(bound)


def slice_extent(extent: str, element: ast.Slice) -> str | None:
    """The extent a stepless slice of an axis of ``extent`` leaves behind, or None if a bound has no known side."""
    upper = extent if element.upper is None else slice_bound(extent, element.upper)
    if element.lower is None or const_int(element.lower) == 0:
        return upper
    lower = slice_bound(extent, element.lower)
    return None if upper is None or lower is None else f"{upper} - ({lower})"


def sliced_extents(node: ast.Subscript, shapes: dict[str, list[str]], known: set[str]) -> list[str] | None:
    """The extents a subscript leaves behind, by numpy's rank rules: a slice KEEPS an axis, an
    index DROPS it. ``None`` when the base or a bound is not one this can spell.

    Narrower than :meth:`ResolveShapeReads.sliced` on purpose, and for the opposite reason: the
    INDEX expression decides no extent, so an index by a loop variable -- ``Q[:, :, k]``, every
    one of these call sites -- has to leave the shape known, and that method declines it.
    """
    if not isinstance(node.value, ast.Name):
        return None
    base = shapes.get(node.value.id)
    elements = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
    if base is None or len(elements) > len(base):
        return None
    tokens: list[str] = []
    for axis, element in enumerate(elements):
        if not isinstance(element, ast.Slice):
            continue
        if element.step is not None:
            return None
        bounds = [b for b in (element.lower, element.upper) if b is not None]
        if any(not is_symbol_expr(b, known) for b in bounds):
            return None
        extent = slice_extent(base[axis], element)
        if extent is None:
            return None
        tokens.append(extent)
    return tokens + base[len(elements) :]


def materialize_strided_helper_args(
    body: Sequence[ast.stmt],
    written_by: dict[str, list[bool]],
    shapes: dict[str, list[str]],
    dtype_of: dict[str, str],
    known: set[str],
) -> list[ast.stmt]:
    """``body`` with every non-contiguous slice argument of a kept-helper call copied through a
    contiguous temp, allocations first.

    dace solves a callee's symbols from what the call passes and equates STRIDES as well as shapes.
    ``bratu_jvp(u, Q[:, :, k], ...)`` hands a rank-3 array's trailing-index view -- strides
    ``(N * (m + 1), m + 1)`` -- to a parameter declared ``[N, N]``, whose strides are ``(N, 1)``:
    the two equations say ``__SOLVE_N = N`` and ``__SOLVE_N = (m + 1) * N`` at once, sympy returns
    nothing, and the frontend reports "Cannot infer values for symbols in inference". Accepting the
    view would make the callee walk the wrong elements, so the view is copied, as
    ``build_callsite_stmts`` does for an array-returning call.

    ``written_by`` says, per call-site position, whether the callee WRITES that parameter; one that
    it does is copied back after the call, or the sweep would be a silent dropped result.

    The temp is allocated at FUNCTION scope, not beside the call: these calls sit in loops, and one
    name with one shape is what dace wants. An extent naming anything but a declared array, scalar
    or symbol is not loop-invariant, and declines the rewrite rather than sizing a buffer off a
    loop variable.
    """
    allocations: list[ast.stmt] = []
    counter = itertools.count()

    def materialized(stmt: ast.stmt) -> list[ast.stmt]:
        pre: list[ast.stmt] = []
        post: list[ast.stmt] = []
        for call in [n for n in walk_nodes(stmt) if isinstance(n, ast.Call)]:
            if not isinstance(call.func, ast.Name):
                continue
            flags = written_by.get(call.func.id)
            if flags is None or len(flags) != len(call.args):
                continue
            for index, arg in enumerate(call.args):
                if not isinstance(arg, ast.Subscript) or contiguous_subscript(arg):
                    continue
                if not isinstance(arg.value, ast.Name) or arg.value.id not in dtype_of:
                    continue
                tokens = sliced_extents(arg, shapes, known)
                if not tokens or any(i not in known for t in tokens for i in IDENT_RE.findall(t)):
                    continue
                name = f"__hslice_{next(counter)}"
                dtype = dtype_of[arg.value.id]
                allocations.append(ast.parse(f"{name} = np.empty(({', '.join(tokens)},), dtype=np.{dtype})").body[0])
                pre.append(ast.parse(f"{name}[:] = {ast.unparse(arg)}").body[0])
                if flags[index]:
                    post.append(ast.parse(f"{ast.unparse(arg)} = {name}").body[0])
                call.args[index] = name_(name)
        return [*pre, stmt, *post]

    def rewrite(stmts: Sequence[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for stmt in stmts:
            for field, value in ast.iter_fields(stmt):
                if isinstance(value, list) and value and all(isinstance(v, ast.stmt) for v in value):
                    set_field(stmt, field, rewrite(value))
            out.extend(materialized(stmt))
        return out

    rewritten = rewrite(body)
    return allocations + rewritten

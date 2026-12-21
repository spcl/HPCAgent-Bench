# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Symbol aliasing, size promotion, sympy-reserved names and strided helper arguments."""

import ast
import copy
import functools
import itertools
from collections.abc import Iterable, Sequence

from hpcagent_bench.support.ordered import OrderedSet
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

__all__ = [
    "NameExtentExpression",
    "SplitReassignedSize",
    "bind_site",
    "body_allocated_shape",
    "body_store_names",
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
    """Whether ``node`` contains a ``min``/``max`` -- an expression dace does not fold."""
    return any(
        isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in ("min", "max")
        for sub in walk_nodes(node)
    )


def spell_aranges_with_named_lengths(fn_ast: ast.FunctionDef, known: set[str]) -> None:
    """``np.arange(lo, hi)`` -> ``np.arange(<n>) + lo`` where a local already NAMES ``hi - lo``."""
    # One scan for every candidate, not one per candidate: scan_size_assigns walks the whole function, and densenet121
    # ran it 879 times for 62 s of a 134 s emit.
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
                # ``arange(n) - span``, not ``arange(n) + -span``: the negation is one more node for every consumer to
                # carry, and dace spells the offset into every memlet that reads it.
                if isinstance(lo, ast.UnaryOp) and isinstance(lo.op, ast.USub):
                    assign.value = ast.BinOp(left=call, op=ast.Sub(), right=lo.operand)
                else:
                    assign.value = ast.BinOp(left=call, op=ast.Add(), right=lo)
            bound = stmt.targets[0] if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 else None
            if isinstance(bound, ast.Name) and bound.id in lengths:
                seen[bound.id] = lengths[bound.id]
    ast.fix_missing_locations(fn_ast)


def names_rebound(fn_ast: ast.FunctionDef) -> set[str]:
    """Names stored more than once in the function (augmented targets count)."""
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
    """Index of the first statement at or after ``start`` whose subtree stores a name in ``sources``."""
    for idx in range(start, len(block)):
        if any(
            isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in sources
            for node in walk_nodes(block[idx])
        ):
            return idx
    return len(block)


def splice_before_rebind(block: list[ast.stmt], start: int, nm: str, rhs: ast.expr, sources: set[str]) -> None:
    """Splice ``rhs`` into ``nm``'s uses from ``start`` up to the first later store of a name it reads."""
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
    """Inline a scalar that is a pure symbolic expression over existing dc.symbols instead of promoting it."""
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
        # Folded at every splice, or a deep net nests one layer's extent inside the next until the expression is
        # hundreds of terms and dace's sympy stops finishing the parse.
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
    """Names every one of whose READS sits in a slice bound -- never in a shape, reshape or axis."""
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
    """The shape the BODY allocates for what it writes into ``hret``, or ``None``."""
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
    # A kept axis reduction (lenet's ``np.max(split, axis=(2, 4))``) writes its operand's shape with the reduced axes
    # dropped, so the operand's allocation sizes the store.
    value = stores[0].value
    reduced: ast.expr | None = None
    if isinstance(value, ast.Call) and not any(k.arg == "keepdims" for k in value.keywords):
        parts = reduce_call_parts(value, {k.arg: k.value for k in value.keywords})
        if parts is not None and parts[0] in DACE_NATIVE_REDUCE_FNS and isinstance(parts[1], ast.Name):
            if parts[2] is None:
                return None  # a scalar result has no extent to declare
            value, reduced = parts[1], parts[2]
    # ``acc / kernel_size`` is ``acc``'s shape: ``values`` names what carries a VALUE rather than an extent, so peeling
    # those leaves the one array the store is shaped by.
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
    """A kept helper's out-param extents, with every FLOOR-DIVIDED one carrying a symbol of its own."""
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
    """Splice a slice bound's definition into the slice, so two spans that ARE one quantity share a spelling."""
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
    """Inline a transient's own .shape[k] dimension read into its uses -- dace forbids a name being both data and
    symbol."""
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
            # ``h__ssa3.shape[2]`` reads a DIMENSION: dragging h__ssa3 in makes an array alias (``h = x``) look like a
            # symbol expression, since ``x`` is a known name.
            bases = shape_base_ids(first_rhs[nm])
            for sub in walk_nodes(first_rhs[nm]):
                if not isinstance(sub, ast.Name) or id(sub) in bases:
                    continue
                if sub.id not in known and sub.id not in cand and sub.id in body_assigned:
                    cand.add(sub.id)
                    changed = True
        if changed:
            first_rhs, order, reassigned = scan_size_assigns(fn_ast, cand)
    # Drop the names whose size is not symbolic -- and, transitively, whatever depended on them -- rather than
    # abandoning promotion for the WHOLE kernel.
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
    """Split a size symbol the body also reassigns: every use, allocation shapes included, reads <name>_iter."""

    __slots__ = ("_droppable", "defined_", "names")

    def __init__(self, names: Iterable[str]) -> None:
        self.names = set(names)
        self.defined_: set[str] = set()  # first assignment per name = the (dropped) def
        self._droppable: set[int] = set()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.stmt:
        """Record which assignments are droppable BEFORE rewriting anything."""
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
    """True when dace's parser resolves ``name`` to a sympy CALLABLE instead of a free symbol."""
    from dace.symbolic import pystr_to_symbolic  # deferred: only the dace emitter needs dace

    try:
        expr = pystr_to_symbolic(f"{name} + 1")
    except Exception:  # noqa: BLE001 -- any sympify failure means the name is unusable as a symbol
        return True
    return not any(str(s) == name for s in expr.free_symbols)


def body_store_names(body: Sequence[ast.stmt]) -> OrderedSet[str]:
    """Every name the statements of ``body`` store or delete -- the only ones a rename may touch."""
    names: OrderedSet[str] = OrderedSet()
    for stmt in body:
        for node in walk_nodes(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                names.add(node.id)
    return names


def names_logical_sparse(kir: KernelIR) -> bool:
    """True when the body still spells a LOGICAL sparse matrix (``A @ x``), i.e. the kir is raw."""
    if not kir.sparse:
        return False
    logical = set(kir.sparse)
    return reads_any(kir.tree, logical)


def called_helpers(body: Sequence[ast.stmt], helpers: list[KernelIR]) -> OrderedSet[str]:
    """Kept-helper names ``body`` still calls."""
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
    """Whether ``node`` selects a CONTIGUOUS block, so its strides are the ones a plain parameter of that shape
    declares."""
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
    """``bound`` as an offset from the start of an axis of ``extent``; None for a negated symbol, which counts from the
    end only when the symbol is positive."""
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
    """The extents a subscript leaves behind, by numpy's rank rules: a slice KEEPS an axis, an index DROPS it."""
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
    """``body`` with every non-contiguous slice argument of a kept-helper call copied through a contiguous temp,
    allocations first."""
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

# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Loop targets, augmented assignments, scatter loops, and the view/rebinding analysis that versions names DaCe would
alias."""

import ast
import copy
import itertools
from collections.abc import Callable, Iterable, Sequence

from hpcagent_bench.translators.numpyto_c.dace.reshape import copy_of, reshape_order_is_c, reshape_source
from hpcagent_bench.translators.numpyto_common.ast_build import (
    expr_of,
    name_,
    statement_lists,
    store_,
    walk_nodes,
)
from hpcagent_bench.translators.numpyto_common.lib_nodes.call_args import np_call_attr
from hpcagent_bench.translators.numpyto_common.numpy_desugar import (
    AUG_OP_SRC,
    expr_rank,
    name_binding_index,
)
from hpcagent_bench.translators.numpyto_common.parallelism import load_names
from hpcagent_bench.translators.numpyto_common.statement_desugar import (
    SplitChainedAssign,
)
from hpcagent_bench.translators.numpyto_common.subscripts import is_full_slice

__all__ = [
    "ALLOCATION_CALLS",
    "ELEMENTWISE_CALLS",
    "SCALAR_BUILTINS",
    "UNBOUND",
    "DesugarAugAssign",
    "DropAliasAssign",
    "DropRedundantSliceStore",
    "PointwiseScatterToLoop",
    "ReachingBindings",
    "RebindVersioner",
    "allocation_binding",
    "arange_identities",
    "bare_alias_binding",
    "binding_rank",
    "binding_regions",
    "binds_a_view",
    "copy_view_bindings",
    "dace_chained_assign_split",
    "for_target_names",
    "fresh_version",
    "inplace_update_targets",
    "inserts_axis",
    "loop_target_ranks",
    "mixed_view_names",
    "nested_in_one_view_region",
    "read_outside",
    "reshape_view_binding",
    "selects_everything",
    "settled_ranks",
    "sole_reaching_bindings",
    "statements_touching",
    "uniquify_nested_loop_targets",
    "value_binding",
    "version_reallocations",
    "version_rebound_names",
    "version_rebound_views",
    "view_binding",
    "view_slice_binding",
    "views_of_written_bases",
    "written_through",
]


def for_target_names(node: ast.For) -> list[str]:
    """The names a ``for`` binds -- one, or each element of a tuple target."""
    targets = node.target.elts if isinstance(node.target, ast.Tuple) else [node.target]
    return [t.id for t in targets if isinstance(t, ast.Name)]


def uniquify_nested_loop_targets(fn_ast: ast.FunctionDef) -> None:
    """Rename a ``for`` target that shadows an ENCLOSING one -- dace gives both the same variable."""
    taken = {n.id for n in walk_nodes(fn_ast) if isinstance(n, ast.Name)}

    def rename(node: ast.For, old: str, new: str) -> None:
        for stmt in [node.target, *node.body, *node.orelse]:
            for name in walk_nodes(stmt):
                if isinstance(name, ast.Name) and name.id == old:
                    name.id = new

    def visit(node: ast.AST, enclosing: set[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, ast.For):
                visit(child, enclosing)
                continue
            inner = set(enclosing)
            for old in for_target_names(child):
                bound = old
                if old in enclosing and not read_outside(fn_ast, child, old):
                    stem = old.lstrip("_") or "it"
                    bound = next(f"{stem}_nested{k}" for k in itertools.count(1) if f"{stem}_nested{k}" not in taken)
                    taken.add(bound)
                    rename(child, old, bound)
                inner.add(bound)
            visit(child, inner)

    visit(fn_ast, set())
    ast.fix_missing_locations(fn_ast)


def read_outside(fn_ast: ast.FunctionDef, loop: ast.For, name: str) -> bool:
    """Is ``name`` LOADED anywhere in ``fn_ast`` other than inside ``loop``'s body?"""
    inside = {id(n) for stmt in loop.body + loop.orelse for n in walk_nodes(stmt)}
    return any(
        isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load) and id(n) not in inside
        for n in walk_nodes(fn_ast)
    )


def loop_target_ranks(fn_ast: ast.FunctionDef) -> dict[str, int]:
    """Rank 0 for every ``for`` target name."""
    ranks: dict[str, int] = {}
    for node in walk_nodes(fn_ast):
        if not isinstance(node, ast.For):
            continue
        targets = node.target.elts if isinstance(node.target, ast.Tuple) else [node.target]
        for t in targets:
            if isinstance(t, ast.Name):
                ranks[t.id] = 0
    return ranks


def arange_identities(tree: ast.AST) -> frozenset[str]:
    """Names ``tree`` binds once to ``np.arange(n)`` and never writes otherwise: element ``p`` of one is ``p``."""
    aranged: set[str] = set()
    stores: dict[str, int] = {}
    for node in walk_nodes(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            stores[node.id] = stores.get(node.id, 0) + 1
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) and isinstance(node.value, ast.Name):
            stores[node.value.id] = stores.get(node.value.id, 0) + 2  # an element write: never the identity
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Call)
            and np_call_attr(node.value.func) == "arange"
            and len(node.value.args) == 1
            and all(kw.arg == "dtype" for kw in node.value.keywords)
        ):
            aranged.add(node.targets[0].id)
    return frozenset(name for name in aranged if stores.get(name) == 1)


class PointwiseScatterToLoop(ast.NodeTransformer):
    """``A[i, j] = / += rhs`` with INDEX ARRAYS -> the explicit point-wise loop."""

    __slots__ = ("ctr", "identities", "ranks")

    def __init__(self, ranks: dict[str, int], identities: frozenset[str] = frozenset()) -> None:
        self.ranks = ranks
        #: Index arrays that are ``np.arange(n)`` (:func:`arange_identities`): element ``p`` of one is ``p``.
        self.identities = identities
        self.ctr = 0

    def visit_Module(self, node: ast.Module) -> ast.Module:
        """Collect the module's arange identities, then lower its scatters."""
        if not self.identities:
            self.identities = arange_identities(node)
        self.generic_visit(node)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        """Collect the function's arange identities, then lower its scatters."""
        if not self.identities:
            self.identities = arange_identities(node)
        self.generic_visit(node)
        return node

    def lower(self, node: ast.Assign | ast.AugAssign, target: ast.expr, op: str) -> ast.stmt | list[ast.stmt]:
        """Lower a store through index arrays into the explicit point-wise loop."""
        if not (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and isinstance(target.slice, ast.Tuple)
        ):
            return node
        elts = target.slice.elts
        if any(isinstance(e, (ast.Slice, ast.Starred)) for e in elts):
            return node
        if any(isinstance(e, ast.Constant) and e.value is Ellipsis for e in elts):
            return node
        ranks = [expr_rank(e, self.ranks) for e in elts]
        if any(r is None or r > 1 for r in ranks) or 1 not in ranks:
            return node
        prefix = f"__hpcagent_bench_scatter{self.ctr}"
        self.ctr += 1
        lines: list[str] = []

        def bind(expr: ast.expr, tmp: str) -> str:
            """Name the operand once before the nest: numpy evaluates the whole right-hand side before the store."""
            if isinstance(expr, ast.Name):
                return expr.id
            lines.append(f"{tmp} = {ast.unparse(expr)}")
            return tmp

        names = [
            ast.unparse(e) if r == 0 else bind(e, f"{prefix}_x{k}")
            for k, (e, r) in enumerate(zip(elts, ranks, strict=False))
        ]
        value_rank = expr_rank(node.value, self.ranks)
        if value_rank is None or value_rank > 1:
            return node  # an unknown or grid-shaped rhs: guessing how it lines up would be a miscompile
        value = ast.unparse(node.value) if value_rank == 0 else bind(node.value, f"{prefix}_v")
        driver = names[ranks.index(1)]
        it = f"{prefix}_i"
        # ``sx[rows, c] = v`` with ``rows = np.arange(p)`` writes row ``p`` at point ``p``: spelled as the loop
        # variable, the store is provably one row per iteration (warpx's per-particle shape factors kept their loops
        # sequential).
        index = ", ".join(
            nm if r == 0 else it if nm in self.identities else f"{nm}[{it}]"
            for nm, r in zip(names, ranks, strict=False)
        )
        rhs = value if value_rank == 0 else f"{value}[{it}]"
        lines.append(f"for {it} in range({driver}.shape[0]):")
        lines.append(f"    {target.value.id}[{index}] {op} {rhs}")
        return [ast.copy_location(stmt, node) for stmt in ast.parse("\n".join(lines)).body]

    def visit_Assign(self, node: ast.Assign) -> ast.stmt | list[ast.stmt]:
        """Lower an index-array assignment into a loop."""
        self.generic_visit(node)
        if len(node.targets) != 1:
            return node
        return self.lower(node, node.targets[0], "=")

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.stmt | list[ast.stmt]:
        """Lower an index-array augmented assignment into a loop."""
        self.generic_visit(node)
        op = AUG_OP_SRC.get(type(node.op))
        return node if op is None else self.lower(node, node.target, op)


class DesugarAugAssign(ast.NodeTransformer):
    """``t op= v`` -> ``t = t op v``: dace turns every augmented store into a WCR edge."""

    __slots__ = ("counter", "ranks")

    def __init__(self, ranks: dict[str, int]) -> None:
        self.ranks = ranks
        self.counter = 0

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.stmt | list[ast.stmt]:
        """Rewrite ``t op= v`` as ``t = t op v``."""
        prelude: list[ast.stmt] = []
        store = self.store(node.target, prelude)
        if store is None:
            return node
        load = name_(node.target.id) if isinstance(node.target, ast.Name) else copy.deepcopy(store)
        load.ctx = ast.Load()
        if isinstance(store, ast.Subscript) and self.index_arrays(store.slice) >= 2:
            loop = self.element_loop(store, node, prelude)
            if loop is None:
                return node
            return [*prelude, ast.fix_missing_locations(ast.copy_location(loop, node))]
        assign = ast.Assign(targets=[store], value=ast.BinOp(left=load, op=node.op, right=node.value))
        return [*prelude, ast.copy_location(assign, node)]

    def index_arrays(self, index: ast.expr) -> int:
        """How many parts of a store's index are arrays."""
        parts = index.elts if isinstance(index, ast.Tuple) else [index]
        return sum(1 for part in parts if not isinstance(part, ast.Slice) and (expr_rank(part, self.ranks) or 0) >= 1)

    def element_loop(self, store: ast.Subscript, node: ast.AugAssign, prelude: list[ast.stmt]) -> ast.For | None:
        """``t[r, c] op= v`` as a loop of element read-modify-writes, index arrays paired by position."""
        parts = store.slice.elts if isinstance(store.slice, ast.Tuple) else [store.slice]
        ranks = [None if isinstance(part, ast.Slice) else expr_rank(part, self.ranks) for part in parts]
        value_rank = expr_rank(node.value, self.ranks)
        if any(rank is None or rank > 1 for rank in ranks) or value_rank is None or value_rank > 1:
            return None
        at = f"__hpcagent_bench_aug{self.counter}"
        self.counter += 1
        arrays = [self.bound(part, prelude) if rank == 1 else part for part, rank in zip(parts, ranks, strict=False)]
        element = [
            ast.Subscript(value=part, slice=name_(at), ctx=ast.Load()) if rank == 1 else part
            for part, rank in zip(arrays, ranks, strict=False)
        ]
        write = ast.Subscript(
            value=copy.deepcopy(store.value), slice=ast.Tuple(elts=element, ctx=ast.Load()), ctx=ast.Store()
        )
        read = copy.deepcopy(write)
        read.ctx = ast.Load()
        value = self.bound(node.value, prelude) if value_rank == 1 else self.once(node.value, prelude)
        if value_rank == 1:
            value = ast.Subscript(value=value, slice=name_(at), ctx=ast.Load())
        first = next(part for part, rank in zip(arrays, ranks, strict=False) if rank == 1)
        return ast.For(
            target=store_(at),
            iter=expr_of(f"range({ast.unparse(first)}.shape[0])"),
            body=[ast.Assign(targets=[write], value=ast.BinOp(left=read, op=node.op, right=value))],
            orelse=[],
        )

    def bound(self, expr: ast.expr, prelude: list[ast.stmt]) -> ast.Name:
        """``expr`` as a name: a bare name as is, anything else bound to a temp above the loop, evaluated once."""
        if isinstance(expr, ast.Name):
            return name_(expr.id)
        name = f"__hpcagent_bench_aug{self.counter}"
        self.counter += 1
        prelude.append(ast.Assign(targets=[store_(name)], value=copy.deepcopy(expr)))
        return name_(name)

    def store(self, target: ast.expr, prelude: list[ast.stmt]) -> ast.Name | ast.Subscript | None:
        """The store target an augmented assignment is rewritten to, or None to keep it."""
        if isinstance(target, ast.Name):
            rank = self.ranks.get(target.id)
            if rank is None:
                return None
            if rank == 0:
                return store_(target.id)
            return ast.Subscript(value=name_(target.id), slice=ast.Slice(), ctx=ast.Store())
        if not isinstance(target, ast.Subscript):
            return None
        base = self.base(target.value, prelude)
        return (
            None if base is None else ast.Subscript(value=base, slice=self.once(target.slice, prelude), ctx=ast.Store())
        )

    def base(self, expr: ast.expr, prelude: list[ast.stmt]) -> ast.expr | None:
        """The array a store lands on, its own indices bound once; None if reaching it calls anything."""
        if isinstance(expr, ast.Name):
            return name_(expr.id)
        if isinstance(expr, ast.Attribute):
            inner = self.base(expr.value, prelude)
            return None if inner is None else ast.Attribute(value=inner, attr=expr.attr, ctx=ast.Load())
        if isinstance(expr, ast.Subscript):
            inner = self.base(expr.value, prelude)
            return (
                None
                if inner is None
                else ast.Subscript(value=inner, slice=self.once(expr.slice, prelude), ctx=ast.Load())
            )
        return None

    def once(self, expr: ast.expr, prelude: list[ast.stmt]) -> ast.expr:
        """``expr`` safe to spell twice: each tuple element or slice bound that calls anything becomes a temp."""
        if isinstance(expr, ast.Tuple):
            return ast.Tuple(elts=[self.once(element, prelude) for element in expr.elts], ctx=ast.Load())
        if isinstance(expr, ast.Slice):
            lower, upper, step = (
                None if part is None else self.once(part, prelude) for part in (expr.lower, expr.upper, expr.step)
            )
            return ast.Slice(lower=lower, upper=upper, step=step)
        if not any(isinstance(sub, ast.Call) for sub in walk_nodes(expr)):
            return copy.deepcopy(expr)
        name = f"__hpcagent_bench_aug{self.counter}"
        self.counter += 1
        prelude.append(ast.Assign(targets=[store_(name)], value=expr))
        return name_(name)


#: Builtins that return a Python scalar whatever they read.
SCALAR_BUILTINS = frozenset({"bool", "complex", "float", "int"})


def binding_rank(value: ast.expr, ranks: dict[str, int]) -> int | None:
    """:func:`expr_rank`, plus the scalar builtins it leaves unranked: cp2k's ``span0 = int(..)``."""
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id in SCALAR_BUILTINS:
        return 0
    return expr_rank(value, ranks)


def settled_ranks(fn: ast.AST, ranks: dict[str, int]) -> dict[str, int]:
    """``ranks`` plus each unranked name whose bindings all agree on scalar-or-array."""
    seen: dict[str, set[int | None]] = {}
    for name, value in name_binding_index(fn)[0]:
        seen.setdefault(name, set()).add(binding_rank(value, ranks))
    settled = dict(ranks)
    for name, bound in seen.items():
        known = {rank for rank in bound if rank is not None}
        if name not in settled and known == bound and (min(known) >= 1 or max(known) == 0):
            settled[name] = min(known)
    return settled


def selects_everything(node: ast.expr) -> bool:
    """True iff a subscript index selects everything -- ``[:]``, or a tuple of ``:``."""
    return is_full_slice(node) or (
        isinstance(node, ast.Tuple) and bool(node.elts) and all(map(is_full_slice, node.elts))
    )


class DropRedundantSliceStore(ast.NodeTransformer):
    """``cn[l][:] = v`` -> ``cn[l] = v``: dace mis-sizes the chained store."""

    __slots__ = ()

    def visit_Assign(self, node: ast.Assign) -> ast.stmt:
        """Trim the redundant full-slice stores of the targets."""
        self.generic_visit(node)
        node.targets = [self.trim(target) for target in node.targets]
        return node

    def trim(self, target: ast.expr) -> ast.expr:
        """Strip trailing full slices from a chained subscript store."""
        while (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Subscript)
            and selects_everything(target.slice)
        ):
            target = target.value
            target.ctx = ast.Store()
        return target


def dace_chained_assign_split(seed_ranks: dict[str, int] | None = None) -> SplitChainedAssign:
    """dace cannot codegen ``a = b = rhs``: split it, a literal repeated (dace issue 05), a temp
    ``__hpcagent_bench_chain<k>``."""
    return SplitChainedAssign(lambda ordinal: f"__hpcagent_bench_chain{ordinal}", True, seed_ranks)


class DropAliasAssign(ast.NodeTransformer):
    """Drop ``<name> = ...`` for each inlined alias name (its uses are substituted)."""

    __slots__ = ("names",)

    def __init__(self, names: Iterable[str]) -> None:
        self.names = set(names)

    def visit_Assign(self, node: ast.Assign) -> ast.stmt | None:
        """Drop an assignment to an inlined alias."""
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in self.names:
            return None
        return node


def view_slice_binding(node: ast.stmt) -> str | None:
    """The bound name of ``name = arr[...]`` when the subscript keeps a dimension, else ``None``."""
    if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
        return None
    target, value = node.targets[0], node.value
    if not (isinstance(target, ast.Name) and isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name)):
        return None
    index = value.slice
    elements = index.elts if isinstance(index, ast.Tuple) else [index]
    if not any(isinstance(element, (ast.Slice, ast.Starred)) for element in elements):
        return None
    return target.id


def bare_alias_binding(node: ast.stmt, symbols: frozenset[str] = frozenset()) -> str | None:
    """The bound name of ``name = other`` -- the whole-array spelling numpy answers with a view."""
    if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
        return None
    target, value = node.targets[0], node.value
    if not (isinstance(target, ast.Name) and isinstance(value, ast.Name)):
        return None
    # A dc.symbol is not storage: ``m_iter = m`` reads a scalar the caller bound, and copying it asks dace for an array
    # of a symbol.
    return None if value.id in symbols else target.id


def reshape_view_binding(node: ast.stmt) -> str | None:
    """The bound name of ``name = np.reshape(other, ..)`` in C order, which dace answers with a View of ``other``."""
    if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
        return None
    source = reshape_source(node.value)
    if not isinstance(source, ast.Name) or source.id == node.targets[0].id:
        return None
    return node.targets[0].id if reshape_order_is_c(node.value) else None


def view_binding(node: ast.stmt, symbols: frozenset[str] = frozenset()) -> str | None:
    """Any spelling that leaves dace holding a View: a kept-dimension slice, a bare alias or a reshape."""
    return view_slice_binding(node) or bare_alias_binding(node, symbols) or reshape_view_binding(node)


#: numpy calls that build a FRESH buffer, so the name they bind is a new array rather than a rebind of the old one.
ALLOCATION_CALLS = frozenset({"empty", "zeros", "ones", "full", "empty_like", "zeros_like", "ones_like", "full_like"})


def allocation_binding(node: ast.stmt) -> str | None:
    """The bound name of ``name = np.empty(..)`` and friends, else ``None``."""
    if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
        return None
    call = node.value
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr in ALLOCATION_CALLS):
        return None
    return node.targets[0].id


def value_binding(node: ast.stmt) -> str | None:
    """The bound name of any ``name = <expr>``, else ``None``."""
    if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
        return None
    return node.targets[0].id


def binding_regions(
    blocks: list[list[ast.stmt]], name: str, binding_of: Callable[[ast.stmt], str | None]
) -> list[tuple[ast.Assign, list[ast.AST]]]:
    """``(binding, statements the binding owns)`` per binding of ``name``, in source order."""
    regions: list[tuple[ast.Assign, list[ast.AST]]] = []
    for block in blocks:
        indices = [i for i, stmt in enumerate(block) if binding_of(stmt) == name]
        for position, index in enumerate(indices):
            binding = block[index]
            if not isinstance(binding, ast.Assign):
                continue
            stop = indices[position + 1] if position + 1 < len(indices) else len(block)
            owned: list[ast.AST] = list(block[index + 1 : stop])
            following = block[stop] if stop < len(block) else None
            if isinstance(following, ast.Assign):
                owned.append(following.value)
            regions.append((binding, owned))
    regions.sort(key=lambda region: region[0].lineno)
    return regions


def written_through(fn: ast.AST) -> set[str]:
    """Names an element or slice store lands on."""
    names: set[str] = set()
    for node in walk_nodes(fn):
        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else ([node.target] if isinstance(node, (ast.AugAssign, ast.AnnAssign)) else [])
        )
        # A tuple target is a list of stores, not one: ``a[i], b[j] = ...`` lands on both.
        flat: list[ast.expr] = []
        for target in targets:
            flat.extend(target.elts if isinstance(target, ast.Tuple) else [target])
        for target in flat:
            if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                names.add(target.value.id)
    return names


def copy_view_bindings(fn: ast.FunctionDef, names: set[str], symbols: frozenset[str] = frozenset()) -> None:
    """Rewrite each view binding of ``names`` to ``np.copy(..)``, in place."""
    names = set(names) - written_through(fn)
    if not names:
        return
    for block in statement_lists(fn):
        for stmt in block:
            if isinstance(stmt, ast.Assign) and view_binding(stmt, symbols) in names:
                stmt.value = copy_of(stmt.value)


def views_of_written_bases(fn: ast.FunctionDef) -> set[str]:
    """View names whose BASE array is stored into later in the same block."""
    names: set[str] = set()
    for block in statement_lists(fn):
        # Per statement, once per block: rescanning the tail for every binding was quadratic.
        stores: list[set[str]] = []
        reads: list[set[str]] = []
        for index, stmt in enumerate(block):
            name = view_slice_binding(stmt)
            # A view slice binding is ``<name> = <array>[<slice>]``, so both bases are named.
            if name is None or not isinstance(stmt, ast.Assign) or not isinstance(stmt.value, ast.Subscript):
                continue
            if not isinstance(stmt.value.value, ast.Name):
                continue
            if not stores:
                stores = [written_through(later) for later in block]
                reads = [load_names(later) for later in block]
            base = stmt.value.value.id
            tail = range(index + 1, len(block))
            store = next((i for i in tail if base in stores[i]), None)
            if store is None:
                continue
            read = max((i for i in tail if name in reads[i]), default=-1)
            if read < store:
                names.add(name)
    return names


def mixed_view_names(fn: ast.FunctionDef, symbols: frozenset[str] = frozenset()) -> set[str]:
    """Names bound BOTH to a view and to a computed value."""
    views: set[str] = set()
    valued: set[str] = set()
    for block in statement_lists(fn):
        for stmt in block:
            if not isinstance(stmt, ast.Assign):
                continue
            for target in stmt.targets:
                if not isinstance(target, ast.Name):
                    continue
                (views if view_binding(stmt, symbols) == target.id else valued).add(target.id)
    for node in walk_nodes(fn):
        loop_target = node.target if isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.For)) else None
        if isinstance(loop_target, ast.Name):
            valued.add(loop_target.id)
    return views & valued


def inplace_update_targets(fn: ast.FunctionDef) -> set[int]:
    """``id()`` of every bare-name ``x += ..`` target -- a store that UPDATES rather than binds."""
    return {
        id(node.target)
        for node in walk_nodes(fn)
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name)
    }


def version_rebound_views(fn: ast.FunctionDef, symbols: frozenset[str] = frozenset()) -> list[str]:
    """Give each rebinding of a view name its own name."""
    return version_rebound_names(fn, lambda stmt: view_binding(stmt, symbols))


def version_reallocations(fn: ast.FunctionDef) -> None:
    """Give each re-ALLOCATION of a name its own name, where the allocations differ."""
    spellings: dict[str, set[str]] = {}
    for block in statement_lists(fn):
        for stmt in block:
            name = allocation_binding(stmt)
            if name is not None and isinstance(stmt, ast.Assign):
                spellings.setdefault(name, set()).add(ast.unparse(stmt.value))
    version_rebound_names(fn, allocation_binding, {n for n, texts in spellings.items() if len(texts) > 1})


def binds_a_view(node: ast.stmt) -> bool:
    """``name = <expr>[...]`` whose subscript keeps a dimension, over any base: the View dace refuses to rebind."""
    if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Subscript)):
        return False
    index = node.value.slice
    elements = index.elts if isinstance(index, ast.Tuple) else [index]
    return any(
        isinstance(element, (ast.Slice, ast.Starred))
        or (isinstance(element, ast.Constant) and element.value is Ellipsis)
        for element in elements
    )


#: The binding a read sees when no binding of the name precedes it: a parameter, a global, or nothing.
UNBOUND = 0


def statements_touching(fn: ast.FunctionDef, name: str) -> set[int]:
    """``id()`` of every statement whose subtree names ``name`` or leaves its block early."""
    touching: set[int] = set()

    def visit(node: ast.AST) -> bool:
        hit = (isinstance(node, ast.Name) and node.id == name) or isinstance(
            node, (ast.Break, ast.Continue, ast.Return, ast.Raise)
        )
        for child in ast.iter_child_nodes(node):
            hit = visit(child) or hit
        if hit and isinstance(node, ast.stmt):
            touching.add(id(node))
        return hit

    visit(fn)
    return touching


class ReachingBindings:
    """Which bindings of one name reach each ``Name`` node of it, over a structured function body."""

    __slots__ = ("bindings", "breaks", "continues", "name", "reached", "sound", "touching")

    def __init__(self, fn: ast.FunctionDef, name: str, bindings: set[int]) -> None:
        self.name = name
        self.bindings = bindings
        self.touching = statements_touching(fn, name)
        self.reached: dict[int, frozenset[int]] = {}
        self.breaks: list[frozenset[int]] = []
        self.continues: list[frozenset[int]] = []
        self.sound = True
        self.block(fn.body, frozenset({UNBOUND}))

    def record(self, node: ast.AST, state: frozenset[int]) -> None:
        """Record that ``state``'s bindings reach each read of the name under ``node``."""
        for sub in walk_nodes(node):
            if isinstance(sub, ast.Name) and sub.id == self.name:
                self.reached[id(sub)] = self.reached.get(id(sub), frozenset()) | state

    def block(self, stmts: Sequence[ast.stmt], state: frozenset[int]) -> frozenset[int]:
        """Propagate the reaching bindings through a statement list."""
        for stmt in stmts:
            if id(stmt) in self.touching:
                state = self.statement(stmt, state)
        return state

    def statement(self, stmt: ast.stmt, state: frozenset[int]) -> frozenset[int]:
        """Propagate the reaching bindings through one statement."""
        if isinstance(stmt, ast.Assign) and id(stmt) in self.bindings:
            self.record(stmt.value, state)
            return frozenset({id(stmt)})
        if isinstance(stmt, ast.If):
            self.record(stmt.test, state)
            return self.block(stmt.body, state) | self.block(stmt.orelse, state)
        if isinstance(stmt, (ast.For, ast.While)):
            return self.loop(stmt, state)
        if isinstance(stmt, (ast.Break, ast.Continue)):
            (self.breaks if isinstance(stmt, ast.Break) else self.continues).append(state)
            return frozenset()
        if "body" in stmt._fields or isinstance(stmt, ast.Match):
            self.sound = False
            return state
        self.record(stmt, state)
        return frozenset() if isinstance(stmt, (ast.Return, ast.Raise)) else state

    def loop(self, stmt: ast.For | ast.While, state: frozenset[int]) -> frozenset[int]:
        """Propagate the reaching bindings through a loop until they settle."""
        if isinstance(stmt, ast.For):
            self.record(stmt.iter, state)
        outer = (self.breaks, self.continues)
        head = state
        while True:
            self.breaks, self.continues = [], []
            if isinstance(stmt, ast.While):
                self.record(stmt.test, head)
            widened = head.union(self.block(stmt.body, head), *self.continues)
            if widened == head:
                break
            head = widened
        breaks = self.breaks
        self.breaks, self.continues = outer
        return self.block(stmt.orelse, head).union(*breaks)


def sole_reaching_bindings(
    fn: ast.FunctionDef, name: str, bindings: set[int], touches: list[ast.Name]
) -> dict[int, int] | None:
    """``id(touch) -> id(binding)`` when exactly one binding of ``name`` reaches every touch, else ``None``."""
    reaching = ReachingBindings(fn, name, bindings)
    if not reaching.sound:
        return None
    owners: dict[int, int] = {}
    for touch in touches:
        sources = reaching.reached.get(id(touch), frozenset())
        if len(sources) != 1 or UNBOUND in sources:
            return None
        owners[id(touch)] = next(iter(sources))
    return owners


def fresh_version(name: str, version: int, taken: set[str]) -> str:
    """``<name>__v<version>``, counting past every spelling in ``taken``; the result is reserved."""
    renamed = f"{name}__v{version}"
    while renamed in taken:
        version += 1
        renamed = f"{name}__v{version}"
    taken.add(renamed)
    return renamed


def version_rebound_names(
    fn: ast.FunctionDef,
    binding_of: Callable[[ast.stmt], str | None],
    candidates: set[str] | None = None,
) -> list[str]:
    """Give each rebinding of a name its own name, in place."""
    versioner = RebindVersioner(fn, binding_of)
    declined: list[str] = []
    for name in sorted({n for block in versioner.blocks for stmt in block if (n := binding_of(stmt))}):
        if candidates is not None and name not in candidates:
            continue
        if versioner.declines(name):
            declined.append(name)
    return declined


class RebindVersioner:
    """The per-function tables :func:`version_rebound_names` decides and renames with."""

    __slots__ = ("binding_of", "blocks", "fn", "loads", "stores", "subtree", "taken", "updates")

    def __init__(self, fn: ast.FunctionDef, binding_of: Callable[[ast.stmt], str | None]) -> None:
        self.fn = fn
        self.binding_of = binding_of
        self.blocks = statement_lists(fn)
        self.stores: dict[str, list[ast.Name]] = {}
        self.loads: dict[str, list[ast.Name]] = {}
        for node in walk_nodes(fn):
            if isinstance(node, ast.Name):
                (self.stores if isinstance(node.ctx, ast.Store) else self.loads).setdefault(node.id, []).append(node)
        self.updates = inplace_update_targets(fn)
        self.taken = set(self.loads) | set(self.stores) | {arg.arg for arg in fn.args.args}
        #: Node ids under each statement, walked once per call: renaming rewrites Name.id, never the tree.
        self.subtree: dict[int, set[int]] = {}

    def node_ids(self, stmt: ast.AST) -> set[int]:
        """The ids of the nodes under ``stmt``, cached."""
        found = self.subtree.get(id(stmt))
        if found is None:
            found = self.subtree[id(stmt)] = {id(node) for node in walk_nodes(stmt)}
        return found

    def declines(self, name: str) -> bool:
        """Version ``name``'s bindings in place; True when it cannot be versioned."""
        regions = binding_regions(self.blocks, name, self.binding_of)
        if len(regions) < 2:
            return False
        bound_here = {id(binding.targets[0]) for binding, unused in regions}
        if any(id(store) not in bound_here | self.updates for store in self.stores.get(name, [])):
            return True  # something else writes the name; its value is no longer just these bindings
        reached = [set().union(*map(self.node_ids, owned)) for unused, owned in regions]
        nested = {
            id(binding) for binding, owned_statements in regions if any(id(binding) in nodes for nodes in reached)
        }
        touches = [node for node in self.loads.get(name, []) + self.stores.get(name, []) if id(node) not in bound_here]
        if nested:
            # A nested value binding belongs to the one outer region enclosing it and renames with it.
            outer = [index for index, (binding, owned_statements) in enumerate(regions) if id(binding) not in nested]
            if not nested_in_one_view_region(regions, reached, nested, outer):
                return self.declines_by_reaching_bindings(name, regions, touches)
            regions = [regions[index] for index in outer]
            reached = [reached[index] for index in outer]
        if any(sum(id(touch) in nodes for nodes in reached) != 1 for touch in touches):
            return True  # a read or update no region owns, or one two regions reach: neither is a rename
        for version, (binding, owned) in enumerate(regions[1:], start=2):
            renamed = fresh_version(name, version, self.taken)
            bound = binding.targets[0]
            if isinstance(bound, ast.Name):
                bound.id = renamed
            for stmt in owned:
                for node in walk_nodes(stmt):
                    if isinstance(node, ast.Name) and node.id == name:
                        node.id = renamed
        return False

    def declines_by_reaching_bindings(
        self, name: str, regions: list[tuple[ast.Assign, list[ast.AST]]], touches: list[ast.Name]
    ) -> bool:
        """Whether to decline versioning a nested binding unless exactly one binding reaches each touch."""
        owners = sole_reaching_bindings(self.fn, name, {id(binding) for binding, unused in regions}, touches)
        if owners is None:
            return True
        # Every touch sees one binding, so each binding names its own touches wherever they sit.
        spelled = {id(regions[0][0]): name}
        for version, (binding, unused) in enumerate(regions[1:], start=2):
            spelled[id(binding)] = fresh_version(name, version, self.taken)
            bound = binding.targets[0]
            if isinstance(bound, ast.Name):
                bound.id = spelled[id(binding)]
        for touch in touches:
            touch.id = spelled[owners[id(touch)]]
        return False


def nested_in_one_view_region(
    regions: list[tuple[ast.Assign, list[ast.AST]]], reached: list[set[int]], nested: set[int], outer: list[int]
) -> bool:
    """Whether every nested binding sits in exactly one outer view region and can rename with it."""
    return not (
        len(outer) < 2
        or not any(binds_a_view(regions[index][0]) for index in outer)
        or any(view_binding(binding) for binding, owned_statements in regions if id(binding) in nested)
        or any(sum(key in reached[index] for index in outer) != 1 for key in nested)
    )


#: numpy allocators whose first arg is a shape tuple (dims dace requires to be symbolic).
ELEMENTWISE_CALLS = frozenset(
    {
        "maximum",
        "minimum",
        "add",
        "subtract",
        "multiply",
        "divide",
        "power",
        "exp",
        "log",
        "sqrt",
        "tanh",
        "sin",
        "cos",
        "abs",
        "absolute",
        "where",
        "clip",
        "sign",
        "floor",
        "ceil",
        "round",
        "square",
        "reciprocal",
        "negative",
        "copy",
    }
)


def inserts_axis(element: ast.expr) -> bool:
    """True iff a subscript element INSERTS a length-1 axis -- ``None`` or ``np.newaxis``."""
    if isinstance(element, ast.Constant) and element.value is None:
        return True
    return (isinstance(element, ast.Name) and element.id == "newaxis") or (
        isinstance(element, ast.Attribute) and element.attr == "newaxis"
    )

# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Ellipsis expansion, implicit trailing slices, and view-alias folding."""

import ast
import copy
import itertools
from collections.abc import Iterator, Sequence

from hpcagent_bench.support.ordered import OrderedSet
from hpcagent_bench.translators.numpyto_common.ast_build import name_, numpy_call, walk_nodes
from hpcagent_bench.translators.numpyto_common.lib_nodes.extents import iter_extent_of
from hpcagent_bench.translators.numpyto_common.lib_nodes.helpers import is_scalar_axis, slice_axes
from hpcagent_bench.translators.numpyto_common.lowering.indexing import (
    compose_kept_axis,
    has_negative_step,
    is_fancy_dim,
)
from hpcagent_bench.translators.numpyto_common.lowering.shape_reads import is_newaxis
from hpcagent_bench.translators.numpyto_common.subscripts import is_full_slice

__all__ = [
    "AliasFold",
    "EllipsisExpander",
    "PadImplicitTrailingSlices",
    "SliceViewFold",
    "SubarrayAliasFold",
    "aliases_with_rebound_base",
    "child_blocks_of",
    "composable_view_aliases",
    "flatten_view_chains",
    "fold_slice_view_aliases",
    "fold_subarray_aliases",
    "is_rank_preserving_slice_view",
    "names_stored_in",
    "names_written_in",
    "refuse_scalarising_a_contraction",
    "reject_view_writes_between_bind_and_use",
    "subarray_alias_candidates",
    "view_alias_candidates",
    "write_back_views",
]


class EllipsisExpander(ast.NodeTransformer):
    """Replace ``...`` in a subscript with explicit full slices from the array's rank (chained
    subscripts flattened first; expression bases sized via :func:`iter_extent_of`).
    """

    __slots__ = ("array_shapes",)

    def __init__(self, array_shapes: dict[str, tuple[str, ...]]) -> None:
        self.array_shapes = array_shapes

    def base_rank(self, base: ast.expr) -> int | None:
        """Axis count of a subscript base, or None; handles arithmetic expression bases whose operands are sized."""
        if isinstance(base, ast.Name):
            shape = self.array_shapes.get(base.id)
            return len(shape) if shape else None
        ext = iter_extent_of(base, self.array_shapes)
        return len(ext) if ext else None

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        """Expand an ellipsis in a subscript into full slices."""
        self.generic_visit(node)
        rank = self.base_rank(node.value)
        if rank is None:
            return node
        sl = node.slice
        elts = list(sl.elts) if isinstance(sl, ast.Tuple) else [sl]
        ell = [k for k, e in enumerate(elts) if isinstance(e, ast.Constant) and e.value is Ellipsis]
        if len(ell) != 1:
            return node
        # Source-axis-consuming entries (exclude the Ellipsis and any newaxis).
        consumed = sum(
            1 for e in elts if not (isinstance(e, ast.Constant) and (e.value is Ellipsis or e.value is None))
        )
        pad = max(rank - consumed, 0)
        pos = ell[0]
        new_elts = (
            elts[:pos] + [ast.Slice(lower=None, upper=None, step=None) for unused in range(pad)] + elts[pos + 1 :]
        )
        node.slice = new_elts[0] if len(new_elts) == 1 else ast.Tuple(elts=new_elts, ctx=ast.Load())
        return ast.copy_location(node, node)


class PadImplicitTrailingSlices(ast.NodeTransformer):
    """Pad implicit trailing full slices onto basic-indexed subscripts up to the array's rank.

    Only basic index entries (Slice, int Constant, non-array Name) are padded; advanced indexing
    (index arrays) is left untouched.
    """

    __slots__ = ("array_shapes",)

    def __init__(self, array_shapes: dict[str, tuple[str, ...]]) -> None:
        self.array_shapes = array_shapes

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        """Add the implicit trailing full slices to a basic subscript."""
        self.generic_visit(node)
        if not isinstance(node.value, ast.Name):
            return node
        shape = self.array_shapes.get(node.value.id)
        if not shape:
            return node
        rank = len(shape)
        sl = node.slice
        elts = list(sl.elts) if isinstance(sl, ast.Tuple) else [sl]

        # A newaxis inserts a result axis but consumes NO source axis, so it must not count
        # against the array rank when padding trailing slices.
        n_index = sum(1 for e in elts if not is_newaxis(e))
        if n_index >= rank:
            return node
        # Basic-indexing gate: a Slice, a newaxis, or integer arithmetic over int Constants and
        # non-array Names -- ``hn[2 * l]`` selects one axis exactly as ``hn[l]`` does. Only an
        # index ARRAY makes a position advanced.
        for e in elts:
            if isinstance(e, ast.Slice) or is_newaxis(e):
                continue
            if is_scalar_axis(e) and not any(
                isinstance(n, ast.Name) and n.id in self.array_shapes for n in walk_nodes(e)
            ):
                continue
            return node  # advanced / unknown index -> skip
        pad = rank - n_index
        new_elts = elts + [ast.Slice(lower=None, upper=None, step=None) for unused in range(pad)]
        node.slice = ast.Tuple(elts=new_elts, ctx=ast.Load())
        return ast.copy_location(node, node)


def fold_subarray_aliases(tree: ast.AST, array_shapes: dict[str, tuple[str, ...]]) -> None:
    """Fold a partial/trailing-slice sub-array alias into one flat multi-dim index
    (``low = A[i, j]`` then ``low[k]`` -> ``A[i, j, k]``). Fires only when the alias is a basic-index
    sub-array of a known array, assigned once, base indices not rebound after it, and every use is
    a further subscript.
    """
    aliases = subarray_alias_candidates(tree, array_shapes)
    if not aliases:
        return
    assigns: dict[str, int] = {}
    sub_value_ids: set = set()
    load_ids: dict[str, list[int]] = {}
    for node in walk_nodes(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in aliases:
                    assigns[t.id] = assigns.get(t.id, 0) + 1
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in aliases:
            sub_value_ids.add(id(node.value))
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in aliases:
            load_ids.setdefault(node.id, []).append(id(node))
    unsafe = aliases_with_rebound_base(tree, aliases)
    good = {
        name: aliases[name]
        for name in aliases
        if name not in unsafe and assigns.get(name, 0) == 1 and all(i in sub_value_ids for i in load_ids.get(name, []))
    }
    if not good:
        return
    SubarrayAliasFold(good).visit(tree)
    ast.fix_missing_locations(tree)


def subarray_alias_candidates(tree: ast.AST, array_shapes: dict[str, tuple[str, ...]]) -> dict[str, tuple]:
    """``{alias: (array, lead indices)}`` for ``alias = A[i, j(, :...)]``: plain scalar leading indices with at least one trailing source axis."""
    aliases: dict[str, tuple] = {}
    for stmt in walk_nodes(tree):
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)):
            continue
        val = stmt.value
        if not (isinstance(val, ast.Subscript) and isinstance(val.value, ast.Name)):
            continue
        shape = array_shapes.get(val.value.id)
        if not shape:
            continue
        elts = list(val.slice.elts) if isinstance(val.slice, ast.Tuple) else [val.slice]
        while elts and is_full_slice(elts[-1]):
            elts.pop()
        if any(isinstance(e, ast.Slice) or (isinstance(e, ast.Constant) and e.value is None) for e in elts):
            continue
        if len(elts) >= len(shape):
            continue
        aliases[stmt.targets[0].id] = (val.value.id, elts)
    return aliases


def aliases_with_rebound_base(tree: ast.AST, aliases: dict[str, tuple]) -> set[str]:
    """Aliases whose base index name is reassigned in a statement that can execute AFTER the alias
    (its block-tail, recursively) -- the folded ``A[i, j, k]`` would read the NEW i/j, not the value
    the alias captured. (Reassignment BEFORE the alias is fine.)"""
    unsafe: set = set()

    def scan(stmts: list[ast.stmt]) -> None:
        for i, s in enumerate(stmts):
            if (
                isinstance(s, ast.Assign)
                and len(s.targets) == 1
                and isinstance(s.targets[0], ast.Name)
                and s.targets[0].id in aliases
            ):
                unused, base = aliases[s.targets[0].id]
                base_names = {n.id for b in base for n in walk_nodes(b) if isinstance(n, ast.Name)}
                if base_names & names_stored_in(stmts[i + 1 :]):
                    unsafe.add(s.targets[0].id)
            for cb in child_blocks_of(s):
                scan(cb)

    if isinstance(tree, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
        scan(tree.body)
    elif isinstance(tree, ast.stmt):
        scan([tree])
    return unsafe


def names_stored_in(stmts: Sequence[ast.stmt]) -> set[str]:
    """Names rebound anywhere in ``stmts``: Store-context Names and for-loop targets."""
    out: set = set()
    for s in stmts:
        for n in walk_nodes(s):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                out.add(n.id)
            elif isinstance(n, ast.For) and isinstance(n.target, ast.Name):
                out.add(n.target.id)
    return out


class AliasFold(ast.NodeTransformer):
    """Fold each alias in ``good`` into its uses (``visit_Subscript``, per subclass) and drop the
    now-unused alias assignment."""

    __slots__ = ("good",)

    def __init__(self, good: dict[str, tuple]) -> None:
        self.good = good

    def visit_Assign(self, node: ast.Assign) -> ast.AST | None:
        """Drop a folded alias assignment."""
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in self.good:
            return None
        self.generic_visit(node)
        return node


class SubarrayAliasFold(AliasFold):
    """``alias[k]`` -> ``A[i, j, k]``."""

    __slots__ = ()

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        """Rewrite ``alias[k]`` as the base array's subscript."""
        self.generic_visit(node)
        if isinstance(node.value, ast.Name) and node.value.id in self.good:
            aname, base = self.good[node.value.id]
            more = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
            new_idx = [copy.deepcopy(b) for b in base] + more
            sl = ast.Tuple(elts=new_idx, ctx=ast.Load()) if len(new_idx) > 1 else new_idx[0]
            return ast.copy_location(ast.Subscript(value=name_(aname), slice=sl, ctx=node.ctx), node)
        return node


def child_blocks_of(stmt: ast.stmt) -> Iterator[list[ast.stmt]]:
    """The statement lists nested in ``stmt``."""
    if isinstance(stmt, (ast.For, ast.While, ast.If)):
        yield stmt.body
        yield stmt.orelse
    elif isinstance(stmt, ast.Try):
        yield stmt.body
        yield stmt.orelse
        yield stmt.finalbody
        for h in stmt.handlers:
            yield h.body


def names_written_in(stmts: Sequence[ast.stmt]) -> OrderedSet[str]:
    """Names written in ``stmts``: a rebind, a loop target, or the base of a
    subscript STORE (``x[...] = ...`` writes THROUGH ``x``, which a plain
    Name-rebind scan misses)."""
    out: OrderedSet[str] = OrderedSet()
    for s in stmts:
        for n in walk_nodes(s):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                out.add(n.id)
            elif isinstance(n, ast.For) and isinstance(n.target, ast.Name):
                out.add(n.target.id)
            elif isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name):
                out.add(n.value.id)
    return out


def reshape_view_of(stmt: ast.stmt) -> tuple[str, str] | None:
    """``(view, base)`` when ``stmt`` is ``view = np.reshape(base, ...)`` of a bare array name, else None."""
    if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)):
        return None
    call = stmt.value
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "reshape"):
        return None
    if not (isinstance(call.func.value, ast.Name) and call.func.value.id == "np" and call.args):
        return None
    base = call.args[0]
    return (stmt.targets[0].id, base.id) if isinstance(base, ast.Name) else None


def slice_view_of(stmt: ast.stmt, shapes: dict[str, tuple[str, ...]]) -> tuple[str, str, ast.Subscript] | None:
    """``(view, base, window)`` when ``stmt`` is ``view = base[lo:hi:k, ...]``, a slice on every axis of a known array:
    the rank-preserving view the whole-array pass materialises as a copy (:func:`is_rank_preserving_slice_view`)."""
    if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)):
        return None
    value = stmt.value
    if not (isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name)):
        return None
    shape = shapes.get(value.value.id)
    if not shape or not is_rank_preserving_slice_view(value, shapes, len(shape)):
        return None
    return stmt.targets[0].id, value.value.id, value


def stores_through(stmt: ast.stmt, name: str) -> bool:
    """Whether ``stmt`` writes array ``name`` in place: a subscript store or an augmented assignment to it."""
    return any(
        (isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name))
        and n.value.id == name
        or (isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name) and n.target.id == name)
        for n in walk_nodes(stmt)
    )


def mentions(stmt: ast.stmt, name: str) -> bool:
    """Whether ``stmt`` mentions ``name``."""
    return any(isinstance(n, ast.Name) and n.id == name for n in walk_nodes(stmt))


def rebinds(stmt: ast.stmt, name: str) -> bool:
    """Whether ``stmt`` is a plain assignment that rebinds ``name``."""
    return isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in stmt.targets)


def write_back_views(tree: ast.AST, shapes: dict[str, tuple[str, ...]]) -> None:
    """Carry stores through a view back to the array it views.

    ``outg = np.reshape(out, shape)`` and slice views are lowered as copies, so each statement
    storing through the view is followed by a copy back, and one writing the base while the view
    is later used is preceded by a copy forward. A loop or branch storing through one and
    reading the other is refused; rebinding either name ends the view.
    """

    def copy_into(dst: str, src: str, window: ast.Subscript | None, after: ast.stmt) -> ast.stmt:
        """``dst[:] = np.reshape(src, shape(dst))`` for a reshape view; for a slice view ``window``, the
        window itself on the base side: ``base[window] = view`` or ``view[:] = base[window]``."""
        whole = ast.Subscript(value=name_(dst), slice=ast.Slice(), ctx=ast.Store())
        if window is None:
            dims = ast.Tuple(elts=[ast.parse(d, mode="eval").body for d in shapes[dst]], ctx=ast.Load())
            stmt = ast.Assign(targets=[whole], value=numpy_call("reshape", [name_(src), dims]))
        elif isinstance(window.value, ast.Name) and window.value.id == dst:
            into = ast.Subscript(value=name_(dst), slice=copy.deepcopy(window.slice), ctx=ast.Store())
            stmt = ast.Assign(targets=[into], value=name_(src))
        else:
            stmt = ast.Assign(targets=[whole], value=copy.deepcopy(window))
        return ast.fix_missing_locations(ast.copy_location(stmt, after))

    def scan(stmts: list[ast.stmt]) -> None:
        for i, bind in enumerate(stmts):
            for block in child_blocks_of(bind):
                scan(block)
            window = None
            matched = reshape_view_of(bind)
            sliced = slice_view_of(bind, shapes) if matched is None else None
            # Only a slice view written through is carried: a read-only one is left to the folds.
            if sliced is not None and any(stores_through(s, sliced[0]) for s in stmts[i + 1 :]):
                matched, window = sliced[:2], sliced[2]
            if matched is None or matched[1] not in shapes or matched[0] == matched[1]:
                continue
            view, base = matched
            bounds = {n.id for n in walk_nodes(window.slice) if isinstance(n, ast.Name)} if window else set()
            j = i + 1
            while j < len(stmts):
                stmt = stmts[j]
                if isinstance(stmt, ast.Assign) and any(
                    isinstance(n, ast.Name) and n.id in matched for n in stmt.targets
                ):
                    break  # either name rebound: no longer this view of that array
                if bounds & names_stored_in([stmt]):
                    # A copy would re-read the window's bounds, which no longer say where the view sits.

                    def unbound(s: ast.stmt, view: str = view) -> bool:
                        return not rebinds(s, view)

                    live = list(itertools.takewhile(unbound, stmts[j:]))
                    if any(mentions(s, view) for s in live) and any(
                        stores_through(s, view) or stores_through(s, base) for s in live
                    ):
                        raise NotImplementedError(f"a bound of view {view!r} is rebound while the view is in use")
                    break
                stored = [n for n in (view, base) if stores_through(stmt, n)]
                if stored and any(child_blocks_of(stmt)) and mentions(stmt, base if stored[0] == view else view):
                    raise NotImplementedError(f"{stored[0]!r} is written in a block that reads its view alias")
                if stored == [view]:
                    stmts.insert(j + 1, copy_into(base, view, window, stmt))
                    j += 1
                elif stored == [base] and any(mentions(later, view) for later in stmts[j + 1 :]):
                    if window is None and view not in shapes:
                        raise NotImplementedError(f"{base!r} is written in place while its view {view!r} is used")
                    stmts.insert(j + 1, copy_into(view, base, window, stmt))
                    j += 1
                j += 1

    if isinstance(tree, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
        scan(tree.body)


def reject_view_writes_between_bind_and_use(
    tree: ast.AST, candidates: dict[str, tuple[str, list[ast.expr]]]
) -> OrderedSet[str]:
    """Candidates whose base array or captured bound name is written after the alias's Assign (same block, recursively); folding them would read post-write values."""
    free_names: dict[str, OrderedSet[str]] = {}
    for name, (base_name, elts) in candidates.items():
        names = OrderedSet((base_name,))
        for e in elts:
            for n in walk_nodes(e):
                if isinstance(n, ast.Name):
                    names.add(n.id)
        free_names[name] = names

    unsafe: OrderedSet = OrderedSet()

    def scan(stmts: Sequence[ast.stmt]) -> None:
        for i, s in enumerate(stmts):
            if (
                isinstance(s, ast.Assign)
                and len(s.targets) == 1
                and isinstance(s.targets[0], ast.Name)
                and s.targets[0].id in candidates
            ):
                name = s.targets[0].id
                written = names_written_in(stmts[i + 1 :])
                if any(n in written for n in free_names[name]):
                    unsafe.add(name)
            for cb in child_blocks_of(s):
                scan(cb)

    if isinstance(tree, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
        scan(tree.body)
    elif isinstance(tree, ast.stmt):
        scan([tree])
    return unsafe


def flatten_view_chains(good: dict[str, tuple[str, list[ast.expr]]]) -> dict[str, tuple[str, list[ast.expr]]]:
    """Compose a view-of-a-view chain down to its root array in one hop (reusing
    :func:`compose_kept_axis`), so a view whose base binding is about to be dropped does not
    reference a removed name.
    """
    resolved: dict[str, tuple[str, list[ast.expr]]] = {}

    def resolve_(name: str, seen: OrderedSet[str]) -> tuple[str, list[ast.expr]]:
        if name in resolved:
            return resolved[name]
        base_name, elts = good[name]
        if base_name in good and base_name not in seen:
            deeper = OrderedSet(seen)
            deeper.add(name)
            root_base, root_elts = resolve_(base_name, deeper)
            kept_positions = [i for i, e in enumerate(root_elts) if isinstance(e, ast.Slice)]
            padded = elts + [
                ast.Slice(lower=None, upper=None, step=None) for unused in range(len(kept_positions) - len(elts))
            ]
            composed = [copy.deepcopy(e) for e in root_elts]
            for pos, u in zip(kept_positions, padded, strict=False):
                root_axis = root_elts[pos]
                if isinstance(root_axis, ast.Slice):
                    composed[pos] = compose_kept_axis(root_axis, u)
            result = (root_base, composed)
        else:
            result = (base_name, elts)
        resolved[name] = result
        return result

    for name in good:
        resolve_(name, OrderedSet())
    return resolved


def is_rank_preserving_slice_view(
    node: ast.Subscript, array_shapes: dict[str, tuple[str, ...]], target_rank: int
) -> bool:
    """Whether ``node`` is a basic slice of a known array that keeps every axis (a dropped axis would
    mis-map copy-nest iterators).
    """
    if not isinstance(node.value, ast.Name):
        return False
    shape = array_shapes.get(node.value.id)
    if not shape or len(shape) != target_rank:
        return False
    elts = slice_axes(node)
    if len(elts) > len(shape) or has_negative_step(elts):
        return False
    return all(isinstance(e, ast.Slice) and not is_fancy_dim(e, array_shapes) for e in elts)


def fold_slice_view_aliases(tree: ast.AST, array_shapes: dict[str, tuple[str, ...]]) -> OrderedSet[str]:
    """Fold a name bound to a partial/strided VIEW of an array into every subscripted use.

    A further subscript composes offsets/strides onto the base (integer index: ``start + step*j``;
    slice: ``start+step*a : start+step*b : step*c``). numpy squeeze semantics select base axes:
    an integer view index drops the axis, a Slice view index keeps it (even at length 1).

    Declines when any use stores THROUGH the alias, or when not provably sound: the alias is
    assigned exactly once, every use is a basic-indexed subscript read, and neither the source
    array nor a name its bounds read is written before every use
    (:func:`reject_view_writes_between_bind_and_use`).
    """
    aliases = view_alias_candidates(tree, array_shapes)
    if not aliases:
        return OrderedSet()
    candidates = composable_view_aliases(tree, aliases, array_shapes)
    if not candidates:
        return OrderedSet()
    unsafe = reject_view_writes_between_bind_and_use(tree, candidates)
    good = {name: v for name, v in candidates.items() if name not in unsafe}
    if not good:
        return OrderedSet()
    good = flatten_view_chains(good)
    SliceViewFold(good).visit(tree)
    ast.fix_missing_locations(tree)
    live = OrderedSet(n.id for n in walk_nodes(tree) if isinstance(n, ast.Name))
    return OrderedSet(name for name in good if name not in live)


def refuse_scalarising_a_contraction(value: ast.expr) -> None:
    """Raise if ``value`` still holds an array-level ``@``; scalarising it would replace the
    contraction with an elementwise product and compute wrong numbers. The emitter guard cannot
    catch it after the rewrite, so refuse before.
    """
    for sub in walk_nodes(value):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.MatMult):
            raise NotImplementedError(
                f"matmul '{ast.unparse(sub)}' was not lowered before slice fusion; "
                f"scalarising it would drop the contraction and silently "
                f"compute an elementwise product"
            )


class SliceViewFold(AliasFold):
    """``view[use]`` -> ``base[composed]``: each kept view axis composed with the use's entry
    (:func:`compose_kept_axis`), dropped view axes passing through."""

    __slots__ = ()

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        """Rewrite ``view[use]`` as the base array's composed subscript."""
        self.generic_visit(node)
        if not (isinstance(node.value, ast.Name) and node.value.id in self.good):
            return node
        base_name, view_elts = self.good[node.value.id]
        kept_positions = [i for i, e in enumerate(view_elts) if isinstance(e, ast.Slice)]
        use_elts = slice_axes(node)
        use_elts = use_elts + [
            ast.Slice(lower=None, upper=None, step=None) for unused in range(len(kept_positions) - len(use_elts))
        ]
        composed = [copy.deepcopy(e) for e in view_elts]
        for pos, u in zip(kept_positions, use_elts, strict=False):
            composed[pos] = compose_kept_axis(view_elts[pos], u)
        sl = ast.Tuple(elts=composed, ctx=ast.Load()) if len(composed) > 1 else composed[0]
        return ast.copy_location(ast.Subscript(value=name_(base_name), slice=sl, ctx=node.ctx), node)


def view_alias_candidates(
    tree: ast.AST, array_shapes: dict[str, tuple[str, ...]]
) -> dict[str, tuple[str, list[ast.expr]]]:
    """``{alias: (base, padded view entries)}`` for basic-indexed views: >=1 Slice, no index array, no negative step."""
    aliases: dict[str, tuple[str, list[ast.expr]]] = {}
    for stmt in walk_nodes(tree):
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)):
            continue
        val = stmt.value
        if not (isinstance(val, ast.Subscript) and isinstance(val.value, ast.Name)):
            continue
        base_name = val.value.id
        shape = array_shapes.get(base_name)
        if not shape:
            continue
        elts = slice_axes(val)
        if len(elts) > len(shape) or any(is_fancy_dim(e, array_shapes) for e in elts):
            continue
        elts = elts + [ast.Slice(lower=None, upper=None, step=None) for unused in range(len(shape) - len(elts))]
        if not any(isinstance(e, ast.Slice) for e in elts) or has_negative_step(elts):
            continue
        aliases[stmt.targets[0].id] = (base_name, elts)
    return aliases


def composable_view_aliases(
    tree: ast.AST, aliases: dict[str, tuple[str, list[ast.expr]]], array_shapes: dict[str, tuple[str, ...]]
) -> dict[str, tuple[str, list[ast.expr]]]:
    """The aliases assigned exactly once whose every use is a BASIC-indexed subscript READ within the
    view's kept rank (never bare, never gathered through an index array, never written through)."""
    assigns: dict[str, int] = {}
    uses_composable: dict[str, bool] = {}
    sub_value_ids: OrderedSet = OrderedSet()
    load_ids: dict[str, list[int]] = {}
    for node in walk_nodes(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in aliases:
                    assigns[t.id] = assigns.get(t.id, 0) + 1
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in aliases:
            name = node.value.id
            sub_value_ids.add(id(node.value))
            kept = sum(1 for e in aliases[name][1] if isinstance(e, ast.Slice))
            use_elts = slice_axes(node)
            ok = (
                len(use_elts) <= kept
                and not any(is_fancy_dim(e, array_shapes) for e in use_elts)
                and not has_negative_step(use_elts)
                and not isinstance(node.ctx, ast.Store)
            )
            uses_composable[name] = uses_composable.get(name, True) and ok
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in aliases:
            load_ids.setdefault(node.id, []).append(id(node))
    return {
        name: aliases[name]
        for name in aliases
        if assigns.get(name, 0) == 1
        and uses_composable.get(name, True)
        and all(i in sub_value_ids for i in load_ids.get(name, []))
    }

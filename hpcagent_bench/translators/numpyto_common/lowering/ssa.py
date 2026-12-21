# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""SSA-style renaming of names rebound with different shapes."""

import ast
from collections.abc import Sequence
from dataclasses import dataclass

from hpcagent_bench.translators.numpyto_common.ast_build import walk_nodes
from hpcagent_bench.translators.numpyto_common.lib_nodes.dims import shape_exprs_equal
from hpcagent_bench.translators.numpyto_common.lib_nodes.extents import iter_extent_of
from hpcagent_bench.translators.numpyto_common.lowering.shape_harvest import (
    branch_pin_,
    collect_dim_aliases,
    shapes_agree_under,
)

__all__ = [
    "SsaRenamer",
    "SsaScope",
    "apply_renames",
    "binds_name",
    "live_on_loop_reentry",
    "read_in",
    "rebinds",
    "rename_reads",
    "ssa_rename_reassigned",
]


def read_in(name: str, blocks: tuple[Sequence[ast.AST], ...]) -> bool:
    """True when ``name`` is read anywhere in ``blocks`` (code running after a nested block); a name
    written and consumed inside the block is unambiguous even if sibling blocks rebind it.
    """
    for block in blocks:
        for stmt in block:
            for sub in walk_nodes(stmt):
                if not (isinstance(sub, ast.Name) and sub.id == name):
                    continue
                # Load is the obvious read. An AugAssign target and a `del` also READ the binding
                # they act on, but both carry ctx=Store/Del -- so a whole-array `e += 1.0` was
                # neither a kill (correctly) nor a read (wrongly), and liveness answered "dead".
                if isinstance(sub.ctx, (ast.Load, ast.Del)):
                    return True
                if isinstance(sub.ctx, ast.Store) and any(
                    isinstance(anc, ast.AugAssign) and anc.target is sub for anc in walk_nodes(stmt)
                ):
                    return True
    return False


def rebinds(stmt: ast.stmt, name: str) -> bool:
    """True when ``stmt`` unconditionally re-binds ``name`` at its own level (a branch-buried rebinding
    does not dominate; AugAssign reads and writes the same buffer and never kills).
    """
    if isinstance(stmt, ast.Assign):
        for tgt in stmt.targets:
            if binds_name(tgt, name):
                return True
    # A For target is NOT a kill: `for e in range(k)` with a runtime k == 0 never binds it, so the
    # previous binding survives the loop. Treating it as one dropped every read before it from the
    # liveness scan (may-define, not must-define).
    return False


def binds_name(target: ast.expr, name: str) -> bool:
    """True when an assignment target binds ``name`` through any nesting (``x``, tuple/star/nested
    patterns); missing a form would wrongly refuse a working kernel.
    """
    if isinstance(target, ast.Name):
        return target.id == name
    if isinstance(target, ast.Starred):
        return binds_name(target.value, name)
    if isinstance(target, (ast.Tuple, ast.List)):
        return any(binds_name(el, name) for el in target.elts)
    return False


def live_on_loop_reentry(stmts: Sequence[ast.stmt], i: int, name: str) -> tuple[Sequence[ast.AST], ...]:
    """The loop-body prefix whose reads of ``name`` can see the binding made at ``stmts[i]`` on
    re-entry: ``stmts[:i]`` up to the first statement that rebinds ``name``.
    """
    prefix = stmts[:i]
    for j, stmt in enumerate(prefix):
        if rebinds(stmt, name):
            # Stop AT the kill, not before it: the killing statement's own RHS still reads the old
            # binding (`X = X * 2.0`, `X, Y = Y, X`) and that read happens on re-entry. Dropping the
            # whole statement skipped it, so a genuinely ambiguous rebinding was accepted.
            return (prefix[:j], [stmt.value] if isinstance(stmt, ast.Assign) else [])
    return (prefix,)


def ssa_rename_reassigned(tree: ast.FunctionDef, arrays_shapes: dict[str, tuple[str, ...]]) -> None:
    """SSA-style rename for Names reassigned with different iteration extents.

    Walks statement lists in source order; when a reassignment yields a new derivable extent,
    mints ``<name>__v<n>`` and rewrites forward loads until the next reassignment. Recurses
    into nested blocks as independent scopes; the first occurrence keeps the name.
    """
    renamer = SsaRenamer(arrays_shapes, collect_dim_aliases(tree, set(arrays_shapes)))
    for node in walk_nodes(tree):
        if isinstance(node, ast.FunctionDef):
            # Per function, like ``version``: a helper's locals are not the kernel's.
            renamer.shape_toks_of.clear()
            renamer.shape_rank.clear()
            renamer.walk(node.body, {}, {}, {}, SsaScope())


@dataclass(frozen=True, slots=True)
class SsaScope:
    """Where a statement list sits: ``nested`` in if/loop body, ``live_after`` following code,
    ``loop_body``, ``reentry`` enclosing loop re-entry points, ``pin`` branch-fixed scalars and
    ``general_side``.
    """

    nested: bool = False
    live_after: tuple[Sequence[ast.AST], ...] = ()
    loop_body: bool = False
    reentry: tuple[tuple[Sequence[ast.stmt], int], ...] = ()
    pin: dict[str, int] | None = None
    general_side: bool = True


class SsaRenamer:
    """State of one :func:`ssa_rename_reassigned` walk: one function-scope rename/shape map
    (Python has no block scope, so same-name assignments in sibling loops are one local).
    """

    __slots__ = ("dim_aliases", "shape_rank", "shape_toks_of", "shapes")

    def __init__(self, arrays_shapes: dict[str, tuple[str, ...]], dim_aliases: dict[str, str]) -> None:
        self.shapes: dict[str, tuple[str, ...]] = {name: tuple(shape) for name, shape in arrays_shapes.items()}
        self.dim_aliases = dim_aliases
        #: Which shape each buffer is currently DECLARED with, and how general each recorded shape is.
        self.shape_toks_of: dict[str, tuple[str, ...]] = {}
        self.shape_rank: dict[str, dict[tuple[str, ...], int]] = {}

    def register_alloc(self, target_id: str, rhs: ast.expr) -> None:
        """Register the shape of tuple-shape ``np.zeros``/``np.empty`` allocators so later reads see the allocated extent inside loop bodies."""
        if not isinstance(rhs, ast.Call):
            return
        func = rhs.func
        attr = None
        if isinstance(func, ast.Attribute):
            attr = func.attr
        elif isinstance(func, ast.Name):
            attr = func.id
        if attr not in {"zeros", "empty", "ones", "ndarray", "zeros_like", "empty_like", "ones_like"}:
            return
        if attr.endswith("_like") and rhs.args and isinstance(rhs.args[0], ast.Name):
            src = self.shapes.get(rhs.args[0].id)
            if src:
                self.shapes[target_id] = src
            return
        if not rhs.args:
            return
        sh = rhs.args[0]
        if isinstance(sh, (ast.Tuple, ast.List)):
            self.shapes[target_id] = tuple(ast.unparse(e) for e in sh.elts)
        elif isinstance(sh, ast.Constant) and isinstance(sh.value, int):
            self.shapes[target_id] = (str(sh.value),)
        elif isinstance(sh, ast.Name):
            self.shapes[target_id] = (sh.id,)

    def walk(
        self,
        stmts: Sequence[ast.stmt],
        rename_map: dict[str, str],
        last_shape: dict[str, tuple[str, ...]],
        version: dict[str, dict[tuple[str, ...], str]],
        scope: SsaScope,
    ) -> None:
        """Rename the reassigned arrays of a statement list, one version per shape."""
        for i, stmt in enumerate(stmts):
            # Rewrite Load-context Names on the RHS / iter / test BEFORE the version-mint decision
            # (the assignment's RHS reads the old version's storage).
            rename_reads(stmt, rename_map)
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                self.rebind(stmt, stmt.targets[0], stmts, i, rename_map, last_shape, version, scope)
            if isinstance(stmt, (ast.For, ast.If, ast.While)):
                self.walk_branches(stmt, stmts, i, rename_map, last_shape, version, scope)

    def rebind(
        self,
        stmt: ast.Assign,
        target: ast.Name,
        stmts: Sequence[ast.stmt],
        i: int,
        rename_map: dict[str, str],
        last_shape: dict[str, tuple[str, ...]],
        version: dict[str, dict[tuple[str, ...], str]],
        scope: SsaScope,
    ) -> None:
        """Decide the name a plain ``Name = expr`` binds: the original, the version already holding
        this shape, or a freshly minted ``<name>__v<n>``."""
        orig = target.id
        # Allocator-style RHS -- register the allocated shape so later reads inside loop bodies
        # resolve their extents. Allocations themselves don't trigger a rename.
        self.register_alloc(orig, stmt.value)
        ext = iter_extent_of(stmt.value, self.shapes)
        if ext is None:
            return
        shape_toks = tuple(ast.unparse(e) for e in ext)
        # ``version[orig]`` is ``{shape_tuple -> active_name}``: each distinct shape gets its own
        # active name, reused by every later assignment with that shape so sibling-loop
        # reassignments stay on the same buffer.
        if not isinstance(version.get(orig), dict):
            version[orig] = {}
        # A binding on the side where the pinned scalar is nonzero holds the general extent
        # spelling; the buffer must be declared with the general one.
        rank = 1 if (scope.pin and scope.general_side) else 0
        name_for_shape = version[orig].get(shape_toks)
        merged_under_pin = False
        if name_for_shape is None:
            name_for_shape, merged_under_pin = self.equal_extent_version(version[orig], shape_toks, scope.pin)
            if name_for_shape is not None:
                version[orig][shape_toks] = name_for_shape
        if name_for_shape is None:
            name_for_shape = self.mint(stmts, i, orig, version[orig], shape_toks, scope)
            version[orig][shape_toks] = name_for_shape
        if name_for_shape != orig:
            target.id = name_for_shape
            rename_map[orig] = name_for_shape
        else:
            rename_map.pop(orig, None)
        last_shape[orig] = shape_toks
        if merged_under_pin:
            if rank > self.shape_rank.setdefault(orig, {}).get(self.shape_toks_of[name_for_shape], 0):
                self.shapes[name_for_shape] = shape_toks
                self.shape_toks_of[name_for_shape] = shape_toks
                self.shape_rank[orig][shape_toks] = rank
        else:
            self.shapes[name_for_shape] = shape_toks
            self.shape_toks_of[name_for_shape] = shape_toks
            self.shape_rank.setdefault(orig, {})[shape_toks] = rank

    def equal_extent_version(
        self, versions: dict[tuple[str, ...], str], shape_toks: tuple[str, ...], pin: dict[str, int] | None
    ) -> tuple[str | None, bool]:
        """The version already bound to an equal extent under another spelling, and whether it was
        equal only under the enclosing branch's pin. Unresolvable answers false (never merge a
        genuine second shape).
        """
        for known_toks, known_name in tuple(versions.items()):
            if len(known_toks) != len(shape_toks):
                continue
            if all(a == b or shape_exprs_equal(a, b) for a, b in zip(known_toks, shape_toks, strict=False)):
                return known_name, False
            if pin and shapes_agree_under(known_toks, shape_toks, pin, self.dim_aliases, self.shapes):
                return known_name, True
        return None, False

    def mint(
        self,
        stmts: Sequence[ast.stmt],
        i: int,
        orig: str,
        versions: dict[tuple[str, ...], str],
        shape_toks: tuple[str, ...],
        scope: SsaScope,
    ) -> str:
        """The name for a new shape of ``orig``: the original name on first occurrence, else
        ``<orig>__v<n>``.
        """
        if not versions:
            return orig
        after = scope.live_after
        for blk, idx in scope.reentry:
            after = after + live_on_loop_reentry(blk, idx, orig)
        if scope.loop_body:
            after = after + live_on_loop_reentry(stmts, i, orig)
        if scope.nested and read_in(orig, after):
            raise NotImplementedError(
                f"{orig!r} (line {stmts[i].lineno}) is re-bound to a different shape "
                f"inside conditional control flow and read again afterwards; "
                f"which buffer that read sees is not decidable statically. Hoist "
                f"the re-binding to function scope, or give the two shapes "
                f"separate names. Bound as {list(versions)}, now {shape_toks}."
            )
        return f"{orig}__v{len(versions)}"

    def walk_branches(
        self,
        stmt: ast.For | ast.If | ast.While,
        stmts: Sequence[ast.stmt],
        i: int,
        rename_map: dict[str, str],
        last_shape: dict[str, tuple[str, ...]],
        version: dict[str, dict[tuple[str, ...], str]],
        scope: SsaScope,
    ) -> None:
        """Recurse into a For/If/While body and orelse with copied maps, so a rename minted inside does
        not escape the block. Enclosing loops' re-entry points are carried down.
        """
        inner_after = (stmts[i + 1 :], *scope.live_after)
        if isinstance(stmt, ast.While):
            inner_after = ([ast.Expr(value=stmt.test)], *inner_after)
        if stmt.orelse and isinstance(stmt, (ast.For, ast.While)):
            inner_after = (stmt.orelse, *inner_after)
        is_loop = isinstance(stmt, (ast.For, ast.While))
        inner_reentry = ((*scope.reentry, (stmts, i))) if scope.loop_body else scope.reentry
        branch_pin, zero_on_taken = branch_pin_(stmt)
        for branch, in_loop, taken in ((stmt.body, is_loop, True), (stmt.orelse, False, False)):
            inner_scope = SsaScope(
                nested=True,
                live_after=inner_after,
                loop_body=in_loop,
                reentry=inner_reentry,
                pin={**(scope.pin or {}), **branch_pin},
                general_side=bool(branch_pin) and taken is not zero_on_taken,
            )
            self.walk(branch, dict(rename_map), dict(last_shape), version, inner_scope)


def rename_reads(stmt: ast.stmt, rename_map: dict[str, str]) -> None:
    """Rename load-context Names ``stmt`` reads before binding: assignment value, AugAssign target,
    if/while test, for iter, expr, return, and buffer base names of subscript/attribute targets.
    """
    if isinstance(stmt, (ast.Assign, ast.AugAssign)):
        apply_renames(stmt.value, rename_map)
        if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            # ``x += y`` reads and writes the binding in force; its Name target carries ctx=Store.
            stmt.target.id = rename_map.get(stmt.target.id, stmt.target.id)
        elif isinstance(stmt, ast.AugAssign):
            apply_renames(stmt.target, rename_map)
        else:
            for tgt in stmt.targets:
                if not isinstance(tgt, ast.Name):
                    apply_renames(tgt, rename_map)
    elif isinstance(stmt, (ast.If, ast.While)):
        apply_renames(stmt.test, rename_map)
    elif isinstance(stmt, ast.For):
        apply_renames(stmt.iter, rename_map)
    elif isinstance(stmt, (ast.Expr, ast.Return)) and stmt.value is not None:
        apply_renames(stmt.value, rename_map)


def apply_renames(node: ast.expr, rename_map: dict[str, str]) -> None:
    """Rename the loads under ``node`` per ``rename_map``, in place."""
    if not rename_map:
        return
    for sub in walk_nodes(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id in rename_map:
            sub.id = rename_map[sub.id]

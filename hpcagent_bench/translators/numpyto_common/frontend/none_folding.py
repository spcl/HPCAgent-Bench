# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``None`` handling: static ``is None`` folds and first-iteration ``None``-seeded accumulators."""

import ast
from collections.abc import Sequence

from hpcagent_bench.support.ordered import OrderedSet
from hpcagent_bench.translators.numpyto_common.ast_build import (
    NESTED_BLOCK_FIELDS,
    name_,
    nested_blocks,
    store_,
    walk_nodes,
)

__all__ = [
    "FoldStaticNoneBranches",
    "PeelNoneSeededAccumulators",
    "assigns_name",
    "bare_none_assign",
    "flag_guard",
    "flag_set_stmt",
    "none_compare",
    "none_toggle_op",
    "rewrite_none_toggle",
    "unique_name",
]


class FoldStaticNoneBranches(ast.NodeTransformer):
    """Constant-fold a decidable ``is [not] None`` compare and eliminate the dead branch.

    Inlining an optional-parameter helper substitutes either literal ``None`` or a real
    expression for the parameter, so the guard becomes decidable. Neither ``is`` nor ``None``
    is emit-able. A compare whose non-``None`` side is a bare name is NOT folded (a local
    genuiinely bound to ``None``); :class:`FoldParamNoneGuard` handles the decided parameter case.
    """

    __slots__ = ()

    #: Expressions that cannot yield ``None`` (indexing, arithmetic, comparison, display).
    #: Excludes Name, Call and BoolOp (``a or None``).
    NEVER_NONE = (ast.Subscript, ast.Attribute, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Tuple, ast.List)

    @staticmethod
    def is_static_none(node: ast.expr) -> bool:
        """Whether ``node`` is the literal None."""
        return isinstance(node, ast.Constant) and node.value is None

    @classmethod
    def never_none(cls, node: ast.expr) -> bool:
        """Whether ``node`` can never be None."""
        return isinstance(node, cls.NEVER_NONE) or (isinstance(node, ast.Constant) and node.value is not None)

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        """Fold a decidable ``is None`` or ``is not None`` comparison to a boolean."""
        self.generic_visit(node)
        if not (len(node.ops) == 1 and isinstance(node.ops[0], (ast.Is, ast.IsNot))):
            return node
        left, right = node.left, node.comparators[0]
        none_left, none_right = self.is_static_none(left), self.is_static_none(right)
        if none_left == none_right:  # neither or both ``None`` -> nothing to decide against
            if none_left:
                return ast.copy_location(ast.Constant(value=isinstance(node.ops[0], ast.Is)), node)
            return node
        if not self.never_none(right if none_left else left):
            return node
        # ``<never None> is None`` -> False, ``is not None`` -> True.
        return ast.copy_location(ast.Constant(value=isinstance(node.ops[0], ast.IsNot)), node)

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        """Replace a conditional expression on a boolean literal with its live branch."""
        self.generic_visit(node)
        if isinstance(node.test, ast.Constant) and isinstance(node.test.value, bool):
            return node.body if node.test.value else node.orelse
        return node

    def visit_If(self, node: ast.If) -> ast.stmt | list[ast.stmt]:
        """Replace an ``if`` on a boolean literal with its live branch."""
        self.generic_visit(node)
        if isinstance(node.test, ast.Constant) and isinstance(node.test.value, bool):
            # Splice in the live branch (a stmt list); an empty branch -> drop.
            return node.body if node.test.value else node.orelse
        return node


def bare_none_assign(stmt: ast.stmt) -> tuple[ast.Assign, ast.Name] | None:
    """``(stmt, X)`` when ``stmt`` is exactly ``X = None``, else ``None``."""
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and isinstance(stmt.value, ast.Constant)
        and stmt.value.value is None
    ):
        return stmt, stmt.targets[0]
    return None


def none_compare(test: ast.expr) -> tuple[str, bool] | None:
    """``(name, is_op)`` for a decidable ``<name> is[ not] None`` compare with the Name on either
    side (``is_op`` True for ``is``, False for ``is not``), else ``None``."""
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], (ast.Is, ast.IsNot))):
        return None
    left, right = test.left, test.comparators[0]
    none_left = isinstance(left, ast.Constant) and left.value is None
    none_right = isinstance(right, ast.Constant) and right.value is None
    if none_left == none_right:  # neither or both -> undecidable
        return None
    target = right if none_left else left
    if not isinstance(target, ast.Name):
        return None
    return target.id, isinstance(test.ops[0], ast.Is)


def none_toggle_op(test: ast.expr, name: str) -> bool | None:
    """``True``/``False`` for a decidable ``<name> is[ not] None`` compare naming ``name``, else
    ``None``. ``True`` for ``is`` (the branch taken while ``name`` is still ``None``), ``False`` for
    ``is not``."""
    decoded = none_compare(test)
    if decoded is None or decoded[0] != name:
        return None
    return decoded[1]


def assigns_name(stmts: Sequence[ast.stmt], name: str) -> bool:
    """Whether some statement in ``stmts`` assigns ``name`` directly (``=`` or ``+=``), not via a helper-call/out= round trip."""
    return any(
        (
            isinstance(s, ast.Assign)
            and len(s.targets) == 1
            and isinstance(s.targets[0], ast.Name)
            and s.targets[0].id == name
        )
        or (isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name) and s.target.id == name)
        for s in stmts
    )


def flag_guard(flag: str, seed_when_none: bool) -> ast.Compare:
    """``flag == 0`` / ``flag != 0`` mirroring ``is`` / ``is not``: flag is 0 exactly while the accumulator would have been None."""
    op: ast.cmpop = ast.Eq() if seed_when_none else ast.NotEq()
    return ast.Compare(left=name_(flag), ops=[op], comparators=[ast.Constant(value=0)])


def flag_set_stmt(flag: str) -> ast.Assign:
    """``flag = 1``."""
    return ast.Assign(targets=[store_(flag)], value=ast.Constant(value=1))


def rewrite_none_toggle(stmts: list[ast.stmt], start: int, name: str, flag: str, in_loop: bool) -> bool:
    """Find the (possibly nested) first-iteration toggle on ``name`` at or after index ``start`` of
    ``stmts`` and rewrite it in place to test ``flag`` instead of ``name is None``, then mark
    ``flag`` seen right after it. Returns ``True`` once one toggle is rewritten. Declines
    outside a loop (``in_loop`` false): a straight-line default fold is handled by
    :mod:`tuple_desugar`. Takes the real list so the inserted ``flag = 1`` is visible.
    """
    for idx in range(start, len(stmts)):
        stmt = stmts[idx]
        if in_loop and isinstance(stmt, ast.If):
            seed_when_none = none_toggle_op(stmt.test, name)
            if seed_when_none is not None and assigns_name(stmt.body, name) and assigns_name(stmt.orelse, name):
                stmt.test = flag_guard(flag, seed_when_none)
                stmts.insert(idx + 1, flag_set_stmt(flag))
                return True
        elif (
            in_loop
            and isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == name
            and isinstance(stmt.value, ast.IfExp)
        ):
            seed_when_none = none_toggle_op(stmt.value.test, name)
            if seed_when_none is not None:
                # A ternary REPLACES the whole Assign with an if/else: C/C++ ternary on two array
                #: operands does not compile, while a per-branch array assign lowers as a copy.
                new_if = ast.If(
                    test=flag_guard(flag, seed_when_none),
                    body=[ast.Assign(targets=[store_(name)], value=stmt.value.body)],
                    orelse=[ast.Assign(targets=[store_(name)], value=stmt.value.orelse)],
                )
                ast.copy_location(new_if, stmt)
                ast.fix_missing_locations(new_if)
                stmts[idx] = new_if
                stmts.insert(idx + 1, flag_set_stmt(flag))
                return True
        nested_in_loop = in_loop or isinstance(stmt, (ast.For, ast.While))
        for nested in nested_blocks(stmt, NESTED_BLOCK_FIELDS):
            if rewrite_none_toggle(nested, 0, name, flag, nested_in_loop):
                return True
    return False


class PeelNoneSeededAccumulators(ast.NodeTransformer):
    """Rewrite ``X = None`` followed by a first-iteration toggle on ``X`` (ternary
    ``seed if X is None else combiner(X, ...)`` or the if/else spelling) to an explicit
    ``__x_seen`` 0/1 flag. The flag replays the same state machine without assuming a reduction
    identity, so any seed is sound. Declines when no matching toggle is found below the bind.
    """

    __slots__ = ()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        """Peel the None-seeded accumulators of the function."""
        self.generic_visit(node)
        taken = OrderedSet(n.id for n in walk_nodes(node) if isinstance(n, ast.Name))
        self.rewrite_block(node.body, taken)
        return node

    def rewrite_block(self, stmts: list[ast.stmt], taken: OrderedSet[str]) -> None:
        """Peel the None-seeded accumulators of one statement list."""
        i = 0
        while i < len(stmts):
            stmt = stmts[i]
            bare = bare_none_assign(stmt)
            if bare is not None:
                assign, target = bare
                name = target.id
                flag = unique_name(f"__{name}_seen", taken)
                if rewrite_none_toggle(stmts, i + 1, name, flag, in_loop=False):
                    taken.add(flag)
                    target.id = flag
                    assign.value = ast.Constant(value=0)
                    ast.fix_missing_locations(assign)
            else:
                # The bind itself may sit inside a branch/loop rather than at this exact level
                # (a guarded accumulator init); keep looking one level down for more starts.
                for nested in nested_blocks(stmt, NESTED_BLOCK_FIELDS):
                    self.rewrite_block(nested, taken)
            i += 1


def unique_name(base: str, taken: OrderedSet[str]) -> str:
    """``base``, or ``base`` suffixed with a counter, that is not already in ``taken``."""
    if base not in taken:
        return base
    k = 1
    while f"{base}{k}" in taken:
        k += 1
    return f"{base}{k}"

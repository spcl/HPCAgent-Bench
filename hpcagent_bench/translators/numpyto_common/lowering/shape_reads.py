# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``arr.shape[k]`` reads resolved against the shape table."""

import ast
import copy
from collections.abc import Mapping, Sequence

from hpcagent_bench.translators.numpyto_common.ast_build import const_int
from hpcagent_bench.translators.numpyto_common.emit_helpers.numpy_names import is_numpy_module
from hpcagent_bench.translators.numpyto_common.lib_nodes.dims import NP_ZEROS_ALIASES
from hpcagent_bench.translators.numpyto_common.lib_nodes.extents import extent_is_scalar, iter_extent_of
from hpcagent_bench.translators.numpyto_common.lib_nodes.helpers import const_or_name

__all__ = [
    "ResolveArrShape",
    "ShapeMidExpressionRewriter",
    "fold_shape_reads_in_table",
    "is_newaxis",
    "is_newaxis_result_axis",
    "negative_literal_offset",
    "resolve_arr_shape_subscript",
    "resolve_shape_token",
]


def negative_literal_offset(node: ast.expr) -> int | None:
    """``K`` for a negative integer literal ``-K`` -- a signed ``Constant`` or ``UnaryOp(USub, Constant)``, the
    form numpy source parses to -- else None. Numpy counts such an index from the end of its axis."""
    k = const_int(node)
    return -k if k is not None and k < 0 else None


def is_newaxis_result_axis(sub: ast.Subscript, k: int) -> bool:
    """True when result axis ``k`` of ``sub`` is a ``np.newaxis`` (all ``:``/newaxis subscript,
    non-negative ``k``): inserts a unit axis consuming no source axis.
    """
    if k < 0:
        return False
    elts = list(sub.slice.elts) if isinstance(sub.slice, ast.Tuple) else [sub.slice]
    if k >= len(elts) or not all(isinstance(e, ast.Slice) or is_newaxis(e) for e in elts):
        return False
    return is_newaxis(elts[k])


def is_newaxis(elt: ast.AST) -> bool:
    """``np.newaxis`` in a subscript, which parses as a ``None`` constant."""
    return isinstance(elt, ast.Constant) and elt.value is None


class ShapeMidExpressionRewriter(ast.NodeTransformer):
    """Replace ``arr.shape[k]`` (and bare ``arr.shape``) in the body with the shape table's symbol
    or extent expression. A rank-shifting subscript base resolves via :func:`iter_extent_of`.
    """

    __slots__ = ("arrays_shapes",)

    def __init__(self, arrays_shapes: Mapping[str, Sequence[str]]) -> None:
        self.arrays_shapes = arrays_shapes

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        """Replace ``arr.shape[k]`` with its shape symbol."""
        # Check the ``arr.shape[k]`` pattern BEFORE descending: ``visit_Attribute`` would otherwise
        # rewrite the inner ``arr.shape`` to a Tuple.
        if (
            isinstance(node.value, ast.Attribute)
            and node.value.attr == "shape"
            and isinstance(node.value.value, ast.Name)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, int)
        ):
            shape = self.arrays_shapes.get(node.value.value.id)
            if shape and 0 <= node.slice.value < len(shape):
                return const_or_name(shape[node.slice.value])
        # ``<array-expr>.shape[k]`` on a Subscript or CALL base (``v[..., None]``,
        # ``np.maximum(h, 0.0)``): resolve the base's static extent (newaxis / Ellipsis
        # aware) and pick axis ``k`` (negative indices allowed). Unresolvable -> left intact.
        if (
            isinstance(node.value, ast.Attribute)
            and node.value.attr == "shape"
            and isinstance(node.value.value, (ast.Subscript, ast.Call))
        ):
            k = const_int(node.slice)
            if k is not None:
                ext = iter_extent_of(node.value.value, self.arrays_shapes)
                if ext is not None and -len(ext) <= k < len(ext):
                    return copy.deepcopy(ext[k])
                # The base's own shape is not knowable everywhere this runs (the first pass
                # has only the DECLARED arrays), but a newaxis is 1 at every rank. Subscript
                # bases only -- a call has no index list to read a newaxis out of.
                if isinstance(node.value.value, ast.Subscript) and is_newaxis_result_axis(node.value.value, k):
                    return ast.Constant(value=1)
        self.generic_visit(node)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """Replace ``len(arr)`` with the first extent's symbol."""
        self.generic_visit(node)
        # ``len(arr)`` -> the array's first-dim size symbol (numpy ``len`` is ``shape[0]``); C/Fortran
        # have no array ``len``. Native-only (python backends keep the builtin).
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "len"
            and len(node.args) == 1
            and not node.keywords
            and isinstance(node.args[0], ast.Name)
        ):
            shape = self.arrays_shapes.get(node.args[0].id)
            if shape:
                return const_or_name(shape[0])
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        """Replace a bare ``.shape`` with the tuple of its extents."""
        self.generic_visit(node)
        if not isinstance(node.value, ast.Name):
            # Bare ``<expr>.shape`` on a Subscript/Call base -> tuple of static extents from
            # :func:`iter_extent_of`; downstream tuple-subscript/reshape folding consumes the literal tuple.
            if node.attr == "shape" and isinstance(node.value, (ast.Subscript, ast.Call)):
                ext = iter_extent_of(node.value, self.arrays_shapes)
                if ext is not None:
                    return ast.Tuple(elts=[copy.deepcopy(e) for e in ext], ctx=ast.Load())
            return node
        shape = self.arrays_shapes.get(node.value.id)
        if not shape:
            return node
        if node.attr == "shape":
            # Use ``const_or_name`` (not ``Name(id=token)``) so compound extent tokens re-parse into a
            # real BinOp rather than a malformed Name.
            return ast.Tuple(elts=[const_or_name(s) for s in shape], ctx=ast.Load())
        if node.attr == "size":
            # ``arr.size`` -> product of shape symbols (each token re-parsed).
            if len(shape) == 1:
                return const_or_name(shape[0])
            expr = const_or_name(shape[0])
            for s in shape[1:]:
                expr = ast.BinOp(left=expr, op=ast.Mult(), right=const_or_name(s))
            return expr
        if node.attr == "ndim":
            return ast.Constant(value=len(shape))
        # ``arr.dtype`` -- leave intact; downstream emit drops the dtype
        # kwarg via the builtin-cast / math rewriters as appropriate.
        return node


def fold_shape_reads_in_table(shapes: dict[str, tuple[str, ...]]) -> None:
    """Fold ``<expr>.shape[k]`` inside the shape table's own tokens, as
    :class:`ShapeMidExpressionRewriter` does in the body. Keeps the table agreeing with the
    body after inlining substitutes non-Name expressions. Never-worse: replace a token only when
    every ``.shape`` read in it resolves.
    """
    rewriter = ShapeMidExpressionRewriter(shapes)
    for name in list(shapes):
        tokens = shapes[name]
        folded: list[str] = []
        for tok in tokens:
            text = str(tok)
            if ".shape" in text:
                try:
                    new = ast.unparse(rewriter.visit(ast.parse(text, mode="eval").body))
                except SyntaxError:
                    new = text
                if ".shape" not in new:
                    text = new
            folded.append(text)
        shapes[name] = tuple(folded)


def resolve_shape_token(node: ast.expr, shape_table: dict[str, tuple[str, ...]]) -> str:
    """Stringify a shape-tuple element, resolving ``arr.shape[i]`` against ``shape_table[arr]``
    (constant ``i``) and ``arr.shape[i] // K`` to the wrapped BinOp; else ``ast.unparse``.
    """
    resolved = resolve_arr_shape_subscript(node, shape_table)
    if resolved is not None:
        return resolved
    if isinstance(node, ast.BinOp):
        left = resolve_shape_token(node.left, shape_table)
        right = resolve_shape_token(node.right, shape_table)
        op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.FloorDiv: "//", ast.Mod: "%"}.get(
            type(node.op)
        )
        if op is not None:
            return f"({left} {op} {right})"
    return ast.unparse(node)


def resolve_arr_shape_subscript(node: ast.expr, shape_table: dict[str, tuple[str, ...]]) -> str | None:
    """Return the resolved shape token for ``arr.shape[i]``, or None
    if the form does not match or the source array is unknown."""
    if not (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "shape"
        and isinstance(node.value.value, ast.Name)
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, int)
    ):
        return None
    src = shape_table.get(node.value.value.id)
    if src is None or node.slice.value >= len(src):
        return None
    return src[node.slice.value]


class ResolveArrShape(ast.NodeTransformer):
    """Replace ``arr.shape[i]`` (constant int ``i``, ``arr`` in the shape table) with the
    corresponding shape token at each source point, forking state at branches. Compound tokens
    are re-parsed into real expression nodes.
    """

    __slots__ = ("_reassign_shapes", "current", "shapes", "zeros_locals")

    def __init__(
        self,
        shapes: dict[str, tuple[str, ...]],
        param_shapes: dict[str, tuple[str, ...]] | None = None,
        zeros_locals: dict[str, tuple[str, ...]] | None = None,
        reassign_shapes: dict[str, list[tuple[str, ...]]] | None = None,
    ) -> None:
        # ``shapes`` is the harvest's final-state table (static fallback). ``current`` is the
        # working table seeded with bench-info params (and non-reassigned locals), updated in
        # source order so ``x.shape[i]`` at line K resolves against ``x`` AT line K.
        self.shapes = shapes
        # ``zeros_locals`` carries harvested shapes of every zeros marker so the resolver can
        # populate ``current`` when it hits one.
        self.zeros_locals = zeros_locals or {}
        # ``reassign_shapes`` is a per-name FIFO of shapes recorded by ``WholeArrayAssignRewriter``;
        # the Nth marker for a name pops its Nth entry in source order.
        self._reassign_shapes: dict[str, list[tuple[str, ...]]] = {
            k: list(v) for k, v in (reassign_shapes or {}).items()
        }
        if param_shapes is not None:
            self.current: dict[str, tuple[str, ...]] = {k: tuple(v) for k, v in param_shapes.items()}
        else:
            self.current = {k: tuple(v) for k, v in shapes.items()}

    def reresolve_token(self, tok: str) -> str:
        """Re-resolve ``arr.shape[i]`` inside ``tok`` against ``self.current``; returned string re-parses via :func:`const_or_name`."""
        try:
            tree = ast.parse(str(tok), mode="eval").body
        except (SyntaxError, ValueError):
            return tok

        class Substitute(ast.NodeTransformer):
            __slots__ = ("current",)

            def __init__(self, current: dict[str, tuple[str, ...]]) -> None:
                self.current = current

            def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
                self.generic_visit(node)
                if not (
                    isinstance(node.value, ast.Attribute)
                    and node.value.attr == "shape"
                    and isinstance(node.value.value, ast.Name)
                    and isinstance(node.slice, ast.Constant)
                    and isinstance(node.slice.value, int)
                ):
                    return node
                src = self.current.get(node.value.value.id)
                if not src or node.slice.value >= len(src):
                    return node
                return const_or_name(src[node.slice.value])

        tree = Substitute(self.current).visit(tree)
        ast.fix_missing_locations(tree)
        return ast.unparse(tree)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        """Resolve the shape reads of the function body."""
        node.body = self.visit_stmt_list(node.body)
        return node

    def visit_For(self, node: ast.For) -> ast.AST:
        """Resolve the shape reads of a for loop."""
        node.iter = self.visit(node.iter)
        node.body = self.visit_stmt_list(node.body)
        node.orelse = self.visit_stmt_list(node.orelse)
        return node

    def visit_If(self, node: ast.If) -> ast.AST:
        """Resolve the shape reads of an ``if``."""
        return self.visit_conditional(node)

    def visit_While(self, node: ast.While) -> ast.AST:
        """Resolve the shape reads of a while loop."""
        return self.visit_conditional(node)

    def visit_conditional(self, node: ast.If | ast.While) -> ast.AST:
        """Resolve the shape reads of a conditional's test and bodies."""
        node.test = self.visit(node.test)
        node.body = self.visit_stmt_list(node.body)
        node.orelse = self.visit_stmt_list(node.orelse)
        return node

    def visit_stmt_list(self, node: Sequence[ast.stmt]) -> list[ast.stmt]:
        """Resolve the shape reads of a statement list, tracking the shapes it rebinds."""
        out: list[ast.stmt] = []
        for stmt in node:
            new_stmt = self.visit(stmt)
            self.update_shape_for(stmt)
            if isinstance(new_stmt, list):
                out.extend(new_stmt)
            else:
                out.append(new_stmt)
        return out

    def update_shape_for(self, stmt: ast.stmt) -> None:
        """Update ``self.current`` for an Assign target: Name alias inherits; constructor calls take
        their shape; BinOp/UnaryOp/IfExp via :func:`iter_extent_of`; elementwise math Call propagates
        the first array operand's shape; otherwise leave the entry.
        """
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)):
            return
        target = stmt.targets[0].id
        rhs = stmt.value
        if (
            isinstance(rhs, ast.Call)
            and isinstance(rhs.func, ast.Name)
            and rhs.func.id == "__hpcagent_bench_zeros__"
            and self.update_marker_shape(target)
        ):
            return
        if isinstance(rhs, ast.Name):
            src = self.current.get(rhs.id)
            if src is not None:
                self.current[target] = src
            return
        if (
            isinstance(rhs, ast.Call)
            and isinstance(rhs.func, ast.Attribute)
            and is_numpy_module(rhs.func.value)
            and self.update_constructor_shape(target, rhs, rhs.func.attr)
        ):
            return
        # An all-size-1 result is a scalar, not a broadcast shape (see extent_is_scalar).
        if isinstance(rhs, (ast.BinOp, ast.UnaryOp, ast.IfExp, ast.Call)):
            ext = iter_extent_of(rhs, self.current)
            if ext is not None and not extent_is_scalar(ext):
                self.current[target] = tuple(ast.unparse(e) for e in ext)

    def update_marker_shape(self, target: str) -> bool:
        """Handle ``target = __hpcagent_bench_zeros__()`` markers against the reassign-shape FIFO or
        ``zeros_locals``, re-resolving ``arr.shape[i]`` tokens against ``self.current``.
        """
        if self._reassign_shapes.get(target):
            self.current[target] = self._reassign_shapes[target].pop(0)
            return True
        if target in self.zeros_locals:
            fresh = tuple(self.reresolve_token(t) for t in self.zeros_locals[target])
            self.current[target] = fresh
            self.zeros_locals[target] = fresh
            return True
        return False

    def update_constructor_shape(self, target: str, rhs: ast.Call, attr: str) -> bool:
        """``np.zeros((N, M))`` / ``np.zeros(x.shape)`` / ``np.empty_like(other)`` / ``np.linspace(a, b,
        n)``: the shape the constructor states. False when it states none this reads."""
        if attr in NP_ZEROS_ALIASES and rhs.args:
            if attr.endswith("_like") and isinstance(rhs.args[0], ast.Name):
                src = self.current.get(rhs.args[0].id)
                if src is not None:
                    self.current[target] = src
                return True
            shape_arg = rhs.args[0]
            if isinstance(shape_arg, (ast.Tuple, ast.List)):
                self.current[target] = tuple(resolve_shape_token(e, self.current) for e in shape_arg.elts)
                return True
            if (
                isinstance(shape_arg, ast.Attribute)
                and shape_arg.attr == "shape"
                and isinstance(shape_arg.value, ast.Name)
            ):
                src = self.current.get(shape_arg.value.id)
                if src is not None:
                    self.current[target] = tuple(src)
                return True
        if attr == "linspace" and len(rhs.args) >= 3:
            self.current[target] = (ast.unparse(rhs.args[2]),)
            return True
        return False

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        """Replace a constant-index ``.shape`` read of a known array with its symbol."""
        self.generic_visit(node)
        if not (
            isinstance(node.value, ast.Attribute)
            and node.value.attr == "shape"
            and isinstance(node.value.value, ast.Name)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, int)
        ):
            return node
        src = self.current.get(node.value.value.id)
        if not src or node.slice.value >= len(src):
            return node
        tok = src[node.slice.value]
        return const_or_name(tok)

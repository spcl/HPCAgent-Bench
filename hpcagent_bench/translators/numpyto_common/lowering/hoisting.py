# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Statement hoisting base plus method-call and computed-index hoisters."""

import ast

from hpcagent_bench.translators.numpyto_common.ast_build import name_, numpy_attribute, store_
from hpcagent_bench.translators.numpyto_common.emit_helpers.numpy_names import is_numpy_module
from hpcagent_bench.translators.numpyto_common.lowering.mathfuncs import METHOD_TO_NP

__all__ = ["ComputedIndexCallHoister", "MethodCallRewriter", "StmtHoister"]


class StmtHoister(ast.NodeTransformer):
    """Base for rewriters that lift a sub-expression into a fresh temp assignment emitted before
    the enclosing statement. A subclass calls :meth:`spill` to replace an inline expression
    with a fresh Name and stage ``<temp> = <expr>`` in :attr:`pre_stmts`; pre_stmts is
    saved/restored per statement so header temps flush before the compound statement and body
    temps before each body statement, at any nesting depth.
    """

    __slots__ = ("_hoist_ctr", "pre_stmts")

    def __init__(self) -> None:
        #: Temp assignments staged for the statement currently being flushed.
        self.pre_stmts: list[ast.stmt] = []
        #: Monotonic id for unique hoist-temp names across the whole body.
        self._hoist_ctr: list[int] = [0]

    def spill(self, expr: ast.expr, prefix: str) -> ast.Name:
        """Stage ``<prefix><n> = <expr>`` and return a Load Name for the temp."""
        self._hoist_ctr[0] += 1
        name = f"{prefix}{self._hoist_ctr[0]}"
        self.pre_stmts.append(ast.Assign(targets=[store_(name)], value=expr))
        return name_(name)

    def flush(self, node: ast.stmt) -> ast.AST | list[ast.stmt]:
        """Visit ``node`` and emit its hoisted statements before it."""
        saved = self.pre_stmts
        self.pre_stmts = []
        self.generic_visit(node)
        pre = self.pre_stmts
        self.pre_stmts = saved
        if not pre:
            return node
        for s in pre:
            ast.copy_location(s, node)
            ast.fix_missing_locations(s)
        return [*pre, node]

    def visit_Assign(self, node: ast.Assign) -> ast.AST | list[ast.stmt]:
        """Hoist out of an assignment."""
        return self.flush(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST | list[ast.stmt]:
        """Hoist out of an augmented assignment."""
        return self.flush(node)

    def visit_Expr(self, node: ast.Expr) -> ast.AST | list[ast.stmt]:
        """Hoist out of an expression statement."""
        return self.flush(node)

    def visit_Return(self, node: ast.Return) -> ast.AST | list[ast.stmt]:
        """Hoist out of a return."""
        return self.flush(node)

    def visit_If(self, node: ast.If) -> ast.AST | list[ast.stmt]:
        """Hoist out of an ``if``."""
        return self.flush(node)

    def visit_While(self, node: ast.While) -> ast.AST | list[ast.stmt]:
        """Hoist out of a while loop."""
        return self.flush(node)

    def visit_For(self, node: ast.For) -> ast.AST | list[ast.stmt]:
        """Hoist out of a for loop."""
        return self.flush(node)


class MethodCallRewriter(StmtHoister):
    """Translate ``a.copy()``, ``A.max()`` etc. into ``np.`` counterparts. Fires when the receiver
    is a bare Name or Subscript of one (never a module-like identifier); a Call receiver is
    hoisted to a temp first (:class:`StmtHoister`).
    """

    __slots__ = ()

    MODULE_NAMES = frozenset({"np", "numpy", "math", "scipy"})

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """Rewrite an array method call as its NumPy function."""
        self.generic_visit(node)
        func = node.func
        # ``a.ravel()`` / ``a.flatten()`` -> ``np.reshape(a, (-1,))``: a 1-D view /
        # copy the reshape expander already lowers (``.ravel() @ .ravel()`` is the
        # flattened-dot idiom in the CG kernels).
        if (
            isinstance(func, ast.Attribute)
            and func.attr in ("ravel", "flatten")
            and not node.args
            and isinstance(func.value, ast.Name)
            and func.value.id not in self.MODULE_NAMES
        ):
            return ast.Call(
                func=numpy_attribute("reshape"),
                args=[func.value, ast.Tuple(elts=[ast.Constant(value=-1)], ctx=ast.Load())],
                keywords=[],
            )
        if not (isinstance(func, ast.Attribute) and func.attr in METHOD_TO_NP):
            return node
        recv = func.value
        # Receiver may be a bare Name or a Subscript of one (``grid[0].copy()``); a module
        # identifier is never a receiver.
        if isinstance(recv, ast.Call):
            # Materialise a Call receiver into a temp before this statement; expanders/backends only
            # accept a Name or Subscript receiver.
            recv = self.spill(recv, "__mc")
        elif not (
            (isinstance(recv, ast.Name) and recv.id not in self.MODULE_NAMES)
            or (
                isinstance(recv, ast.Subscript)
                and isinstance(recv.value, ast.Name)
                and recv.value.id not in self.MODULE_NAMES
            )
        ):
            return node
        return ast.Call(
            func=numpy_attribute(METHOD_TO_NP[func.attr]),
            args=[recv, *list(node.args)],
            keywords=node.keywords,
        )


class ComputedIndexCallHoister(StmtHoister):
    """Hoist a Call used as a subscript index into a fresh temp assignment before the statement.

    Any Call index is spilled except scalar builtins the emitters render inline as index
    expressions (``int``/``abs``/``min``/``max``/``len``/``round``). For ``argmax``/``argmin``
    over a non-Name operand (slice or nested Call), the operand is materialised into its own
    temp Name first, since their expander requires a Name operand.
    """

    __slots__ = ()

    #: Scalar builtins each backend renders inline in index position -- left in
    #: place so a plain ``hist[int(x)]`` does not gain a needless spill temp.
    INLINE_INDEX_BUILTINS = frozenset({"int", "abs", "min", "max", "len", "round"})

    #: ``np`` arg-reductions whose expander needs a bare-Name operand (the
    #: LibNode call-hoister leaves their non-Name first arg unmaterialised).
    ARG_REDUCTIONS = frozenset({"argmax", "argmin"})

    def should_hoist(self, e: ast.expr) -> bool:
        """Whether an index expression is a call to hoist."""
        if not isinstance(e, ast.Call):
            return False
        f = e.func
        return not (isinstance(f, ast.Name) and f.id in self.INLINE_INDEX_BUILTINS)

    def is_arg_reduction(self, call: ast.Call) -> bool:
        """Whether ``call`` is a NumPy arg-reduction."""
        f = call.func
        return isinstance(f, ast.Attribute) and f.attr in self.ARG_REDUCTIONS and is_numpy_module(f.value)

    def hoist_index(self, e: ast.Call) -> ast.Name:
        """Spill index Call ``e`` to a fresh Name. For an argmax / argmin over a
        non-Name operand, materialise that operand into its own temp Name first so
        the reduction expander (which needs a Name operand) can lower it."""
        if self.is_arg_reduction(e) and e.args and not isinstance(e.args[0], ast.Name):
            e.args[0] = self.spill(e.args[0], "__ixa")
        return self.spill(e, "__ix")

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        """Hoist the call indices of a subscript into temporaries."""
        self.generic_visit(node)
        sl = node.slice
        is_tuple = isinstance(sl, ast.Tuple)
        elts = list(sl.elts) if isinstance(sl, ast.Tuple) else [sl]
        new_elts = [self.hoist_index(e) if isinstance(e, ast.Call) and self.should_hoist(e) else e for e in elts]
        if new_elts != elts:
            node.slice = ast.Tuple(elts=new_elts, ctx=ast.Load()) if is_tuple else new_elts[0]
        return node

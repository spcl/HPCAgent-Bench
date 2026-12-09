# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Resolve ``.shape`` reads to symbolic extents; scalar/float analysis and scalar-alias copies."""

import ast
import copy
from collections.abc import Sequence

from hpcagent_bench.translators.numpyto_c.dace.extents import fold_expr
from hpcagent_bench.translators.numpyto_c.dace.rewrites import is_symbol_expr
from hpcagent_bench.translators.numpyto_c.dace.symbols import slice_extent
from hpcagent_bench.translators.numpyto_c.dace.views import ELEMENTWISE_CALLS, inserts_axis
from hpcagent_bench.translators.numpyto_common.ast_build import (
    SubstituteLoads,
    const_float,
    walk_nodes,
)
from hpcagent_bench.translators.numpyto_common.emit_helpers.numpy_names import is_numpy_module, numpy_submodule_attr
from hpcagent_bench.translators.numpyto_common.frontend import fold_shape_expr
from hpcagent_bench.translators.numpyto_common.statement_desugar import (
    is_scalar_literal,
)

__all__ = [
    "ALLOC_FUNCS",
    "FLOAT_CALLS",
    "INT_CALLS",
    "SCALAR_BUILTINS_",
    "BroadcastScalarWhere",
    "CopyScalarAlias",
    "ResolveShapeReads",
    "float_names",
    "is_float_expr",
    "widen_int_seeds",
]


class ResolveShapeReads(ast.NodeTransformer):
    """Rewrite every ``<name>.shape[k]`` to the symbolic extent in effect at that point.

    DaCe has no runtime ``.shape``: an array's extents ARE symbols, so a shape read has to be
    resolved before the frontend sees it. ``ShapeToSymbol`` did this for the declared arguments
    only, and a read on a TRANSIENT survived -- ``(h.shape[3] + 2 - kw) // 1 + 1``. That is not
    merely unresolved: it makes the enclosing size expression non-symbolic, and because
    :func:`plan_size_promotion` is all-or-nothing, ONE such read stops every size scalar in the
    kernel from becoming a symbol. The whole conv family refuses on that.

    The table is flow-sensitive -- ``h`` is rebound per layer and its extents change with it -- so
    the target's shape is learned only AFTER its right-hand side is rewritten, and statements are
    visited in order.

    Inference is deliberately conservative: an extent guessed wrong is a miscompile, not a refusal.
    Only an alias, an allocation, a reshape, a transpose, a rank-2 matmul (exact, not a guess) and a
    broadcast whose every operand is known are inferred; ONE unknown operand poisons the whole
    expression, leaving the name unknown and its ``.shape`` read intact. Taking the known side of an
    elementwise pair -- what this did before -- is what miscompiled ``flat @ clusters - bn_mean``:
    the rank-2 matmul is unknown, so the result adopted ``bn_mean``'s RANK-1 shape and axis 1's
    extent was read as axis 0's.
    """

    __slots__ = ("alias_seen", "aliases", "shape_tuples", "shapes")

    def __init__(self, shapes: dict[str, list[str]]) -> None:
        self.shapes: dict[str, list[str]] = {k: [fold_shape_expr(t) for t in v] for k, v in shapes.items()}
        self.aliases: dict[str, ast.expr] = {}
        self.alias_seen: set[str] = set()
        #: ``shp = x.shape`` bindings, spelled where they are read: dace holds no tuple in a name.
        self.shape_tuples: dict[str, ast.Tuple] = {}

    def canon(self, token: str) -> str:
        """An extent token with its size-scalar aliases substituted away, then folded -- resnet's
        residual reaches one extent as both ``__inl12_oh`` and ``__inl3_oh``."""
        if not self.aliases:
            return fold_shape_expr(token)
        try:
            tree = ast.parse(token, mode="eval")
        except SyntaxError:
            return token
        return fold_shape_expr(ast.unparse(SubstituteLoads(self.aliases).visit(tree).body))

    def note_alias(self, name: str, value: ast.expr) -> None:
        """Record ``name = <integer expression>`` so :meth:`canon` can substitute it away."""
        rank0 = {nm for nm, shape in self.shapes.items() if shape == []}
        reads_self = any(isinstance(n, ast.Name) and n.id == name for n in walk_nodes(value))
        # A rebind and a self-update (``n = n + 1``, once per loop trip) are both dropped: an alias
        # standing for the wrong trip would equate two extents that differ.
        if name in self.alias_seen or reads_self or not is_symbol_expr(value, rank0 | set(self.aliases)):
            self.aliases.pop(name, None)
            self.alias_seen.add(name)
            return
        self.alias_seen.add(name)
        # Folded on the way in: without it alias N carries alias N-1's whole expansion, so the AST
        # deepens once per layer and resnet101's 101 layers overflow the deepcopy in SubstituteLoads.
        self.aliases[name] = fold_expr(SubstituteLoads(self.aliases).visit(copy.deepcopy(value)))

    def cumulative_axis(self, node: ast.Call) -> tuple[ast.expr, int] | None:
        """``(operand, axis)`` of an ``np.cumsum``/``np.cumprod`` written with a literal axis, else
        ``None``. A ``dtype=``/``out=`` spelling is left alone: the rewrite below moves the axis, and
        carrying the rest of the call across it would be a guess about what they mean here."""
        if len(node.args) == 2 and not node.keywords:
            axis = node.args[1]
        elif len(node.args) == 1 and len(node.keywords) == 1 and node.keywords[0].arg == "axis":
            axis = node.keywords[0].value
        else:
            return None
        if not (isinstance(axis, ast.Constant) and isinstance(axis.value, int)):
            return None
        return node.args[0], axis.value

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """``np.swapaxes(x, i, j)`` -> ``np.transpose(x, perm)``, and an INNER-axis cumulative scan
        -> the same scan on the last axis between two transposes. Both need the operand RANK, and
        this table is the emitter's only flow-SENSITIVE one -- netvlad rebinds a name across ranks."""
        self.generic_visit(node)
        # ``x.reshape((shp,))`` whose ``shp`` was just spelled as its tuple: the tuple IS the shape.
        if isinstance(node.func, ast.Attribute) and node.func.attr == "reshape" and len(node.args) == 1:
            arg = node.args[0]
            if isinstance(arg, ast.Tuple) and len(arg.elts) == 1 and isinstance(arg.elts[0], ast.Tuple):
                node.args = [arg.elts[0]]
        if not (isinstance(node.func, ast.Attribute) and is_numpy_module(node.func.value)):
            return node
        if node.func.attr == "swapaxes" and len(node.args) == 3 and not node.keywords:
            shape = self.infer(node.args[0])
            axes = [a.value for a in node.args[1:] if isinstance(a, ast.Constant) and isinstance(a.value, int)]
            if not shape or len(axes) != 2:
                return node
            perm = list(range(len(shape)))
            i, j = axes[0] % len(shape), axes[1] % len(shape)
            perm[i], perm[j] = perm[j], perm[i]
            order = ", ".join(str(p) for p in perm)
            return ast.copy_location(
                ast.parse(f"np.transpose({ast.unparse(node.args[0])}, ({order}))", mode="eval").body, node
            )
        # dace lowers a prefix scan along the LAST axis only -- an inner axis is a strided chain per
        # outer index, which its Scan libnode's single ``stride`` cannot express. The scan axis is
        # swapped to the end, scanned there, and swapped back; the permutation is its own inverse,
        # so one order string spells both transposes.
        if node.func.attr in ("cumsum", "cumprod"):
            spec = self.cumulative_axis(node)
            shape = self.infer(spec[0]) if spec else None
            if spec is None or not shape or len(shape) < 2:
                return node
            operand, axis = spec
            rank = len(shape)
            axis %= rank
            if axis == rank - 1:
                return node
            perm = list(range(rank))
            perm[axis], perm[rank - 1] = perm[rank - 1], perm[axis]
            order = ", ".join(str(p) for p in perm)
            scan = f"np.{node.func.attr}(np.transpose({ast.unparse(operand)}, ({order})), axis={rank - 1})"
            return ast.copy_location(ast.parse(f"np.transpose({scan}, ({order}))", mode="eval").body, node)
        return node

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        """Replace a ``.shape[k]`` read with the extent in effect."""
        if isinstance(node.value, ast.Attribute) and node.value.attr == "shape":
            # ``x.shape[k]`` is resolved below as one extent; the bare ``x.shape`` inside it is not visited.
            node.value.value = self.visit(node.value.value)
            node.slice = self.visit(node.slice)
        else:
            self.generic_visit(node)
        value = node.value
        if isinstance(value, ast.Tuple) and isinstance(node.slice, (ast.Constant, ast.UnaryOp)):
            index = ast.literal_eval(node.slice) if isinstance(node.slice, ast.UnaryOp) else node.slice.value
            if isinstance(index, int) and -len(value.elts) <= index < len(value.elts):
                return ast.copy_location(copy.deepcopy(value.elts[index]), node)
        # Inferred, not looked up by name: densenet reads a dimension off a SLICE (y[:, 0:64]).
        if (
            isinstance(value, ast.Attribute)
            and value.attr == "shape"
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, int)
        ):
            tokens = self.infer(value.value)
            if tokens is not None and 0 <= node.slice.value < len(tokens):
                token = fold_shape_expr(tokens[node.slice.value])
                return ast.copy_location(ast.parse(token, mode="eval").body, node)
        return node

    def generic_visit(self, node: ast.AST) -> ast.AST:
        """Keep a known array's own extents in ``np.empty(x.shape)``; visit other nodes as usual."""
        # ``np.empty(x.shape, ...)`` of an array dace knows takes the descriptor's own extents: spelled by inference,
        # they can differ in form from what dace derives for x's other readers (cp2k_grid_integrate's ``2 * s + 1``
        # against its arange's ``(s + 1) - (-s)``), and the broadcasts against those readers stop matching.
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and is_numpy_module(node.func.value)
            and node.func.attr in ("empty", "zeros", "ones", "full")
            and node.args
            and isinstance(node.args[0], ast.Attribute)
            and node.args[0].attr == "shape"
            and isinstance(node.args[0].value, ast.Name)
        ):
            node.args[1:] = [self.visit(arg) for arg in node.args[1:]]
            node.keywords = [self.visit(keyword) for keyword in node.keywords]
            return node
        return super().generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
        """A whole ``x.shape`` read is the tuple of ``x``'s extents (dace has no runtime ``.shape`` value)."""
        self.generic_visit(node)
        if node.attr != "shape" or not isinstance(node.ctx, ast.Load):
            return node
        tokens = self.infer(node.value)
        if not tokens:
            return node
        spelled = ", ".join(fold_shape_expr(t) for t in tokens) + ("," if len(tokens) == 1 else "")
        return ast.copy_location(ast.parse(f"({spelled})", mode="eval").body, node)

    def visit_Name(self, node: ast.Name) -> ast.expr:
        """Replace a read of a shape-tuple name with its extents."""
        spelled = self.shape_tuples.get(node.id) if isinstance(node.ctx, ast.Load) else None
        return node if spelled is None else ast.copy_location(copy.deepcopy(spelled), node)

    def visit_Assign(self, node: ast.Assign) -> ast.Assign | None:
        """Resolve the value's shape reads, then record the shape the assignment binds."""
        reads_shape = isinstance(node.value, ast.Attribute) and node.value.attr == "shape"
        for target in node.targets:
            if isinstance(target, ast.Name):
                self.shape_tuples.pop(target.id, None)
        node.value = self.visit(node.value)  # resolve reads against the shapes in effect BEFORE this
        if (
            reads_shape
            and isinstance(node.value, ast.Tuple)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            self.shape_tuples[node.targets[0].id] = node.value
            return None
        inferred = self.infer(node.value)
        eig = self.eigh_shapes(node.value) or self.ix_shapes(node.value)
        for target in node.targets:
            # ``w, U = np.linalg.eigh(A)``: the eigenvalues ``(n,)`` and the eigenvectors ``(n, n)``.
            if eig is not None and isinstance(target, ast.Tuple):
                for element, shape in zip(target.elts, eig, strict=False):
                    if isinstance(element, ast.Name):
                        self.shapes[element.id] = shape
                continue
            if eig is not None and isinstance(target, ast.Name):
                inferred = eig[0]
            if isinstance(target, ast.Name):
                if inferred is not None:
                    self.shapes[target.id] = [fold_shape_expr(t) for t in inferred]
                elif not self.accumulates(target.id, node.value):
                    self.shapes.pop(target.id, None)  # rebound to something unknown: forget the old
                if not inferred:  # rank 0 or unknown: the only forms that can be a size alias
                    self.note_alias(target.id, node.value)
        return node

    def visit_For(self, node: ast.For) -> ast.stmt:
        """A ``range`` loop target is a rank-0 integer: lstm indexes ``w_hh[l - 1]`` with one."""
        if (
            isinstance(node.target, ast.Name)
            and isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Name)
            and node.iter.func.id == "range"
        ):
            self.shapes[node.target.id] = []
        self.generic_visit(node)
        return node

    def accumulates(self, name: str, value: ast.expr) -> bool:
        """True iff ``value`` is an elementwise UPDATE of ``name`` -- ``out = np.maximum(out, ...)``,
        alexnet's max-pool workspace. Not a guess: one transient keeps one descriptor, so a write
        back into it has the shape dace already has. ``@`` is excluded -- it changes the extents."""
        if name not in self.shapes:
            return False
        if isinstance(value, ast.BinOp) and isinstance(value.op, ast.MatMult):
            return False
        elementwise = isinstance(value, (ast.BinOp, ast.UnaryOp)) or (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr in ELEMENTWISE_CALLS
        )
        return elementwise and any(
            isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load) for n in walk_nodes(value)
        )

    def tuple_tokens(self, node: ast.expr) -> list[str] | None:
        """The extent tokens of a shape ARGUMENT, or None when its RANK is not established.

        A tuple spells its own extents. A ``.shape`` read carries the array's WHOLE rank:
        ``N = np.zeros(C.shape)`` reading as the rank-1 ``['C.shape']`` is what rewrote
        ``N.shape[0]`` to a bare ``C.shape`` -- a tuple where mandelbrot's loop wanted an extent --
        while ``N.shape[1]`` fell out of range and survived, so one nest disagreed with itself.
        Anything else is one extent only if it is PROVABLY rank 0; an expression whose rank is
        unknown refuses rather than donating a rank of 1.
        """
        if isinstance(node, ast.Tuple):
            return [ast.unparse(e) for e in node.elts] if node.elts else None
        if isinstance(node, ast.Attribute) and node.attr == "shape" and isinstance(node.value, ast.Name):
            tokens = self.shapes.get(node.value.id)
            return list(tokens) if tokens else None
        return [ast.unparse(node)] if self.infer(node) == [] else None

    def ix_shapes(self, node: ast.expr) -> list[list[str]] | None:
        """``np.ix_(a, b, ...)``'s open grids: the k-th is ``a_k``'s extent on axis k and 1 elsewhere."""
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "ix_"):
            return None
        if not is_numpy_module(node.func.value) or not node.args:
            return None
        extents = [extent for extent in (self.infer(a) for a in node.args) if extent is not None and len(extent) == 1]
        if len(extents) != len(node.args):
            return None
        rank = len(extents)
        return [["1"] * k + extent + ["1"] * (rank - k - 1) for k, extent in enumerate(extents)]

    def eigh_shapes(self, node: ast.expr) -> list[list[str]] | None:
        """``[w, U]`` extents of an ``np.linalg.eigh`` / ``eigvalsh`` call over a known square operand."""
        if not isinstance(node, ast.Call) or numpy_submodule_attr(node, "linalg") not in ("eigh", "eigvalsh"):
            return None
        if not node.args:
            return None
        operand = self.infer(node.args[0])
        if operand is not None and len(operand) == 2:
            n = operand[0]
        elif isinstance(node.args[0], ast.Name):
            n = f"{node.args[0].id}.shape[0]"  # square, whatever its extent
        else:
            return None
        return [[n], [n, n]]

    def infer(self, node: ast.expr) -> list[str] | None:
        """The symbolic shape of an expression, or None if it cannot be inferred."""
        if is_scalar_literal(node):
            return []  # rank 0: a literal broadcasts against anything and decides no extent
        if isinstance(node, ast.Name):
            return self.shapes.get(node.id)
        if isinstance(node, ast.UnaryOp):
            return self.infer(node.operand)
        if isinstance(node, ast.Compare):
            return self.broadcast([node.left, *node.comparators])
        if isinstance(node, ast.BinOp):
            return self.matmul(node) if isinstance(node.op, ast.MatMult) else self.broadcast([node.left, node.right])
        if isinstance(node, ast.Attribute) and node.attr == "T":
            base = self.infer(node.value)
            return None if base is None else list(reversed(base))
        if isinstance(node, ast.Subscript):
            return self.sliced(node)
        if not isinstance(node, ast.Call):
            return None
        if isinstance(node.func, ast.Name):
            # A scalar builtin over rank-0 arguments is rank 0 (``lamax = int(la_max[task])``);
            # leaving it rankless would poison every extent downstream of it.
            if node.func.id not in SCALAR_BUILTINS_ or not all(self.infer(a) == [] for a in node.args):
                return None
            return []
        if not isinstance(node.func, ast.Attribute):
            return None
        if numpy_submodule_attr(node, "linalg") in ("inv", "cholesky") and node.args:
            return self.infer(node.args[0])
        if is_numpy_module(node.func.value) and node.func.attr == "eye" and len(node.args) == 1:
            return [ast.unparse(node.args[0])] * 2
        if is_numpy_module(node.func.value) and node.func.attr == "tensordot":
            return self.tensordotted(node)
        if is_numpy_module(node.func.value) and node.func.attr == "moveaxis":
            return self.movedaxis(node.args)
        # ``x.reshape(shape)``: the method form of ``np.reshape(x, shape)``.
        if node.func.attr == "reshape" and node.args and not is_numpy_module(node.func.value):
            shape = node.args[0] if len(node.args) == 1 else ast.Tuple(elts=list(node.args), ctx=ast.Load())
            return self.reshaped(node.func.value, shape)
        return self.method_call(node.func.attr, node.args)

    def method_call(self, name: str, args: Sequence[ast.expr]) -> list[str] | None:
        """Extents of an ``np.<name>(*args)`` / ``x.<name>(*args)`` call."""
        if name in ALLOC_FUNCS and args:
            return self.tuple_tokens(args[0])
        if name == "reshape" and len(args) > 1:
            return self.reshaped(args[0], args[1])
        if name == "transpose" and args:
            return self.transposed(args)
        if name in ELEMENTWISE_CALLS:
            return self.broadcast(args)
        if name == "dot" and len(args) == 2:
            return self.dotted(args)
        if name == "arange":
            return self.aranged(args)
        return None

    def reshaped(self, source: ast.expr, shape: ast.expr) -> list[str] | None:
        """``np.reshape(source, shape)``'s extents, numpy's ``-1`` spelled out: the source's size over the
        product of the other dims, literal or symbolic. Taken verbatim, ``np.reshape(x3, (b, c, -1))``
        made ``x4.shape[2]`` the extent ``-1``, and the softmax reductions over it looped ``range(-1)``.
        A ``-1`` over an unsized source, or more than one, is declined."""
        tokens = self.tuple_tokens(shape)
        if tokens is None:
            return None
        inferred = [i for i, token in enumerate(tokens) if token == "-1"]
        if not inferred:
            return tokens
        size = self.infer(source)
        if len(inferred) > 1 or not size:
            return None
        others = [f"({token})" for i, token in enumerate(tokens) if i != inferred[0]]
        product = " * ".join(f"({token})" for token in size)
        tokens[inferred[0]] = f"({product}) // ({' * '.join(others)})" if others else product
        return tokens

    def aranged(self, args: Sequence[ast.expr]) -> list[str] | None:
        """``np.arange`` is rank 1 and its extent is EXACT: the stop for one argument, the span for
        two. A step makes it a ceiling division this declines to spell rather than guess.

        Without this an index grid poisons every expression it reaches. cp2k_grid_integrate builds
        its degree masks as ``np.arange(nlp)[:, None, None]``; the ``arange`` was rankless, so the
        whole ``(zi <= si) & (yi + xi <= lp - si)`` condition was, and the fill that
        :class:`BroadcastScalarWhere` exists to apply never fired.
        """
        if len(args) == 1:
            return [ast.unparse(args[0])]
        if len(args) == 2:
            return [f"({ast.unparse(args[1])}) - ({ast.unparse(args[0])})"]
        return None

    def dotted(self, args: Sequence[ast.expr]) -> list[str] | None:
        """``np.dot`` of two rank-1 operands is rank 0 -- numpy's inner product.

        Every other rank combination is declined rather than guessed: rank-2 ``dot`` is a matmul and
        a rank-0 operand is a broadcast, and an invented rank is a miscompile. Rank 0 is what
        :class:`CopyScalarAlias` needs to see: minife's ``rtrans = float(np.dot(r, r))`` left the
        name rankless, so ``oldrtrans = rtrans`` was not recognised as a scalar alias, dace issue
        05 aliased the container, and ``beta = rtrans / oldrtrans`` was 1.0 on every CG trip.
        """
        ranks = [self.infer(a) for a in args]
        return [] if all(r is not None and len(r) == 1 for r in ranks) else None

    def sliced(self, node: ast.Subscript) -> list[str] | None:
        """A subscript's extents by numpy's rank rules: a slice KEEPS an axis, an integer index
        DROPS it, ``None`` INSERTS a length-1 one. Any other form is declined -- an invented extent
        is a miscompile, not a refusal."""
        base = self.infer(node.value)
        if base is None:
            return None
        elements = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        # Every axis indexed by an integer array: numpy's advanced indexing, the indices' broadcast shape.
        if len(elements) == len(base) and all(isinstance(e, ast.Name) and self.shapes.get(e.id) for e in elements):
            return self.broadcast(elements)
        ellipses = [i for i, e in enumerate(elements) if isinstance(e, ast.Constant) and e.value is Ellipsis]
        if len(ellipses) > 1:
            return None
        if ellipses:
            # ``...`` stands for every axis the other elements do not index, each kept whole.
            covered = sum(0 if inserts_axis(e) else 1 for i, e in enumerate(elements) if i != ellipses[0])
            fill = [ast.Slice(lower=None, upper=None, step=None) for unused_axis in range(len(base) - covered)]
            elements = elements[: ellipses[0]] + fill + elements[ellipses[0] + 1 :]
        if sum(0 if inserts_axis(e) else 1 for e in elements) > len(base):
            return None
        rank0 = {name for name, shape in self.shapes.items() if shape == []}
        tokens: list[str] = []
        axis = 0
        for element in elements:
            if inserts_axis(element):
                tokens.append("1")
                continue
            extent = base[axis]
            axis += 1
            if isinstance(element, ast.Slice):
                span = self.span(extent, element)
                if span is None:
                    return None
                tokens.append(span)
            elif not is_symbol_expr(element, rank0):
                return None  # a mask, an index array or an ellipsis: not this one's rank to guess
        return tokens + base[axis:]

    def span(self, extent: str, element: ast.expr) -> str | None:
        """The extent one slice leaves behind, or None when the form is not one this can spell."""
        if not isinstance(element, ast.Slice) or element.step is not None:
            return None  # a strided slice's length is a ceiling division, not a difference
        rank0 = {name for name, shape in self.shapes.items() if shape == []}
        bounds = [b for b in (element.lower, element.upper) if b is not None]
        if any(not is_symbol_expr(b, rank0) for b in bounds):
            return None
        return slice_extent(extent, element)

    def tensordotted(self, node: ast.Call) -> list[str] | None:
        """``np.tensordot(a, b, axes=([i...], [j...]))``: ``a``'s free axes, then ``b``'s, both in order."""
        if len(node.args) != 2:
            return None
        axes = node.args[2] if len(node.args) > 2 else next((k.value for k in node.keywords if k.arg == "axes"), None)
        left, right = self.infer(node.args[0]), self.infer(node.args[1])
        if left is None or right is None or not isinstance(axes, (ast.Tuple, ast.List)) or len(axes.elts) != 2:
            return None
        picked = []
        for side, rank in zip(axes.elts, (len(left), len(right)), strict=True):
            items = side.elts if isinstance(side, (ast.Tuple, ast.List)) else [side]
            axes_of = [a.value for a in items if isinstance(a, ast.Constant) and isinstance(a.value, int)]
            if len(axes_of) != len(items):
                return None
            picked.append({axis % rank for axis in axes_of})
        return [t for i, t in enumerate(left) if i not in picked[0]] + [
            t for i, t in enumerate(right) if i not in picked[1]
        ]

    def movedaxis(self, args: Sequence[ast.expr]) -> list[str] | None:
        """``np.moveaxis(x, source, destination)`` with one integer axis each."""
        if len(args) != 3:
            return None
        base = self.infer(args[0])
        source, destination = args[1], args[2]
        if base is None or not (isinstance(source, ast.Constant) and isinstance(destination, ast.Constant)):
            return None
        if not (isinstance(source.value, int) and isinstance(destination.value, int)):
            return None
        order = list(range(len(base)))
        order.insert(destination.value % len(base), order.pop(source.value % len(base)))
        return [base[axis] for axis in order]

    def transposed(self, args: Sequence[ast.expr]) -> list[str] | None:
        """The shape of a transpose of the first argument."""
        base = self.infer(args[0])
        if base is None:
            return None
        if len(args) == 1:
            return list(reversed(base))
        order = args[1].elts if isinstance(args[1], ast.Tuple) else []
        axes = [a.value for a in order if isinstance(a, ast.Constant) and isinstance(a.value, int)]
        if len(axes) != len(base) or sorted(axes) != list(range(len(base))):
            return None
        return [base[axis] for axis in axes]

    def matmul(self, node: ast.BinOp) -> list[str] | None:
        """``[m, k] @ [k, n]`` is exact; any other rank pair stays unknown."""
        left, right = self.infer(node.left), self.infer(node.right)
        if left is None or right is None or len(left) != 2 or len(right) != 2:
            return None
        return [left[0], right[1]]

    def broadcast(self, operands: Sequence[ast.expr]) -> list[str] | None:
        """The broadcast shape of an elementwise operand list, or None when it is not certain.

        Numpy's own rule, applied exactly: align right, and each axis takes whichever operand
        carries a non-1 extent there. Two operands disagreeing on a non-1 axis is refused -- numpy
        raises on it too, so there is no answer to give. One unknown operand poisons the result:
        taking the known side instead would adopt its RANK, and a rank-1 shape read as a rank-2
        value's is a miscompile rather than a refusal.

        Reading the widest operand alone -- what this did before -- is not the same thing and cost
        cp2k_grid_integrate its rank: ``zi <= si`` pairs a ``[nlp, 1, 1]`` grid with a
        ``[nlp, 1, 1, 1]`` one, so axis 1's extent lives only on the SHORTER side and the whole
        condition came back unknown.
        """
        shapes: list[list[str]] = []
        for operand in operands:
            shape = self.infer(operand)
            if shape is None:
                return None
            shapes.append(shape)
        longest = max(shapes, key=len) if shapes else []
        result: list[str] = list(longest)
        for shape in shapes:
            offset = len(result) - len(shape)
            for axis, extent in enumerate(shape):
                standing = result[offset + axis]
                if standing == "1":
                    result[offset + axis] = extent
                # Canonically: an extent reached two ways is spelled two ways.
                elif extent != "1" and self.canon(extent) != self.canon(standing):
                    return None
        return result


ALLOC_FUNCS = frozenset({"zeros", "empty", "ones", "full"})


class BroadcastScalarWhere(ResolveShapeReads):
    """Fill a scalar branch of ``np.where`` to the condition's shape where the branches under-size it.

    DaCe sizes a ``where`` from its BRANCHES only. Two scalar branches leave the result shapeless and
    it refuses outright ("Both x and y cannot be scalars in numpy.where"); one scalar branch beside a
    NARROWER array branch is worse, because it answers -- with a result a rank short of numpy's, and
    the refusal lands later, on whatever reads the missing axis. Filling the scalar branch to the
    condition's own extents keeps numpy's answer exactly: numpy broadcasts all three operands, and
    the fill contributes the extents the condition already had.

    Inference is the base class's, which poisons on an unknown operand: ``x @ w + bias`` taking
    ``bias``'s rank-1 shape is a miscompile for a fill and for a ``.shape`` read alike.

    A float literal fills in ``float_dtype`` when given: an opmath kernel computes in the precision
    global, and numpy's dtype-less ``np.full(shape, -1.0)`` is float64, which no helper declared in
    that precision binds (conv2d_gelu_gap's ``_adaptive_avg_pool2d``).
    """

    __slots__ = ("float_dtype",)

    def __init__(self, shapes: dict[str, list[str]], float_dtype: str | None = None) -> None:
        super().__init__(shapes)
        self.float_dtype = float_dtype

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """Broadcast a scalar ``np.where`` branch to the condition's shape."""
        self.generic_visit(node)  # innermost first: a nested where is filled before it is measured
        if not (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "where"
            and is_numpy_module(node.func.value)
            and len(node.args) == 3
            and not node.keywords
        ):
            return node
        # A scalar PARAMETER (match_score in needleman_wunsch) is rank 0 exactly like a literal --
        # infer() already resolves it via value_shapes -- but is_scalar_literal alone missed it,
        # so a where(cond, scalar_param, scalar_param) passed through unfilled and dace refused.
        scalars = [k for k in (1, 2) if is_scalar_literal(node.args[k]) or self.infer(node.args[k]) == []]
        if not scalars:
            return node
        shape = self.infer(node.args[0])
        if not shape:
            return node  # unknown, or a scalar condition: an invented extent would be a miscompile
        if len(scalars) == 1:
            # One array branch: dace sizes the result from it alone, so a WIDER condition comes out
            # a rank short of what numpy gives. cp2k_grid_integrate's
            # ``np.where(<4-D mask>, cxyz[:nlp, :nlp, :nlp], 0.0)`` became rank 3, and the
            # ``np.tensordot(gated, ..., axes=([3], [2]))`` that reads it said only "Axes for left
            # tensor are out-of-bounds" -- the rank was already lost two statements earlier. Filled
            # only where the condition is WIDER: at equal rank the branches already carry it, and
            # materialising a fill there costs a temp the size of the result for nothing.
            other = self.infer(node.args[3 - scalars[0]])
            if not other or len(shape) <= len(other):
                return node
        extents = ", ".join(shape) + ("," if len(shape) == 1 else "")
        fill = scalars[0]
        value = node.args[fill]
        dtype = f", dtype={self.float_dtype}" if self.float_dtype and const_float(value) is not None else ""
        node.args[fill] = ast.parse(f"np.full(({extents}), {ast.unparse(value)}{dtype})", mode="eval").body
        return ast.fix_missing_locations(node)


#: Bare-name calls whose result is rank 0 when every argument is, and whose kind is decided.
SCALAR_BUILTINS_ = frozenset({"int", "float", "abs", "min", "max", "round"})
FLOAT_CALLS = frozenset(
    {
        "float",
        "float32",
        "float64",
        "exp",
        "log",
        "log2",
        "log10",
        "sqrt",
        "sin",
        "cos",
        "tan",
        "tanh",
        "arctan2",
        "atan2",
        "fabs",
        "hypot",
        "erf",
        "mean",
        "std",
        "var",
        "linalg",
    }
)
INT_CALLS = frozenset({"int", "int32", "int64", "len", "argmax", "argmin", "floor_divide"})


def is_float_expr(node: ast.expr, floats: set[str]) -> bool:
    """Conservative: True only where the value is CERTAINLY floating point (or complex).

    One-directional on purpose. Both consumers fall back to the integer spelling when this says no,
    and an integer spelling is right for a float too (``x + 0`` keeps float64) while the reverse
    would widen an index scalar.
    """
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (float, complex))
    if isinstance(node, ast.Name):
        return node.id in floats
    if isinstance(node, ast.UnaryOp):
        return is_float_expr(node.operand, floats)
    if isinstance(node, ast.BinOp):
        return isinstance(node.op, ast.Div) or is_float_expr(node.left, floats) or is_float_expr(node.right, floats)
    if isinstance(node, ast.Subscript):
        return is_float_expr(node.value, floats)
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute):
            name = node.func.attr
        elif isinstance(node.func, ast.Name):
            name = node.func.id
        else:
            name = ""
        if name in INT_CALLS:
            return False
        return name in FLOAT_CALLS or any(is_float_expr(a, floats) for a in node.args)
    return False


def float_names(fn_ast: ast.FunctionDef, declared: set[str]) -> set[str]:
    """Every name that certainly holds a floating-point value, to a least fixed point."""
    floats = set(declared)
    while True:
        grown: set[str] = set()
        for node in walk_nodes(fn_ast):
            if not isinstance(node, (ast.Assign, ast.AugAssign)) or not is_float_expr(node.value, floats):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            grown |= {t.id for t in targets if isinstance(t, ast.Name) and t.id not in floats}
        if not grown:
            return floats
        floats |= grown


class CopyScalarAlias(ResolveShapeReads):
    """``x = y`` on a scalar makes ``x`` a second NAME for ``y``'s container (dace issue 05), so a
    later write through either one lands in the other: spell it ``x = y + 0`` to force a copy.

    Only a bare rank-0 Name is rewritten. An array alias is numpy's own semantics, a declared
    parameter is copied by the frontend already, and an operand whose rank the base class cannot
    infer is left alone -- an invented copy on a rank it guessed wrong is a miscompile.
    """

    __slots__ = ("floats", "skip")

    def __init__(self, shapes: dict[str, list[str]], floats: set[str], skip: set[str]) -> None:
        super().__init__(shapes)
        self.floats = floats
        self.skip = skip

    def infer(self, node: ast.expr) -> list[str] | None:
        """The base class declines a bare-name call; ``center = int(center0_value)`` is rank 0."""
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in SCALAR_BUILTINS_:
            ranks = [super(CopyScalarAlias, self).infer(a) for a in node.args]
            return [] if ranks and all(r == [] for r in ranks) else None
        return super().infer(node)

    def visit_Assign(self, node: ast.Assign) -> ast.Assign | None:
        """Copy a scalar alias assignment so the two names stop sharing a container."""
        visited = super().visit_Assign(node)
        if visited is None:
            return None
        node = visited
        value = node.value
        if (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(value, ast.Name)
            and value.id not in self.skip
            and value.id != node.targets[0].id
            and self.infer(value) == []
        ):
            zero = ast.Constant(value=0.0 if is_float_expr(value, self.floats) else 0)
            node.value = ast.copy_location(ast.BinOp(left=value, op=ast.Add(), right=zero), node)
        return node


def widen_int_seeds(fn_ast: ast.FunctionDef, floats: set[str], skip: set[str]) -> None:
    """``udiff = 1`` fixes an int64 container that silently TRUNCATES a later float store into it
    (dace issue 06), so the convergence loop it opens exits after two trips: seed it as a float."""
    seeds: dict[str, list[ast.Assign]] = {}
    widen: set[str] = set()
    for node in walk_nodes(fn_ast):
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
            continue
        name = node.targets[0].id
        if name in skip:
            continue
        if (
            isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, int)
            and not isinstance(node.value.value, bool)
        ):
            seeds.setdefault(name, []).append(node)
        elif is_float_expr(node.value, floats):
            widen.add(name)
    for name in widen & set(seeds):
        for node in seeds[name]:
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, int):
                widened = ast.Constant(value=float(node.value.value))
                node.value = ast.copy_location(widened, node.value)

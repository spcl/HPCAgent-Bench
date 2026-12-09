# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reshape, einsum, reversed-slice and flip rewrites for the DaCe frontend."""

import ast
import copy
import functools
from collections.abc import Iterable, Sequence

from hpcagent_bench.translators.numpyto_c.dace.rewrites import is_symbol_expr
from hpcagent_bench.translators.numpyto_common.ast_build import (
    const_int,
    numpy_attribute,
    numpy_call,
    statement_lists,
    walk_nodes,
)
from hpcagent_bench.translators.numpyto_common.emit_helpers.numpy_names import is_numpy_module
from hpcagent_bench.translators.numpyto_common.lib_nodes.call_args import np_call_attr
from hpcagent_bench.translators.numpyto_common.numpy_desugar import (
    expr_rank,
)

__all__ = [
    "FRESH_ARRAY_CALLS",
    "DesugarContractionFreeEinsum",
    "DesugarReverseSlice",
    "DesugarUnreplacedCalls",
    "DivisibleStridedSpan",
    "FlipReplacer",
    "MaterializeDynamicFlip",
    "MaterializeWrittenReshape",
    "NormalizeReshape",
    "ResolveInferredReshape",
    "copy_of",
    "fresh_binding_index",
    "is_literal_one",
    "is_negative_one",
    "name_uses",
    "negative_step",
    "ordered_reshape_source",
    "reshape_order_is_c",
    "reshape_source",
    "reshape_target",
    "stored_through",
]


def is_negative_one(node: ast.expr | None) -> bool:
    """``-1``, which reaches the AST as a USub over a Constant (:func:`const_int` reads either spelling)."""
    return const_int(node) == -1


def reshape_target(node: ast.Call) -> tuple[str | None, list[ast.expr]]:
    """``(name, shape_args)`` for a reshape call on a plain name, else ``(None, [])``."""
    if not isinstance(node.func, ast.Attribute) or node.func.attr != "reshape":
        return None, []
    if is_numpy_module(node.func.value):
        return (node.args[0].id, node.args[1:]) if node.args and isinstance(node.args[0], ast.Name) else (None, [])
    return (node.func.value.id, node.args) if isinstance(node.func.value, ast.Name) else (None, [])


class ResolveInferredReshape(ast.NodeTransformer):
    """Replace the ``-1`` in ``x.reshape(1, -1, 1, 1)`` with the extent numpy would infer.

    numpy reads ``-1`` as "work it out from the size"; dace takes the shape literally and rejects
    a negative dimension. The inferred extent is the operand's size over the product of the dims
    that were spelled out, so it is only computable here when the operand's shape is known and
    every other dim is a literal -- otherwise the chain is left for dace to refuse rather than
    guessed at.
    """

    __slots__ = ("arr_shapes",)

    def __init__(self, arr_shapes: dict[str, list[str]]) -> None:
        self.arr_shapes = arr_shapes

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """Replace a reshape's ``-1`` with the inferred extent."""
        self.generic_visit(node)
        base, args = reshape_target(node)
        if base not in self.arr_shapes or not args:
            return node
        dims = args[0].elts if len(args) == 1 and isinstance(args[0], (ast.Tuple, ast.List)) else args
        inferred = [i for i, d in enumerate(dims) if is_negative_one(d)]
        spelled = [d for i, d in enumerate(dims) if i not in inferred]
        extents = [d.value for d in spelled if isinstance(d, ast.Constant) and isinstance(d.value, int)]
        if len(inferred) != 1 or len(extents) != len(spelled):
            return node
        divisor = 1
        for extent_value in extents:
            divisor *= extent_value
        size = " * ".join(f"({tok})" for tok in self.arr_shapes[base])
        extent = size if divisor == 1 else f"({size}) // {divisor}"
        dims[inferred[0]] = ast.parse(extent, mode="eval").body
        return ast.fix_missing_locations(node)


class NormalizeReshape(ast.NodeTransformer):
    """Spell a reshape the two ways dace can follow: a tuple shape, and ``ravel`` for a bare ``-1``.

    numpy takes ``a.reshape(6)`` and ``a.reshape((6,))`` as the same call. dace's
    ``_ndarray_reshape`` unconditionally unwraps its varargs to the first element and then iterates
    it, so a single scalar extent reaches ``reshape`` as a bare symbol and dies with ``'symbol'
    object is not iterable`` -- a message that names no reshape and no kernel.

    A lone ``-1`` cannot become a tuple: dace takes the shape literally and allocates a negative
    extent. It is numpy's flatten-to-1-D, which is exactly ``ravel``, and dace does register that.
    The ``order=`` keyword goes with it: a plain ``ravel()`` reads C order, so an F-order flatten
    would come back permuted.
    """

    __slots__ = ()

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """Respell a reshape as a tuple shape, or ``ravel`` for a bare ``-1``."""
        self.generic_visit(node)
        base, args = reshape_target(node)
        # A resolved base already proves the callee is ``<receiver>.reshape``.
        if base is None or len(args) == 0 or not isinstance(node.func, ast.Attribute):
            return node
        numpy_form = is_numpy_module(node.func.value)
        dims = args[0].elts if len(args) == 1 and isinstance(args[0], (ast.Tuple, ast.List)) else list(args)
        if len(dims) == 1 and is_negative_one(dims[0]):
            receiver = node.args[0] if numpy_form else node.func.value
            order = [keyword for keyword in node.keywords if keyword.arg == "order"]
            ravel = ast.Call(func=ast.Attribute(value=receiver, attr="ravel", ctx=ast.Load()), args=[], keywords=order)
            return ast.fix_missing_locations(ast.copy_location(ravel, node))
        if len(args) == 1 and isinstance(args[0], (ast.Tuple, ast.List)):
            return node
        # ``a.reshape(b.shape)`` passes a whole shape, which :class:`ResolveShapeReads` spells as its tuple.
        if len(args) == 1 and isinstance(args[0], ast.Attribute) and args[0].attr == "shape":
            return node
        shape = ast.Tuple(elts=list(args), ctx=ast.Load())
        node.args = [node.args[0], shape] if numpy_form else [shape]
        return ast.fix_missing_locations(node)


#: numpy calls that return a new array no other name refers to. The ``np.fft`` transforms always
#: allocate their result (vexx_k's ``fwfft`` reshapes an ``fftn`` result and writes through it).
FRESH_ARRAY_CALLS = frozenset(
    {"zeros", "empty", "ones", "full", "zeros_like", "empty_like", "ones_like", "full_like", "copy"}
    | {f"fft.{kind}{axes}" for kind in ("fft", "ifft", "rfft", "irfft") for axes in ("", "2", "n")}
)


def reshape_source(value: ast.expr) -> ast.expr | None:
    """The array ``src.reshape(...)`` or ``np.reshape(src, ...)`` reshapes, else None."""
    if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == "reshape"):
        return None
    if is_numpy_module(value.func.value):
        return value.args[0] if value.args else None
    return value.func.value


def reshape_order_is_c(value: ast.expr) -> bool:
    """Whether a reshape call keeps numpy's default C order, the one dace answers with a View."""
    keywords = value.keywords if isinstance(value, ast.Call) else []
    order = next((keyword.value for keyword in keywords if keyword.arg == "order"), None)
    return not (isinstance(order, ast.Constant) and order.value != "C")


def ordered_reshape_source(value: ast.expr) -> str | None:
    """The source name of ``src.reshape(...)`` or ``np.reshape(src, ...)`` with a non-C ``order=``, else None."""
    source = reshape_source(value)
    if not isinstance(source, ast.Name) or reshape_order_is_c(value):
        return None
    return source.id


def copy_of(value: ast.expr) -> ast.Call:
    """``np.copy(value)`` at ``value``'s location: a plain array where dace would hold a View."""
    return ast.copy_location(numpy_call("copy", [value]), value)


def stored_through(root: ast.AST, name: str) -> bool:
    """Whether some statement under ``root`` writes into ``name``'s elements, as numpy does in place."""
    for node in walk_nodes(root):
        if isinstance(node, ast.AugAssign):
            targets: list[ast.expr] = [node.target]
        elif isinstance(node, ast.Assign):
            targets = [target for target in node.targets if isinstance(target, ast.Subscript)]
        else:
            continue
        for written in targets:
            base = written
            while isinstance(base, ast.Subscript):
                base = base.value
            if isinstance(base, ast.Name) and base.id == name:
                return True
    return False


def name_uses(nodes: Iterable[ast.AST], name: str) -> list[ast.Name]:
    """Every occurrence of ``name`` under ``nodes``, read or bound."""
    return [found for node in nodes for found in walk_nodes(node) if isinstance(found, ast.Name) and found.id == name]


def fresh_binding_index(block: Sequence[ast.stmt], at: int, name: str) -> int | None:
    """The index of the last statement before ``at`` binding ``name``, when it binds a new array."""
    for index in range(at - 1, -1, -1):
        stmt = block[index]
        if not name_uses([stmt], name) or not isinstance(stmt, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == name for target in stmt.targets):
            continue
        fresh = isinstance(stmt.value, ast.Call) and np_call_attr(stmt.value.func) in FRESH_ARRAY_CALLS
        return index if fresh and len(stmt.targets) == 1 else None
    return None


class MaterializeWrittenReshape(ast.NodeTransformer):
    """Copy a non-C-order reshape that is later written through, when its source is private to it.

    numpy returns a fresh array for such a reshape. dace materializes it as well, then refuses a store
    through the result because the write would not reach the source (vexx_k's ``rhocg[nl0] += ...``
    on what ``fwfft`` returned). An explicit ``np.copy`` is the same program without that view.

    Copied only when the source is bound to a new array in the same block, above the reshape, and is
    neither rebound in between nor named anywhere else in the function. Then nothing can observe
    whether the write reached the source, whatever layout numpy gave it.
    """

    __slots__ = ()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        """Materialize the written reshapes of every statement list of the function."""
        for block in statement_lists(node):
            for at, stmt in enumerate(block):
                self.materialize(node, block, at, stmt)
        return node

    def materialize(self, fn: ast.FunctionDef, block: Sequence[ast.stmt], at: int, stmt: ast.stmt) -> None:
        """Copy the reshape ``stmt`` binds if it is later written through and its source is private to it."""
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)):
            return
        source = ordered_reshape_source(stmt.value)
        if source is None or not stored_through(fn, stmt.targets[0].id):
            return
        start = fresh_binding_index(block, at, source)
        if start is None:
            return
        rebound = any(isinstance(use.ctx, ast.Store) for use in name_uses(block[start + 1 : at + 1], source))
        if rebound or len(name_uses(block[start : at + 1], source)) != len(name_uses([fn], source)):
            return
        stmt.value = copy_of(stmt.value)


class DesugarUnreplacedCalls(ast.NodeTransformer):
    """Rewrite a numpy call dace has no replacement for; unrewritten it becomes an untyped callback
    ("KeyError: pyobject"). outer -> broadcast product, ascontiguousarray -> copy (also contiguous)."""

    __slots__ = ("ranks",)

    def __init__(self, ranks: dict[str, int]) -> None:
        self.ranks = ranks

    def outer_operand(self, node: ast.expr) -> str:
        """``node`` as a vector: ``np.outer`` ravels an operand known to have more than one axis."""
        text = ast.unparse(node)
        return f"({text}).ravel()" if (expr_rank(node, self.ranks) or 1) > 1 else f"({text})"

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """Rewrite a NumPy call DaCe has no replacement for."""
        self.generic_visit(node)
        if not (isinstance(node.func, ast.Attribute) and is_numpy_module(node.func.value) and not node.keywords):
            return node
        if node.func.attr == "outer" and len(node.args) == 2:
            a, b = self.outer_operand(node.args[0]), self.outer_operand(node.args[1])
            return ast.copy_location(ast.parse(f"{a}[:, None] * {b}[None, :]", mode="eval").body, node)
        if node.func.attr == "ascontiguousarray" and len(node.args) == 1:
            return ast.copy_location(ast.parse(f"({ast.unparse(node.args[0])}).copy()", mode="eval").body, node)
        return node


class DesugarContractionFreeEinsum(ast.NodeTransformer):
    """Rewrite a two-operand einsum that sums NOTHING into the broadcast product it already is.

    ``np.einsum('ei,ek->eik', a, b)`` is ``np.outer`` batched over ``e``: every index survives into
    the output, so no index is contracted. dace routes every two-operand einsum through its GEMM
    path anyway, and with an empty sum that mints a batched MatMul of K=1. ``simplify`` then
    collapses the ``[E, 4, 1]`` and ``[E, 1, 8]`` operand views back to rank 2, which MatMul's
    dispatch has no case for, so expansion dies in ``NotImplementedError: Matrix multiplication not
    implemented for shapes: [E, 4] and [E, 8]`` -- shapes that never conform as a matrix product
    because they were never meant to be one.

    Value-preserving by construction: with nothing summed, each output element is a single product
    of one element from each operand, so there is no accumulation to reorder. Same rewrite
    ``np.outer`` already gets above, generalised to leading batch axes.
    """

    __slots__ = ()

    @staticmethod
    def broadcast_index(operand: str, out: str) -> str | None:
        """``operand``'s subscripts as an index into ``out``'s axes, or None if it needs a transpose."""
        positions = [out.index(ch) for ch in operand]
        # An operand whose axes reach the output out of order needs a real transpose; leave it for
        # dace rather than guess a permutation this kernel has never asked for.
        if positions != sorted(positions):
            return None
        return ", ".join(":" if ch in operand else "None" for ch in out)

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """Rewrite a contraction-free two-operand einsum as a broadcast product."""
        self.generic_visit(node)
        if not (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "einsum"
            and is_numpy_module(node.func.value)
            and len(node.args) == 3
        ):
            return node
        # ``optimize`` picks a contraction ORDER, and there is no contraction here; any other
        # keyword (``out``, ``dtype``) changes what the call means, so it keeps its einsum.
        if any(kw.arg != "optimize" for kw in node.keywords):
            return node
        spec = node.args[0]
        if not (isinstance(spec, ast.Constant) and isinstance(spec.value, str) and "->" in spec.value):
            return node
        lhs, unused, out = spec.value.replace(" ", "").partition("->")
        operands = lhs.split(",")
        if len(operands) != 2:
            return node
        a, b = operands
        # A repeated subscript is a diagonal and a dropped one is a reduction -- neither is a plain
        # product. Requiring the union to BE the output rules both out, along with any summed index.
        if len({*a}) != len(a) or len({*b}) != len(b) or len({*out}) != len(out):
            return node
        if {*a} | {*b} != {*out}:
            return node
        left, right = self.broadcast_index(a, out), self.broadcast_index(b, out)
        if left is None or right is None:
            return node
        src = f"({ast.unparse(node.args[1])})[{left}] * ({ast.unparse(node.args[2])})[{right}]"
        return ast.copy_location(ast.parse(src, mode="eval").body, node)


class DesugarReverseSlice(ast.NodeTransformer):
    """Rewrite a reversed read to the positive-step slice it reverses, flipped -- dace rejects negative-stride subscripts.

    ``x[::-1]`` -> ``np.flip(x, axis=0)``; ``x[a:b, ::-1]`` -> ``np.flip(x[a:b, :], axis=1)``; ``x[u:l:-1]`` reads
    ``x[l + 1:u + 1]`` backwards. Only step ``-1`` over literal non-negative bounds is rewritten: a negative bound
    counts from the end, which the ascending spelling would not. An integer index before a reversed axis drops
    its axis, so the flip's axis counts it out; any other non-slice element there (an index array, ``None``,
    ``...``) could change the numbering, and the subscript stays as written. A STORE through a reversed slice
    stays too, and dace refuses it loudly.
    """

    __slots__ = ()

    @staticmethod
    def ascending(reverse: ast.Slice) -> ast.Slice | None:
        """The positive-step slice holding the elements ``reverse`` (step -1) reads, or None when a bound is not a
        literal non-negative int."""
        upper, lower = (None if bound is None else const_int(bound) for bound in (reverse.lower, reverse.upper))
        if (reverse.lower is not None and (upper is None or upper < 0)) or (
            reverse.upper is not None and (lower is None or lower < 0)
        ):
            return None
        # x[u:l:-1] reads u, u - 1, ..., l + 1
        return ast.Slice(
            lower=None if lower is None else ast.Constant(value=lower + 1),
            upper=None if upper is None else ast.Constant(value=upper + 1),
        )

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        """Rewrite a reversed slice read as the flipped positive-step slice."""
        self.generic_visit(node)
        if not isinstance(node.ctx, ast.Load):
            return node
        elements = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        positive: list[ast.expr] = []
        axes: list[int] = []
        axis = 0
        numbering_known = True
        for element in elements:
            if isinstance(element, ast.Slice) and is_negative_one(element.step):
                ascending = self.ascending(element)
                if ascending is None or not numbering_known:
                    return node
                positive.append(ascending)
                axes.append(axis)
                axis += 1
            elif isinstance(element, ast.Slice):
                positive.append(element)
                axis += 1
            else:
                # An int literal drops its axis; anything else may be an index array or a new axis.
                positive.append(element)
                numbering_known = numbering_known and const_int(element) is not None
        if not axes:
            return node
        # Trailing whole-axis slices select nothing: ``x[1:3, :, :]`` is ``x[1:3]``, and ``x[:, :]`` is ``x``.
        while (
            positive
            and isinstance(positive[-1], ast.Slice)
            and not (positive[-1].lower or positive[-1].upper or positive[-1].step)
        ):
            positive.pop()
        source = node.value
        if positive:
            index = ast.Tuple(elts=positive, ctx=ast.Load()) if len(positive) > 1 else positive[0]
            source = ast.Subscript(value=node.value, slice=index, ctx=ast.Load())
        # ``axis`` is not decoration: ``x[::-1]`` reverses the FIRST axis only, while a bare ``np.flip`` reverses
        # every one of them. The two agree at rank 1 and diverge above it.
        flip_axis = (
            ast.Constant(value=axes[0])
            if len(axes) == 1
            else ast.Tuple(elts=[ast.Constant(value=a) for a in axes], ctx=ast.Load())
        )
        flip = ast.Call(
            func=numpy_attribute("flip"), args=[source], keywords=[ast.keyword(arg="axis", value=flip_axis)]
        )
        return ast.fix_missing_locations(ast.copy_location(flip, node))


class DivisibleStridedSpan(ast.NodeTransformer):
    """Respell a strided slice's stop so its length is DIVISIBLE by the step.

    The tap-loop idiom every pooling and convolution port uses takes one wide strided slice per
    kernel tap: ``padded[..., ky:ky + span:stride]`` with ``span = (out_len - 1) * stride + 1``. That
    span is the tight one -- it stops exactly on the last element -- and it is what makes dace refuse
    the write. dace sizes the slice as ``ceiling(span / stride)``, which for ``A * stride + 1``
    simplifies to ``A + ceiling(1/stride)`` and no further: ``stride`` is a runtime scalar, so sympy
    cannot rule out 0 and will not fold ``ceiling(1/stride)`` to 1. The accumulator it is added into
    is ``A + 1`` long, spelled directly, and the two shapes then fail to broadcast even though they
    are the same number.

    Spelling the span ``(A + 1) * stride`` instead makes ``ceiling((A + 1) * stride / stride)`` fold
    to ``A + 1`` exactly, matching the target with no assumption about ``stride`` at all. The slice
    selects the SAME elements either way -- both yield ``A + 1`` of them for any ``stride >= 1``; only
    the stop moves, from the last element to one full step past it, which a slice clamps.
    """

    __slots__ = ()

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        """Respell each strided slice's stop so its length divides by the step."""
        self.generic_visit(node)
        elements = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        for element in elements:
            if isinstance(element, ast.Slice):
                self.respell(element)
        return node

    def respell(self, element: ast.Slice) -> None:
        """Rewrite ``lower : lower + (A * step + 1) : step`` in place to ``lower : lower + (A + 1) * step``."""
        if element.step is None or element.upper is None or negative_step(element.step):
            return
        step = ast.unparse(element.step)
        span = self.span_expr(element)
        if span is None:
            return
        # ``A * step + 1``: the multiplier must be the step ITSELF, or the rewrite changes which
        # elements the slice picks rather than only where it stops.
        if not (isinstance(span, ast.BinOp) and isinstance(span.op, ast.Add) and is_literal_one(span.right)):
            return
        product = span.left
        if not (isinstance(product, ast.BinOp) and isinstance(product.op, ast.Mult)):
            return
        if ast.unparse(product.right) == step:
            count = product.left
        elif ast.unparse(product.left) == step:
            count = product.right
        else:
            return
        wider = ast.BinOp(
            op=ast.Mult(),
            left=ast.BinOp(left=count, op=ast.Add(), right=ast.Constant(value=1)),
            right=copy.deepcopy(element.step),
        )
        element.upper = (
            wider if element.lower is None else ast.BinOp(left=copy.deepcopy(element.lower), op=ast.Add(), right=wider)
        )
        ast.fix_missing_locations(element)

    @staticmethod
    def span_expr(element: ast.Slice) -> ast.expr | None:
        """The span out of ``upper``: ``upper`` itself when the slice starts at 0, else what is left
        once ``lower`` is taken out of it. A stop that does not contain ``lower`` is not this idiom.

        Over the whole ``+`` chain, not just its top node: ``oy0 + (h - 1) * stride + 1`` parses
        left-associatively, so ``upper.left`` is ``oy0 + (h - 1) * stride`` and ``upper.right`` is
        ``1``, and a match against ``lower`` on either one fails for a slice that carries the idiom.
        """
        upper = element.upper
        if element.lower is None:
            return upper
        lower = ast.unparse(element.lower)
        terms: list[ast.expr] = []
        pending = [upper] if upper is not None else []
        while pending:
            term = pending.pop()
            if isinstance(term, ast.BinOp) and isinstance(term.op, ast.Add):
                pending.extend([term.right, term.left])
            else:
                terms.append(term)
        spelled = [ast.unparse(t) for t in terms]
        if lower not in spelled:
            return None
        rest = [t for t, text in zip(terms, spelled, strict=False) if text != lower]
        if len(rest) != len(terms) - 1 or not rest:
            return None  # ``lower`` appearing twice is not this idiom either
        return functools.reduce(lambda left, right: ast.BinOp(left=left, op=ast.Add(), right=right), rest)


def is_literal_one(node: ast.expr) -> bool:
    """Whether ``node`` is the integer literal 1."""
    return isinstance(node, ast.Constant) and node.value == 1 and not isinstance(node.value, bool)


def negative_step(step: ast.expr) -> bool:
    """True when ``step`` is negative on its face.

    The respelling is only an identity for a POSITIVE step: ``ceiling((A*s + 1)/s)`` and
    ``ceiling((A + 1)*s/s)`` are both ``A + 1`` for ``s >= 1``, and disagree for every ``s <= -1``
    (measured: 635 disagreements over lengths 1..24, steps -1..-3). A reverse slice never carries
    this idiom -- ``A*s + 1`` is at most 1 with a negative ``s``, so the tight slice is empty -- and
    ``DesugarReverseSlice`` has already rewritten the literal ones by the time this pass runs. The
    guard is here so the rewrite does not depend on that ordering.

    A symbolic step is treated as positive: it is a stride, positive by construction, and it is the
    same assumption dace's own nonnegative symbol canonicalization makes. A step that is zero is
    rejected by the slice itself, under either spelling.
    """
    if isinstance(step, ast.UnaryOp) and isinstance(step.op, ast.USub):
        return True
    return isinstance(step.value, (int, float)) and step.value < 0 if isinstance(step, ast.Constant) else False


class FlipReplacer(ast.NodeTransformer):
    """Replace a materialisable np.flip(base[lo:hi]) with a reversing-copy workspace slice, via the owner."""

    __slots__ = ("owner", "prelude")

    def __init__(self, owner: "MaterializeDynamicFlip", prelude: list[ast.stmt]) -> None:
        self.owner = owner
        self.prelude = prelude

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """Replace a materializable ``np.flip`` with a reversing-copy workspace."""
        self.generic_visit(node)  # innermost flips first (their copy loop precedes the outer's)
        spec = self.owner.match_dynamic_flip(node)
        if spec is None:
            return node
        return self.owner.materialize(spec, self.prelude)


class MaterializeDynamicFlip(ast.NodeTransformer):
    """Materialise a dynamic-length np.flip into a fixed-extent reversing-copy workspace -- dace rejects a View there."""

    __slots__ = ("arr_dtypes", "arr_shapes", "ctr", "symbols", "workspaces")

    def __init__(self, arr_shapes: dict[str, list[str]], arr_dtypes: dict[str, str], symbols: set[str]) -> None:
        self.arr_shapes = arr_shapes
        self.arr_dtypes = arr_dtypes
        self.symbols = set(symbols)
        self.ctr = 0
        self.workspaces: dict[str, tuple[str, str]] = {}  # ws name -> (extent token, dtype expr)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.stmt:
        """Materialize the function's dynamic flips and declare their workspaces."""
        node.body = self.process_body_(node.body)
        if not self.workspaces:
            return node
        decls = [
            ast.parse(f"{ws} = np.zeros(({ext},), dtype={dt})").body[0] for ws, (ext, dt) in self.workspaces.items()
        ]
        at = (
            1
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            )
            else 0
        )
        node.body[at:at] = decls
        ast.fix_missing_locations(node)
        return node

    def visit_For(self, node: ast.For | ast.While | ast.If) -> ast.stmt:
        """Materialize the dynamic flips of the loop or branch bodies."""
        node.body = self.process_body_(node.body)
        node.orelse = self.process_body_(node.orelse)
        return node

    visit_While = visit_For
    visit_If = visit_For

    def process_body_(self, stmts: Sequence[ast.stmt]) -> list[ast.stmt]:
        """Materialize the dynamic flips of one statement list, each copy loop before its statement."""
        out: list[ast.stmt] = []
        for stmt in stmts:
            if isinstance(stmt, (ast.For, ast.While, ast.If)):
                out.append(self.visit(stmt))  # recurse: flips inside nested bodies hoist there
                continue
            prelude: list[ast.stmt] = []
            new_stmt = FlipReplacer(self, prelude).visit(stmt)
            out.extend(prelude)
            out.append(new_stmt)
        return out

    def match_dynamic_flip(self, node: ast.Call) -> tuple[str, ast.expr | None, ast.expr] | None:
        """Return ``(base, lo, hi)`` for a materialisable dynamic-length ``np.flip``, else None."""
        if not (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "flip"
            and is_numpy_module(node.func.value)
            and len(node.args) == 1
        ):
            return None
        for kw in node.keywords:  # only a bare / axis=0 flip is an unambiguous axis-0 reverse
            if not (kw.arg == "axis" and isinstance(kw.value, ast.Constant) and kw.value.value == 0):
                return None
        arg = node.args[0]
        if not (
            isinstance(arg, ast.Subscript) and isinstance(arg.value, ast.Name) and isinstance(arg.slice, ast.Slice)
        ):
            return None
        base = arg.value.id
        if base not in self.arr_shapes or len(self.arr_shapes[base]) != 1 or arg.slice.step is not None:
            return None
        hi = arg.slice.upper
        # A whole-array or static-length reverse lowers on its own; only a runtime-length reverse needs materialising.
        if hi is None or is_symbol_expr(hi, self.symbols):
            return None
        return base, arg.slice.lower, hi

    def materialize(self, spec: tuple[str, ast.expr | None, ast.expr], prelude: list[ast.stmt]) -> ast.expr:
        """Add the reversing-copy loop of one flip to the prelude and return its workspace read."""
        base, lo, hi = spec
        ws, fi = f"__hpcagent_bench_flip{self.ctr}", f"__hpcagent_bench_fi{self.ctr}"
        self.ctr += 1
        self.workspaces[ws] = (self.arr_shapes[base][0], self.arr_dtypes.get(base, "dc_float"))
        hi_src = ast.unparse(hi)
        length = hi_src if lo is None else f"({hi_src}) - ({ast.unparse(lo)})"
        loop = f"for {fi} in range({length}):\n    {ws}[{fi}] = {base}[({hi_src}) - 1 - {fi}]"
        prelude.append(ast.parse(loop).body[0])
        return ast.parse(f"{ws}[0:{length}]", mode="eval").body

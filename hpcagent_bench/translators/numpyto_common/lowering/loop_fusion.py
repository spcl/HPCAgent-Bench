# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Greedy fusion of consecutive loop nests over provably-equal iteration counts (issue #272).

Two adjacent top-level ``for`` nests fuse when the later (consumer) nest reads the earlier
(producer) nest's output array only through indices that are affine-consistent with the
producer's own write index at the same normalized iteration, and the producer array is read
nowhere else. The fused nest emits ONE canonical loop per axis -- starting at 0, the original
step kept unless the span divides by it exactly (``0:2N:2`` -> ``0:N:1``; ``0:N:2`` stays
``0:N:2``) -- with each side's loop variable rewritten through its affine map
(``index = low + step * t``) into the emitted index expressions. The producer's store becomes
a scalar local inside the consumer body, so a producer read nowhere else is contracted: its
allocation marker and shape-table entries are dropped with the nest.

Legality is refuse-don't-guess throughout: no loop interchange or permutation (axis ``i`` of
the producer pairs only with axis ``i`` of the consumer), no fusion into a matmul-shaped nest,
no fusion when a trip count, an index relation, or a dependence cannot be proved from the AST
alone. A refused pair is simply left unfused.
"""

import ast
import copy
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from hpcagent_bench.translators.numpyto_common.ast_build import name_, store_, walk_nodes
from hpcagent_bench.translators.numpyto_common.lib_nodes.helpers import const_

__all__ = ["LoopFusion"]

#: The allocation-site marker the hoisters emit for a local buffer (see
#: ``lib_nodes.helpers.alloc_marker``); the only statement allowed between a producer nest
#: and its consumer, and the only form a contracted producer's allocation may take.
ALLOC_MARKER = "__hpcagent_bench_zeros__"

#: An affine form ``const + sum(coeff * name)`` over integer constants and bare names.
Affine = tuple[int, dict[str, int]]


def norm(const: int, coeffs: dict[str, int]) -> Affine:
    return (const, {k: v for k, v in coeffs.items() if v})


def affine_of(node: ast.expr) -> Affine | None:
    """The affine form of ``node``, or None when it is not provably affine over bare names."""
    if isinstance(node, ast.Constant):
        return (node.value, {}) if isinstance(node.value, int) and not isinstance(node.value, bool) else None
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
        return (0, {node.id: 1})
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = affine_of(node.operand)
        if inner is None:
            return None
        if isinstance(node.op, ast.USub):
            return (-inner[0], {k: -v for k, v in inner[1].items()})
        return inner
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
        left, right = affine_of(node.left), affine_of(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Mult):
            # One side must be a bare constant: ``2 * N`` is affine, ``N * N`` is not.
            if not left[1]:
                return norm(left[0] * right[0], {k: left[0] * v for k, v in right[1].items()})
            if not right[1]:
                return norm(right[0] * left[0], {k: right[0] * v for k, v in left[1].items()})
            return None
        sign = 1 if isinstance(node.op, ast.Add) else -1
        coeffs = dict(left[1])
        for k, v in right[1].items():
            coeffs[k] = coeffs.get(k, 0) + sign * v
        return norm(left[0] + sign * right[0], coeffs)
    return None


def affine_sub(a: Affine, b: Affine) -> Affine:
    coeffs = dict(a[1])
    for k, v in b[1].items():
        coeffs[k] = coeffs.get(k, 0) - v
    return norm(a[0] - b[0], coeffs)


def affine_exact_div(a: Affine, step: int) -> Affine | None:
    """``a / step`` when every coefficient and the constant divide exactly -- the only
    step normalisation permitted (``2N / 2 == N``); ``N / 2`` stays unproved."""
    if a[0] % step or any(v % step for v in a[1].values()):
        return None
    return norm(a[0] // step, {k: v // step for k, v in a[1].items()})


def affine_expr(a: Affine) -> ast.expr:
    """Spell an affine form back as an expression: ``N``, ``2 * N + 1``, ``N - 1``."""
    const, coeffs = a
    parts: list[tuple[bool, ast.expr]] = []  # (is_subtract, term)
    for nm, coeff in coeffs.items():
        term: ast.expr = name_(nm) if abs(coeff) == 1 else ast.BinOp(const_(abs(coeff)), ast.Mult(), name_(nm))
        parts.append((coeff < 0, term))
    if const or not parts:
        parts.append((const < 0, const_(abs(const))))
    expr: ast.expr = ast.UnaryOp(ast.USub(), parts[0][1]) if parts[0][0] else parts[0][1]
    for subtract, term in parts[1:]:
        expr = ast.BinOp(expr, ast.Sub() if subtract else ast.Add(), term)
    return expr


def compose_var(index: Affine, var: str, var_affine: Affine) -> Affine | None:
    """``index`` with ``var`` replaced by ``var_affine``; None unless ``index`` is affine
    in ``var`` alone (a constant index composes to itself)."""
    coeff = index[1].get(var, 0)
    if set(index[1]) - {var}:
        return None
    const = index[0] + coeff * var_affine[0]
    coeffs = {k: coeff * v for k, v in var_affine[1].items()}
    return norm(const, coeffs)


@dataclass(slots=True)
class Axis:
    var: str
    low: Affine
    span: Affine  # high - low
    step: int


@dataclass(slots=True)
class Plan:
    emitted: str  # fresh canonical loop variable for this axis
    mode: str  # "t": 0:count:1 (perfect division); "v": 0:span:step (step kept)
    stop: Affine  # count (mode t) or span (mode v)
    step: int
    prod_index: Affine  # producer loop var, as an affine form over ``emitted``
    cons_index: Affine  # consumer loop var, same


def subscript_base(node: ast.AST) -> str | None:
    return node.value.id if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) else None


def store_subscript(stmt: ast.stmt) -> ast.Subscript | None:
    if isinstance(stmt, ast.Assign):
        target = stmt.targets[0]
    elif isinstance(stmt, ast.AugAssign | ast.For | ast.AsyncFor):
        target = stmt.target
    else:
        target = None
    return target if isinstance(target, ast.Subscript) and subscript_base(target) is not None else None


def slice_elts(sub: ast.Subscript) -> list[ast.expr]:
    return list(sub.slice.elts) if isinstance(sub.slice, ast.Tuple) else [sub.slice]


def store_base(stmt: ast.stmt) -> str:
    sub = store_subscript(stmt)
    return subscript_base(sub) or "" if sub is not None else ""


def same_store(a: ast.stmt, b: ast.stmt) -> bool:
    """Both statements store into the same array at textually the same index."""
    sa, sb = store_subscript(a), store_subscript(b)
    return (
        sa is not None
        and sb is not None
        and subscript_base(sa) == subscript_base(sb)
        and ast.dump(sa.slice) == ast.dump(sb.slice)
    )


def store_slice_len(stmt: ast.stmt) -> int:
    sub = store_subscript(stmt)
    return len(slice_elts(sub)) if sub is not None else -1


def loads(node: ast.AST, name: str) -> list[ast.Name]:
    return [n for n in walk_nodes(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id == name]


def loads_all(node: ast.AST) -> list[ast.Name]:
    return [n for n in walk_nodes(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)]


def read_bases(node: ast.AST) -> set[str]:
    return {
        base
        for sub in walk_nodes(node)
        if isinstance(sub, ast.Subscript) and not isinstance(sub.ctx, ast.Store) and (base := subscript_base(sub))
    }


def written_bases(node: ast.AST) -> set[str]:
    return {
        base
        for sub in walk_nodes(node)
        if isinstance(sub, ast.Subscript) and isinstance(sub.ctx, ast.Store) and (base := subscript_base(sub))
    }


def is_alloc_marker(stmt: ast.stmt, name: str | None = None) -> bool:
    return (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and isinstance(stmt.targets[0].ctx, ast.Store)
        and (name is None or stmt.targets[0].id == name)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Name)
        and stmt.value.func.id == ALLOC_MARKER
    )


@dataclass(slots=True)
class Nest:
    """A flattened ``for`` nest: axes outermost-first, the innermost body's statement list."""

    node: ast.For
    axes: list[Axis]
    body: list[ast.stmt]  # the innermost body, borrowed from ``node``
    scalars: list[str] = field(default_factory=list)  # scalar-temp targets before the tail
    store_base: str = ""
    tail: list[ast.stmt] = field(default_factory=list)
    # Nested-reduction form only: the statements before the reduction loop in the outer
    # body (scalar temps + the init store); empty for every other shape.
    prefix: list[ast.stmt] = field(default_factory=list)

    @property
    def is_reduction(self) -> bool:
        return len(self.tail) == 2


def parse_nest(stmt: ast.stmt) -> Nest | None:
    if not isinstance(stmt, ast.For):
        return None
    axes: list[Axis] = []
    node = stmt
    while True:
        axis = range_axis(node)
        if axis is None:
            return None
        axes.append(axis)
        if len(node.body) != 1 or not isinstance(node.body[0], ast.For):
            break
        node = node.body[0]
    var_names = {a.var for a in axes}
    # Bounds must not read the nest's own variables (triangular nests): a canonical count
    # would reference an outer axis's emitted variable, which this pass does not rewrite.
    if any((set(a.low[1]) | set(a.span[1])) & var_names for a in axes):
        return None
    nest = Nest(node=stmt, axes=axes, body=node.body)
    idx = 0
    while idx < len(nest.body):
        s = nest.body[idx]
        if (
            isinstance(s, ast.Assign)
            and len(s.targets) == 1
            and isinstance(s.targets[0], ast.Name)
            and isinstance(s.targets[0].ctx, ast.Store)
            and s.targets[0].id not in var_names
        ):
            nest.scalars.append(s.targets[0].id)
            idx += 1
            continue
        break
    tail = nest.body[idx:]
    if (
        len(tail) == 1
        and isinstance(tail[0], ast.Assign)
        and store_subscript(tail[0]) is not None
        or (
            len(tail) == 2
            and isinstance(tail[0], ast.Assign)
            and isinstance(tail[1], ast.AugAssign)
            and store_subscript(tail[0]) is not None
            and store_subscript(tail[1]) is not None
            and same_store(tail[0], tail[1])
            and store_slice_len(tail[0]) == len(axes) - 1
        )
    ):
        nest.store_base = store_base(tail[0])
        nest.tail = tail
    elif (
        len(tail) >= 1
        and isinstance(tail[-1], ast.For)
        and (red_axis := range_axis(tail[-1])) is not None
        and (red := split_reduction(tail[-1].body, var_names | {red_axis.var})) is not None
        and (pre := split_reduction(tail[:-1], var_names, reduction=False)) is not None
        and same_store(red[1][0], pre[1][0])
        and store_slice_len(red[1][0]) == len(axes)
    ):
        # Nested reduction: init store in the outer body, accumulate in an inner loop
        # (``for i: for j: out[i,j] = 0; for k: out[i,j] += ...``) -- the shape the
        # reduction expanders emit. The producer temps belong in the inner body.
        if (set(red_axis.low[1]) | set(red_axis.span[1])) & (var_names | {red_axis.var}):
            return None
        nest.axes = [*axes, red_axis]
        nest.body = tail[-1].body
        nest.prefix = tail[:-1]
        nest.scalars = [*pre[0], *red[0]]
        nest.store_base = store_base(red[1][0])
        nest.tail = [pre[1][0], red[1][0]]
    else:
        return None
    return nest if nest.store_base else None


def split_reduction(
    body: list[ast.stmt], var_names: set[str], *, reduction: bool = True
) -> tuple[list[str], list[ast.stmt]] | None:
    """``(scalar temps, [store])`` for a body of scalar assigns plus one subscript store.

    The store must be a plain ``Assign`` for an init (``reduction=False``) and may be an
    ``AugAssign`` or self-referential ``Assign`` for the accumulate step.
    """
    scalars: list[str] = []
    idx = 0
    while idx < len(body):
        s = body[idx]
        if (
            isinstance(s, ast.Assign)
            and len(s.targets) == 1
            and isinstance(s.targets[0], ast.Name)
            and isinstance(s.targets[0].ctx, ast.Store)
            and s.targets[0].id not in var_names
        ):
            scalars.append(s.targets[0].id)
            idx += 1
            continue
        break
    rest = body[idx:]
    if len(rest) != 1 or store_subscript(rest[0]) is None:
        return None
    if not reduction and not isinstance(rest[0], ast.Assign):
        return None
    return scalars, rest


def range_axis(for_node: ast.For) -> Axis | None:
    """One loop axis: variable, affine low/span, positive constant step -- else None."""
    if not isinstance(for_node.target, ast.Name) or not isinstance(for_node.target.ctx, ast.Store):
        return None
    call = for_node.iter
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "range"):
        return None
    if call.keywords or not 1 <= len(call.args) <= 3 or for_node.orelse:
        return None
    low: Affine | None
    high: Affine | None
    step_node: ast.expr | None
    if len(call.args) == 1:
        low, high, step_node = (0, {}), affine_of(call.args[0]), None
    elif len(call.args) == 2:
        low, high, step_node = affine_of(call.args[0]), affine_of(call.args[1]), None
    else:
        low, high, step_node = affine_of(call.args[0]), affine_of(call.args[1]), call.args[2]
    if low is None or high is None:
        return None
    step = 1
    if step_node is not None:
        step_aff = affine_of(step_node)
        if step_aff is None or step_aff[1] or step_aff[0] <= 0:
            return None
        step = step_aff[0]
    return Axis(var=for_node.target.id, low=low, span=affine_sub(high, low), step=step)


class Substitutor(ast.NodeTransformer):
    """Replace Load names by affine index expressions (deep-copied per use)."""

    def __init__(self, mapping: dict[str, ast.expr]) -> None:
        self.mapping = mapping

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if isinstance(node.ctx, ast.Load) and node.id in self.mapping:
            return copy.deepcopy(self.mapping[node.id])
        return node


class ProducerReadDropper(ast.NodeTransformer):
    """Replace every read ``producer[...]`` by the fused scalar local."""

    def __init__(self, producer: str, tmp: str) -> None:
        self.producer = producer
        self.tmp = tmp

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        if subscript_base(node) == self.producer and not isinstance(node.ctx, ast.Store):
            return name_(self.tmp)
        visited = self.generic_visit(node)
        assert isinstance(visited, ast.expr)
        return visited


class LoopFusion:
    """Fuse consecutive elementwise nests whose iteration counts provably agree.

    ``params`` are the kernel's declared array names (never contracted); ``shape_tables``
    are the shared name -> shape dicts whose producer entries are dropped on contraction;
    ``local_dtypes`` loses the producer's entry and gains the fused scalar's.
    """

    __slots__ = (
        "blocked",
        "counter",
        "header_loads",
        "loads_at",
        "local_dtypes",
        "params",
        "stores_at",
        "tables",
        "used",
    )

    def __init__(
        self,
        *,
        params: set[str],
        shape_tables: Sequence[dict[str, Any]],
        local_dtypes: dict[str, str] | None = None,
        blocked: set[str] | None = None,
    ) -> None:
        self.params = params
        self.tables: list[dict[str, Any]] = []
        seen: set[int] = set()
        for t in shape_tables:
            if id(t) not in seen:
                seen.add(id(t))
                self.tables.append(t)
        self.local_dtypes = local_dtypes if local_dtypes is not None else {}
        self.blocked = blocked or set()
        self.counter = 0
        self.used: set[str] = set(params) | self.blocked
        for t in self.tables:
            self.used |= set(t)
        #: Per name, the top-level statements (by identity) that load it, with those Load Names, and that store it.
        #: ``apply`` replaces the fused statements and never edits another, so it keeps both current and a guard
        #: reads the function's names without walking it once per attempt.
        self.loads_at: dict[str, dict[int, list[ast.Name]]] = {}
        self.stores_at: dict[str, dict[int, ast.stmt]] = {}
        #: Load Names outside the function body (arguments, decorators, return annotation).
        self.header_loads: dict[str, list[ast.Name]] = {}

    def index(self, stmt: ast.stmt) -> None:
        """Record the Load and Store Names of ``stmt``, now in the function body."""
        for n in walk_nodes(stmt):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                self.loads_at.setdefault(n.id, {}).setdefault(id(stmt), []).append(n)
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                self.stores_at.setdefault(n.id, {})[id(stmt)] = stmt

    def unindex(self, stmt: ast.stmt) -> None:
        """Forget ``stmt``, cut from the function body."""
        for n in walk_nodes(stmt):
            if isinstance(n, ast.Name):
                self.loads_at.get(n.id, {}).pop(id(stmt), None)
                self.stores_at.get(n.id, {}).pop(id(stmt), None)

    def tree_loads(self, name: str) -> list[ast.Name]:
        """``loads(tree, name)`` from the index."""
        return [*self.header_loads.get(name, ()), *(n for ns in self.loads_at.get(name, {}).values() for n in ns)]

    def fresh(self, prefix: str) -> str:
        while True:
            self.counter += 1
            cand = f"{prefix}{self.counter}"
            if cand not in self.used:
                self.used.add(cand)
                return cand

    def run(self, tree: ast.FunctionDef) -> int:
        """Fuse greedily to a fixpoint over ``tree.body``; returns the fusion count."""
        self.used |= {n.id for n in walk_nodes(tree) if isinstance(n, ast.Name)}
        self.header_loads = {}
        self.loads_at = {}
        self.stores_at = {}
        for stmt in tree.body:
            self.index(stmt)
        for field_name, value in ast.iter_fields(tree):
            if field_name != "body":
                for part in value if isinstance(value, list) else [value]:
                    if isinstance(part, ast.AST):
                        for n in loads_all(part):
                            self.header_loads.setdefault(n.id, []).append(n)
        fusions = 0
        changed = True
        while changed:
            changed = False
            for i, stmt in enumerate(tree.body):
                producer = parse_nest(stmt)
                if producer is None or producer.is_reduction:
                    continue  # a reduction nest is a consumer here, never a producer
                if self.try_fuse(tree, i, producer):
                    fusions += 1
                    changed = True
                    break
        if fusions:
            # The fused nests are new nodes: one fix at the end, not a whole-tree walk per fusion.
            ast.fix_missing_locations(tree)
        return fusions

    def try_fuse(self, tree: ast.FunctionDef, i: int, producer: Nest) -> bool:
        body = tree.body
        j = i + 1
        while j < len(body) and is_alloc_marker(body[j]):
            j += 1
        if j >= len(body):
            return False
        consumer = parse_nest(body[j])
        if consumer is None:
            return False
        pn = producer.store_base
        if pn in self.params or pn in self.blocked or pn == consumer.store_base:
            return False
        if not self.guards(tree, i, j, producer, consumer, pn):
            return False
        plan = self.axis_plan(producer, consumer, pn)
        if plan is None:
            return False
        self.apply(tree, i, j, producer, consumer, plan, pn)
        return True

    def guards(self, tree: ast.FunctionDef, i: int, j: int, producer: Nest, consumer: Nest, pn: str) -> bool:
        # The producer is read ONLY inside the consumer nest (single consumer -- fusing
        # while other reads remain would recompute or go stale), and only through
        # subscripts inside its innermost body (never a bound, never a bare whole-array read).
        in_consumer = {id(n) for n in walk_nodes(consumer.node) if isinstance(n, ast.Name)}
        prod_store = store_subscript(producer.tail[0])
        prod_base_id = id(prod_store.value) if prod_store is not None else -1
        if any(id(n) not in in_consumer and id(n) != prod_base_id for n in self.tree_loads(pn)):
            return False
        subscript_bases = {
            id(sub.value)
            for sub in walk_nodes(consumer.node)
            if isinstance(sub, ast.Subscript) and subscript_base(sub) == pn
        }
        if any(id(n) not in subscript_bases for n in loads(consumer.node, pn)):
            return False
        body_ids = {id(n) for s in consumer.body for n in walk_nodes(s)}
        if any(
            isinstance(sub, ast.Subscript) and subscript_base(sub) == pn and id(sub) not in body_ids
            for sub in walk_nodes(consumer.node)
        ):
            return False
        # No other assignment to the producer may exist besides its allocation marker(s).
        if any(
            stmt is not producer.node and not is_alloc_marker(stmt, pn) for stmt in self.stores_at.get(pn, {}).values()
        ):
            return False
        # Producer dependences: no self-read (discounting the store target's own base name),
        # no read of the consumer's output (fused, it would see per-iteration fresh values),
        # no consumer write of the producer, and no cross-read of either nest's scalar temps.
        store_target = store_subscript(producer.tail[0])
        if any(n is not store_target.value for n in loads(producer.node, pn) if store_target is not None):
            return False
        if consumer.store_base in read_bases(producer.node) or pn in written_bases(consumer.node):
            return False
        prod_loads = {
            n.id
            for s in producer.body
            for n in walk_nodes(s)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
        }
        cons_loads = {
            n.id for n in walk_nodes(consumer.node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
        }
        if consumer.store_base in prod_loads:
            return False  # bare whole-array read of the consumer's output, not a subscript
        if set(producer.scalars) & cons_loads or set(consumer.scalars) & prod_loads:
            return False
        if set(producer.scalars) & set(consumer.scalars):
            return False
        # Intervening allocation markers must not rebind a name either nest's bounds read:
        # the canonical count is evaluated at the consumer's position, after them.
        bound_names = {
            nm for nest in (producer, consumer) for a in nest.axes for nm in (set(a.low[1]) | set(a.span[1]))
        }
        return all(
            not (isinstance(body_k, ast.Assign) and body_k.targets[0].id in bound_names)  # type: ignore[attr-defined]
            for body_k in tree.body[i + 1 : j]
        )

    def axis_plan(self, producer: Nest, consumer: Nest, pn: str) -> list[Plan] | None:
        """Per-axis canonical emission, or None when any axis cannot be proved to match.

        Mode ``"t"``: both spans divide by their step exactly and give the same count --
        emit ``0:count:1``. Mode ``"v"``: spans and steps are identical but do not divide
        exactly -- emit ``0:span:step`` with the original step. Mixed or differing counts
        refuse. The producer's write index and every consumer read of it must then agree
        as affine forms over the emitted variable, axis by axis (no permutation).
        """
        if len(producer.axes) != len(consumer.axes):
            return None
        store = store_subscript(producer.tail[0])
        if store is None or len(slice_elts(store)) != len(producer.axes):
            return None
        reads = [
            sub
            for s in consumer.body
            for sub in walk_nodes(s)
            if isinstance(sub, ast.Subscript) and subscript_base(sub) == pn and not isinstance(sub.ctx, ast.Store)
        ]
        if any(len(slice_elts(r)) != len(producer.axes) for r in reads):
            return None
        plan: list[Plan] = []
        for idx, (pa, ca) in enumerate(zip(producer.axes, consumer.axes, strict=True)):
            p_count = affine_exact_div(pa.span, pa.step)
            c_count = affine_exact_div(ca.span, ca.step)
            emitted = self.fresh("__lft")
            if p_count is not None and c_count is not None and p_count == c_count:
                mode, stop, step = "t", p_count, 1
                p_var: Affine = norm(pa.low[0], {**pa.low[1], emitted: pa.step})
                c_var: Affine = (ca.low[0], {**ca.low[1], emitted: ca.step})
                c_var = norm(c_var[0], c_var[1])
            elif pa.span == ca.span and pa.step == ca.step:
                mode, stop, step = "v", pa.span, pa.step
                p_var = norm(pa.low[0], {**pa.low[1], emitted: 1})
                c_var = norm(ca.low[0], {**ca.low[1], emitted: 1})
            else:
                return None
            write_idx = affine_of(slice_elts(store)[idx])
            if write_idx is None:
                return None
            write_t = compose_var(write_idx, pa.var, p_var)
            # A producer that writes one cell for every iteration (slope 0 over the emitted
            # variable) leaves the consumer reading the LAST write in the unfused code --
            # fusing would hand it each iteration's value instead. Refuse.
            if write_t is None or write_t[1].get(emitted, 0) == 0:
                return None
            for r in reads:
                read_idx = affine_of(slice_elts(r)[idx])
                if read_idx is None:
                    return None
                if compose_var(read_idx, ca.var, c_var) != write_t:
                    return None
            plan.append(Plan(emitted=emitted, mode=mode, stop=stop, step=step, prod_index=p_var, cons_index=c_var))
        return plan

    def apply(
        self, tree: ast.FunctionDef, i: int, j: int, producer: Nest, consumer: Nest, plan: list[Plan], pn: str
    ) -> None:
        tmp = self.fresh("__lfv")
        # Producer side: loop variables become their affine maps; the store becomes the
        # scalar local every fused consumer read will take instead.
        prod_stmts: list[ast.stmt] = [copy.deepcopy(s) for s in producer.body]
        prod_map = {pa.var: affine_expr(pl.prod_index) for pa, pl in zip(producer.axes, plan, strict=True)}
        for s in prod_stmts:
            Substitutor(prod_map).visit(s)
        store_stmt = prod_stmts[-1]
        assert isinstance(store_stmt, ast.Assign)
        store_stmt.targets = [store_(tmp)]
        # Consumer side: loop variables through their maps, then producer reads -> scalar.
        cons_stmts: list[ast.stmt] = [copy.deepcopy(s) for s in consumer.body]
        cons_map = {ca.var: affine_expr(pl.cons_index) for ca, pl in zip(consumer.axes, plan, strict=True)}
        for s in cons_stmts:
            Substitutor(cons_map).visit(s)
            ProducerReadDropper(pn, tmp).visit(s)
        fused_body = prod_stmts + cons_stmts

        def canonical_for(pl: Plan, inner: list[ast.stmt]) -> ast.For:
            if pl.mode == "t":
                call = ast.Call(func=name_("range"), args=[affine_expr(pl.stop)], keywords=[])
            elif pl.step == 1:
                call = ast.Call(func=name_("range"), args=[const_(0), affine_expr(pl.stop)], keywords=[])
            else:
                call = ast.Call(
                    func=name_("range"), args=[const_(0), affine_expr(pl.stop), const_(pl.step)], keywords=[]
                )
            return ast.For(target=store_(pl.emitted), iter=call, body=inner, orelse=[])

        # Rebuild the canonical nest, innermost axis first. A nested-reduction consumer
        # keeps its init statements in the outer body, ahead of the reduction loop.
        current: ast.For | None = None
        outer_plans = plan
        if consumer.prefix:
            prefix_stmts: list[ast.stmt] = [copy.deepcopy(s) for s in consumer.prefix]
            for s in prefix_stmts:
                Substitutor(cons_map).visit(s)
            red_for = canonical_for(plan[-1], fused_body)
            outer_body: list[ast.stmt] = [*prefix_stmts, red_for]
            outer_plans = plan[:-1]
            current = None
            for pl in reversed(outer_plans):
                current = canonical_for(pl, [current] if current else outer_body)
        else:
            for pl in reversed(plan):
                current = canonical_for(pl, [current] if current else fused_body)
        assert current is not None
        body = tree.body
        for gone in (body[i], body[j], *(s for s in body if is_alloc_marker(s, pn))):
            self.unindex(gone)
        self.index(current)
        body[j] = current
        del body[i]
        # Contract the producer: drop its allocation marker(s) and shape-table entries.
        body[:] = [s for s in body if not is_alloc_marker(s, pn)]
        for t in self.tables:
            t.pop(pn, None)
        dtype = self.local_dtypes.pop(pn, None)
        if dtype:
            self.local_dtypes[tmp] = dtype

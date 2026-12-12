# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Fusion of sibling loops that pass a local array through each iteration, with reduction interchange (issue #272).

``loop_fusion`` fuses perfect element-wise nests. What it leaves behind are chains whose consumer is a reduction
(``np.sum(x, axis=k)`` lowers to ``out[i, j] = 0`` followed by an accumulator loop) or whose producer is one, and
chains consumed by two nests. This pass handles them with three rewrites, each guarded by a dependence check:

1. **Fuse sibling loops.** Two ``for`` loops with the same ``range`` header merge into one, the later body after the
   earlier one, when every array either of them writes and the other touches is indexed, in every access of both
   loops, by the loop variable itself at one common subscript position. Different iterations then touch different
   elements and only same-iteration dependences remain, which the merged body keeps in order. The earlier loop may sink
   past statements it is independent of. A pair fuses only when the earlier loop writes a local array the later one
   reads, so unrelated loops stay apart. The pass recurses into the merged body, so ``i``, ``j`` and ``k`` levels fuse
   in turn.
2. **Interchange a reduction.** ``for k: out[..k..] = 0; for j: out[..k..] += e(j, k)`` becomes
   ``for k: out[..k..] = 0`` and ``for j: for k: out[..k..] += e(j, k)``. Every accumulator is touched by one ``k`` only
   and still sums in ``j`` order, so the result is bitwise unchanged. It is applied only when it lets a producer loop
   over ``j`` fuse into the reduction.
3. **Contract to a scalar.** A local array whose every mention sits in one loop body, each subscripted by exactly the
   enclosing loop variables, and whose first mention there is a plain store, becomes a scalar local.

Refuse, never guess: a pair or array that cannot be proved legal stays as it is, which is still correct output.
"""

import ast
import copy
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from hpcagent_bench.translators.numpyto_common.ast_build import name_, statement_lists, store_, walk_nodes
from hpcagent_bench.translators.numpyto_common.ir import numpy_origin, tag_numpy_origin
from hpcagent_bench.translators.numpyto_common.lowering.loop_fusion import (
    Substitutor,
    is_alloc_marker,
    slice_elts,
    subscript_base,
)

__all__ = ["NestFusion"]


@dataclass(slots=True)
class Footprint:
    """What a statement list touches: names read and written, loop variables bound, subscripted accesses per array."""

    reads: set[str] = field(default_factory=set)
    writes: set[str] = field(default_factory=set)
    loop_vars: set[str] = field(default_factory=set)
    bare: set[str] = field(default_factory=set)  # names used other than as a subscript base
    accesses: dict[str, list[ast.Subscript]] = field(default_factory=dict)
    call_args: set[str] = field(default_factory=set)  # bare names passed to a call
    jumps: bool = False  # break / continue / return / raise / while: the iteration order is observable


def footprint(stmts: Sequence[ast.stmt], arrays: set[str]) -> Footprint:
    """The footprint of ``stmts``; an array passed whole to a call counts as written by it."""
    fp = Footprint()
    for stmt in stmts:
        nodes = list(walk_nodes(stmt))
        bases = {id(n.value) for n in nodes if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)}
        targets = {id(n.target) for n in nodes if isinstance(n, ast.For)}
        for node in nodes:
            note(fp, node, bases, targets)
    fp.writes |= fp.call_args & arrays
    return fp


def note(fp: Footprint, node: ast.AST, bases: set[int], targets: set[int]) -> None:
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        fp.accesses.setdefault(node.value.id, []).append(node)
        (fp.writes if isinstance(node.ctx, ast.Store) else fp.reads).add(node.value.id)
    elif isinstance(node, ast.Name) and id(node) not in bases:
        if id(node) in targets:
            fp.loop_vars.add(node.id)
            return
        fp.bare.add(node.id)
        (fp.writes if isinstance(node.ctx, ast.Store) else fp.reads).add(node.id)
    elif isinstance(node, ast.AugAssign):
        base = subscript_base(node.target) or (node.target.id if isinstance(node.target, ast.Name) else None)
        if base is not None:
            fp.reads.add(base)
    elif isinstance(node, ast.Call):
        fp.call_args.update(arg.id for arg in node.args if isinstance(arg, ast.Name))
    elif isinstance(node, (ast.Break, ast.Continue, ast.Return, ast.Raise, ast.While)):
        fp.jumps = True


def independent(first: Footprint, second: Footprint) -> bool:
    """No name is written by one and touched by the other: the two statements commute."""
    return not (
        first.writes & (second.reads | second.writes | second.loop_vars)
        or second.writes & (first.reads | first.loop_vars)
    )


def header(loop: ast.For) -> str | None:
    """The loop's ``range(...)`` header as text, ``None`` for any other loop."""
    call = loop.iter
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "range"):
        return None
    if call.keywords or loop.orelse or not isinstance(loop.target, ast.Name):
        return None
    return ast.dump(call)


def loop_var(loop: ast.For) -> str:
    assert isinstance(loop.target, ast.Name)
    return loop.target.id


def partitioned(accesses: Sequence[tuple[ast.Subscript, str]]) -> bool:
    """Every access names its loop variable, bare, at one common subscript position."""
    common: set[int] | None = None
    for sub, var in accesses:
        here = {q for q, elt in enumerate(slice_elts(sub)) if isinstance(elt, ast.Name) and elt.id == var}
        common = here if common is None else common & here
        if not common:
            return False
    return True


def binds_once(loop: ast.For) -> bool:
    """The loop variable is bound by this loop only, and never assigned in the body."""
    var = loop_var(loop)
    binders = sum(
        isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == var for n in walk_nodes(loop)
    )
    stores = sum(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id == var for n in walk_nodes(loop))
    return binders == 1 and stores == 1


def is_init(stmt: ast.stmt) -> bool:
    """``X[...] = e`` where ``e`` reads no element and calls nothing."""
    return (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and subscript_base(stmt.targets[0]) is not None
        and not any(isinstance(n, (ast.Subscript, ast.Call)) for n in walk_nodes(stmt.value))
    )


def is_accumulate(stmt: ast.stmt) -> bool:
    """``X[...] = e`` or ``X[...] += e``."""
    if isinstance(stmt, ast.Assign):
        return len(stmt.targets) == 1 and subscript_base(stmt.targets[0]) is not None
    return isinstance(stmt, ast.AugAssign) and subscript_base(stmt.target) is not None


def marker_name(stmt: ast.AST) -> str | None:
    """The array an allocation marker declares, else ``None``."""
    if isinstance(stmt, ast.Assign) and is_alloc_marker(stmt) and isinstance(stmt.targets[0], ast.Name):
        return stmt.targets[0].id
    return None


def carry_notes(sources: Sequence[ast.stmt], target: ast.stmt) -> None:
    """Give ``target`` the numpy-origin notes of the loops it replaces (a note rides on its statement)."""
    notes = list(dict.fromkeys(note for stmt in sources if (note := numpy_origin(stmt)) is not None))
    if notes:
        tag_numpy_origin([target], "; ".join(notes))


class ScalarRewriter(ast.NodeTransformer):
    """Replace every ``X[...]`` by the scalar local that holds it."""

    def __init__(self, array: str, scalar: str) -> None:
        self.array = array
        self.scalar = scalar

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        if subscript_base(node) == self.array:
            return ast.Name(id=self.scalar, ctx=node.ctx)
        visited = self.generic_visit(node)
        assert isinstance(visited, ast.expr)
        return visited


class NestFusion:
    """Fuse sibling loops through local arrays, interchange reductions to enable it, contract what dies.

    ``params`` are the kernel's declared array names (never contracted), ``shape_tables`` the shared name -> shape
    dicts whose entries of a contracted array are dropped, ``local_dtypes`` loses the array's entry and gains the
    scalar's.
    """

    __slots__ = ("arrays", "blocked", "counter", "footprints", "local_dtypes", "locals", "params", "tables", "used")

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
        for table in shape_tables:
            if id(table) not in seen:
                seen.add(id(table))
                self.tables.append(table)
        self.local_dtypes = local_dtypes if local_dtypes is not None else {}
        self.blocked = blocked or set()
        self.counter = 0
        self.used: set[str] = set(params) | self.blocked
        self.arrays: set[str] = set()
        self.locals: set[str] = set()
        self.footprints: dict[int, tuple[ast.stmt, Footprint]] = {}

    def local_arrays(self) -> set[str]:
        return {name for table in self.tables for name in table} - self.params - self.blocked

    def fresh(self) -> str:
        while True:
            self.counter += 1
            candidate = f"__nfs{self.counter}"
            if candidate not in self.used:
                self.used.add(candidate)
                return candidate

    def run(self, tree: ast.FunctionDef) -> int:
        """Fuse, interchange and contract to a fixpoint over ``tree.body``; returns the rewrite count."""
        self.used |= {n.id for n in walk_nodes(tree) if isinstance(n, ast.Name)}
        self.locals = self.local_arrays()
        self.footprints.clear()
        self.arrays = self.locals | self.params
        for table in self.tables:
            self.used |= set(table)
        count = self.process(tree.body)
        count += self.contract_all(tree)
        ast.fix_missing_locations(tree)
        return count

    def process(self, stmts: list[ast.stmt]) -> int:
        count = 0
        while self.interchange_to_fuse(stmts):
            count += 1
        count += self.fuse_all(stmts)
        for stmt in stmts:
            if isinstance(stmt, ast.For):
                count += self.process(stmt.body)
        return count

    def fuse_all(self, stmts: list[ast.stmt]) -> int:
        """One left-to-right sweep: each loop tries to absorb the nearest earlier loop of the same header; a merged
        loop is tried again as a consumer. Every merge removes a loop, so the sweep ends."""
        count = 0
        b = 1
        while b < len(stmts):
            later = stmts[b]
            key = header(later) if isinstance(later, ast.For) else None
            fused = None
            for a in range(b - 1, -1, -1) if key is not None else ():
                earlier = stmts[a]
                if isinstance(earlier, ast.For) and header(earlier) == key:
                    fused = self.fuse_pair(stmts, a, b)
                    if fused is not None:
                        break
            if fused is None:
                b += 1
                continue
            stmts[:] = fused
            count += 1
            b = max(b - 1, 1)
        return count

    def foot(self, stmt: ast.stmt) -> Footprint:
        """The footprint of ``stmt``, computed once: a statement is never mutated, a merge builds a new one."""
        cached = self.footprints.get(id(stmt))
        if cached is None or cached[0] is not stmt:
            cached = (stmt, footprint([stmt], self.arrays))
            self.footprints[id(stmt)] = cached
        return cached[1]

    def interchange_to_fuse(self, stmts: list[ast.stmt]) -> bool:
        """Interchange one reduction loop when that lets an earlier loop fuse into it; commit only on success."""
        for b, stmt in enumerate(stmts):
            swapped = self.interchange(stmt) if isinstance(stmt, ast.For) else None
            if swapped is None:
                continue
            trial = [*stmts[:b], swapped[0], swapped[1], *stmts[b + 1 :]]
            for a in range(b, -1, -1):
                fused = self.fuse_pair(trial, a, b + 1)
                if fused is not None:
                    stmts[:] = fused
                    return True
        return False

    def fuse_pair(self, stmts: list[ast.stmt], a: int, b: int) -> list[ast.stmt] | None:
        """``stmts`` with loop ``a`` merged into loop ``b`` (the earlier body first), or ``None`` when not provable."""
        first, second = stmts[a], stmts[b]
        if not (isinstance(first, ast.For) and isinstance(second, ast.For)):
            return None
        key = header(first)
        if key is None or key != header(second):
            return None
        fa, fb = self.foot(first), self.foot(second)
        if not fa.writes & fb.reads & self.locals:
            return None
        if not self.pair_legal(first, second, fa, fb):
            return None
        if any(not independent(fa, self.foot(between)) for between in stmts[a + 1 : b]):
            return None
        var = self.merged_var(fa, fb, loop_var(first), loop_var(second))
        bodies = [
            [Substitutor({loop_var(loop): name_(var)}).visit(copy.deepcopy(s)) for s in loop.body]
            for loop in (first, second)
        ]
        merged = ast.For(target=store_(var), iter=copy.deepcopy(first.iter), body=[*bodies[0], *bodies[1]], orelse=[])
        carry_notes([first, second], merged)
        return [*stmts[:a], *stmts[a + 1 : b], merged, *stmts[b + 1 :]]

    def merged_var(self, fa: Footprint, fb: Footprint, avar: str, bvar: str) -> str:
        """The merged loop's variable: one of the two when the other body does not already use that name, else fresh."""
        if avar == bvar or avar not in fb.reads | fb.writes | fb.loop_vars:
            return avar
        if bvar not in fa.reads | fa.writes | fa.loop_vars:
            return bvar
        return self.fresh()

    def pair_legal(self, first: ast.For, second: ast.For, fa: Footprint, fb: Footprint) -> bool:
        avar, bvar = loop_var(first), loop_var(second)
        if fa.jumps or fb.jumps or not binds_once(first) or not binds_once(second):
            return False
        arrays = self.arrays
        if not fa.writes & fb.reads & self.locals:
            return False
        for name in (fa.writes & (fb.reads | fb.writes)) | (fb.writes & fa.reads):
            if name not in arrays or name in fa.bare or name in fb.bare:
                return False
            accesses = [(sub, avar) for sub in fa.accesses.get(name, [])]
            accesses += [(sub, bvar) for sub in fb.accesses.get(name, [])]
            if not partitioned(accesses):
                return False
        return True

    def interchange(self, loop: ast.For) -> tuple[ast.For, ast.For] | None:
        """``(init loop, interchanged reduction)`` for ``for k: inits; for j: acc(j, k)``, ``None`` when not provable."""
        if header(loop) is None or len(loop.body) < 2 or not isinstance(loop.body[-1], ast.For):
            return None
        *inits, inner = loop.body
        assert isinstance(inner, ast.For)
        kvar = loop_var(loop)
        if header(inner) is None or loop_var(inner) == kvar or not binds_once(loop):
            return None
        if not all(is_init(s) for s in inits) or not all(is_accumulate(s) for s in inner.body):
            return None
        fi, fp = footprint(inits, self.arrays), footprint(inner.body, self.arrays)
        # A Name stored or read in the loop header of j must not be k (a triangular nest cannot swap).
        if any(isinstance(n, ast.Name) and n.id == kvar for n in walk_nodes(inner.iter)):
            return None
        if fp.writes - self.locals - self.params or fp.jumps or fi.jumps:
            return None
        for name in fp.writes | fi.writes:
            if name in fp.bare or name in fi.bare:
                return None
            if not partitioned([(sub, kvar) for sub in fi.accesses.get(name, []) + fp.accesses.get(name, [])]):
                return None
        if loop_var(inner) in fi.reads | fi.writes | fi.loop_vars:
            return None
        init_loop = ast.For(target=store_(kvar), iter=copy.deepcopy(loop.iter), body=inits, orelse=[])
        k_loop = ast.For(target=store_(kvar), iter=copy.deepcopy(loop.iter), body=inner.body, orelse=[])
        j_loop = ast.For(target=store_(loop_var(inner)), iter=copy.deepcopy(inner.iter), body=[k_loop], orelse=[])
        carry_notes([loop], init_loop)
        return init_loop, j_loop

    def contract_all(self, tree: ast.FunctionDef) -> int:
        """Contract, in one sweep, every local array that lives inside a single loop body; the count.

        Contracting one array changes no other array's mention count, so one count taken up front stays valid."""
        mentions = Counter(n.id for n in walk_nodes(tree) if isinstance(n, ast.Name))
        mentions.subtract(Counter(name for n in walk_nodes(tree) if (name := marker_name(n)) is not None))
        gone: set[str] = set()
        self.contract_in(tree.body, [], mentions, gone)
        if gone:
            for block in statement_lists(tree):
                block[:] = [s for s in block if marker_name(s) not in gone]
        return len(gone)

    def contract_in(self, stmts: list[ast.stmt], chain: list[str], mentions: Counter[str], gone: set[str]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name):
                inner_chain = [*chain, stmt.target.id]
                self.contract_loop(stmt, inner_chain, mentions, gone)
                self.contract_in(stmt.body, inner_chain, mentions, gone)

    def contract_loop(self, loop: ast.For, chain: list[str], mentions: Counter[str], gone: set[str]) -> None:
        """Contract every local array that lives only inside ``loop``'s body; ``mentions`` excludes markers."""
        inside = Counter(n.id for s in loop.body for n in walk_nodes(s) if isinstance(n, ast.Name))
        for name in sorted((self.locals - gone) & inside.keys()):
            if inside[name] != mentions[name] or not self.confined(loop, chain, name):
                continue
            scalar = self.fresh()
            rewriter = ScalarRewriter(name, scalar)
            loop.body[:] = [rewriter.visit(s) for s in loop.body]
            gone.add(name)
            for table in self.tables:
                table.pop(name, None)
            dtype = self.local_dtypes.pop(name, None)
            if dtype:
                self.local_dtypes[scalar] = dtype

    def declared_ranks(self, name: str) -> set[int]:
        """Ranks the shape tables give ``name``: every table entry that is a flat shape tuple."""
        return {
            len(shape)
            for table in self.tables
            if isinstance(shape := table.get(name), (tuple, list)) and all(isinstance(e, (str, int)) for e in shape)
        }

    def confined(self, loop: ast.For, chain: list[str], name: str) -> bool:
        """Every access is ``name[v1, ..., vp]`` over the ``p`` innermost enclosing loop variables, and the first
        statement of the body touching ``name`` is a plain top-level store that does not read it."""
        accesses = [
            n for s in loop.body for n in walk_nodes(s) if isinstance(n, ast.Subscript) and subscript_base(n) == name
        ]
        # A bare mention (a whole-array use) is a Name that is not a subscript base.
        if not accesses or sum(
            isinstance(n, ast.Name) and n.id == name for s in loop.body for n in walk_nodes(s)
        ) != len(accesses):
            return False
        rank = len(slice_elts(accesses[0]))
        # The accesses must index every axis: a row view of a higher-rank array is not an element.
        if rank > len(chain) or self.declared_ranks(name) != {rank}:
            return False
        expected = chain[-rank:]
        for sub in accesses:
            elts = slice_elts(sub)
            if [e.id if isinstance(e, ast.Name) else None for e in elts] != expected:
                return False
        # A write-only array is a dead store, not a temp passed through the loop: contracted, its scalar loses the
        # element type the emitter infers from the array's stores (cloudsc's llflag, declared float and set True).
        if not any(isinstance(sub.ctx, ast.Load) for sub in accesses):
            return False
        first = next(s for s in loop.body if any(isinstance(n, ast.Name) and n.id == name for n in walk_nodes(s)))
        if not (isinstance(first, ast.Assign) and len(first.targets) == 1 and subscript_base(first.targets[0]) == name):
            return False
        return not any(isinstance(n, ast.Name) and n.id == name for n in walk_nodes(first.value))

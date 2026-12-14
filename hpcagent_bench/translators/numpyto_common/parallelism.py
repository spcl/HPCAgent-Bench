"""Timestep-loop detection carried on the IR.

A *source-form* judgement (not a dependence analysis): a ``for t in
range(TSTEPS)`` loop steps time -- each iteration depends on the last -- so it
must stay rolled (never unrolled or vectorized). The imperative backends
(C / Fortran) emit loops regardless.
"""

import ast
from collections.abc import Sequence

from hpcagent_bench.translators.numpyto_common.ast_build import walk_nodes
from hpcagent_bench.translators.numpyto_common.ir import KernelIR

__all__ = [
    "AUG_REDUCTION_OP",
    "MAX_NAMES",
    "MIN_NAMES",
    "TIMESTEP_SYMBOLS",
    "UnsupportedParallelError",
    "accumulator_observed",
    "any_parallelizable_loop",
    "assigns_a_live_out_scalar",
    "bare_axes",
    "bare_store_names",
    "body_scalars",
    "call_leaf",
    "collapsible_depth",
    "has_carried_scalar",
    "has_indirect_scatter",
    "index_exprs",
    "index_is_indirect",
    "is_range_for",
    "is_timestep_loop",
    "load_names",
    "loop_index",
    "loop_is_parallel_safe",
    "loop_reduction",
    "omp_private_scalars",
    "range_args",
    "range_bound_names",
    "range_step_sign",
    "reads_acc",
    "reads_before_write",
    "reads_name",
    "reduction_op",
    "require_parallelizable",
    "scalar_accumulators",
    "scalars_live_after",
    "statements_after",
    "store_targets",
    "subscript_idx_safe",
    "written_arrays",
    "written_partition_consistent",
]

#: Symbol-name fragments that mark a time-stepping loop bound (HPCAgent-Bench /
#: polybench convention). Matched case-insensitively as a substring of the symbol
#: name, so ``TSTEPS`` / ``tsteps`` / ``NITER`` / ``n_niter_outer`` all count. A
#: separator inside the fragment breaks it: ``t_steps`` does NOT match, because no
#: entry below is a substring of it.
TIMESTEP_SYMBOLS: tuple[str, ...] = (
    "TSTEPS",
    "TSTEP",
    "TIMESTEPS",
    "TMAX",
    "NITER",
    "NSTEPS",
    "NTIMESTEPS",
    "NTIME",
)


def range_bound_names(node: ast.For) -> set[str] | None:
    """Names referenced in the ``range(...)`` bounds of a ``for`` loop, or
    ``None`` if the loop is not a ``for x in range(...)``."""
    it = node.iter
    if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"):
        return None
    names = set()
    for arg in it.args:
        for sub in walk_nodes(arg):
            if isinstance(sub, ast.Name):
                names.add(sub.id)
    return names


def is_timestep_loop(node: ast.AST, timestep_symbols: tuple[str, ...] = TIMESTEP_SYMBOLS) -> bool:
    """True when ``node`` is a ``for`` loop whose range bound references a
    time-stepping symbol (so it must stay rolled, never unrolled)."""
    if not isinstance(node, ast.For):
        return False
    names = range_bound_names(node)
    if not names:
        return False
    syms = tuple(s.lower() for s in timestep_symbols)
    return any(s in nm.lower() for nm in names for s in syms)


# Parallel-loop analysis (OpenMP parallel-scope emission).
#
# A *source-form* dependence check (not a full polyhedral analysis): decide,
# from a loop's AST alone, whether ``for idx in range(...)`` can be emitted as a
# ``#pragma omp parallel for`` -- possibly with a ``reduction(op:acc)`` clause --
# without changing results. Errs toward serial: anything not proven independent
# stays a plain loop. The imperative backends (C / Fortran) consume these; the
# same predicates gate numba's ``prange`` (single source of truth).


class UnsupportedParallelError(NotImplementedError):
    """The kernel cannot be soundly emitted as an OpenMP-parallel region without
    an atomic (a data-dependent / colliding scatter) or has no parallelizable
    loop at all. The parallel emit variant raises this and the emit fails: the serial
    target is requested by name, never substituted."""


def index_exprs(sub: ast.Subscript) -> list[ast.expr]:
    """The per-axis index expressions of a subscript (``A[i, j]`` -> ``[i, j]``)."""
    sl = sub.slice
    return list(sl.elts) if isinstance(sl, ast.Tuple) else [sl]


def reads_name(node: ast.AST, name: str) -> bool:
    """True when ``name`` is referenced anywhere in ``node``."""
    return any(isinstance(n, ast.Name) and n.id == name for n in walk_nodes(node))


def is_range_for(node: ast.AST) -> bool:
    """True for a plain ``for <name> in range(...)`` loop (single-name target)."""
    return (
        isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and isinstance(node.iter, ast.Call)
        and isinstance(node.iter.func, ast.Name)
        and node.iter.func.id == "range"
    )


def loop_index(node: ast.For) -> str:
    """The loop variable of a ``for <name> in ...`` loop."""
    if not isinstance(node.target, ast.Name):
        raise TypeError(f"loop target {ast.unparse(node.target)} is not a single name")
    return node.target.id


def range_args(node: ast.For) -> list[ast.expr]:
    """The arguments of the ``range(...)`` a ``for`` loop iterates."""
    if not isinstance(node.iter, ast.Call):
        raise TypeError(f"loop iterable {ast.unparse(node.iter)} is not a call")
    return node.iter.args


def subscript_idx_safe(sub: ast.Subscript, idx: str) -> bool:
    """A subscript of a WRITTEN array is cross-iteration independent under a
    parallel loop on ``idx`` iff ``idx`` appears as a BARE index in >=1 axis and
    never in a derived form. Iteration ``i`` then only ever touches the ``i``-th
    slice, so reordering iterations cannot make one read a cell another wrote.

    Refused (returns False):
    * ``idx`` shifted / scaled (``A[i-1]``, ``A[2*i]``) -- a stencil straddles iterations;
    * ``idx`` inside a data-dependent index (``A[perm[i]]``) -- unknown collision pattern;
    * ``idx`` absent (``out[0]``, ``A[j]``) -- a same-cell write every iteration (reduction).
    """
    bare = False
    for e in index_exprs(sub):
        if isinstance(e, ast.Name) and e.id == idx:
            bare = True
            continue
        if reads_name(e, idx):
            return False  # idx appears, but not as a bare axis index.
    return bare


def store_targets(node: ast.AST) -> list[ast.expr]:
    """Every expression an Assign / AugAssign ``node`` stores to, a tuple or list target unpacked: dwt2d's
    ``out[:h, :h], out[h:2 * h, :h] = ...`` stores ``out`` twice, which a top-level-only walk did not see."""
    if isinstance(node, ast.Assign):
        pending: list[ast.expr] = list(node.targets)
    elif isinstance(node, ast.AugAssign):
        pending = [node.target]
    else:
        return []
    flat: list[ast.expr] = []
    while pending:
        target = pending.pop()
        if isinstance(target, (ast.Tuple, ast.List)):
            pending.extend(target.elts)
        elif isinstance(target, ast.Starred):
            pending.append(target.value)
        else:
            flat.append(target)
    return flat


def written_arrays(body: ast.AST) -> set[str]:
    """Names of arrays written (via a subscript store or aug-store) anywhere in ``body``."""
    out: set[str] = set()
    for n in walk_nodes(body):
        for t in store_targets(n):
            if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                out.add(t.value.id)
    return out


def load_names(node: ast.AST) -> set[str]:
    """Bare names READ (Load context) anywhere in ``node``."""
    return {n.id for n in walk_nodes(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def bare_store_names(node: ast.AST) -> set[str]:
    """Names bound by a bare-Name store (assignment / loop target) in ``node`` --
    scalar variables, not subscript element stores."""
    return {n.id for n in walk_nodes(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def reads_before_write(stmts: Sequence[ast.stmt], scalars: set[str], defined: set[str]) -> bool:
    """True if some scalar in ``scalars`` is READ before it is WRITTEN, in execution
    order over ``stmts`` (a loop-carried scalar: the read observes a prior iteration's
    value). ``defined`` is the set already bound on entry. Conservative across control
    flow: a definition inside one ``if`` branch or a (possibly zero-trip) loop body is
    NOT treated as binding the outer scope."""
    for stmt in stmts:
        if isinstance(stmt, (ast.For, ast.While)):
            head = stmt.iter if isinstance(stmt, ast.For) else stmt.test
            if any(nm in scalars and nm not in defined for nm in load_names(head)):
                return True
            inner = set(defined) | (bare_store_names(stmt.target) if isinstance(stmt, ast.For) else set())
            if reads_before_write(stmt.body, scalars, inner) or reads_before_write(stmt.orelse, scalars, set(defined)):
                return True
        elif isinstance(stmt, ast.If):
            if any(nm in scalars and nm not in defined for nm in load_names(stmt.test)):
                return True
            if reads_before_write(stmt.body, scalars, set(defined)) or reads_before_write(
                stmt.orelse, scalars, set(defined)
            ):
                return True
        else:
            if any(nm in scalars and nm not in defined for nm in load_names(stmt)):
                return True
            defined |= bare_store_names(stmt)
    return False


def has_carried_scalar(node: ast.For) -> bool:
    """True if the loop body reads a body-assigned scalar before it writes it -- a
    loop-carried scalar (a lag/shift like ``b[i] = s; s = a[i]``) that a parallel
    schedule races on. The loop index is pre-bound (defined every iteration)."""
    scalars = bare_store_names(ast.Module(body=list(node.body), type_ignores=[]))
    return reads_before_write(node.body, scalars, {loop_index(node)})


def assigns_a_live_out_scalar(node: ast.For) -> bool:
    """True if the body assigns a bare scalar it never READS back.

    Such a store cannot be a private temp -- nothing in the loop consumes it -- so it exists only
    to be read AFTER the loop, and the value that must survive is the one the LAST iteration wrote.
    A parallel schedule keeps an arbitrary thread's instead. This is the max/argmax pair (``if c: m
    = a[i]; idx = i``, read once past the loop): :func:`has_carried_scalar` sees no read-before-write
    inside the body and passed it, and numba's prange then returned the seed value.

    Loop targets are excluded -- an iterator is rebound from its own range every iteration, so it
    carries nothing even when the body never reads it.
    """
    body = ast.Module(body=list(node.body), type_ignores=[])
    iterators = {node.target.id} if isinstance(node.target, ast.Name) else bare_store_names(node.target)
    for n in walk_nodes(body):
        if isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)):
            iterators |= bare_store_names(n.target)
    return bool(bare_store_names(body) - iterators - load_names(body))


def body_scalars(node: ast.For) -> set[str]:
    """Bare names the loop body binds, less every loop iterator inside it (rebound by its own range)."""
    body = ast.Module(body=list(node.body), type_ignores=[])
    iterators = {node.target.id} if isinstance(node.target, ast.Name) else bare_store_names(node.target)
    for n in walk_nodes(body):
        if isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)):
            iterators |= bare_store_names(n.target)
    return bare_store_names(body) - iterators


def omp_private_scalars(node: ast.For, arrays: set[str], reduction_acc: str | None = None) -> list[str]:
    """The scalars a parallel ``node``'s ``private(...)`` clause must list, sorted.

    The emitters declare every scalar local once at function top, so without the clause all threads
    share each body temp and overwrite one another between its store and its load. Arrays (a
    pointer, or a Fortran array the loop writes elements of) stay shared, the reduction accumulator
    has its own clause, and a parallel-safe body writes every other scalar before reading it, so
    no thread needs the value on entry."""
    return sorted(body_scalars(node) - arrays - {reduction_acc})


def enclosing_blocks(root: ast.AST, stmt: ast.stmt) -> list[tuple[list[ast.stmt], int, ast.AST]] | None:
    """``(block, position, owner)`` from ``root`` down to ``stmt``: each statement list that holds the
    path, where in it the path continues, and the node that owns the list. ``None`` when ``stmt`` is
    not under ``root``."""
    for field, block in ast.iter_fields(root):
        if field not in ("body", "orelse", "finalbody", "handlers") or not isinstance(block, list):
            continue
        for pos, child in enumerate(block):
            if child is stmt:
                return [(block, pos, root)]
            below = enclosing_blocks(child, stmt)
            if below is not None:
                return [(block, pos, root), *below]
    return None


def scalars_live_after(root: ast.AST, node: ast.For) -> set[str]:
    """The :func:`body_scalars` of ``node`` that something after the loop reads before rebinding.

    "After" is everything that can run next inside the enclosing function: the rest of each block
    on the way up, and the whole body again of every enclosing loop (its next iteration). A loop
    that is not under ``root`` has nothing known after it, so nothing is reported."""
    after = statements_after(root, node)
    if after is None:
        return set()
    return {name for name in body_scalars(node) if reads_before_write(after, {name}, set())}


def statements_after(root: ast.AST, node: ast.stmt) -> list[ast.stmt] | None:
    """What can run after ``node`` inside the enclosing function (see :func:`scalars_live_after`), or ``None``
    when ``node`` is not under ``root``."""
    path = enclosing_blocks(root, node)
    if path is None:
        return None
    after: list[ast.stmt] = []
    for block, pos, owner in reversed(path):
        if isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            after += block[pos + 1 :]
            break
        after += block[pos + 1 :]
        if isinstance(owner, ast.While):
            after += [ast.Expr(value=owner.test), *owner.body]
        elif isinstance(owner, (ast.For, ast.AsyncFor)):
            after += owner.body
    return after


def bare_axes(sub: ast.Subscript, idx: str) -> set[int]:
    """Axis positions where ``idx`` appears as a BARE index in ``sub``."""
    return {k for k, e in enumerate(index_exprs(sub)) if isinstance(e, ast.Name) and e.id == idx}


def written_partition_consistent(body: ast.AST, idx: str, written: set[str]) -> bool:
    """A parallel loop on ``idx`` partitions each written array along ONE axis. If
    ``idx`` indexes a written array on two DIFFERENT axes across its accesses
    (``A[i, j]`` written but ``A[j, i]`` read -- an in-place transpose), the
    per-iteration regions overlap and the iterations are not independent."""
    axes: dict = {}
    for n in walk_nodes(body):
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id in written:
            axes.setdefault(n.value.id, set()).update(bare_axes(n, idx))
    return all(len(seen) <= 1 for seen in axes.values())


def loop_is_parallel_safe(node: ast.AST, root: ast.AST | None = None) -> bool:
    """Conservatively decide whether ``for idx in range(...)`` can run in parallel
    (independent iterations) without changing results. Errs toward serial: any
    pattern not proven independent returns False. Scalar reductions / carried
    scalars are rejected here -- they are handled by :func:`loop_reduction`.

    ``root`` is the tree the loop sits in. With it, a body scalar that is read after the loop
    (:func:`scalars_live_after`) also keeps the loop serial: only the LAST iteration's value is
    numpy's, and a parallel schedule leaves an arbitrary thread's. Without it only the
    never-read-in-the-body case (:func:`assigns_a_live_out_scalar`) is caught."""
    if not (isinstance(node, ast.For) and is_range_for(node)):
        return False
    idx = loop_index(node)
    body = ast.Module(body=list(node.body), type_ignores=[])
    for n in walk_nodes(body):
        if isinstance(n, ast.Assign):
            for t in store_targets(n):
                if isinstance(t, ast.Name) and reads_name(n.value, t.id):
                    return False  # self-referential carried scalar (``s = s + ...``).
        elif isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
            return False  # scalar reduction / accumulator (``s += ...``).
    if has_carried_scalar(node):
        return False  # a scalar read before write across iterations (``b[i] = s; s = a[i]``).
    if assigns_a_live_out_scalar(node):
        return False  # a scalar written for a reader PAST the loop -- only the last iteration's counts.
    if root is not None and scalars_live_after(root, node):
        return False  # the same, for a scalar the body ALSO reads.
    written = written_arrays(body)
    for n in walk_nodes(body):
        if (
            isinstance(n, ast.Subscript)
            and isinstance(n.value, ast.Name)
            and n.value.id in written
            and not subscript_idx_safe(n, idx)
        ):
            return False
    return written_partition_consistent(body, idx, written)


#: Call-leaf names that are a max / min combiner (bare ``max`` or ``np.maximum`` / ``fmax`` ...).
MAX_NAMES = frozenset({"max", "maximum", "amax", "fmax"})
MIN_NAMES = frozenset({"min", "minimum", "amin", "fmin"})
#: Python aug-assign op -> OpenMP reduction operator (only the associative ones we can express).
AUG_REDUCTION_OP = {ast.Add: "+", ast.Mult: "*"}


def call_leaf(func: ast.AST) -> str | None:
    """The bare / attribute-leaf name of a call target (``max`` or ``np.maximum`` -> the last name)."""
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def reduction_op(value: ast.AST, acc: str) -> str | None:
    """If ``value`` combines the accumulator ``acc`` with one other term under an
    OpenMP-expressible associative operator, return the clause operator
    ('+', '*', 'max', 'min'); else None. Recognizes ``acc + x`` / ``acc * x``
    (either operand order) and ``max(acc, x)`` / ``np.maximum(acc, x)`` / min."""
    if isinstance(value, ast.BinOp) and isinstance(value.op, (ast.Add, ast.Mult)):
        left_acc, right_acc = reads_acc(value.left, acc), reads_acc(value.right, acc)
        # Exactly one operand must be the BARE accumulator and the other independent of it.
        # ``acc + acc*x`` reads acc on both sides -- a recurrence, not a reduction; treating it
        # as reduction(+) makes each thread start from the identity and drop the compounding.
        if left_acc == right_acc:
            return None
        other = value.right if left_acc else value.left
        if reads_name(other, acc):
            return None
        return "+" if isinstance(value.op, ast.Add) else "*"
    if isinstance(value, ast.Call):
        leaf = call_leaf(value.func)
        if leaf in MAX_NAMES or leaf in MIN_NAMES:
            # one arg is the bare accumulator, every other arg independent of it.
            bare = [a for a in value.args if reads_acc(a, acc)]
            rest = [a for a in value.args if not reads_acc(a, acc)]
            if len(bare) == 1 and not any(reads_name(a, acc) for a in rest):
                return "max" if leaf in MAX_NAMES else "min"
    return None


def reads_acc(node: ast.AST, acc: str) -> bool:
    """Whether ``node`` reads the accumulator ``acc``."""
    return isinstance(node, ast.Name) and node.id == acc


def loop_reduction(node: ast.AST) -> tuple[str, str] | None:
    """If ``node`` is a ``for`` loop whose ONLY cross-iteration dependence is a
    single scalar accumulator combined under an OpenMP-expressible operator
    (+, *, max, min), return ``(op, acc_name)`` for a ``reduction(op:acc)``
    clause; else None. Every array write must be iteration-independent, so the
    accumulator is the sole race a reduction clause must cover."""
    if not (isinstance(node, ast.For) and is_range_for(node)):
        return None
    idx = loop_index(node)
    body = ast.Module(body=list(node.body), type_ignores=[])
    accs = scalar_accumulators(body)
    if accs is None or len(accs) != 1:
        return None  # 0 -> not a reduction; >1 -> too complex to clause soundly
    acc, op = next(iter(accs.items()))
    if accumulator_observed(body, acc) or accumulator_reset(body, acc):
        return None
    written = written_arrays(body)
    for n in walk_nodes(body):
        if (
            isinstance(n, ast.Subscript)
            and isinstance(n.value, ast.Name)
            and n.value.id in written
            and not subscript_idx_safe(n, idx)
        ):
            return None
    if not written_partition_consistent(body, idx, written):
        return None  # a written array indexed by idx on two axes (in-place transpose) still races.
    return op, acc


def scalar_accumulators(body: ast.AST) -> dict[str, str] | None:
    """``{name: op}`` of the scalars ``body`` combines under a reduction operator; None when a scalar
    aug-op has no reduction form, a name is accumulated under two different ops, or a scalar is
    self-referential without being a known reduction."""
    accs: dict = {}
    for n in walk_nodes(body):
        if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
            op = AUG_REDUCTION_OP.get(type(n.op))
            if op is None or accs.get(n.target.id, op) != op:
                return None
            accs[n.target.id] = op
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if not isinstance(t, ast.Name):
                    continue
                op = reduction_op(n.value, t.id)
                if op is not None:
                    if accs.get(t.id, op) != op:
                        return None
                    accs[t.id] = op
                elif reads_name(n.value, t.id):
                    return None
    return accs


def accumulator_reset(body: ast.AST, acc: str) -> bool:
    """Whether a store rebinds the accumulator without reading it: the sequential result is then the
    last partial value, which a ``reduction(op:acc)`` clause does not produce."""
    return any(
        isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == acc for t in n.targets)
        and not any(isinstance(x, ast.Name) and x.id == acc for x in walk_nodes(n.value))
        for n in walk_nodes(body)
    )


def accumulator_observed(body: ast.AST, acc: str) -> bool:
    """Whether the accumulator's LIVE value is read outside its own combine. Captured each iteration
    (``s = s + a[i]; out[i] = s`` -- a prefix scan) or otherwise read, a ``reduction(op:acc)`` clause
    would hand out racy per-thread partials, not the running value."""
    combine_loads: set[int] = set()
    for n in walk_nodes(body):
        combines = (isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name) and n.target.id == acc) or (
            isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == acc for t in n.targets)
        )
        if combines and isinstance(n, (ast.AugAssign, ast.Assign)):
            combine_loads |= {id(x) for x in walk_nodes(n.value) if isinstance(x, ast.Name) and x.id == acc}
    return any(
        isinstance(n, ast.Name) and n.id == acc and isinstance(n.ctx, ast.Load) and id(n) not in combine_loads
        for n in walk_nodes(body)
    )


def index_is_indirect(sub: ast.Subscript) -> bool:
    """True if any axis index of ``sub`` is data-dependent -- contains a nested
    subscript (``A[perm[i]]``), i.e. a gathered index that may collide on write."""
    return any(any(isinstance(x, ast.Subscript) for x in walk_nodes(e)) for e in index_exprs(sub))


def has_indirect_scatter(tree: ast.AST) -> bool:
    """True if ``tree`` contains a store whose target index is data-dependent (a
    colliding scatter, ``A[perm[i]] = ...`` / ``+=``). The parallel emitter
    refuses such a kernel rather than emit an atomic."""
    for n in walk_nodes(tree):
        for t in store_targets(n):
            if isinstance(t, ast.Subscript) and index_is_indirect(t):
                return True
    return False


def any_parallelizable_loop(tree: ast.AST) -> bool:
    """True if ``tree`` has at least one non-timestep ``for`` loop that is either
    iteration-independent or a recognized scalar reduction -- i.e. the parallel
    variant would emit at least one ``#pragma omp parallel for``."""
    return any(
        not is_timestep_loop(n) and (loop_is_parallel_safe(n, tree) or loop_reduction(n) is not None)
        for n in walk_nodes(tree)
        if isinstance(n, ast.For)
    )


def range_step_sign(step_node: ast.AST | None) -> int | None:
    """+1 / -1 when a ``range()`` step's sign is decidable from the AST alone, else ``None``.

    ``None`` means the sign is a RUNTIME fact: the emitted C/Fortran loop then needs a
    ternary-guarded direction (not a canonical OpenMP loop form), and the direction cannot be
    baked in. A textual ``startswith("-")`` on the emitted step is only right for a literal: with
    ``s = -1`` held in a variable the text is ``s``, so C would emit a forward loop that runs zero
    times and Fortran would adjust the inclusive bound the wrong way and overrun it."""
    if step_node is None:
        return 1
    if isinstance(step_node, ast.UnaryOp) and isinstance(step_node.op, ast.USub):
        inner = range_step_sign(step_node.operand)
        return None if inner is None else -inner
    if isinstance(step_node, ast.Constant) and isinstance(step_node.value, (int, float)):
        return -1 if step_node.value < 0 else 1
    return None


def collapsible_depth(node: ast.For) -> int:
    """How many loop levels starting at ``node`` (inclusive) may share ONE
    ``#pragma omp ... collapse(k)`` -- the largest ``k`` for which flattening the first ``k``
    levels into a single iteration space is still provably sound. Always >= 1 (``node`` alone,
    no ``collapse`` clause needed). The CALLER must already have proven ``node`` itself safe
    (``loop_is_parallel_safe(node)`` -- this function does not re-check level 0).

    ``collapse`` lets the runtime interleave iterations of every collapsed level across threads
    in ANY order, not just serialize the inner levels within one outer iteration. So each
    additional level ``L`` is only folded in when ALL of the following hold:

    * **Perfectly nested** (OpenMP's canonical loop-nest form): the loop wrapping ``L`` has
      NOTHING in its body but ``L`` itself -- ``len(body) == 1``. A sibling statement between
      two loop headers (an accumulator init, a second loop) is exactly what already stops the
      walk at conv2d_bias's inner reduction and gemm's ``acc = 0.0`` init below.
    * **Rectangular**: ``L``'s ``range(...)`` bounds do not reference any loop variable already
      in the collapsed group -- a bound that depends on an outer index (``range(i)``, a
      triangular solve) makes the iteration space a non-rectangle, which plain ``collapse``
      cannot express.
    * **Canonical step**: ``L``'s step sign is known at compile time (:func:`range_step_sign`),
      matching the same requirement already enforced on ``node`` itself by the caller.
    * **Not a timestep loop** (:func:`is_timestep_loop`) -- defensive; in practice a timestep
      bound already fails one of the checks above.
    * **Independently safe on ITS OWN index**: ``loop_is_parallel_safe(L)`` (not
      :func:`loop_reduction` -- a level whose only safety comes from a reduction is deliberately
      excluded, so ``collapse`` never has to reason about a reduction spanning more than one
      dimension; the reduction loop still gets its own correct ``reduction(op:acc)`` clause,
      just not folded into an outer ``collapse``). Checking the OUTER index alone is NOT
      enough here: a write like ``A[i, i]`` is safe to reorder over ``i`` but not over an inner
      ``j`` that never appears in it, and that hazard only shows up when ``j`` is checked as
      its own index against the same body.
    """
    depth = 1
    collapsed_names = {loop_index(node)}
    cur = node
    while len(cur.body) == 1 and isinstance(cur.body[0], ast.For):
        nxt = cur.body[0]
        if not is_range_for(nxt) or is_timestep_loop(nxt):
            break
        nxt_args = range_args(nxt)
        if range_step_sign(nxt_args[2] if len(nxt_args) == 3 else None) is None:
            break
        if any(reads_name(arg, name) for arg in nxt_args for name in collapsed_names):
            break  # a bound depends on an already-collapsed index -- not rectangular.
        if loop_reduction(nxt) is not None or not loop_is_parallel_safe(nxt):
            break
        collapsed_names.add(loop_index(nxt))
        depth += 1
        cur = nxt
    return depth


def require_parallelizable(kir: KernelIR) -> None:
    """Refuse a kernel the parallel variant can't soundly emit: a colliding scatter, or no parallelizable loop."""
    if has_indirect_scatter(kir.tree):
        raise UnsupportedParallelError(
            f"{kir.kernel_name}: data-dependent scatter write needs an atomic; no parallel variant"
        )
    if not any_parallelizable_loop(kir.tree):
        raise UnsupportedParallelError(f"{kir.kernel_name}: no iteration-independent or reduction loop to parallelize")

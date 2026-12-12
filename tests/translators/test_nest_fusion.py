# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Nest fusion (#272): sibling loops that hand a local array through each iteration fuse, a reduction interchanges to
meet its producer, and arrays that die inside one iteration become scalars. Anything not provably legal stays unfused.

Every fused form is executed against the unfused source and compared bit for bit: a wrong index or a reordered
accumulation is a silent wrong answer, so structure alone proves nothing.
"""

import ast
import copy
from collections.abc import Callable

import numpy as np
import pytest

from hpcagent_bench import paths
from hpcagent_bench.translators.numpyto_common.ir import KernelIR
from hpcagent_bench.translators.numpyto_common.lowering.nest_fusion import NestFusion
from hpcagent_bench.translators.numpyto_common.lowering.pipeline import lower
from tests.translators.op_oracle import parse_source

MARKER = "__hpcagent_bench_zeros__"
PARAMS = {"x", "y", "out", "out2"}


def run(src: str, shapes: dict[str, tuple[str, ...]], n: int = 5) -> tuple[ast.FunctionDef, dict[str, object], int]:
    """Fuse ``src`` (one function); ``(tree, shape table after, rewrite count)``."""
    tree = ast.parse(src).body[0]
    assert isinstance(tree, ast.FunctionDef)
    table: dict[str, object] = dict(shapes)
    count = NestFusion(params=set(PARAMS), shape_tables=[table], local_dtypes={}).run(tree)
    return tree, table, count


def execute(tree: ast.FunctionDef, alloc: list[tuple[int, ...]], args: dict[str, np.ndarray], n: int) -> None:
    """Call the function; each allocation marker hands out the next zeroed buffer of ``alloc``."""
    pending = list(alloc)
    namespace: dict[str, object] = {MARKER: lambda *a, **k: np.zeros(pending.pop(0)), "N": n, "M": n}
    exec(compile(ast.Module(body=[tree], type_ignores=[]), "<nest-fusion-test>", "exec"), namespace)  # noqa: S102
    func = namespace[tree.name]
    assert callable(func)
    func(**args)


def same_as_unfused(
    src: str,
    shapes: dict[str, tuple[str, ...]],
    alloc: list[tuple[int, ...]],
    make: Callable[[np.random.Generator, int], dict[str, np.ndarray]],
    *,
    n: int = 5,
    fused_alloc: list[tuple[int, ...]] | None = None,
) -> tuple[ast.FunctionDef, dict[str, object], int]:
    """Fuse, then run fused and unfused on the same inputs and demand identical bits."""
    tree, table, count = run(src, shapes, n)
    reference = ast.parse(src).body[0]
    assert isinstance(reference, ast.FunctionDef)
    want, got = make(np.random.default_rng(3), n), make(np.random.default_rng(3), n)
    execute(reference, alloc, want, n)
    execute(tree, fused_alloc if fused_alloc is not None else alloc, got, n)
    for name in want:
        np.testing.assert_array_equal(got[name], want[name], err_msg=name)
    return tree, table, count


def names(tree: ast.AST) -> set[str]:
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}


def inputs(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    return {"x": rng.standard_normal((n, n)), "y": rng.standard_normal(3), "out": np.zeros((n, 3))}


# A sum over axis 1 of a producer: the accumulator loop runs k then the reduced j, the producer runs i, j, k.
INTERCHANGE_SRC = (
    "def f(x, y, out):\n"
    f"    p = {MARKER}()\n"
    "    for i in range(N):\n"
    "        for j in range(N):\n"
    "            for k in range(3):\n"
    "                p[i, j, k] = x[i, j] * y[k] + 1.5\n"
    f"    s = {MARKER}()\n"
    "    for i in range(N):\n"
    "        for k in range(3):\n"
    "            s[i, k] = 0.0\n"
    "            for j in range(N):\n"
    "                s[i, k] = s[i, k] + p[i, j, k]\n"
    "    for i in range(N):\n"
    "        for k in range(3):\n"
    "            out[i, k] = s[i, k]\n"
)


def test_reduction_interchanges_and_folds_its_producer() -> None:
    tree, table, count = same_as_unfused(
        INTERCHANGE_SRC, {"p": ("N", "N", "3"), "s": ("N", "3")}, [(5, 5, 3), (5, 3)], inputs, fused_alloc=[(5, 3)]
    )
    fused = ast.unparse(tree)
    assert count >= 1 and "p" not in names(tree) and "p" not in table, fused
    # the accumulators still sum over j in order: j is the outer of the two inner loops now
    assert fused.index("for j in range(N)") < fused.index("for k in range(3)", fused.index("for j in range(N)")), fused


# A scalar chain read by two reductions, force_lj in miniature: both reductions run over k, a producer feeds both.
TWO_CONSUMERS_SRC = (
    "def f(x, y, out):\n"
    f"    r = {MARKER}()\n"
    "    for i in range(N):\n"
    "        for j in range(N):\n"
    "            r[i, j] = 0.0\n"
    "            for k in range(3):\n"
    "                r[i, j] = r[i, j] + (x[i, k] - x[j, k]) * (x[i, k] - x[j, k])\n"
    f"    q = {MARKER}()\n"
    "    for i in range(N):\n"
    "        for j in range(N):\n"
    "            q[i, j] = 1.0 / (r[i, j] + 1.0)\n"
    f"    s = {MARKER}()\n"
    "    for i in range(N):\n"
    "        for k in range(3):\n"
    "            s[i, k] = 0.0\n"
    "            for j in range(N):\n"
    "                s[i, k] = s[i, k] + q[i, j] * q[i, j] * (x[i, k] - x[j, k])\n"
    "    for i in range(N):\n"
    "        for k in range(3):\n"
    "            out[i, k] = s[i, k]\n"
)


def pos(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    return {"x": rng.standard_normal((n, 3)), "y": np.zeros(3), "out": np.zeros((n, 3))}


def test_two_consumers_leave_only_per_row_state() -> None:
    shapes = {"r": ("N", "N"), "q": ("N", "N"), "s": ("N", "3")}
    tree, table, count = same_as_unfused(TWO_CONSUMERS_SRC, shapes, [(5, 5), (5, 5), (5, 3)], pos, fused_alloc=[(5, 3)])
    assert count >= 3, ast.unparse(tree)
    assert set(table) == {"s"}, table  # r and q became scalars, no N x N array is left


def test_unrelated_loops_stay_apart() -> None:
    src = (
        "def f(x, y, out, out2):\n"
        "    for i in range(N):\n"
        "        out[i] = x[i] * 2.0\n"
        "    for i in range(N):\n"
        "        out2[i] = y[i] + 1.0\n"
    )
    assert run(src, {})[2] == 0


def test_a_write_only_array_is_not_contracted() -> None:
    """Regression: cloudsc's ``llflag`` (declared float, set True, never read) became a scalar that lost the logical
    element type the Fortran emitter infers from the array's stores, and ``x_nfs6 = .true.`` failed to compile."""
    src = (
        "def f(x, y, out, out2):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(N):\n"
        "        p[i] = True\n"
        "        out[i] = x[i]\n"
    )
    tree, unused_table, unused_count = run(src, {"p": ("N",)})
    assert "p" in names(tree), ast.unparse(tree)


@pytest.mark.parametrize(
    ("read", "why"),
    [
        ("p[i + 1]", "shifted read"),
        ("p[N - 1 - i]", "reversed read"),
    ],
)
def test_producer_read_at_another_iteration_is_refused(read: str, why: str) -> None:
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(N):\n"
        "        p[i] = x[i] * 2.0\n"
        "    for i in range(N - 1):\n"
        f"        out[i] = {read}\n"
    )
    tree, table, count = run(src, {"p": ("N",)})
    assert count == 0 and "p" in table, why


def test_transposed_read_is_refused() -> None:
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(N):\n"
        "        for j in range(N):\n"
        "            p[i, j] = x[i, j] * 2.0\n"
        "    for i in range(N):\n"
        "        for j in range(N):\n"
        "            out[i, j] = p[j, i]\n"
    )
    assert run(src, {"p": ("N", "N")})[2] == 0


def test_read_after_write_of_the_producers_input_is_refused() -> None:
    """The consumer overwrites ``x`` at ``[i, j]`` while the producer read ``x[j, i]``: fused, the producer would see
    values the consumer already replaced."""
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(N):\n"
        "        for j in range(N):\n"
        "            p[i, j] = x[j, i] * 2.0\n"
        "    for i in range(N):\n"
        "        for j in range(N):\n"
        "            x[i, j] = p[i, j] + 1.0\n"
    )
    assert run(src, {"p": ("N", "N")})[2] == 0


def test_scalar_carried_between_the_loops_is_refused() -> None:
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    t = 0.0\n"
        "    for i in range(N):\n"
        "        t = t + x[i]\n"
        "        p[i] = t\n"
        "    for i in range(N):\n"
        "        out[i] = p[i] + t\n"
    )
    assert run(src, {"p": ("N",)})[2] == 0


def test_interchange_is_refused_when_an_accumulator_reads_a_neighbour() -> None:
    """``s[k]`` accumulates from ``s[k - 1]``: swapping j and k would change which value it adds."""
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(N):\n"
        "        for j in range(N):\n"
        "            p[i, j] = x[i, j] * 2.0\n"
        f"    s = {MARKER}()\n"
        "    for i in range(N):\n"
        "        for k in range(1, 3):\n"
        "            s[i, k] = 0.0\n"
        "            for j in range(N):\n"
        "                s[i, k] = s[i, k] + s[i, k - 1] + p[i, j]\n"
    )
    tree, table, count = run(src, {"p": ("N", "N"), "s": ("N", "3")})
    assert "p" in table, ast.unparse(tree)


def test_interchange_is_refused_for_a_triangular_reduction() -> None:
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(N):\n"
        "        for j in range(N):\n"
        "            p[i, j] = x[i, j] * 2.0\n"
        "    for i in range(N):\n"
        "        for k in range(3):\n"
        "            out[i, k] = 0.0\n"
        "            for j in range(k):\n"
        "                out[i, k] = out[i, k] + p[i, j]\n"
    )
    assert "p" in run(src, {"p": ("N", "N")})[1]


def test_a_row_access_of_a_higher_rank_array_is_not_an_element() -> None:
    """``p`` is declared N x N but indexed once: the access names a row, which a scalar cannot stand for."""
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(N):\n"
        "        p[i] = x[i] * 2.0\n"
        "    for i in range(N):\n"
        "        out[i] = p[i]\n"
    )
    tree, table, count = run(src, {"p": ("N", "N")})
    assert count == 1 and "p" in table, ast.unparse(tree)  # fused, not contracted


FORCE_LJ = "hpcagent_bench/benchmarks/scientific_computing/n_body_methods/force_lj/force_lj_numpy.py"


def lower_force_lj() -> KernelIR:
    kir = parse_source(
        (paths.repo_root() / FORCE_LJ).read_text(),
        "force_lj",
        ["pos", "cutoff"],
        ["force"],
        {"pos": "(N, 3)", "force": "(N, 3)"},
        {"N": 4},
    )
    return lower(kir)


def test_force_lj_allocates_no_square_buffer() -> None:
    """At XL (N = 405224) one N x N float64 array is 1.3 TB; the unfused form held dpos, N x N x 3, at 2.9 TB."""
    lowered = lower_force_lj()
    square = {name: shape for name, shape in lowered.zeros_locals.items() if list(shape).count("N") >= 2}
    assert not square, f"force_lj allocates N x N buffers: {square}"


def call_force_lj(lowered: KernelIR, pos: np.ndarray) -> np.ndarray:
    """Execute the lowered function; an allocation marker becomes a zeroed buffer of its recorded shape and the
    reassigned ``force`` parameter stays the caller's array."""
    n = pos.shape[0]
    out = np.zeros((n, 3))
    tree = copy.deepcopy(lowered.tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and isinstance(node.targets[0], ast.Name):
            call = node.value
            if isinstance(call.func, ast.Name) and call.func.id == MARKER:
                call.func = ast.Name(id="alloc", ctx=ast.Load())
                call.args = [ast.Constant(node.targets[0].id)]
                call.keywords = []

    def alloc(name: str) -> np.ndarray:
        if name == "force":
            return out
        return np.zeros(tuple(eval(extent, {"N": n}) for extent in lowered.zeros_locals[name]))  # noqa: S307

    namespace: dict[str, object] = {"alloc": alloc, "N": n}
    module = ast.fix_missing_locations(ast.Module(body=[tree], type_ignores=[]))
    exec(compile(module, "<force-lj>", "exec"), namespace)  # noqa: S102
    func = namespace["force_lj"]
    assert callable(func)
    func(pos, 1.4, out)
    return out


def test_force_lj_matches_the_unfused_lowering_bit_for_bit(monkeypatch: pytest.MonkeyPatch) -> None:
    pos = np.random.default_rng(11).uniform(0.0, 2.5, (9, 3))
    fused = call_force_lj(lower_force_lj(), pos)
    monkeypatch.setattr(NestFusion, "run", lambda self, tree: 0)
    unfused = call_force_lj(lower_force_lj(), pos)
    assert np.any(fused != 0.0)
    np.testing.assert_array_equal(fused, unfused)


def test_no_array_is_contracted_when_it_outlives_the_iteration() -> None:
    """``p`` is read by a later nest over another axis order: it must stay an array."""
    src = (
        "def f(x, out, out2):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(N):\n"
        "        for j in range(N):\n"
        "            p[i, j] = x[i, j] * 2.0\n"
        "    for i in range(N):\n"
        "        for j in range(N):\n"
        "            out[i, j] = p[i, j]\n"
        "    for j in range(N):\n"
        "        out2[j] = p[0, j]\n"
    )
    assert "p" in run(src, {"p": ("N", "N")})[1]

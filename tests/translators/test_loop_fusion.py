# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Greedy loop fusion (#272): consecutive nests fuse only on provably-equal iteration
counts with affine-consistent producer reads; everything else is refused and left unfused.

The numeric assertions matter as much as the structural ones: a shifted-range fusion that
emit the right loop header but folds the wrong offset into an index is a silent wrong
answer, so each emitted form is executed against the unfused numpy reference.
"""

import ast
import json
import pathlib
import re
import tempfile

import numpy as np
import pytest

from hpcagent_bench import paths
from hpcagent_bench.translators.numpyto_c.emit import emit_c
from hpcagent_bench.translators.numpyto_common.frontend import parse_kernel
from hpcagent_bench.translators.numpyto_common.lowering.loop_fusion import LoopFusion
from hpcagent_bench.translators.numpyto_common.lowering.pipeline import lower
from hpcagent_bench.translators.numpyto_fortran.emit import emit_fortran
from hpcagent_bench.translators.numpyto_fortran.intrinsics import renders_natively
from tests.translators import op_oracle as oo
from tests.translators.op_oracle import parse_source

MARKER = "__hpcagent_bench_zeros__"


def fuse(
    src: str, shapes: dict[str, tuple[str, ...]] | None = None
) -> tuple[ast.FunctionDef, dict[str, tuple[str, ...]], int]:
    """Run the fusion pass over one parsed function; ``(tree, shape table, fusion count)``."""
    tree = ast.parse(src).body[0]
    assert isinstance(tree, ast.FunctionDef)
    table = dict(shapes or {})
    fusion = LoopFusion(params={"x", "y", "out", "b"}, shape_tables=[table], local_dtypes={})
    count = fusion.run(tree)
    return tree, table, count


def run_fused(tree: ast.FunctionDef, alloc_shape: tuple[int, ...], *args: object, n: int = 6) -> None:
    """Execute the fused function; the allocation marker hands out a zeroed scratch buffer."""
    namespace: dict[str, object] = {MARKER: lambda *a, **k: np.zeros(alloc_shape), "N": n, "M": n}
    exec(compile(ast.Module(body=[tree], type_ignores=[]), "<loop-fusion-test>", "exec"), namespace)  # noqa: S102
    func = namespace[tree.name]
    assert callable(func)
    func(*args)


def exec_fused(src: str, shape: tuple[int, ...], *args: object, n: int | None = None) -> str:
    tree, unused_table, count = fuse(src, {"p": ("N",)})
    assert count == 1, ast.unparse(tree)
    if n is None:
        n = int(args[0].shape[0]) if args and hasattr(args[0], "shape") else 6
    run_fused(tree, shape, *args, n=n)
    return ast.unparse(tree)


def test_literal_identical_ranges_fuse_and_contract() -> None:
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(N):\n"
        "        p[i] = x[i] * 2.0\n"
        "    for j in range(N):\n"
        "        out[j] = p[j] + 1.0\n"
    )
    tree, table, count = fuse(src, {"p": ("N",), "out": ("N",)})
    assert count == 1
    fused = ast.unparse(tree)
    assert "p" not in {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}, fused
    assert "p" not in table, table  # contracted: allocation + shape entry dropped
    assert fused.count("for ") == 1, fused
    x = np.arange(6.0)
    out = np.zeros(6)
    run_fused(tree, (6,), x, out)
    np.testing.assert_array_equal(out, 2.0 * x + 1.0)


def test_shifted_ranges_fuse_with_folded_offsets() -> None:
    """``0:N:1`` producer, ``1:N+1:1`` consumer: same count N, consumer index folds ``-1``."""
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(N):\n"
        "        p[i] = x[i] * 2.0\n"
        "    for j in range(1, N + 1):\n"
        "        out[j - 1] = p[j - 1] + 1.0\n"
    )
    fused = exec_fused(src, (6,), np.arange(6.0), out := np.zeros(6))
    assert "range(N)" in fused, fused  # canonical 0:N:1
    np.testing.assert_array_equal(out, 2.0 * np.arange(6.0) + 1.0)


def test_perfectly_divisible_step_normalises_to_one() -> None:
    """``0:2N:2`` producer, ``0:N:1`` consumer: counts both N after exact division."""
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(0, 2 * N, 2):\n"
        "        p[i] = x[i] * 2.0\n"
        "    for j in range(N):\n"
        "        out[j] = p[2 * j] + 1.0\n"
    )
    x = np.arange(12.0)
    out = np.zeros(6)
    fused = exec_fused(src, (12,), x, out, n=6)
    assert "range(N)" in fused, fused  # 0:2N:2 -> 0:N:1
    assert "2 *" in fused, fused  # producer index expressed through the normalized variable
    np.testing.assert_array_equal(out, 2.0 * x[::2] + 1.0)


def test_non_divisible_step_stays_unchanged() -> None:
    """``0:N:2`` on both sides: counts agree (ceil(N/2)) but no exact division -- the
    emitted header keeps the original step instead of inventing a stop adjustment."""
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(0, N, 2):\n"
        "        p[i] = x[i] * 2.0\n"
        "    for j in range(0, N, 2):\n"
        "        out[j] = p[j] + 1.0\n"
    )
    x = np.arange(7.0)
    out = np.zeros(7)
    fused = exec_fused(src, (7,), x, out)  # n=7 via size below
    assert "range(0, N, 2)" in fused, fused
    expected = np.zeros(7)
    expected[::2] = 2.0 * x[::2] + 1.0
    np.testing.assert_array_equal(out, expected)


def test_structural_swap_of_ranges_keeps_step_two_unfused() -> None:
    """``0:N:2`` does NOT match ``0:N:1``: the count of the first is not provably N."""
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(0, N, 2):\n"
        "        p[i] = x[i] * 2.0\n"
        "    for j in range(N):\n"
        "        out[j] = p[j] + 1.0\n"
    )
    tree, table, count = fuse(src, {"p": ("N",)})
    assert count == 0
    assert "p" in table
    assert MARKER in ast.unparse(tree)


def test_differing_trip_counts_refuse() -> None:
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(N):\n"
        "        p[i] = x[i] * 2.0\n"
        "    for j in range(M):\n"
        "        out[j] = p[j] + 1.0\n"
    )
    unused_tree, table, count = fuse(src, {"p": ("N",)})
    assert count == 0 and "p" in table


def test_non_affine_count_refuses() -> None:
    """``range(N * N)`` on both sides has no affine count -- refused, never guessed."""
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(N * N):\n"
        "        p[i] = x[i] * 2.0\n"
        "    for j in range(N * N):\n"
        "        out[j] = p[j] + 1.0\n"
    )
    unused_tree, unused_table, count = fuse(src, {"p": ("N",)})
    assert count == 0


def test_shifted_read_refuses() -> None:
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(N):\n"
        "        p[i] = x[i] * 2.0\n"
        "    for j in range(N - 1):\n"
        "        out[j] = p[j + 1] + 1.0\n"
    )
    unused_tree, unused_table, count = fuse(src, {"p": ("N",)})
    assert count == 0


def test_transposed_read_refuses() -> None:
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(N):\n"
        "        for k in range(N):\n"
        "            p[i, k] = x[i] * 2.0\n"
        "    for i in range(N):\n"
        "        for k in range(N):\n"
        "            out[i, k] = p[k, i] + 1.0\n"
    )
    unused_tree, unused_table, count = fuse(src, {"p": ("N", "N")})
    assert count == 0


def test_read_after_write_hazards_refuse() -> None:
    """Consumer overwrites the producer: fusing would feed it per-iteration values."""
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(N):\n"
        "        p[i] = x[i] * 2.0\n"
        "    for j in range(N):\n"
        "        p[j] = p[j] + 1.0\n"
    )
    unused_tree, unused_table, count = fuse(src, {"p": ("N",)})
    assert count == 0


def test_consumer_writing_producer_input_refuses() -> None:
    """The producer reads ``x``; the consumer writes ``x`` -- fused, later producer
    iterations would read the consumer's fresh values instead of the originals."""
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(N):\n"
        "        p[i] = x[i] * 2.0\n"
        "    for j in range(N):\n"
        "        x[j] = p[j] + 1.0\n"
    )
    unused_tree, unused_table, count = fuse(src, {"p": ("N",)})
    assert count == 0


def test_producer_reading_consumer_output_refuses() -> None:
    """Bare read (``probe(out)``), not a subscript: still the consumer's fresh values."""
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(N):\n"
        "        p[i] = probe(out, i)\n"
        "    for j in range(N):\n"
        "        out[j] = p[j] + 1.0\n"
    )
    unused_tree, unused_table, count = fuse(src, {"p": ("N",)})
    assert count == 0


def test_second_consumer_refuses() -> None:
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(N):\n"
        "        p[i] = x[i] * 2.0\n"
        "    for j in range(N):\n"
        "        out[j] = p[j] + 1.0\n"
        "    for j in range(N):\n"
        "        out[j] = out[j] + p[j]\n"
    )
    unused_tree, table, count = fuse(src, {"p": ("N",)})
    assert count == 0 and "p" in table


def test_reduction_with_identical_iteration_space_fuses() -> None:
    """Producer (i,k) into a nested-reduction consumer (i,k): identical counts per axis,
    accumulator order unchanged, so the sum is bitwise the unfused one."""
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(N):\n"
        "        for k in range(3):\n"
        "            p[i, k] = x[i] * (k + 1.0)\n"
        "    for i in range(N):\n"
        "        out[i] = 0.0\n"
        "        for k in range(3):\n"
        "            out[i] = out[i] + p[i, k]\n"
    )
    tree, table, count = fuse(src, {"p": ("N", "3")})
    assert count == 1, ast.unparse(tree)
    assert "p" not in table
    x = np.arange(4.0)
    out = np.zeros(4)
    run_fused(tree, (4, 3), x, out, n=4)
    np.testing.assert_array_equal(out, x * 6.0)


def test_matmul_shaped_consumer_refuses() -> None:
    """Fusion into a matmul nest is out of scope: operand stays materialized."""
    src = (
        "def f(x, out):\n"
        f"    p = {MARKER}()\n"
        "    for i in range(N):\n"
        "        for k in range(N):\n"
        "            p[i, k] = x[i] * 2.0\n"
        "    for i in range(N):\n"
        "        for j in range(N):\n"
        "            out[i] = 0.0\n"
        "            for k in range(N):\n"
        "                out[i] = out[i] + p[i, k] * b[k]\n"
    )
    unused_tree, table, count = fuse(src, {"p": ("N", "N")})
    assert count == 0 and "p" in table


def test_force_lj_chain_contracts_dead_intermediates() -> None:
    """Translator level: the rsq/safe_rsq/r2inv chain and __cb1 contract away; dpos
    remains (its second consumer would need loop interchange, which #272 does not emit)."""
    path = (
        paths.repo_root() / "hpcagent_bench/benchmarks/scientific_computing/n_body_methods/force_lj/force_lj_numpy.py"
    )
    src = path.read_text()
    kir = parse_source(src, "force_lj", ["pos", "cutoff"], ["force"], {"pos": "(N, 3)", "force": "(N, 3)"}, {"N": 4})
    lowered = lower(kir)
    for gone in ("__cb1", "__cb3", "__cb4", "rsq", "in_range", "safe_rsq"):
        assert gone not in lowered.zeros_locals, gone
    assert "dpos" in lowered.zeros_locals  # documented remaining limit: needs interchange


# -- Cross-target indexing base (#322 audit) -------------------------------------------------
#
# Fusion normalizes in the shared AST, where ``range`` is Python's: 0-based, stop-exclusive.
# The emitters preserve those loop-variable VALUES exactly -- C ``for (t = 0; t < N; ...)``,
# Fortran ``do t = 0, (N) - 1`` (inclusive end, adjusted -1) -- and Fortran adds a uniform
# ``+ 1`` at every subscript. Trip counts therefore agree by construction on both targets,
# and affine index expressions (``2*t``, ``1 + t``) mean the same element everywhere. The
# tests below pin that contract numerically on both backends, because a base or endpoint
# slip in either emitter would read/work the wrong element while looking plausible.


def emit_both(src: str, shapes: dict[str, str], syms: dict[str, int]) -> tuple[str, str, str]:
    """``(lowered AST, C text, Fortran text)`` for one ``f(x, out)`` source."""
    d = pathlib.Path(tempfile.mkdtemp())
    npy = d / "f.py"
    npy.write_text(src)
    bi = d / "bi.json"
    bi.write_text(json.dumps(oo.bench_info_("f", ["x"], ["out"], shapes, syms)))
    kir_c = lower(parse_kernel(npy, bi))
    kir_f = lower(parse_kernel(npy, bi), native_call=renders_natively)
    return ast.unparse(kir_c.tree), emit_c(kir_c, fn_name="f"), emit_fortran(kir_f, fn_name="f")


def assert_c_fortran_agree(src: str, x: np.ndarray, shapes: dict[str, str], syms: dict[str, int]) -> None:
    """Both native backends reproduce the numpy reference of ``src`` exactly."""
    status = oo.run_op(
        src,
        "f",
        {"x": x},
        {"out": (syms["N"],)},
        syms,
        shapes=shapes,
        backends=("c", "fortran"),
    )
    oo.assert_backends_ok(status, ("c", "fortran"), src.splitlines()[1])


@pytest.mark.parametrize(
    ("label", "body", "xlen", "syms", "shapes", "fortran_loop"),
    [
        pytest.param(
            "shifted-consumer",
            "    p = np.zeros(out.shape[0])\n"
            "    for i in range(out.shape[0]):\n"
            "        p[i] = x[i] * 2.0\n"
            "    for j in range(1, out.shape[0] + 1):\n"
            "        out[j - 1] = p[j - 1] + 1.0\n",
            6,
            {"N": 6},
            {"x": "(N,)", "out": "(N,)"},
            r"do \w+ = 0, \(N\) - 1\n",
            id="shifted-1-to-N+1",
        ),
        pytest.param(
            "step2-producer",
            "    p = np.zeros(2 * out.shape[0])\n"
            "    for i in range(0, 2 * out.shape[0], 2):\n"
            "        p[i] = x[i] * 2.0\n"
            "    for j in range(out.shape[0]):\n"
            "        out[j] = p[2 * j] + 1.0\n",
            12,
            {"N": 6, "M": 12},
            {"x": "(M,)", "out": "(N,)"},
            r"do \w+ = 0, \(N\) - 1\n",
            id="step2-perfect-division",
        ),
        pytest.param(
            "nondiv-step2",
            "    p = np.zeros(x.shape[0])\n"
            "    for i in range(0, x.shape[0], 2):\n"
            "        p[i] = x[i] * 2.0\n"
            "    for j in range(0, x.shape[0], 2):\n"
            "        out[j] = p[j] + 1.0\n",
            7,
            {"N": 7},
            {"x": "(N,)", "out": "(N,)"},
            r"do \w+ = 0, \(N\) - 1, 2\n",
            id="step2-not-divisible",
        ),
        pytest.param(
            "var-as-value",
            "    p = np.zeros(out.shape[0] + 1)\n"
            "    for i in range(1, out.shape[0] + 1):\n"
            "        p[i] = x[i] + i * 1.0\n"
            "    for j in range(out.shape[0]):\n"
            "        out[j] = p[j + 1]\n",
            7,
            {"N": 6, "M": 7},
            {"x": "(M,)", "out": "(N,)"},
            r"do \w+ = 0, \(N\) - 1\n",
            id="loop-var-as-value",
        ),
    ],
)
def test_fused_loops_agree_in_c_and_fortran(
    label: str, body: str, xlen: int, syms: dict[str, int], shapes: dict[str, str], fortran_loop: str
) -> None:
    """The canonical fused loop runs the same trip count and reads the same elements in
    C (0-based exclusive) and Fortran (1-based inclusive): header arithmetic pinned, then
    numerics vs numpy on both backends."""
    src = "import numpy as np\ndef f(x, out):\n" + body
    lowered_ast, c_text, fortran_text = emit_both(src, shapes, syms)
    assert "__lfv" in lowered_ast and "p[" not in lowered_ast, lowered_ast  # fusion, not contraction
    assert re.search(r"for \(int64_t \w+ = 0; \w+ < ", c_text), c_text
    assert re.search(fortran_loop, fortran_text), fortran_text
    assert_c_fortran_agree(src, np.arange(xlen, dtype=np.float64) + 0.5, shapes, syms)

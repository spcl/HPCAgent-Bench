# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Two ways a compile-time rank was lost, and the group-norm axis fold that needed it back."""

import ast
import dataclasses

import pytest

from hpcagent_bench.translators.numpyto_common.numpy_desugar import rank_table
from hpcagent_bench.translators.numpyto_common.tuple_desugar import Env, TupleDesugar, desugar_tuples


@dataclasses.dataclass(frozen=True)
class Folded:
    """What one interpreter run leaves behind: its rank table and the rewritten function."""

    ranks: dict[str, int]
    source: str


def fold(
    src: str, ranks: dict, int_scalars: frozenset[str] = frozenset(), arrays: frozenset[str] = frozenset()
) -> Folded:
    """Run the interpreter over ``src``'s single function; ``TupleDesugar`` is slotted, so the folded function travels
    beside it rather than on it."""
    fn = ast.parse(src).body[0]
    interp = TupleDesugar(int_scalars, frozenset(), arrays, ranks)
    fn.body = interp.run(fn.body, Env(bound=set(int_scalars) | set(arrays)), linear=True)
    return Folded(interp.ranks, ast.unparse(fn))


def source_of(folded: Folded) -> str:
    return folded.source


def test_an_allocation_sized_by_a_scalar_expression_is_one_dimensional() -> None:
    fn = ast.parse("def f(n, b):\n    d = np.zeros(n * b, dtype=np.int64)\n    e = np.zeros(n, dtype=np.int64)\n")
    ranks = rank_table(fn.body[0], {"n": 0, "b": 0})
    assert (ranks.get("d"), ranks.get("e")) == (1, 1), ranks


@pytest.mark.parametrize(
    ("src", "ranks", "int_scalars", "want", "rank_of_y"),
    [
        # ``x.shape[2:]`` -- the "trailing axes" idiom.
        (
            "def f(x, g):\n    n, c = x.shape[0], x.shape[1]\n    y = x.reshape((n, g, c // g) + x.shape[2:])\n",
            {"x": 4},
            frozenset({"g", "n", "c"}),
            "x.reshape((n, g, c // g, x.shape[2], x.shape[3]))",
            5,
        ),
        # ``x.shape[:-1]`` is the same idiom from the other end; the bound must fold, not the extents.
        (
            "def f(x):\n    y = x.reshape(x.shape[:-1] + (1,))\n",
            {"x": 3},
            frozenset(),
            "x.reshape((x.shape[0], x.shape[1], 1))",
            3,
        ),
        # The LENGTH is what must be compile-time.
        (
            "def f(x, k):\n    y = x.reshape(x.shape[k:] + (1,))\n",
            {"x": 3},
            frozenset({"k"}),
            "(x.shape[0], x.shape[1], x.shape[2])[k:]",
            None,
        ),
    ],
    ids=["trailing_axes", "negative_bound", "symbolic_bound"],
)
def test_a_slice_of_the_shape_tuple_is_still_compile_time(
    src: str, ranks: dict[str, int], int_scalars: frozenset[str], want: str, rank_of_y: int | None
) -> None:
    interp = fold(src, ranks=ranks, int_scalars=int_scalars, arrays=frozenset({"x"}))
    assert want in source_of(interp), source_of(interp)
    if rank_of_y is None:
        assert "y" not in interp.ranks
    else:
        assert interp.ranks["y"] == rank_of_y


def test_the_group_norm_axis_folds_once_the_reshape_collapses() -> None:
    interp = fold(
        "def f(x, g):\n"
        "    n, c = x.shape[0], x.shape[1]\n"
        "    y = x.reshape((n, g, c // g) + x.shape[2:])\n"
        "    m = np.mean(y, axis=tuple(range(2, y.ndim)), keepdims=True)\n",
        ranks={"x": 4},
        int_scalars=frozenset({"g", "n", "c"}),
        arrays=frozenset({"x"}),
    )
    assert "axis=(2, 3, 4)" in source_of(interp)


@pytest.mark.parametrize(
    ("rebind", "rank"),
    [
        # The max-pool accumulator.
        ("np.maximum(out, x)", 4),
        # The conservative half: after the loop ``out`` is rank 4 or rank 1 depending on a trip count nothing here can
        # evaluate, so it has no compile-time rank.
        ("np.full((5,), 0.0)", None),
    ],
    ids=["preserving", "changing"],
)
def test_a_rank_preserving_rebind_inside_a_loop_keeps_the_rank(rebind: str, rank: int | None) -> None:
    interp = fold(
        "def f(x, ks):\n"
        "    out = np.full((1, 2, 3, 4), 0.0)\n"
        "    for k in range(ks):\n"
        f"        out = {rebind}\n" + ("    y = out.reshape(out.shape[1:])\n" if rank is not None else ""),
        ranks={"x": 4},
        int_scalars=frozenset({"ks"}),
        arrays=frozenset({"x"}),
    )
    if rank is None:
        assert "out" not in interp.ranks
        return
    assert interp.ranks["out"] == rank
    assert "out.reshape((out.shape[1], out.shape[2], out.shape[3]))" in source_of(interp)


def test_desugar_tuples_entry_point_agrees() -> None:
    """The module entry point, not just the interpreter -- it is what the frontend calls."""
    fn = ast.parse(
        "def f(x, g):\n"
        "    n, c = x.shape[0], x.shape[1]\n"
        "    y = x.reshape((n, g, c // g) + x.shape[2:])\n"
        "    m = np.mean(y, axis=tuple(range(2, y.ndim)), keepdims=True)\n"
    ).body[0]
    desugar_tuples(fn, int_scalars=frozenset({"g", "n", "c"}), arrays=frozenset({"x"}), ranks={"x": 4})
    assert "axis=(2, 3, 4)" in ast.unparse(fn)

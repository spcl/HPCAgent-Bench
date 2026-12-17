# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``x.shape[k]`` is rewritten to the extent the manifest declares for ``x``."""

import ast

import pytest

from hpcagent_bench.translators.numpyto_common.frontend import (
    ArrayDesc,
    apply_subscript_axes,
    parse_shape_expression,
    resolve_shape_reads,
)


def fn_(src: str) -> ast.FunctionDef:
    return ast.parse(src).body[0]


def env(**shapes: str) -> dict[str, ArrayDesc]:
    return {n: ArrayDesc(name=n, dtype="float64", shape=parse_shape_expression(s)) for n, s in shapes.items()}


def axes_(dims: tuple[str, ...], expr: str) -> list[str]:
    """Result dims of subscripting ``dims`` with the subscript written in ``expr``."""
    return apply_subscript_axes(list(dims), ast.parse(expr, mode="eval").body.slice, set())


@pytest.mark.parametrize(
    ("src", "shapes", "resolved"),
    [
        # ``psi_frag[f]`` picks a fragment and ``[..., 0]`` its first state.
        (
            "def f(psi_frag, out):\n v = psi_frag[0][..., 0]\n out[:] = v.shape[0] + v.shape[2]\n",
            {"psi_frag": "(nfrag, Lb, Lb, Lb, nstate)", "out": "(1,)"},
            "out[:] = Lb + Lb",
        ),
        ("def f(x, out):\n out[:] = x.shape[-1]\n", {"x": "(n, m, k)", "out": "(1,)"}, "out[:] = k"),
    ],
    ids=["chain_of_subscripts_resolves_like_one", "negative_axis_counts_from_the_end"],
)
def test_a_shape_read_resolves_to_the_declared_extent(src: str, shapes: dict[str, str], resolved: str) -> None:
    fn = fn_(src)
    assert resolve_shape_reads(fn, env(**shapes)) == []
    assert resolved in ast.unparse(fn)


def test_an_unresolvable_read_is_reported_and_left_alone() -> None:
    # Nothing is guessed.
    fn = fn_("def f(x, out):\n out[:] = q.shape[0]\n")
    assert resolve_shape_reads(fn, env(x="(n,)", out="(1,)")) == ["q.shape[0]"]
    assert "q.shape[0]" in ast.unparse(fn)
    # ``()`` is a resolver out of evidence, not a rank-0 array.
    fn = fn_("def f(x, out):\n s = x[0].shape\n out[:] = s[0]\n")
    assert resolve_shape_reads(fn, env(x="(n,)", out="(1,)")) != []
    assert "()" not in ast.unparse(fn)


def test_a_rebound_scalar_is_not_folded() -> None:
    # Only a local bound ONCE to a declared extent is interchangeable with it.
    fn = fn_("def f(x, out):\n k = x.shape[0]\n k = k - 1\n out[:] = k\n")
    resolve_shape_reads(fn, env(x="(n,)", out="(1,)"))
    src = ast.unparse(fn)
    assert "k = n" in src
    assert "k = k - 1" in src
    assert "out[:] = k" in src


def test_a_name_read_inside_a_store_target_is_not_a_rebinding() -> None:
    # ``row[i % nb0] += w`` writes ``row`` and only READS ``nb0``.
    fn = fn_("def f(x, row, out):\n nb0 = x.shape[0]\n row[0, 0 % nb0] += 1.0\n out[:] = nb0\n")
    resolve_shape_reads(fn, env(x="(n,)", row="(n, n)", out="(1,)"))
    src = ast.unparse(fn)
    assert "row[0, 0 % n] += 1.0" in src
    assert "out[:] = n" in src


@pytest.mark.parametrize(
    ("dims", "expr", "axes"),
    [
        (("M",), "a[0:3 * npeaks:3]", ["((3 * npeaks) + 2) // 3"]),
        (("M",), "a[:npeaks]", ["npeaks"]),
        (("M",), "a[2:7]", ["(7) - (2)"]),
        (("M",), "a[::2]", ["((M) + 1) // 2"]),
        (("M",), "a[:-1]", ["(M) - 1"]),
        # A whole-axis slice is the one case where the source extent IS the answer, and it stays the very object it was
        # handed -- callers pass AST exprs through this untouched.
        (("M", "N"), "a[:, :]", ["M", "N"]),
        # A symbolic or reversed step has no ceiling form here, and answering with the source extent would be a wrong
        # number presented as a resolved one.
        (("M",), "a[::k]", []),
        (("M",), "a[::-1]", []),
        # One unsizable axis takes the whole shape with it -- a partially-right shape is not a shape.
        (("M", "N"), "a[::k, :]", []),
    ],
)
def test_a_bounded_or_strided_slice_is_sized_not_passed_through(
    dims: tuple[str, ...], expr: str, axes: list[str]
) -> None:
    # A slice axis keeps the SOURCE extent only for a whole-axis slice.
    assert axes_(dims, expr) == axes

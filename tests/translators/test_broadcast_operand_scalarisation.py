# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Scalarising an operand that carries its own broadcast reshape."""

import ast

import pytest

from hpcagent_bench.translators.numpyto_common.lib_nodes import scalarize_at_iters


def iters(n: int) -> list[ast.expr]:
    return [ast.Name(id=f"__w{i}", ctx=ast.Load()) for i in range(n)]


def scalarised(src: str, shapes: dict[str, tuple[str, ...]], n: int) -> str:
    """``src`` rendered at an ``n``-deep nest by the np.* expanders' scalariser."""
    return ast.unparse(scalarize_at_iters(ast.parse(src, mode="eval").body, iters(n), shapes))


@pytest.mark.parametrize(
    ("depth", "expected"),
    [
        # The offset is zero when the ranks already agree -- the arithmetic that was there before.
        pytest.param(3, "cxyz[__w0, __w1, __w2]", id="equal-rank-is-unchanged"),
        # numpy broadcasts right-aligned: under a 4-deep nest a rank-3 read takes the LAST three iters.
        pytest.param(4, "cxyz[__w1, __w2, __w3]", id="lower-rank-right-aligns"),
    ],
)
def test_a_lower_rank_subscript_operand_right_aligns(depth: int, expected: str) -> None:
    got = scalarised("cxyz[:a, :b, :c]", {"cxyz": ("A", "B", "C")}, depth)
    assert got == expected, got

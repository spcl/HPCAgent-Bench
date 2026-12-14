# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Python builtins inside a shape token have to become C, not be copied through.

A kernel defends a manifest scalar with ``int(group_norm_num_groups)`` before passing it as an
extent, and that call rides into the allocation's shape. ``int`` is a TYPE in C, not a function, so
copying the token through emitted ``int(group_norm_num_groups)`` and the compiler stopped at
``expected ')' before 'group_norm_num_groups'`` -- a whole kernel lost to one token.

The cast is not a workaround for the syntax: it is the same operation. Python's ``int()`` and a C
integer cast both truncate toward zero.
"""

import ast

import pytest

from hpcagent_bench.translators.numpyto_c.emit import c_shape_token, render_c_shape


def render(expr: str) -> str:
    return render_c_shape(ast.parse(expr, mode="eval"))


def test_shape_token_entry_point_agrees() -> None:
    """The token entry point is what the allocation sites call, so pin it too."""
    assert c_shape_token("int(num_groups)") == "(int64_t)(num_groups)"


@pytest.mark.parametrize("expr", ["int_floor(a, b)", "__npb_int_pow(a, b)"])
def test_real_c_helpers_are_still_emitted_as_calls(expr: str) -> None:
    """Only `int` is reinterpreted; a genuine C helper call must stay a call."""
    assert render(expr) == expr


def test_an_extent_read_out_of_an_index_array_is_indexed_in_c() -> None:
    """minife sizes a buffer by ``row_offsets[n] - row_offsets[0]``: a subscript is C syntax already."""
    assert (
        c_shape_token("row_offsets[(nx + 1) * 2] - row_offsets[0]") == "(row_offsets[((nx + 1) * 2)] - row_offsets[0])"
    )
    assert c_shape_token("grid[i, j]") == "grid[i][j]"

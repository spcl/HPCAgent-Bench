# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for ``np.var / std / argmax / argmin / any / all /
count_nonzero / linalg.norm`` expanders with axis = None / int /
tuple semantics + keepdims.

The contract under test is the LOOP STRUCTURE produced by each
expander -- iteration count and per-axis subscript form. Numerical
correctness is checked separately by the compile-and-run sweep.
"""

import ast

import pytest

from hpcagent_bench.translators.numpyto_common.lib_nodes import (
    expand_all,
    expand_argmax,
    expand_linalg_norm,
    expand_var,
)
from tests.translators.expand_ctx import expand_ctx


def call_args(src: str) -> tuple[list[ast.expr], list[ast.keyword]]:
    call = ast.parse(src, mode="eval").body
    return call.args, call.keywords


def target(name: str) -> ast.Name:
    return ast.Name(id=name, ctx=ast.Store())


def count_for_loops(stmts: list[ast.stmt]) -> int:
    n = 0
    for stmt in stmts:
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.For):
                n += 1
    return n


# A. np.var                                                                   #


def has_const_zero_subscript(stmts: list[ast.stmt]) -> bool:
    """Whether any subscript indexes a constant 0 (the reduced axis kept by ``keepdims``)."""
    for stmt in stmts:
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Tuple):
                for elt in sub.slice.elts:
                    if isinstance(elt, ast.Constant) and elt.value == 0:
                        return True
    return False


def test_var_axis_tuple_of_three_on_four_dim() -> None:
    """conv2d-style: ``np.var(arr, axis=(1, 2, 3))`` on (N, H, W, C) ->
    keeps axis 0, reduces inner three. 1 outer + 3 inner = 4 loops
    for mean, 1 outer + 3 inner = 4 loops for the squared-dev pass.
    Total = 8."""
    args, kws = call_args("np.var(A, axis=(1, 2, 3))")
    stmts = expand_var(target("out"), args, {"A": ("N", "H", "W", "C")}, expand_ctx(kws))
    assert count_for_loops(stmts) == 8


def test_var_keepdims_writes_const_zero_on_reduced_axis() -> None:
    args, kws = call_args("np.var(A, axis=1, keepdims=True)")
    stmts = expand_var(target("out"), args, {"A": ("N", "M", "K")}, expand_ctx(kws))
    assert has_const_zero_subscript(stmts)


# B. np.any / np.all                                                          #


def test_all_axis_tuple_collapses_to_scalar() -> None:
    args, kws = call_args("np.all(A, axis=(0, 1))")
    stmts = expand_all(target("out"), args, {"A": ("N", "M")}, expand_ctx(kws))
    # All axes reduced, no kept axes -> 2 inner loops.
    assert count_for_loops(stmts) == 2


# C. np.argmax / np.argmin                                                    #


def test_argmax_axis_tuple_two_axes_on_three_dim() -> None:
    """``np.argmax(A, axis=(0, 1))`` on (N, M, K) -> keeps axis 2;
    per-K position writes the FLAT index across (N, M). Loop count:
    1 outer (K) + 2 inner = 3."""
    args, kws = call_args("np.argmax(A, axis=(0, 1))")
    stmts = expand_argmax(target("out"), args, {"A": ("N", "M", "K")}, expand_ctx(kws))
    assert count_for_loops(stmts) == 3


def test_argmax_axis_tuple_duplicate_rejected() -> None:
    """``np.argmax(A, axis=(0, 0))`` is a user error -- numpy itself
    raises ValueError on duplicate axes."""
    args, kws = call_args("np.argmax(A, axis=(0, 0))")
    with pytest.raises(NotImplementedError, match="duplicate"):
        expand_argmax(target("out"), args, {"A": ("N", "M")}, expand_ctx(kws))


# D. np.linalg.norm (full axis + keepdims)                                    #


def test_linalg_norm_keepdims_true() -> None:
    args, kws = call_args("np.linalg.norm(A, axis=0, keepdims=True)")
    stmts = expand_linalg_norm(target("out"), args, {"A": ("N", "M")}, expand_ctx(kws))
    # Same loop count -- keepdims only affects the target subscript.
    assert count_for_loops(stmts) == 2
    assert has_const_zero_subscript(stmts)


def test_linalg_norm_rejects_unsupported_ord() -> None:
    """Supported: the default 2-norm, ``ord=1`` (sum|v|) and ``ord=inf`` (max|v|).
    An arbitrary p-norm (``ord=3``) has no closed-form elementwise lowering, so it must
    still raise (callers do it by hand)."""
    args, kws = call_args("np.linalg.norm(A, ord=3)")
    with pytest.raises(NotImplementedError):
        expand_linalg_norm(target("out"), args, {"A": ("N",)}, expand_ctx(kws))

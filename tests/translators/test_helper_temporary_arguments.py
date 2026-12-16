# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Which call arguments are buffers the caller allocates, and so take the compute dtype."""

import ast

import pytest

from hpcagent_bench.translators.numpyto_common.frontend.helper_params import is_temporary, keeps_parameter_dtype

FORMAL = {"w", "x"}


@pytest.mark.parametrize("arg", ["w", "w[0]", "w[0][1]", "w[0, :, :]"])
def test_a_parameter_and_an_index_into_it_are_not_temporaries(arg: str) -> None:
    assert not is_temporary(ast.parse(arg, mode="eval").body, FORMAL)


@pytest.mark.parametrize("arg", ["local", "local[0]", "w[1:3]", "x @ w", "w[1:3][0]", "w[k]", "w[k - 1, 0]"])
def test_a_local_a_bounded_window_and_an_expression_are_temporaries(arg: str) -> None:
    assert is_temporary(ast.parse(arg, mode="eval").body, FORMAL)


def test_a_local_copied_from_a_parameter_keeps_the_parameters_dtype() -> None:
    fn = ast.parse(
        "def f(h0, out):\n"
        " hn = h0.copy()\n"
        " layer_in = np.empty_like(out)\n"
        " fresh = np.zeros(4)\n"
        " cast = h0.astype(np.float32)\n"
        " both = np.empty_like(out, dtype=np.float32)\n"
    ).body[0]
    assert isinstance(fn, ast.FunctionDef)
    formal = {"h0", "out"}
    assert keeps_parameter_dtype(fn, "hn", formal)
    assert keeps_parameter_dtype(fn, "layer_in", formal)
    assert not keeps_parameter_dtype(fn, "fresh", formal)
    assert not keeps_parameter_dtype(fn, "both", formal)

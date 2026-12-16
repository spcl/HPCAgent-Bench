# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A kept helper that counts or indexes with a scalar parameter declares it an integer."""

import ast

from hpcagent_bench.translators.numpyto_common.frontend import widen_counting_scalar_params
from hpcagent_bench.translators.numpyto_common.ir import ScalarDesc


def test_a_scalar_the_body_only_compares_keeps_its_inferred_dtype() -> None:
    """The widening reads evidence, not a hunch: a parameter nothing counts with is left alone."""
    hfn = ast.parse("def h(x, y):\n    if x > y:\n        return x\n    return y\n").body[0]
    scalars = [ScalarDesc(name="x", dtype="float64"), ScalarDesc(name="y", dtype="float64")]
    widen_counting_scalar_params(hfn, scalars)
    assert [s.dtype for s in scalars] == ["float64", "float64"]

# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Gather indices spelled as a BOUNDED slice, and the rank a contraction result carries."""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import pytest

from tests.translators.op_oracle import all_ok, run_op

BACKENDS = ("c", "fortran")
TOL = 1e-9


class Case(NamedTuple):
    """One compile-and-run input set for ``run_op``."""

    src: str
    inputs: dict[str, np.ndarray]
    outputs: dict[str, tuple[int, ...]]
    symbols: dict[str, int]
    shapes: dict[str, str]
    dtypes: dict[str, str]


def bounded_gather() -> Case:
    # minife's ``contrib = values[:nnz] * x[cols[:nnz]]``.
    src = (
        "import numpy as np\n"
        "def f(nnz_box, cols, values, x, out):\n"
        "    nnz = int(nnz_box[0])\n"
        "    contrib = values[:nnz] * x[cols[:nnz]]\n"
        "    out[:nnz] = contrib\n"
    )
    NNZMAX, NCOL = 12, 7
    nnz = 5  # deliberately < NNZMAX: the padding beyond it must never be read
    rng = np.random.default_rng(0)
    nnz_box = np.array([nnz], dtype=np.int64)
    cols = rng.integers(0, NCOL, size=NNZMAX).astype(np.int64)
    values = rng.standard_normal(NNZMAX)
    x = rng.standard_normal(NCOL)
    return Case(
        src,
        {"nnz_box": nnz_box, "cols": cols, "values": values, "x": x},
        {"out": (NNZMAX,)},
        {"NNZMAX": NNZMAX, "NCOL": NCOL},
        {"nnz_box": "(1,)", "cols": "(NNZMAX,)", "values": "(NNZMAX,)", "x": "(NCOL,)", "out": "(NNZMAX,)"},
        {"nnz_box": "int64", "cols": "int64"},
    )


def offset_gather() -> Case:
    # ``x[cols[1:1+m]]`` reads ``cols[1 + k]`` at result position k.
    src = (
        "import numpy as np\n"
        "def f(cols, values, x, out):\n"
        "    m = out.shape[0]\n"
        "    contrib = values[1:1 + m] * x[cols[1:1 + m]]\n"
        "    out[:] = contrib\n"
    )
    NNZ, NCOL, M = 9, 6, 4
    rng = np.random.default_rng(1)
    cols = rng.integers(0, NCOL, size=NNZ).astype(np.int64)
    values = rng.standard_normal(NNZ)
    x = rng.standard_normal(NCOL)
    return Case(
        src,
        {"cols": cols, "values": values, "x": x},
        {"out": (M,)},
        {"NNZ": NNZ, "NCOL": NCOL, "M": M},
        {"cols": "(NNZ,)", "values": "(NNZ,)", "x": "(NCOL,)", "out": "(M,)"},
        {"cols": "int64"},
    )


def moveaxis_over_contraction() -> Case:
    # ``tensordot(a, b, axes=([2], [0]))`` on rank-3 operands is rank 4, not the ``max(3, 3)`` the broadcast fallback
    # reported -- and a rank read wrong gives ``moveaxis`` a permutation of the wrong length for the array it permutes.
    src = (
        "import numpy as np\n"
        "def f(a, b, out):\n"
        "    out[:, :, :, :] = np.moveaxis(np.tensordot(a, b, axes=([2], [0])), 0, 1)\n"
    )
    P, Q, R, S, T = 2, 3, 4, 2, 3
    rng = np.random.default_rng(4)
    a = rng.standard_normal((P, Q, R))
    b = rng.standard_normal((R, S, T))
    return Case(
        src,
        {"a": a, "b": b},
        {"out": (Q, P, S, T)},
        {"P": P, "Q": Q, "R": R, "S": S, "T": T},
        {"a": "(P,Q,R)", "b": "(R,S,T)", "out": "(Q,P,S,T)"},
        {},
    )


@pytest.mark.parametrize("case", [bounded_gather, offset_gather, moveaxis_over_contraction])
def test_a_gather_index_bounded_by_a_runtime_scalar_shorter_than_the_buffer(
    case: Callable[[], Case],
) -> None:
    one = case()
    res = run_op(
        one.src,
        "f",
        one.inputs,
        one.outputs,
        one.symbols,
        shapes=one.shapes,
        dtypes=one.dtypes or None,
        backends=BACKENDS,
        rtol=TOL,
        atol=TOL,
    )
    passed, r = all_ok(res)
    assert passed, r

# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fancy index-array scatter / gather with a runtime-materialised index row."""

import numpy as np

from tests.translators.op_oracle import all_ok, run_op

ALL = ("c", "cpp", "fortran", "numba")


def test_scatter_add_duplicate_indices_is_buffered() -> None:
    # numpy fancy ``A[idx] += rhs`` is BUFFERED, not accumulating: a repeated index is written once (last-write-wins),
    # NOT summed.
    src = "import numpy as np\ndef scatter(idx, rhs, A):\n A[idx] += rhs\n"
    idx = np.array([0, 0, 1, 3, 3, 3], dtype=np.int64)
    rhs = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    ok, res = all_ok(
        run_op(
            src,
            "scatter",
            {"idx": idx, "rhs": rhs},
            {"A": (5,)},
            {"nk": 6, "nn": 5},
            shapes={"idx": "(nk,)", "rhs": "(nk,)", "A": "(nn,)"},
            backends=ALL,
        )
    )
    assert ok, res


def test_roll_sliced_self_assign() -> None:
    # ``X[:, :, k] = np.roll(X[:, :, k], -1, axis=1)`` -- the QE vexx negrp>1 band-group shift: sliced operand AND
    # target, in place.
    src = "import numpy as np\ndef roll_self(buf):\n buf[:, :, 0] = np.roll(buf[:, :, 0], -1, axis=1)\n"
    R, C, D = 3, 5, 1
    ok, res = all_ok(
        run_op(
            src, "roll_self", {}, {"buf": (R, C, D)}, {"R": R, "C": C, "D": D}, shapes={"buf": "(R,C,D)"}, backends=ALL
        )
    )
    assert ok, res


def test_chained_gather_composes_the_outer_index_into_the_index_array() -> None:
    """``A[idx][j] == A[idx[j]]``, NOT ``A[idx, j]``."""
    import ast as ast_

    from hpcagent_bench.translators.numpyto_common.lowering import ChainedSubscriptFlattener

    x = np.arange(12.0).reshape(4, 3)
    aj = np.array([[2, 0], [1, 3], [3, 3]])
    assert np.array_equal(x[aj][:, None, :, :], x[aj[:, None], :])

    tree = ast_.parse("y = x[aj][:, None, :, :]")
    ChainedSubscriptFlattener({"x": ("n", "3"), "aj": ("p", "j")}).visit(tree)
    assert ast_.unparse(tree).strip() == "y = x[aj[:, None], :]"


def test_gather_two_broadcast_arrays_plus_scalar_axis() -> None:
    src = (
        "import numpy as np\n"
        "def gather3(A, r, c, out):\n"
        " nrow, ncol, nblk = A.shape\n"
        " t = np.zeros((nrow, ncol), A.dtype)\n"
        " t = A[r, c, 0]\n"
        " out[:, :] = t\n"
    )
    nrow, ncol, nblk = 5, 4, 3
    rng = np.random.default_rng(0)
    A = rng.standard_normal((nrow, ncol, nblk))
    r = rng.integers(0, nrow, size=(nrow, 1)).astype(np.int64)
    c = rng.integers(0, ncol, size=(1, ncol)).astype(np.int64)
    ok, res = all_ok(
        run_op(
            src,
            "gather3",
            {"A": A, "r": r, "c": c},
            {"out": (nrow, ncol)},
            {"nrow": nrow, "ncol": ncol, "nblk": nblk},
            shapes={"A": "(nrow,ncol,nblk)", "r": "(nrow,1)", "c": "(1,ncol)", "out": "(nrow,ncol)"},
            backends=("c", "cpp", "fortran"),
        )
    )
    assert ok, res


def test_gather_broadcast_axis_extent_one_reads_index_zero() -> None:
    src = (
        "import numpy as np\n"
        "def gather_bcast(A, r, c, out):\n"
        " nrow, ncol = A.shape\n"
        " t = np.zeros((nrow, ncol), A.dtype)\n"
        " t = A[r, c]\n"
        " out[:, :] = t\n"
    )
    nrow, ncol = 5, 4
    rng = np.random.default_rng(2)
    A = rng.standard_normal((nrow, ncol))
    r = rng.integers(0, nrow, size=(nrow, 1)).astype(np.int64)
    c = rng.integers(0, ncol, size=(1, ncol)).astype(np.int64)
    ok, res = all_ok(
        run_op(
            src,
            "gather_bcast",
            {"A": A, "r": r, "c": c},
            {"out": (nrow, ncol)},
            {"nrow": nrow, "ncol": ncol},
            shapes={"A": "(nrow,ncol)", "r": "(nrow,1)", "c": "(1,ncol)", "out": "(nrow,ncol)"},
            backends=("c", "cpp", "fortran"),
        )
    )
    assert ok, res

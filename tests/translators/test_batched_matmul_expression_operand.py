# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Batched ``@`` where an operand is an EXPRESSION, not a bare Name."""

import pathlib

import numpy as np
import pytest

from tests.translators.op_oracle import assert_all_ok, run_op

SYMS = {"NB": 3, "MM": 4, "KK": 5, "NN": 2, "NT": 2}
BACKENDS = ("c", "cpp", "fortran")

#: Distinct primes-ish scales per tap so a lowering that reads the WRONG tap disagrees.
W = (
    np.arange(SYMS["KK"] * SYMS["NN"] * SYMS["NT"], dtype=np.float64).reshape(SYMS["KK"], SYMS["NN"], SYMS["NT"]) + 1.0
) / 7.0
X = (
    np.arange(SYMS["NB"] * SYMS["MM"] * SYMS["KK"], dtype=np.float64).reshape(SYMS["NB"], SYMS["MM"], SYMS["KK"]) - 3.0
) / 5.0
A = (np.arange(SYMS["MM"] * SYMS["KK"], dtype=np.float64).reshape(SYMS["MM"], SYMS["KK"]) + 2.0) / 3.0
V = (
    np.arange(SYMS["NB"] * SYMS["KK"] * SYMS["NN"], dtype=np.float64).reshape(SYMS["NB"], SYMS["KK"], SYMS["NN"]) - 1.0
) / 11.0

RIGHT_SRC = (
    "import numpy as np\n"
    "def bmr(x, w, out):\n"
    "    nt = w.shape[2]\n"
    "    for t in range(nt):\n"
    "        out[:] = out + x @ w[:, :, t]\n"
)

LEFT_SRC = "import numpy as np\ndef bml(a, v, out):\n    out[:] = a @ v[:, :, :]\n"


def test_batched_matmul_with_a_sliced_right_operand() -> None:
    """``(NB, MM, KK) @ w[:, :, t]`` -- the conv_transpose2d shape."""
    status = run_op(
        RIGHT_SRC,
        "bmr",
        {"x": X.copy(), "w": W.copy()},
        {"out": (SYMS["NB"], SYMS["MM"], SYMS["NN"])},
        SYMS,
        shapes={"x": "(NB, MM, KK)", "w": "(KK, NN, NT)", "out": "(NB, MM, NN)"},
        backends=BACKENDS,
    )
    assert_all_ok(status)
    status = run_op(
        LEFT_SRC,
        "bml",
        {"a": A.copy(), "v": V.copy()},
        {"out": (SYMS["NB"], SYMS["MM"], SYMS["NN"])},
        SYMS,
        shapes={"a": "(MM, KK)", "v": "(NB, KK, NN)", "out": "(NB, MM, NN)"},
        backends=BACKENDS,
    )
    assert_all_ok(status)


#: A batched matmul whose contracted extents cannot be proven equal (``KK`` against ``LL``): the hoister declines it, as
#: it must when it cannot tell the contraction apart from a mismatch.
UNPROVEN_SRC = (
    "import numpy as np\n"
    "def bmu(x, w, out):\n"
    "    acc = np.zeros((x.shape[0], x.shape[1], w.shape[1]))\n"
    "    acc += x @ w\n"
    "    out[:] = acc\n"
)


def test_a_declined_batched_matmul_is_refused_not_scalarised(tmp_path: pathlib.Path) -> None:
    import json

    from hpcagent_bench.translators.numpyto_common.frontend import parse_kernel
    from hpcagent_bench.translators.numpyto_common.lowering import lower
    from tests.translators.op_oracle import bench_info_

    npy = tmp_path / "bmu_numpy.py"
    npy.write_text(UNPROVEN_SRC, encoding="utf-8")
    shapes = {"x": "(NB, MM, KK)", "w": "(LL, NN)", "out": "(NB, MM, NN)"}
    info = bench_info_("bmu", ["x", "w"], ["out"], shapes, {"NB": 2, "MM": 3, "KK": 4, "LL": 4, "NN": 2})
    bi = tmp_path / "bench_info.json"
    bi.write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(NotImplementedError, match="drop the contraction"):
        lower(parse_kernel(npy, bi))

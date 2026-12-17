# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""``np.floor``/``np.ceil`` on a forward-substituted int/int division must stay REAL."""

import json
import pathlib
import tempfile

import numpy as np

from tests.translators import op_oracle as oo

#: Mirrors cp2k_grid_integrate's ``kshifted = float(kcontinuous) - float(int(shift_local[2]))`` / ``kperiod =
#: float(int(npts_global[2]))`` / ``kg = int(kshifted - kperiod * np.floor(kshifted / kperiod))`` shape: a
#: loop-invariant scalar pair, read only inside the deeper ``j`` loop, is the exact
#: ``ForwardSubstituteInvariantScalars`` candidate.
SRC = (
    "import numpy as np\n"
    "def f(a, b, out):\n"
    "    for i in range(a.shape[0]):\n"
    "        shifted = float(i) - float(int(a[i]))\n"
    "        period = float(int(b[i]))\n"
    "        for j in range(out.shape[1]):\n"
    "            out[i, j] = shifted - period * np.floor(shifted / period)\n"
)

#: a[0] = 5 with i = 0 makes shifted = -5.0, period = 4.0: floor(-5/4) = floor(-1.25) = -2, giving out = -5 - 4*(-2) =
#: 3.0.
A = np.array([5, 0, 10, 3], dtype=np.int64)
B = np.array([4, 4, 4, 4], dtype=np.int64)


def test_floor_of_forward_substituted_scalar_stays_real_division() -> None:
    status = oo.run_op(
        SRC,
        "f",
        {"a": A, "b": B},
        {"out": (4, 2)},
        {"N": 4, "K": 2},
        shapes={"a": "(N,)", "b": "(N,)", "out": "(N, K)"},
        dtypes={"a": "int64", "b": "int64"},
        backends=("fortran",),
    )
    assert status == {"fortran": "ok"}, status

    # Direct text pin: whatever ``expr_is_integer`` decides about the substituted divide's operands, the SAME decision
    # must gate the division's own promotion -- so an ``aint(`` call's argument is never built from a bare (unwrapped)
    # integer-kind subexpression divide.
    d = pathlib.Path(tempfile.mkdtemp())
    npy = d / "f.py"
    npy.write_text(SRC)
    bi = d / "bi.json"
    bi.write_text(
        json.dumps(
            oo.bench_info_(
                "f",
                ["a", "b"],
                ["out"],
                {"a": "(N,)", "b": "(N,)", "out": "(N, K)"},
                {"N": 4, "K": 2},
                {"a": "int64", "b": "int64"},
            )
        )
    )
    oo.emit_native(npy, bi, d, "f")
    text = (d / "f.f90").read_text()
    assert "aint((INT(" not in text, f"aint() reached an unpromoted integer divide:\n{text}"

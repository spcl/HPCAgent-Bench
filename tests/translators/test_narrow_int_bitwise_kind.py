# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bitwise ops on a NARROW integer array, across every native backend.

An int8/int16/int32 array element promotes to the int64 ABI integer on a scalar read
(``INT(a(i), c_int64_t)`` in Fortran), so the literal it is paired with in a bitwise op has to be
suffixed to the PROMOTED kind. Suffixing it to the array's DECLARED width emitted
``IAND(int64, 1_c_int8_t)``, which gfortran rejects outright:
``Arguments of 'iand' have different kind type parameters``. comet_int4_gemm was the first kernel
in the corpus to pair a narrow int array with a literal mask, so it shipped and CI found it.
"""

import numpy as np

from tests.translators.op_oracle import all_ok, run_op

ALL = ("c", "cpp", "fortran", "numba")

SRC = (
    "import numpy as np\n"
    "def f(codes, out):\n"
    "    for i in range(out.shape[0]):\n"
    "        out[i] = (codes[i] & 1) + ((codes[i] >> 1) & 1)\n"
)


def test_a_narrow_int_array_masks_against_a_literal_on_every_backend() -> None:
    for tag, npdt in (("int8", np.int8), ("int16", np.int16), ("int32", np.int32)):
        codes = np.arange(8, dtype=npdt)
        ok, res = all_ok(
            run_op(
                SRC,
                "f",
                {"codes": codes},
                {"out": (8,)},
                {"N": 8},
                shapes={"codes": "(N,)", "out": "(N,)"},
                backends=ALL,
                dtypes={"codes": tag, "out": "int64"},
            )
        )
        assert ok, (tag, res)


#: int4_gemm's unpack after nest fusion inlines ``packed = w[i].astype(np.int32)`` into ``packed & 15``: the operand
#: is then a cast, not the int32 temp, and the literal still has to take the cast's kind.
CAST_SRC = (
    "import numpy as np\n"
    "def f(codes, out):\n"
    "    for i in range(out.shape[0]):\n"
    "        out[i] = codes[i].astype(np.int32) & 15\n"
)


def test_a_literal_masked_against_an_int32_cast_takes_the_cast_kind() -> None:
    """Regression: the literal took the int64 kind of the narrow read UNDER the cast, and gfortran refused
    ``IAND(INT(..., c_int32_t), 15_c_int64_t)``: ``Arguments of 'iand' have different kind type parameters``."""
    codes = np.arange(-8, 8, dtype=np.int8)
    ok, res = all_ok(
        run_op(
            CAST_SRC,
            "f",
            {"codes": codes},
            {"out": (16,)},
            {"N": 16},
            shapes={"codes": "(N,)", "out": "(N,)"},
            backends=ALL,
            dtypes={"codes": "int8", "out": "int64"},
        )
    )
    assert ok, res

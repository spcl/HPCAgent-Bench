# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A scalar-used local assigned an all-size-1 broadcast is a SCALAR, not a ``(1,)`` array."""

import numpy as np

from hpcagent_bench.translators.numpyto_common.ir import KernelIR
from tests.translators.op_oracle import all_ok, parse_source, run_op

ALL = ("c", "cpp", "fortran", "numba")

# max + argmax over ``a`` seeded from the size-1 buffer x[0]; ``c`` is the s315 scalar-from-size-1-broadcast.
SRC = (
    "def f(a, x, out):\n"
    "    m = x[0]\n"
    "    idx = 0\n"
    "    for i in range(len(a)):\n"
    "        c = (a[i] > x)\n"
    "        if c:\n"
    "            m = a[i]\n"
    "            idx = i\n"
    "    out[0] = m + float(idx)\n"
)


def test_scalar_local_from_size1_broadcast_all_backends() -> None:
    a = np.array([0.2, 0.9, 0.5, 0.7, 0.1, 0.95, 0.3], dtype=np.float64)
    ok, res = all_ok(
        run_op(
            SRC,
            "f",
            {"a": a, "x": np.array([0.0])},
            {"out": (1,)},
            {"N": len(a)},
            shapes={"a": "(N,)", "x": "(1,)", "out": "(1,)"},
            backends=ALL,
        )
    )
    assert ok, res


def kir_(src: str) -> KernelIR:
    from hpcagent_bench.translators.numpyto_common.lowering import lower

    return lower(parse_source(src, "f", ["a", "x"], ["out"], {"a": "(N,)", "x": "(1,)", "out": "(1,)"}, {"N": 8}))

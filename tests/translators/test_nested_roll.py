# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for ``np.roll`` nested inside a broadcast expression."""

import shutil

import numpy as np
import pytest

from tests.translators.op_oracle import assert_all_ok, run_op

NATIVE = ("c", "fortran")


def oracle_available() -> None:
    if not (shutil.which("gcc") and shutil.which("gfortran")):
        pytest.skip("gcc/gfortran needed for the native numerical check")


@pytest.mark.parametrize(
    ("rhs", "seed"),
    [
        # Positive shift, kw axis, Subscript operand (the ls3df _hpsi bug).
        pytest.param("a[..., None] * np.roll(b[1], 1, axis=0)", 0, id="subscript-operand"),
        # Negative shift + kw axis, the acc = ... + w * (roll(+m) + roll(-m)) stencil.
        pytest.param("a[..., None] * (np.roll(b[1], 2, axis=2) + np.roll(b[1], -2, axis=2))", 1, id="negative-shift"),
        # Positional (non-kw) axis argument, Subscript operand.
        pytest.param("a[..., None] * np.roll(b[2], 1, 1)", 2, id="positional-axis"),
    ],
)
def test_nested_roll_of_a_subscript_operand_e2e(rhs: str, seed: int) -> None:
    oracle_available()
    rng = np.random.default_rng(seed)
    src = f"import numpy as np\ndef f(a, b, out):\n    out[:] = {rhs}\n"
    a, b = rng.random((4, 5)), rng.random((3, 4, 5, 6))
    res = run_op(
        src,
        "f",
        {"a": a, "b": b},
        {"out": (4, 5, 6)},
        {"K": 3, "X": 4, "Y": 5, "Z": 6},
        shapes={"a": "(X, Y)", "b": "(K, X, Y, Z)", "out": "(X, Y, Z)"},
        rtol=1e-6,
        atol=1e-6,
        backends=NATIVE,
    )
    assert_all_ok(res, f"nested-roll[{rhs}]")

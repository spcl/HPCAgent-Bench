# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""``A[:, mask] = v`` -- a boolean mask on a NON-leading axis, and its ``~mask`` inversion."""

import numpy as np
import pytest

from hpcagent_bench.translators.numpyto_c.emit import emit_c
from hpcagent_bench.translators.numpyto_common.lowering import lower
from tests.translators.op_oracle import assert_all_ok, parse_source, run_op

SYMS = {"NR": 3, "NC": 5}
SHAPES = {"a": "(NR, NC)", "idx": "(NC,)", "out": "(NR, NC)"}
DTYPES = {"idx": "int64"}

#: ``idx`` is built so the mask is mixed -- an all-true or all-false mask agrees with numpy under a broken guard too.
IDX = np.array([0, 1, 2, 3, 0], dtype=np.int64)
A = np.arange(15, dtype=np.float64).reshape(3, 5) + 1.0
#: The leading-axis case below uses its own (NBLK, BSQ) buffer.
LEAD_A = np.arange(12, dtype=np.float64).reshape(4, 3) + 1.0


def kernel(store: str) -> str:
    return (
        f"import numpy as np\ndef am(a, idx, out):\n    valid = (idx != 0) & (idx <= 2)\n    out[:] = a\n    {store}\n"
    )


STORES = ["out[:, ~valid] = 0.0", "out[:, valid] = 0.0", "out[:, ~valid] = 7.5"]


@pytest.mark.parametrize("store", STORES)
def test_axis_mask_store_agrees_with_numpy(store: str) -> None:
    status = run_op(
        kernel(store),
        "am",
        {"a": A.copy(), "idx": IDX.copy()},
        {"out": (3, 5)},
        SYMS,
        shapes=SHAPES,
        dtypes=DTYPES,
        backends=("c", "cpp", "fortran"),
    )
    assert_all_ok(status, store)


def test_an_array_rhs_over_a_masked_axis_is_declined() -> None:
    src = (
        "import numpy as np\n"
        "def am(a, idx, out):\n"
        "    valid = (idx != 0) & (idx <= 2)\n"
        "    out[:] = a\n"
        "    out[:, valid] = a[:, valid]\n"
    )
    kir = parse_source(src, "am", ["a", "idx"], ["out"], SHAPES, SYMS, DTYPES)
    with pytest.raises(NotImplementedError, match="MASK"):
        emit_c(lower(kir), fn_name="am")


#: cp2k_density_matrix_trs4's filter step: a per-row norm test zeroing whole rows of a (nblocks, bs * bs) buffer.
LEAD_SYMS = {"NBLK": 4, "BSQ": 3}
LEAD_SHAPES = {"a": "(NBLK, BSQ)", "norm": "(NBLK,)", "out": "(NBLK, BSQ)"}
#: Mixed on purpose: rows 1 and 2 survive, rows 0 and 3 are zeroed.
NORM = np.array([0.1, 5.0, 7.0, 0.2], dtype=np.float64)

LEAD_SRC = "import numpy as np\ndef lm(a, norm, out):\n    out[:] = a\n    out[norm < 1.0] = 0.0\n"


def test_a_mask_over_the_leading_axis_agrees_with_numpy() -> None:
    status = run_op(
        LEAD_SRC,
        "lm",
        {"a": LEAD_A.copy(), "norm": NORM.copy()},
        {"out": (4, 3)},
        LEAD_SYMS,
        shapes=LEAD_SHAPES,
        backends=("c", "cpp", "fortran"),
    )
    assert_all_ok(status)


def test_the_leading_axis_guard_reads_the_row_iterator() -> None:
    """The mask spans axis 0 only, so its guard must read the OUTER iterator."""
    kir = lower(parse_source(LEAD_SRC, "lm", ["a", "norm"], ["out"], LEAD_SHAPES, LEAD_SYMS))
    lines = [ln.strip() for ln in emit_c(kir, fn_name="lm").splitlines()]
    (guard,) = [ln for ln in lines if "norm[" in ln and ln.startswith("if")]
    outer = guard[guard.index("norm[") + len("norm[") : guard.index("]", guard.index("norm["))]
    (store,) = [ln for ln in lines if ln.startswith("out[") and "= 0.0" in ln]
    # The row iterator drives BOTH the guard and the store's FIRST subscript; the column iterator must not appear in the
    # guard at all.
    assert store.startswith(f"out[({outer})*"), (guard, store)
    assert guard.count("[") == 1, guard

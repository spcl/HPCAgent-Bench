# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-element ``np.repeat`` counts (the CSR row-index idiom) lower without a row-index array."""

import ast

import numpy as np
import pytest

from hpcagent_bench.translators.numpyto_common.lib_nodes import expand_repeat
from tests.translators.op_oracle import assert_all_ok, run_op

NATIVE = ("c", "cpp", "fortran")


def expand_(src: str, shapes: dict) -> str:
    """Run ``expand_repeat`` over the single ``out = np.repeat(...)`` statement in ``src``."""
    assign = ast.parse(src).body[0]
    shape_table = dict(shapes)
    stmts = expand_repeat(
        assign.targets[0], assign.value.args, shape_table, assign.value.keywords, local_dtypes={}, fresh_local_allocs={}
    )
    return "\n".join(ast.unparse(ast.fix_missing_locations(s)) for s in stmts)


def test_per_element_count_uses_running_offset_not_multiply() -> None:
    got = expand_("row_index = np.repeat(a, np.diff(p))", {"a": ("M",), "p": ("M + 1",)})
    assert "= 0" in got, f"no running offset init/advance in:\n{got}"
    assert "+= 1" in got, f"no running offset init/advance in:\n{got}"
    assert "p[__rep_i0 + 1] - p[__rep_i0]" in got, f"count not read as p[i+1] - p[i]:\n{got}"
    assert "* p" not in got, f"count array used as a scalar multiplier:\n{got}"
    assert "p *" not in got, f"count array used as a scalar multiplier:\n{got}"
    # The written element comes from the SOURCE at the outer index, not the count.
    assert "row_index[" in got
    assert "] = a[__rep_i0]" in got


def test_extent_telescopes_to_diff_endpoints() -> None:
    shape_table = {"a": ("M",), "p": ("M + 1",)}
    fresh_local_allocs = {}
    assign = ast.parse("row_index = np.repeat(a, np.diff(p))").body[0]
    expand_repeat(
        assign.targets[0],
        assign.value.args,
        shape_table,
        assign.value.keywords,
        local_dtypes={},
        fresh_local_allocs=fresh_local_allocs,
    )
    assert shape_table["row_index"] == ("p[M + 1 - 1] - p[0]",)
    assert fresh_local_allocs["row_index"] == ("p[M + 1 - 1] - p[0]",)

    # A per-element count with no derivable sum (a bare counts array, not ``np.diff(p)``) must NOT guess an extent: it
    # is refused with a message naming the offending form.
    with pytest.raises(NotImplementedError, match="derivable sum"):
        expand_("row_index = np.repeat(a, counts)", {"a": ("M",), "counts": ("M",)})


def test_numeric_row_lengths_from_csr_row_ptr_zero_and_unequal_counts() -> None:
    """The idiom that found the gap, exercised end to end: spmv's ``row_index = np.repeat(np.arange(M),
    np.diff(A_indptr))``."""
    p = np.array([0, 2, 2, 5, 9], dtype=np.int64)
    m = p.shape[0] - 1
    expected = np.repeat(np.arange(m), np.diff(p))
    k = int(expected.shape[0])
    src = (
        "import numpy as np\n\n"
        "def k(p, out):\n"
        "    m = p.shape[0] - 1\n"
        "    row_index = np.repeat(np.arange(m), np.diff(p))\n"
        "    out[:] = row_index\n"
    )
    assert_all_ok(
        run_op(
            src,
            "k",
            {"p": p},
            {"out": (k,)},
            {},
            shapes={"p": "(5,)", "out": f"({k},)"},
            backends=NATIVE,
            dtypes={"p": "int64", "out": "int64"},
        )
    )

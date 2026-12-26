# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A helper's ``M = nl.shape[1]`` is renamed to the alias ``M_1``, so the mask built from ``arange(M_1)`` must still
get its full ``(n_owned, M_1)`` shape. Taking it for ``(n_owned, 1)`` pinned every mask read to column 0."""

import json
import pathlib
import re
from collections.abc import Callable

import pytest

from hpcagent_bench.translators.numpyto_c.emit import emit_c
from hpcagent_bench.translators.numpyto_common.frontend import parse_kernel
from hpcagent_bench.translators.numpyto_common.ir import KernelIR
from hpcagent_bench.translators.numpyto_common.lowering import lower
from hpcagent_bench.translators.numpyto_fortran.emit import emit_fortran

MASK_GATHER = """import numpy as np
def k(x, nl, cnt, out, n_local):
    out[:] = helper(x, nl, cnt, n_local)
def helper(x, nl, cnt, n_local):
    n_owned = int(n_local)
    M = nl.shape[1]
    slot = np.arange(M)
    valid = slot[None, :] < cnt[:n_owned, None]
    j = np.where(valid, nl[:n_owned], 0)
    d = x[:n_owned, None, :] - x[j]
    return d
"""


def kernel_ir(d: pathlib.Path) -> KernelIR:
    (d / "k_numpy.py").write_text(MASK_GATHER)
    (d / "k.json").write_text(
        json.dumps(
            {
                "benchmark": {
                    "name": "k",
                    "short_name": "k",
                    "relative_path": ".",
                    "module_name": "k",
                    "func_name": "k",
                    "domain": "d",
                    "dwarf": "d",
                    "parameters": {"S": {"N": 4, "M": 3}},
                    "init": {
                        "func_name": "",
                        "input_args": [],
                        "output_args": [],
                        "arrays": {"x": "(N, 3)", "nl": "(N, M)", "cnt": "(N,)", "out": "(N, M, 3)"},
                        "dtypes": {"nl": "int32", "cnt": "int32"},
                    },
                    "input_args": ["x", "nl", "cnt", "out", "n_local"],
                    "array_args": ["x", "nl", "cnt", "out"],
                    "output_args": ["out"],
                }
            }
        )
    )
    return lower(parse_kernel(d / "k_numpy.py", d / "k.json"))


#: The gather's mask read per target: C ``valid[row*M_1 + col] ? ... : 0``, Fortran ``if (valid(col + 1, row + 1)) then``,
#: the mask named after the inlined helper.
MASK_READ = {
    "c": re.compile(r"valid\[[^\]]*\]\s*\?"),
    "fortran": re.compile(r"if \(\w*valid\([^\n]*\)\) then"),
}


# Reproducer: examinimd valid[i, 0] gather mask (main CI e2e fortran nonfinite)
@pytest.mark.parametrize("target, emit", [("c", emit_c), ("fortran", emit_fortran)])
def test_a_gather_mask_over_an_aliased_extent_is_read_at_the_neighbor_iterator(
    target: str, emit: Callable[..., str], tmp_path: pathlib.Path
) -> None:
    reads = MASK_READ[target].findall(emit(kernel_ir(tmp_path), fn_name="k"))
    assert len(reads) == 1, reads
    assert "si1" in reads[0], reads[0]

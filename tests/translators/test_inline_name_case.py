# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A spliced helper local is unique against the caller's names and its siblings without regard to case."""

import ast
import pathlib

import numpy as np

from hpcagent_bench.translators.numpyto_fortran.emit import emit_fortran
from tests.translators.test_fortran_review_findings import run_fortran
from tests.translators.test_translator_review_findings import N, kernel_ir

#: ``h`` and ``H`` in one helper, as dwt2d's level has them.
BODY = """import numpy as np


def halves(a, out):
    for lvl in range(2):
        h = N >> (lvl + 1)
        H = a[0:h] - a[h : 2 * h]
        out[0:h] = H + H[::-1] * h


def k(a, out):
    halves(a, out)
"""


# Reproducer (never remove): h and H spliced as __inl1_h and __inl1_H, which Fortran reads as one name, so dwt2d's
# Fortran reference was refused once its helper was inlined
def test_locals_differing_by_case_stay_distinct(tmp_path: pathlib.Path) -> None:
    kir = kernel_ir(tmp_path, BODY, {"a": "(N,)", "out": "(N,)"}, ["out"])
    names = {n.id for n in ast.walk(kir.tree) if isinstance(n, ast.Name)}
    assert len({n.lower() for n in names}) == len(names), sorted(names)
    a, out = np.arange(N, dtype=np.float64) ** 2, np.zeros(N)
    run_fortran(emit_fortran(kir, fn_name="k"), tmp_path, [a, out])
    h, q = N // 2, N // 4
    wide, narrow = a[:h] - a[h:], a[:q] - a[q:h]
    np.testing.assert_array_equal(out[:h], np.concatenate([narrow + narrow[::-1] * q, (wide + wide[::-1] * h)[q:]]))

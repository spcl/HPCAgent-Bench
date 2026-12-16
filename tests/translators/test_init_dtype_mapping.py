# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The manifest's declared element types (``declared_dtypes``), the one dtype source of the frontend."""

import pytest

from hpcagent_bench.emit_bridge import InitDocument
from hpcagent_bench.translators.numpyto_common.frontend import declared_dtypes

# The DECLARED half: a manifest states an array's element type on its           #
# ``init.arrays`` entry, and the reader must pick it up from THAT spelling.     #
# Reading only ``init.dtypes`` (the retired one, which now carries symbols)     #
# silently defaulted every declared array to float64: complex buffers lost      #
# their imaginary part and int index arrays emitted as doubles.                 #


@pytest.mark.parametrize(
    ("document", "expected"),
    [
        pytest.param(
            {
                "arrays": {
                    "ip": {"shape": "(N,)", "dtype": "int32"},
                    "z": {"shape": "(N,)", "dtype": "complex128"},
                    "a": "(N,)",  # shorthand: shape only, no dtype to report
                }
            },
            {"ip": "int32", "z": "complex128"},
            id="arrays_entry",
        ),
        # A bench_info JSON on disk may predate the move, and ``init.dtypes`` is also where a non-array name
        # (a symbol / plain scalar) is typed -- both must come through.
        pytest.param(
            {"arrays": {"a": {"shape": "(N,)", "dtype": "int32"}}, "dtypes": {"b": "float32", "n_iter": "int64"}},
            {"a": "int32", "b": "float32", "n_iter": "int64"},
            id="legacy_block",
        ),
        # the current spelling wins over the legacy block
        pytest.param(
            {"arrays": {"a": {"shape": "(N,)", "dtype": "complex128"}}, "dtypes": {"a": "float64"}},
            {"a": "complex128"},
            id="arrays_entry_wins",
        ),
    ],
)
def test_declared_dtypes_reads_the_arrays_entry(document: dict[str, object], expected: dict[str, str]) -> None:
    assert declared_dtypes(InitDocument.model_validate(document)) == expected

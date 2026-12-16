# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""``arr[idx] = v`` is a boolean-MASK select or an integer-index SCATTER, and only the index array's DTYPE separates
them -- shape equality cannot."""

import re

from hpcagent_bench.translators.numpyto_c.emit import emit_c
from hpcagent_bench.translators.numpyto_common.lowering import lower
from tests.translators.op_oracle import parse_source


def emit_c_(src: str, inputs: list[str], shapes: dict[str, str], syms: dict[str, int], dtypes: dict[str, str]) -> str:
    return emit_c(lower(parse_source(src, "f", inputs, [], shapes, syms, dtypes)), fn_name="f")


SRC = "import numpy as np\ndef f(out, idx):\n out[idx] = 0.0\n"


def test_the_scatter_runs_over_the_index_set_not_the_target() -> None:
    """The loop bound is the INDEX array's extent."""
    c = emit_c_(SRC, ["out", "idx"], {"out": "(N,)", "idx": "(M,)"}, {"N": 8, "M": 3}, {"idx": "int64"})
    scatter = [ln for ln in c.splitlines() if "out[idx[" in ln]
    assert scatter, c
    bound = [ln for ln in c.splitlines() if "for (" in ln and "< M;" in ln]
    assert bound, f"scatter loop is not bounded by the index extent M:\n{c}"


def test_a_mask_computed_in_the_kernel_is_still_a_mask() -> None:
    src = "import numpy as np\ndef f(out, src, horizon):\n m = np.less(src, horizon)\n out[m] = 0.0\n"
    c = emit_c_(src, ["out", "src", "horizon"], {"out": "(N,)", "src": "(N,)"}, {"N": 8}, {})
    # Nest fusion may merge producer and consumer and contract ``m`` to the scalar ``__nfsN``: still a guard on the
    # mask.
    assert re.search(r"if \((m\[[^]]+\]|__nfs\d+)\)", c), (
        f"a kernel-computed np.less mask did not lower to a guard:\n{c}"
    )
    assert "out[m]" not in c, f"mask left as a raw array subscript (will not compile):\n{c}"

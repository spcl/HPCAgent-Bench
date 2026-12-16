# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A tuple-returning helper has no ABI to be called across, so the frontend splices it into its call site as ONE
expression: a conditional selecting between tuple literals."""

import json
import pathlib
from collections.abc import Callable

import pytest

from hpcagent_bench.translators.numpyto_c.emit import emit_c
from hpcagent_bench.translators.numpyto_common.frontend import parse_kernel
from hpcagent_bench.translators.numpyto_common.ir import KernelIR
from hpcagent_bench.translators.numpyto_common.lowering import lower
from hpcagent_bench.translators.numpyto_fortran.emit import emit_fortran

#: A guarded early return and a fall-through one, both 4-tuples, over locals the splice folds in.
TUPLE_HELPER_KERNEL = """import numpy as np


def _span(n, s, k):
    off = k - 1
    lo = 0 if off >= 0 else (-off + s - 1) // s
    if off < 0 or lo >= n:
        return lo, lo, 700, 800
    hi = min(n, off // s + 1)
    return lo, hi, 900, 1000


def k(a, out):
    for i in range(3):
        lo, hi, p, q = _span(N, 1, i)
        for j in range(lo, hi):
            out[j] = a[j] + 1.0 * p + 2.0 * q
"""

BENCH_INFO = {
    "benchmark": {
        "name": "k",
        "short_name": "k",
        "relative_path": ".",
        "module_name": "k",
        "func_name": "k",
        "domain": "d",
        "dwarf": "d",
        "parameters": {"S": {"N": 8}},
        "init": {"func_name": "", "input_args": [], "output_args": [], "arrays": {"a": "(N,)", "out": "(N,)"}},
        "input_args": ["a", "out"],
        "array_args": ["a", "out"],
        "output_args": ["out"],
    }
}

UNPACKED = ("lo", "hi", "p", "q")


@pytest.fixture(name="kir")
def kir_fixture(tmp_path: pathlib.Path) -> KernelIR:
    (tmp_path / "k_numpy.py").write_text(TUPLE_HELPER_KERNEL)
    (tmp_path / "k.json").write_text(json.dumps(BENCH_INFO))
    return lower(parse_kernel(tmp_path / "k_numpy.py", tmp_path / "k.json"))


def bindings(src: str, name: str) -> list[str]:
    """Every emitted statement that binds ``name``; declarations and comparisons excluded."""
    out = []
    for line in src.splitlines():
        stripped = line.strip()
        if "=" not in stripped or "==" in stripped:
            continue
        if stripped.split("=", 1)[0].strip() == name:
            out.append(stripped)
    return out


@pytest.mark.parametrize("emit", [emit_c, emit_fortran], ids=["c", "fortran"])
def test_every_unpacked_target_is_bound_exactly_once(emit: Callable[[KernelIR], str], kir: KernelIR) -> None:
    """The whole point of the unpack: four names, four bindings, in either language."""
    src = emit(kir)
    bound = {name: bindings(src, name) for name in UNPACKED}
    assert all(len(v) == 1 for v in bound.values()), (
        f"each of {list(UNPACKED)} must be bound exactly once; got { {k: len(v) for k, v in bound.items()} }"
    )
    # Four bindings that all read the same value would mean the tuple was projected once and copied.
    values = [v[0].split("=", 1)[1].strip() for v in bound.values()]
    assert len(set(values)) == len(values), f"unpacked targets share a value: {values}"


def test_the_c_emit_projects_each_element_through_the_conditional(kir: KernelIR) -> None:
    """Element ``i`` must come from element ``i`` of BOTH setups, and from no other element."""
    src = emit_c(kir)
    p_line = bindings(src, "p")[0]
    q_line = bindings(src, "q")[0]
    assert "700" in p_line, f"p lost a setup: {p_line}"
    assert "900" in p_line, f"p lost a setup: {p_line}"
    assert "800" not in p_line, f"p picked up q's element: {p_line}"
    assert "1000" not in p_line, f"p picked up q's element: {p_line}"
    assert "800" in q_line, f"q lost a setup: {q_line}"
    assert "1000" in q_line, f"q lost a setup: {q_line}"
    assert "700" not in q_line, f"q picked up p's element: {q_line}"
    assert "900" not in q_line, f"q picked up p's element: {q_line}"
    # The guard is shared, so it has to be repeated per element rather than evaluated once.
    assert p_line.count("?") >= 1
    assert q_line.count("?") >= 1

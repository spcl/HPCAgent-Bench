# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A manifest's declared array dtype is the dtype the run materialises (compared via ``storage_dtype``), at an
explicit precision rather than the initializer's default."""

import numpy as np
import pytest

from hpcagent_bench.categories import Preset
from hpcagent_bench.dtypes import storage_dtype
from hpcagent_bench.frameworks.benchmark import Benchmark
from hpcagent_bench.spec import KERNELS, BenchSpec

#: The precision the check runs at where the kernel supports it: fp64, the precision a job submission asks for, so it is
#: the precision a disagreement is reached at in practice.
PRECISION = "float64"
#: The Precision-enum spelling of :data:`PRECISION`, to test a manifest's ``allowed_precisions`` list against.
PRECISION_NAME = "fp64"

KERNEL_NAMES = sorted(KERNELS.select_keys("all"))

#: Every manifest parsed ONCE per process.
SPECS = KERNELS.specs()


def declared_dtypes(spec: BenchSpec) -> dict[str, str]:
    """``{array: dtype}`` the manifest declares, from either spelling of the init block."""
    out: dict[str, str] = {}
    if spec.init is None:
        return out
    for name, entry in (spec.init.shapes or {}).items():
        if isinstance(entry, dict) and "dtype" in entry:
            out[name] = entry["dtype"]
    for name, dtype in (spec.init.dtypes or {}).items():
        out.setdefault(name, dtype)
    return out


def check_precision(spec: BenchSpec) -> str:
    """The precision to materialise ``spec`` at: :data:`PRECISION` where the manifest declares fp64, else the first
    precision it DOES declare."""
    return PRECISION if PRECISION_NAME in spec.allowed_precisions else spec.allowed_precisions[0]


def disagreements(key: str) -> list[tuple[str, str, str]]:
    """``(array, declared, realised)`` for every array of ``key`` whose dtype does not match."""
    spec = SPECS[key]
    declared = declared_dtypes(spec)
    if not declared:
        return []
    data = Benchmark(key).get_data(Preset.S, datatype=check_precision(spec))
    bad = []
    for name, want in declared.items():
        value = data.get(name)
        if not isinstance(value, np.ndarray):
            continue
        expected = np.dtype(storage_dtype(want)).name
        if value.dtype.name != expected:
            bad.append((name, expected, value.dtype.name))
    return bad


@pytest.mark.parametrize("key", KERNEL_NAMES)
def test_every_declared_array_dtype_is_the_one_materialised(key: str) -> None:
    bad = disagreements(key)
    at = check_precision(SPECS[key])
    assert not bad, f"declared dtype is not the one the run materialises at {at}: " + ", ".join(
        f"{n}: declared {w}, got {g}" for n, w, g in bad
    )


def undeclared_integer_arrays(key: str) -> list[tuple[str, str]]:
    """``(array, realised)`` for every integer array of ``key`` the manifest leaves undeclared."""
    spec = SPECS[key]
    if spec.init is None:
        return []
    declared = declared_dtypes(spec)
    data = Benchmark(key).get_data(Preset.S, datatype=PRECISION)
    bad = []
    for name in spec.array_args:
        value = data.get(name)
        if isinstance(value, np.ndarray) and value.dtype.kind in "iub" and name not in declared:
            bad.append((name, value.dtype.name))
    return bad


@pytest.mark.parametrize("key", KERNEL_NAMES)
def test_every_integer_array_declares_its_dtype(key: str) -> None:
    """The other direction: an array left undeclared is typed at the run precision."""
    bad = undeclared_integer_arrays(key)
    assert not bad, "an integer array the initializer materialises is not declared: " + ", ".join(
        f"{name}: {dtype}" for name, dtype in bad
    )

# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Once the inputs exist, the framework is bound to THEIR precision: a compile-time-typed framework built at fp64
over fp32 inputs corrupts memory."""

import pathlib
from collections.abc import Iterator

import numpy as np
import pytest

from hpcagent_bench import config
from hpcagent_bench.categories import Preset
from hpcagent_bench.frameworks import framework

#: The kernel the CI failure named: the smallest corpus kernel whose hand-written ``initialize()`` defaults to fp32.
KERNEL = "arc_distance"

PRESET = Preset.S


@pytest.fixture
def dtype_globals(tmp_path: pathlib.Path) -> Iterator[None]:
    """Give the process back the framework dtype globals, and send the run's results shard to ``tmp_path``.
    ``Framework.set_datatype`` writes MODULE globals that every framework and every numpy reference reads."""
    before = (framework.np_float, framework.np_complex)
    config.set_override("record.db_path", str(tmp_path / "hpcagent_bench.db"))
    config.set_override("record.allow_memory_db", True)
    yield
    config.clear_override("record.db_path")
    config.clear_override("record.allow_memory_db")
    framework.np_float, framework.np_complex = before


@pytest.mark.parametrize(
    "draws",
    [
        pytest.param([(None, np.float64)], id="no-datatype-is-fp64"),
        pytest.param([("float32", np.float32)], id="requested-fp32"),
        pytest.param([("float32", np.float32), ("float64", np.float64)], id="one-object-each-precision"),
    ],
)
def test_a_datatype_less_run_materializes_fp64_over_an_fp32_initializer_default(
    draws: list[tuple[str | None, type]],
) -> None:
    """``get_data`` passes the run's precision to the initializer, fp64 when none is requested: an initializer's own
    fp32 default made a "float64" row an fp32 run (nbody)."""
    from hpcagent_bench.frameworks import Benchmark

    bench = Benchmark(KERNEL)
    for datatype, expected in draws:
        bdata = bench.get_data(PRESET, datatype, input_seed=1)
        arrays = [v for v in bdata.values() if isinstance(v, np.ndarray)]
        assert arrays, f"{KERNEL} materialized no arrays at preset {PRESET}"
        materialized = {a.dtype.type for a in arrays}
        assert materialized == {expected}, sorted(np.dtype(t).name for t in materialized)
        assert bdata["datatype"] is expected


def test_run_binds_the_framework_to_the_precision_of_the_data(dtype_globals: None) -> None:
    """An fp32 run leaves the framework bound to the precision the data actually has."""
    from hpcagent_bench.frameworks import Benchmark, Test, generate_framework

    Test(Benchmark(KERNEL), generate_framework("numpy")).run(
        preset=PRESET, validate=False, repeat=1, timeout=120.0, ignore_errors=False, datatype="float32"
    )
    assert framework.np_float is np.float32, (
        f"{KERNEL} ran on fp32 data but the framework is bound to {np.dtype(framework.np_float).name}; "
        "a compiled backend would size its buffers from this and read past the end of every input"
    )


def test_run_records_the_requested_precision_not_the_detected_one(dtype_globals: None, tmp_path: pathlib.Path) -> None:
    """The other half of the same run: the FRAMEWORK follows the data, the recorded ROW follows the request.
    ``datatype`` is the column ``plot -d`` filters on and every speedup groups by."""
    from hpcagent_bench.support.collect import canon_db
    from hpcagent_bench.support.collect.sweep import CanonTarget, run_framework_sweep

    canon = CanonTarget(tmp_path / "canon.db", "resync")
    run_framework_sweep(KERNEL, "numpy", PRESET, False, 1, 120.0, False, None, canon=canon)
    recorded = [row["datatype"] for row in canon_db.read(canon.db, run="resync")]
    assert recorded, f"{KERNEL} recorded no rows in {canon.db}"
    assert set(recorded) == {"float64"}, (
        f"{KERNEL} ran with no --datatype but recorded {sorted(set(recorded))}; the column is the "
        "requested contract, so a `plot -d float64` selection would drop this kernel's rows entirely"
    )

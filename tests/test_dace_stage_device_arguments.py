# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""A host array bound to a device-resident descriptor is staged before the GPU call."""

import types
from typing import ClassVar

import dace
import numpy as np
import pytest

from hpcagent_bench.frameworks import dace_framework
from hpcagent_bench.vocabulary import Arch


class StagedArray:
    """Stand-in for a device array: records what it was staged from."""

    def __init__(self, host: np.ndarray) -> None:
        self.host = host


def device_signature() -> dace.SDFG:
    """``A_data`` and ``x`` on the device, ``table`` on the host, ``alpha`` a by-value scalar."""
    sdfg = dace.SDFG("device_signature")
    sdfg.add_array("A_data", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("x", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("table", [8], dace.float64)
    sdfg.add_scalar("alpha", dace.float64)
    return sdfg


@pytest.fixture
def staging(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dace_framework, "stage_to_device", lambda cupy, arr: StagedArray(arr))


@pytest.mark.usefixtures("staging")
@pytest.mark.parametrize("staged", [True, False], ids=["host-buffer", "left-alone"])
def test_a_host_buffer_for_a_device_descriptor_is_staged(staged: bool) -> None:
    """A host buffer for a device descriptor is staged; host-storage arrays, scalars and already staged arrays are
    left alone."""
    host = np.arange(8.0)
    already = StagedArray(np.zeros(8))
    table = np.ones(8)
    kwargs = {"A_data": host} if staged else {"x": already, "table": table, "alpha": 2.0, "N": 8}
    dace_framework.stage_device_arguments(device_signature(), kwargs, cupy=None)
    if staged:
        assert isinstance(kwargs["A_data"], StagedArray)
        assert kwargs["A_data"].host is host
    else:
        assert kwargs == {"x": already, "table": table, "alpha": 2.0, "N": 8}


# Reproducer: DaCe refused matmul_min_subtract's shape () input for the one-element array its program declares.
def test_a_zero_dimensional_host_array_reaches_an_array_descriptor_as_one_element() -> None:
    sdfg = dace.SDFG("one_element")
    sdfg.add_array("c", [1], dace.float64)
    sdfg.add_scalar("alpha", dace.float64)
    c, alpha = np.array(3.0), np.array(2.0)
    kwargs = {"c": c, "alpha": alpha, "N": 8}
    dace_framework.give_zero_dim_arrays_a_length(sdfg, kwargs)
    assert kwargs["c"].shape == (1,)
    assert np.shares_memory(kwargs["c"], c)
    assert kwargs["alpha"] is alpha


class FakeSpec:
    input_args = ("A", "x")
    output_args = ("x",)


class FakeBench:
    spec = FakeSpec()


class FakeFramework:
    """The members ``DaceFramework.call_args`` reads, for a GPU flavor."""

    column: ClassVar[types.SimpleNamespace] = types.SimpleNamespace(arch=Arch.GPU)

    def arg_renames(self, bench: FakeBench) -> dict[str, str]:
        return {}

    def params(self, bench: FakeBench) -> list[str]:
        return []

    def shape_symbols(self, impl: object, bench: FakeBench, resolved: dict, bound: dict) -> dict:
        return {}

    def import_kernel(self, bench: FakeBench) -> None:
        return None


def test_the_expanded_buffers_of_a_sparse_argument_reach_the_gpu_call_staged(monkeypatch: pytest.MonkeyPatch) -> None:
    """End to end through ``call_args``: ``x`` was staged by the per-run copy; the sparse ``A``'s ``A_data`` buffer
    comes from the data bag as host memory and must be staged here."""
    from hpcagent_bench.initialize import SPARSE_BUFFERS_KEY

    monkeypatch.setattr(dace_framework, "stage_to_device", lambda cupy, arr: StagedArray(arr))
    monkeypatch.setattr(dace_framework, "device_staging_module", lambda: None)
    monkeypatch.setattr(dace_framework, "bind_closure_arrays", lambda program, declared: {})
    sdfg = device_signature()
    impl = dace_framework.TimedCompiledSDFG(None, sdfg, "device_signature")
    staged_x = StagedArray(np.zeros(8))
    bdata = {"A": object(), "A_data": np.arange(8.0), "x": np.zeros(8), SPARSE_BUFFERS_KEY: {"A": ("A_data",)}}

    _, kwargs = dace_framework.DaceFramework.call_args(FakeFramework(), FakeBench(), impl, {"x": staged_x}, bdata)

    assert isinstance(kwargs["A_data"], StagedArray), f"A_data reached the GPU call as {type(kwargs['A_data'])}"
    assert kwargs["x"] is staged_x
